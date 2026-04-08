"""
TabularAgentGraph — LangGraph orchestration for tabular ML workflow.
Mirrors TimeSeriesAgentGraph but uses a single train/val/test split (no slicing).
"""

import os
import pandas as pd
import numpy as np
import logging
import json
from typing import Dict, Any
from pathlib import Path
from datetime import datetime

from langgraph.graph import StateGraph, END

from agents.tabular_preprocess_agent import TabularPreprocessAgent
from agents.tabular_analysis_agent import TabularAnalysisAgent
from agents.tabular_model_agent import TabularModelAgent
from agents.tabular_predict_agent import TabularPredictAgent
from agents.tabular_report_agent import TabularReportAgent
from utils.tabular_data_utils import TabularDataLoader, TabularDataSplitter
from utils.file_utils import FileSaver

logger = logging.getLogger(__name__)


class TabularAgentGraph:
    """
    LangGraph-based orchestrator for tabular ML agents.
    Pipeline: preprocess → analyze → model_select → predict → report
    """

    def __init__(self, config: Dict[str, Any], model: str = "gpt-4o", debug: bool = False):
        self.config = config
        self.model = model
        self.debug = debug

        output_dir = config.get('output_dir', 'results_tabular')
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        self.output_dir = output_dir

        # Instantiate agents
        self.preprocess_agent = TabularPreprocessAgent(model, config)
        self.analysis_agent = TabularAnalysisAgent(model, config)
        self.model_agent = TabularModelAgent(model, config)
        self.predict_agent = TabularPredictAgent(model, config)
        self.report_agent = TabularReportAgent(model, config)

        self.graph = self._build_graph()

    # ─────────────────────────── Nodes ───────────────────────────────────

    def _preprocess_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        print("  [preprocess] Cleaning data and inferring types...")
        result = self.preprocess_agent.run(
            state['raw_data'],
            state['target_column'],
            output_dir=self.output_dir
        )
        state['cleaned_data'] = result['cleaned_data']
        state['feature_types'] = result['feature_types']
        state['task_type'] = result['task_type']
        state['quality_report'] = result['quality_report']
        state['analysis_stats'] = result.get('analysis_stats', {})
        state['data_summary'] = result.get('data_summary', '')
        state['preprocess_visualizations'] = result['visualizations']
        state['preprocess_config'] = result['preprocess_config']
        state['target_column'] = result['preprocess_config'].get('target_column', state['target_column'])

        # Check if data is already split (pre-split mode)
        mode = state['config'].get('mode', 'single_file')
        if mode == 'pre_split':
            # Use existing splits, just apply preprocessing to each
            print("  [preprocess] Using pre-split data (no re-splitting)")
            X_train = state['X_train']
            X_val = state['X_val']
            X_test = state['X_test']
            y_train = state['y_train']
            y_val = state['y_val']
            y_test = state['y_test']

            # Apply same preprocessing to all splits
            # (Note: cleaned_data is only train set in pre-split mode)
            # We need to apply the same cleaning to val and test
            # For now, assume they're already clean (same source)
        else:
            # Single-file mode: split after cleaning
            X_train, X_val, X_test, y_train, y_val, y_test = TabularDataSplitter.split(
                state['cleaned_data'],
                state['target_column'],
                state['task_type'],
                train_ratio=state['config'].get('train_ratio', 0.6),
                val_ratio=state['config'].get('val_ratio', 0.2),
                test_ratio=state['config'].get('test_ratio', 0.2),
                random_seed=state['config'].get('random_seed', 42),
            )

        # Apply feature engineering if enabled
        # For small datasets (<1000 samples), disable polynomial features to avoid overfitting
        n_samples = len(X_train)
        enable_fe = state['config'].get('enable_feature_engineering', True)

        if enable_fe and n_samples < 1000:
            # Small data: only use scaling, no polynomial or aggressive selection
            print(f"  [preprocess] Small dataset ({n_samples} samples), using conservative feature engineering...")
            try:
                from utils.feature_engineering import engineer_features
                X_train, X_val, X_test = engineer_features(
                    X_train, y_train, X_val, X_test,
                    state['feature_types'],
                    state['task_type'],
                    config={
                        'enable_polynomial': False,  # Disable for small data
                        'enable_scaling': True,
                        'enable_selection': False,   # Keep all features for small data
                        'enable_pca': False,
                    }
                )
                print(f"  [preprocess] Features after engineering: {X_train.shape[1]} (was {len(state['feature_types'])})")
            except Exception as e:
                logger.warning(f"Feature engineering failed: {e}, using cleaned data")
        elif enable_fe:
            # Large data: use full feature engineering
            print("  [preprocess] Applying feature engineering...")
            try:
                from utils.feature_engineering import engineer_features
                X_train, X_val, X_test = engineer_features(
                    X_train, y_train, X_val, X_test,
                    state['feature_types'],
                    state['task_type'],
                    config={
                        'enable_polynomial': state['config'].get('enable_polynomial', True),
                        'enable_scaling': state['config'].get('enable_scaling', True),
                        'enable_selection': state['config'].get('enable_selection', True),
                        'enable_pca': state['config'].get('enable_pca', False),
                    }
                )
                print(f"  [preprocess] Features after engineering: {X_train.shape[1]} (was {len(state['feature_types'])})")
            except Exception as e:
                logger.warning(f"Feature engineering failed: {e}, using cleaned data")

        state['X_train'] = X_train
        state['X_val'] = X_val
        state['X_test'] = X_test
        state['y_train'] = y_train
        state['y_val'] = y_val
        state['y_test'] = y_test
        print(f"  [preprocess] task_type={state['task_type']}, shape={state['cleaned_data'].shape}")
        print(f"  [preprocess] split: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")
        return state

    def _analyze_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        print("  [analyze] Selecting models based on data analysis...")
        result = self.analysis_agent.run(
            state['cleaned_data'],
            state['feature_types'],
            state['task_type'],
            state['target_column'],
            analysis_stats=state.get('analysis_stats'),
            data_summary=state.get('data_summary'),
        )
        state['analysis_result'] = result
        print(f"  [analyze] Recommendations: {result.get('recommendations', [])}")
        print(f"  [analyze] Reasoning: {result.get('reasoning', '')}")
        return state

    def _model_select_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        print("  [model_select] Selecting and validating models...")
        result = self.model_agent.run(
            state['analysis_result'],
            state['X_train'], state['y_train'],
            state['X_val'], state['y_val'],
            state['task_type']
        )
        state['selected_models'] = result
        state['best_hyperparameters'] = {m['model']: m['hyperparameters'] for m in result}
        state['val_metrics'] = {m['model']: m['val_metrics'] for m in result}
        print(f"  [model_select] Selected: {[m['model'] for m in result]}")
        return state

    def _predict_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        print("  [predict] Generating ensemble predictions...")
        X_fit = pd.concat([state['X_train'], state['X_val']], ignore_index=True)
        y_fit = pd.concat([state['y_train'], state['y_val']], ignore_index=True)
        result = self.predict_agent.run(
            state['selected_models'],
            X_fit, y_fit,
            state['X_test'], state['y_test'],
            state['task_type'],
            output_dir=self.output_dir
        )
        state['predict_result'] = result
        state['final_training_scope'] = 'train_val'
        state['final_training_rows'] = len(X_fit)
        print(f"  [predict] Test metrics: {result.get('test_metrics', {})}")
        return state

    def _report_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        print("  [report] Generating report...")
        experiment_summary = {
            'task_type': state.get('task_type'),
            'target_column': state.get('target_column'),
            'quality_report': state.get('quality_report', {}),
            'feature_types': state.get('feature_types', {}),
            'analysis_result': state.get('analysis_result', {}),
            'selected_models': [m['model'] for m in state.get('selected_models', [])],
            'best_hyperparameters': state.get('best_hyperparameters', {}),
            'val_metrics': state.get('val_metrics', {}),
            'test_metrics': state.get('predict_result', {}).get('test_metrics', {}),
            'ensemble_predictions': state.get('predict_result', {}).get('ensemble_predictions', {}),
            'final_training_scope': state.get('final_training_scope', 'train'),
            'final_training_rows': state.get('final_training_rows', len(state.get('X_train', []))),
            'config': {k: v for k, v in state.get('config', {}).items()
                       if not isinstance(v, (pd.DataFrame, pd.Series))},
        }
        report = self.report_agent.run(experiment_summary)
        state['report'] = report
        state['experiment_summary'] = experiment_summary
        return state

    # ─────────────────────────── Graph ───────────────────────────────────

    def _build_graph(self):
        workflow = StateGraph(dict)
        workflow.add_node("preprocess", self._preprocess_node)
        workflow.add_node("analyze", self._analyze_node)
        workflow.add_node("model_select", self._model_select_node)
        workflow.add_node("predict", self._predict_node)
        workflow.add_node("report", self._report_node)
        workflow.add_edge("preprocess", "analyze")
        workflow.add_edge("analyze", "model_select")
        workflow.add_edge("model_select", "predict")
        workflow.add_edge("predict", "report")
        workflow.add_edge("report", END)
        workflow.set_entry_point("preprocess")
        return workflow.compile()

    # ─────────────────────────── Run ─────────────────────────────────────

    def run(self) -> Dict[str, Any]:
        print("=" * 60)
        print("TabularAgentGraph: loading data...")

        mode = self.config.get('mode', 'single_file')
        target_column = self.config.get('target_column')

        if mode == 'pre_split':
            # Pre-split mode: load train/val/test separately
            train_path = self.config.get('train_path')
            val_path = self.config.get('val_path')
            test_path = self.config.get('test_path')

            if not all([train_path, val_path, test_path]):
                raise ValueError("Pre-split mode requires train_path, val_path, and test_path")

            # Load all three files
            df_train, target_column = TabularDataLoader.load(train_path, target_column)
            df_val, _ = TabularDataLoader.load(val_path, target_column)
            df_test, _ = TabularDataLoader.load(test_path, target_column)

            # Infer task type from training data
            task_type_cfg = self.config.get('task_type', 'auto')
            if task_type_cfg == 'auto':
                task_type = TabularDataLoader.infer_task_type(df_train, target_column)
            else:
                task_type = task_type_cfg

            # Split features and target
            X_train = df_train.drop(columns=[target_column])
            y_train = df_train[target_column]
            X_val = df_val.drop(columns=[target_column])
            y_val = df_val[target_column]
            X_test = df_test.drop(columns=[target_column])
            y_test = df_test[target_column]

            # Use train data as raw_data for preprocessing agent
            raw_df = df_train

            print(f"Data loaded (pre-split): target='{target_column}', task={task_type}")
            print(f"  Train: {df_train.shape}")
            print(f"  Val:   {df_val.shape}")
            print(f"  Test:  {df_test.shape}")

        else:
            # Single-file mode: auto-split
            data_path = self.config.get('data_path')
            if not data_path:
                raise ValueError("Single-file mode requires data_path")

            # Load data
            df, target_column = TabularDataLoader.load(data_path, target_column)

            # Infer task type early (for stratified split)
            task_type_cfg = self.config.get('task_type', 'auto')
            if task_type_cfg == 'auto':
                task_type = TabularDataLoader.infer_task_type(df, target_column)
            else:
                task_type = task_type_cfg

            # Split data
            X_train, X_val, X_test, y_train, y_val, y_test = TabularDataSplitter.split(
                df, target_column, task_type,
                train_ratio=self.config.get('train_ratio', 0.6),
                val_ratio=self.config.get('val_ratio', 0.2),
                test_ratio=self.config.get('test_ratio', 0.2),
                random_seed=self.config.get('random_seed', 42),
            )

            raw_df = df

            print(f"Data loaded (auto-split): {df.shape}, target='{target_column}', task={task_type}")
            print(f"Split: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")

        print("=" * 60)

        # Build initial state
        state = {
            'raw_data': raw_df,
            'target_column': target_column,
            'X_train': X_train,
            'X_val': X_val,
            'X_test': X_test,
            'y_train': y_train,
            'y_val': y_val,
            'y_test': y_test,
            'config': self.config,
        }

        # Run graph
        if self.debug:
            trace = []
            for chunk in self.graph.stream(state):
                trace.append(chunk)
            final_state = trace[-1]
        else:
            final_state = self.graph.invoke(state)

        # Save outputs
        self._save_results(final_state)

        return final_state

    # ─────────────────────────── Save ────────────────────────────────────

    def _save_results(self, state: Dict[str, Any]):
        output_path = Path(self.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Save JSON report
        summary = state.get('experiment_summary', {})
        predict_result = state.get('predict_result', {})
        full_result = {
            'timestamp': timestamp,
            'experiment_summary': summary,
            'test_metrics': predict_result.get('test_metrics', {}),
            'ensemble_predictions': predict_result.get('ensemble_predictions', {}),
            'confidence_intervals': predict_result.get('confidence_intervals', {}),
            'visualizations': {
                **state.get('preprocess_visualizations', {}),
                **predict_result.get('visualizations', {}),
            },
            'report': state.get('report', ''),
        }

        json_path = output_path / f"tabular_results_{timestamp}.json"
        try:
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(full_result, f, indent=2, ensure_ascii=False, default=str)
            print(f"Results saved to: {json_path}")
        except Exception as e:
            logger.error(f"Failed to save JSON results: {e}")

        # Save markdown report
        report = state.get('report', '')
        if report:
            md_path = output_path / f"tabular_report_{timestamp}.md"
            try:
                md_path.write_text(report, encoding='utf-8')
                print(f"Report saved to: {md_path}")
            except Exception as e:
                logger.error(f"Failed to save markdown report: {e}")
