#!/usr/bin/env python3
"""
Tabular ML Agent — Entry Point
Supports both single-file (auto-split) and pre-split (train/val/test) modes.
"""

import os
import sys
import json
import time
import argparse
from datetime import datetime
from pathlib import Path

# Add parent directory to path so imports work when run from time_series_agent/
sys.path.insert(0, str(Path(__file__).parent))

from graph.tabular_agent_graph import TabularAgentGraph
from config.tabular_config import TABULAR_DEFAULT_CONFIG

if __name__ == "__main__":
    print("=" * 60)
    print("TimeSeriesScientist — Tabular ML Workflow")
    print("=" * 60)

    # ── 1. Parse arguments ────────────────────────────────────────────────
    parser = argparse.ArgumentParser(description="Tabular ML Agent")
    parser.add_argument("--data", type=str, help="Single CSV file (will be auto-split)")
    parser.add_argument("--train", type=str, help="Training CSV file (pre-split mode)")
    parser.add_argument("--val", type=str, help="Validation CSV file (pre-split mode)")
    parser.add_argument("--test", type=str, help="Test CSV file (pre-split mode)")
    parser.add_argument("--target", type=str, default=None, help="Target column name")
    parser.add_argument("--output", type=str, default="results_tabular", help="Output directory")
    parser.add_argument("--n_candidates", type=int, default=5, help="Number of candidate models")
    parser.add_argument("--k_models", type=int, default=3, help="Number of models for ensemble")
    args = parser.parse_args()

    # ── 2. Build config ───────────────────────────────────────────────────
    config = TABULAR_DEFAULT_CONFIG.copy()

    # Determine mode: single-file or pre-split
    if args.train and args.val and args.test:
        # Pre-split mode
        config["mode"] = "pre_split"
        config["train_path"] = args.train
        config["val_path"] = args.val
        config["test_path"] = args.test
        print(f"Mode: Pre-split")
        print(f"  Train: {args.train}")
        print(f"  Val:   {args.val}")
        print(f"  Test:  {args.test}")
    elif args.data:
        # Single-file mode (auto-split)
        config["mode"] = "single_file"
        config["data_path"] = args.data
        print(f"Mode: Single-file (auto-split)")
        print(f"  Data: {args.data}")
    else:
        print("Error: Must provide either --data (single file) or --train/--val/--test (pre-split)")
        sys.exit(1)

    config["target_column"] = args.target
    config["output_dir"] = args.output
    config["n_candidates"] = args.n_candidates
    config["k_models"] = args.k_models
    config["task_type"] = "auto"
    config["debug"] = False

    # ── LLM selection ──────────────────────────────────────────────────────
    config["llm_provider"] = "local_qwen"
    config["llm_model_path"] = "/root/TimeSeriesScientist/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c"
    config["llm_load_in_4bit"] = False
    # ──────────────────────────────────────────────────────────────────────

    # ── 3. Check API key (only needed for OpenAI) ─────────────────────────
    if config["llm_provider"] == "openai" and not os.environ.get("OPENAI_API_KEY"):
        print("Error: Please set the OPENAI_API_KEY environment variable before running.")
        sys.exit(1)

    # ── 4. Initialize graph ───────────────────────────────────────────────
    print("Initializing Tabular Agent Graph...")
    graph = TabularAgentGraph(
        config=config,
        model=config["llm_model"],
        debug=config["debug"]
    )

    # ── 5. Run workflow ───────────────────────────────────────────────────
    print("Running tabular ML workflow...")
    start_time = time.time()
    final_state = graph.run()
    elapsed = time.time() - start_time

    print(f"\nTotal execution time: {elapsed:.2f}s ({elapsed/60:.2f} min)")

    # ── 6. Print summary ──────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)

    predict_result = final_state.get('predict_result', {})
    test_metrics = predict_result.get('test_metrics', {})
    task_type = final_state.get('task_type', 'unknown')

    print(f"Task type: {task_type}")
    print(f"Selected models: {[m['model'] for m in final_state.get('selected_models', [])]}")
    print()

    if test_metrics:
        print("Test Metrics:")
        for model_name, metrics in test_metrics.items():
            if task_type == 'regression':
                print(f"  {model_name}: MAE={metrics.get('mae', 'N/A'):.4f}, "
                      f"RMSE={metrics.get('rmse', 'N/A'):.4f}, "
                      f"R²={metrics.get('r2', 'N/A'):.4f}")
            else:
                print(f"  {model_name}: Accuracy={metrics.get('accuracy', 'N/A'):.4f}, "
                      f"F1={metrics.get('f1', 'N/A'):.4f}")

    print(f"\nOutput directory: {config['output_dir']}")
    print("Experiment completed!")
