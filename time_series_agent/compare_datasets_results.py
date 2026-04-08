#!/usr/bin/env python3
"""
Compare ablation study results across multiple datasets.
Generate radar charts and comparison plots for MAE, RMSE, R2.
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import argparse

# Set Chinese font
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def load_ablation_results(result_dir):
    """Load ablation study results from a directory"""
    result_dir = Path(result_dir)

    # Find the ablation results JSON file
    json_files = list(result_dir.glob("ablation_results_*.json"))

    if not json_files:
        print(f"Warning: No ablation results found in {result_dir}")
        return None

    # Use the most recent file
    json_file = sorted(json_files)[-1]

    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    return data

def extract_metrics(ablation_data):
    """Extract metrics from ablation data"""
    metrics = {}

    # Handle both old format (direct A/B/C/D keys) and new format (nested in 'results')
    if 'results' in ablation_data:
        # New format: {"results": {"A": {...}, "B": {...}}}
        data_to_process = ablation_data['results']
    else:
        # Old format: {"A": {...}, "B": {...}}
        data_to_process = ablation_data

    for group, result in data_to_process.items():
        if group in ['A', 'B', 'C', 'D']:
            ensemble = result.get('ensemble', {})
            metrics[group] = {
                'mae': ensemble.get('mae', float('inf')),
                'rmse': ensemble.get('rmse', float('inf')),
                'r2': ensemble.get('r2', 0.0)
            }

    return metrics

def plot_radar_chart(datasets_metrics, output_path):
    """
    Plot radar chart comparing A/B/C/D groups across datasets.
    Each dataset is a separate subplot.
    """
    n_datasets = len(datasets_metrics)

    # Create subplots
    fig, axes = plt.subplots(1, n_datasets, figsize=(6*n_datasets, 6),
                             subplot_kw=dict(projection='polar'))

    if n_datasets == 1:
        axes = [axes]

    groups = ['A', 'B', 'C', 'D']
    group_labels = {
        'A': 'Full System',
        'B': 'w/o Analysis',
        'C': 'w/o HPO',
        'D': 'w/o Preprocess'
    }
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

    for idx, (dataset_name, metrics) in enumerate(datasets_metrics.items()):
        ax = axes[idx]

        # Prepare data for radar chart
        # Use normalized metrics (lower is better for MAE/RMSE, higher is better for R2)
        categories = ['MAE\n(lower better)', 'RMSE\n(lower better)', 'R²\n(higher better)']
        n_categories = len(categories)

        # Calculate angles for each axis
        angles = np.linspace(0, 2 * np.pi, n_categories, endpoint=False).tolist()
        angles += angles[:1]  # Complete the circle

        # Plot each group
        for group, color in zip(groups, colors):
            if group not in metrics:
                continue

            m = metrics[group]

            # Normalize metrics to 0-1 scale for visualization
            # For MAE and RMSE: invert so that lower is better shows as higher on radar
            # For R2: keep as is (higher is better)

            # Get all values for normalization
            all_mae = [metrics[g]['mae'] for g in groups if g in metrics]
            all_rmse = [metrics[g]['rmse'] for g in groups if g in metrics]
            all_r2 = [metrics[g]['r2'] for g in groups if g in metrics]

            mae_min, mae_max = min(all_mae), max(all_mae)
            rmse_min, rmse_max = min(all_rmse), max(all_rmse)
            r2_min, r2_max = min(all_r2), max(all_r2)

            # Normalize (invert MAE and RMSE so higher is better on chart)
            if mae_max > mae_min:
                mae_norm = 1 - (m['mae'] - mae_min) / (mae_max - mae_min)
            else:
                mae_norm = 1.0

            if rmse_max > rmse_min:
                rmse_norm = 1 - (m['rmse'] - rmse_min) / (rmse_max - rmse_min)
            else:
                rmse_norm = 1.0

            if r2_max > r2_min:
                r2_norm = (m['r2'] - r2_min) / (r2_max - r2_min)
            else:
                r2_norm = 1.0

            values = [mae_norm, rmse_norm, r2_norm]
            values += values[:1]  # Complete the circle

            # Plot
            ax.plot(angles, values, 'o-', linewidth=2, label=group_labels[group], color=color)
            ax.fill(angles, values, alpha=0.15, color=color)

        # Customize
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, fontsize=10)
        ax.set_ylim(0, 1)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=8)
        ax.grid(True)
        ax.set_title(f'{dataset_name}', fontsize=14, fontweight='bold', pad=20)

        if idx == 0:
            ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=10)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved radar chart: {output_path}")
    plt.close()

def plot_metric_comparison(datasets_metrics, metric_name, output_path):
    """
    Plot bar chart comparing a specific metric across datasets.
    """
    groups = ['A', 'B', 'C', 'D']
    group_labels = {
        'A': 'Full System',
        'B': 'w/o Analysis',
        'C': 'w/o HPO',
        'D': 'w/o Preprocess'
    }
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

    # Prepare data
    datasets = list(datasets_metrics.keys())
    n_datasets = len(datasets)
    n_groups = len(groups)

    # Create figure
    fig, ax = plt.subplots(figsize=(max(10, 2*n_datasets), 6))

    # Bar width and positions
    bar_width = 0.2
    x = np.arange(n_datasets)

    # Plot bars for each group
    for i, group in enumerate(groups):
        values = []
        for dataset in datasets:
            metrics = datasets_metrics[dataset]
            if group in metrics:
                values.append(metrics[group][metric_name.lower()])
            else:
                values.append(0)

        offset = (i - n_groups/2 + 0.5) * bar_width
        bars = ax.bar(x + offset, values, bar_width, label=group_labels[group], color=colors[i])

        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}',
                       ha='center', va='bottom', fontsize=8)

    # Customize
    ax.set_xlabel('Dataset', fontsize=12, fontweight='bold')
    ax.set_ylabel(metric_name, fontsize=12, fontweight='bold')
    ax.set_title(f'{metric_name} Comparison Across Datasets', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=45, ha='right')
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved {metric_name} comparison: {output_path}")
    plt.close()

def plot_heatmap(datasets_metrics, output_path):
    """
    Plot heatmap showing MAE values for all datasets and groups.
    """
    groups = ['A', 'B', 'C', 'D']
    group_labels = {
        'A': 'Full System',
        'B': 'w/o Analysis',
        'C': 'w/o HPO',
        'D': 'w/o Preprocess'
    }

    datasets = list(datasets_metrics.keys())

    # Prepare data matrix
    data_matrix = []
    for dataset in datasets:
        row = []
        for group in groups:
            if group in datasets_metrics[dataset]:
                row.append(datasets_metrics[dataset][group]['mae'])
            else:
                row.append(np.nan)
        data_matrix.append(row)

    data_matrix = np.array(data_matrix)

    # Create heatmap
    fig, ax = plt.subplots(figsize=(8, max(4, len(datasets)*0.5)))

    im = ax.imshow(data_matrix, cmap='RdYlGn_r', aspect='auto')

    # Set ticks
    ax.set_xticks(np.arange(len(groups)))
    ax.set_yticks(np.arange(len(datasets)))
    ax.set_xticklabels([group_labels[g] for g in groups])
    ax.set_yticklabels(datasets)

    # Rotate the tick labels
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Add colorbar
    cbar = ax.figure.colorbar(im, ax=ax)
    cbar.ax.set_ylabel("MAE (lower is better)", rotation=-90, va="bottom", fontsize=10)

    # Add text annotations
    for i in range(len(datasets)):
        for j in range(len(groups)):
            if not np.isnan(data_matrix[i, j]):
                text = ax.text(j, i, f'{data_matrix[i, j]:.3f}',
                             ha="center", va="center", color="black", fontsize=9)

    ax.set_title("MAE Heatmap Across Datasets and Groups", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved heatmap: {output_path}")
    plt.close()

def plot_improvement_analysis(datasets_metrics, output_path):
    """
    Plot improvement of A (Full System) over other groups.
    """
    groups = ['B', 'C', 'D']
    group_labels = {
        'B': 'vs w/o Analysis',
        'C': 'vs w/o HPO',
        'D': 'vs w/o Preprocess'
    }
    colors = ['#ff7f0e', '#2ca02c', '#d62728']

    datasets = list(datasets_metrics.keys())
    n_datasets = len(datasets)

    # Calculate improvement percentages
    improvements = {g: [] for g in groups}

    for dataset in datasets:
        metrics = datasets_metrics[dataset]
        if 'A' not in metrics:
            for g in groups:
                improvements[g].append(0)
            continue

        mae_a = metrics['A']['mae']

        for g in groups:
            if g in metrics:
                mae_g = metrics[g]['mae']
                # Improvement = (mae_g - mae_a) / mae_g * 100
                if mae_g > 0:
                    improvement = (mae_g - mae_a) / mae_g * 100
                else:
                    improvement = 0
            else:
                improvement = 0
            improvements[g].append(improvement)

    # Create figure
    fig, ax = plt.subplots(figsize=(max(10, 2*n_datasets), 6))

    # Bar width and positions
    bar_width = 0.25
    x = np.arange(n_datasets)

    # Plot bars for each comparison
    for i, group in enumerate(groups):
        offset = (i - len(groups)/2 + 0.5) * bar_width
        bars = ax.bar(x + offset, improvements[group], bar_width,
                     label=group_labels[group], color=colors[i])

        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            if abs(height) > 0.1:
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.1f}%',
                       ha='center', va='bottom' if height > 0 else 'top', fontsize=8)

    # Add horizontal line at y=0
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)

    # Customize
    ax.set_xlabel('Dataset', fontsize=12, fontweight='bold')
    ax.set_ylabel('MAE Improvement (%)', fontsize=12, fontweight='bold')
    ax.set_title('Full System (A) Improvement Over Other Groups', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=45, ha='right')
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved improvement analysis: {output_path}")
    plt.close()

def generate_summary_table(datasets_metrics, output_path):
    """
    Generate a summary table in CSV format.
    """
    groups = ['A', 'B', 'C', 'D']

    rows = []
    for dataset in datasets_metrics.keys():
        metrics = datasets_metrics[dataset]
        for group in groups:
            if group in metrics:
                m = metrics[group]
                rows.append({
                    'Dataset': dataset,
                    'Group': group,
                    'MAE': m['mae'],
                    'RMSE': m['rmse'],
                    'R2': m['r2']
                })

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    print(f"Saved summary table: {output_path}")

    return df

def main():
    parser = argparse.ArgumentParser(description='Compare ablation study results across datasets')
    parser.add_argument('--results', nargs='+', required=True,
                       help='Paths to ablation result directories')
    parser.add_argument('--names', nargs='+', required=True,
                       help='Names for each dataset')
    parser.add_argument('--output', default='comparison_results',
                       help='Output directory for plots')

    args = parser.parse_args()

    if len(args.results) != len(args.names):
        print("Error: Number of result directories must match number of names")
        return

    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load all results
    print("Loading ablation results...")
    datasets_metrics = {}

    for result_dir, name in zip(args.results, args.names):
        print(f"  Loading {name} from {result_dir}...")
        data = load_ablation_results(result_dir)
        if data:
            metrics = extract_metrics(data)
            datasets_metrics[name] = metrics
            print(f"    Found groups: {list(metrics.keys())}")

    if not datasets_metrics:
        print("Error: No valid results found")
        return

    print(f"\nLoaded {len(datasets_metrics)} datasets")

    # Generate plots
    print("\nGenerating plots...")

    # 1. Radar chart
    plot_radar_chart(datasets_metrics, output_dir / 'radar_chart.png')

    # 2. MAE comparison
    plot_metric_comparison(datasets_metrics, 'MAE', output_dir / 'mae_comparison.png')

    # 3. RMSE comparison
    plot_metric_comparison(datasets_metrics, 'RMSE', output_dir / 'rmse_comparison.png')

    # 4. R2 comparison
    plot_metric_comparison(datasets_metrics, 'R2', output_dir / 'r2_comparison.png')

    # 5. Heatmap
    plot_heatmap(datasets_metrics, output_dir / 'mae_heatmap.png')

    # 6. Improvement analysis
    plot_improvement_analysis(datasets_metrics, output_dir / 'improvement_analysis.png')

    # 7. Summary table
    df = generate_summary_table(datasets_metrics, output_dir / 'summary_table.csv')

    print("\n" + "="*70)
    print("Summary Table:")
    print("="*70)
    print(df.to_string(index=False))
    print("="*70)

    print(f"\nAll plots saved to: {output_dir}")
    print("\nGenerated files:")
    print("  - radar_chart.png: Radar chart comparing all groups")
    print("  - mae_comparison.png: MAE bar chart")
    print("  - rmse_comparison.png: RMSE bar chart")
    print("  - r2_comparison.png: R2 bar chart")
    print("  - mae_heatmap.png: MAE heatmap")
    print("  - improvement_analysis.png: A group improvement over others")
    print("  - summary_table.csv: Summary table in CSV format")

if __name__ == '__main__':
    main()
