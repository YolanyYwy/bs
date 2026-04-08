#!/usr/bin/env python3
"""
Batch comparison tool - compare multiple experiment runs.
Useful for comparing different configurations or hyperparameters.
"""

import sys
import subprocess
from pathlib import Path
import argparse

def find_ablation_results(base_dir):
    """Find all ablation result directories under base_dir"""
    base_path = Path(base_dir)

    if not base_path.exists():
        return []

    # Find all directories containing ablation_results_*.json
    result_dirs = []
    for json_file in base_path.rglob("ablation_results_*.json"):
        result_dirs.append(json_file.parent)

    # Remove duplicates
    result_dirs = list(set(result_dirs))
    result_dirs.sort()

    return result_dirs

def main():
    parser = argparse.ArgumentParser(description='Batch comparison of ablation results')
    parser.add_argument('--base-dir', default='.',
                       help='Base directory to search for ablation results')
    parser.add_argument('--pattern', default='results_ablation_*',
                       help='Pattern to match result directories')
    parser.add_argument('--output', default='batch_comparison',
                       help='Output directory')
    parser.add_argument('--auto-name', action='store_true',
                       help='Automatically generate dataset names from directory names')

    args = parser.parse_args()

    print("="*70)
    print("Batch Comparison Tool")
    print("="*70)
    print(f"Base directory: {args.base_dir}")
    print(f"Pattern: {args.pattern}")
    print()

    # Find all result directories
    base_path = Path(args.base_dir)
    result_dirs = sorted(base_path.glob(args.pattern))

    if not result_dirs:
        print(f"Error: No directories found matching pattern: {args.pattern}")
        sys.exit(1)

    # Filter directories that contain ablation results
    valid_dirs = []
    for dir_path in result_dirs:
        json_files = list(dir_path.glob("ablation_results_*.json"))
        if json_files:
            valid_dirs.append(dir_path)

    if not valid_dirs:
        print("Error: No valid ablation results found")
        sys.exit(1)

    print(f"Found {len(valid_dirs)} result directories:")
    for i, dir_path in enumerate(valid_dirs, 1):
        print(f"  {i}. {dir_path.name}")
    print()

    # Generate dataset names
    if args.auto_name:
        # Extract meaningful names from directory names
        dataset_names = []
        for dir_path in valid_dirs:
            # Remove common prefixes/suffixes
            name = dir_path.name
            name = name.replace('results_ablation_', '')
            name = name.replace('_final', '')
            name = name.replace('results_', '')
            dataset_names.append(name)
    else:
        # Ask user for names
        print("Enter dataset names (or press Enter to use directory names):")
        dataset_names = []
        for i, dir_path in enumerate(valid_dirs, 1):
            default_name = dir_path.name.replace('results_ablation_', '').replace('_final', '')
            user_input = input(f"  {i}. Name for {dir_path.name} [{default_name}]: ").strip()
            dataset_names.append(user_input if user_input else default_name)
        print()

    print("Dataset mapping:")
    for dir_path, name in zip(valid_dirs, dataset_names):
        print(f"  {dir_path.name} -> {name}")
    print()

    # Run comparison
    print("Running comparison...")
    cmd = [
        sys.executable,
        "compare_datasets_results.py",
        "--results"] + [str(d) for d in valid_dirs] + [
        "--names"] + dataset_names + [
        "--output", args.output
    ]

    result = subprocess.run(cmd)

    if result.returncode == 0:
        print()
        print("="*70)
        print("Batch comparison completed successfully!")
        print("="*70)
        print(f"\nView results in: {args.output}")
    else:
        print()
        print("Error: Comparison failed")
        sys.exit(1)

if __name__ == '__main__':
    main()
