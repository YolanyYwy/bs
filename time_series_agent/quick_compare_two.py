#!/usr/bin/env python3
"""
Quick comparison script for two datasets (most common use case).
"""

import sys
import subprocess
from pathlib import Path

def main():
    if len(sys.argv) < 5:
        print("Usage: python quick_compare_two.py <result_dir1> <name1> <result_dir2> <name2> [output_dir]")
        print("\nExample:")
        print("  python quick_compare_two.py \\")
        print("      results_ablation_4A_final PHM2016_4A \\")
        print("      results_ablation_4B_final PHM2016_4B \\")
        print("      comparison_4A_vs_4B")
        sys.exit(1)

    result_dir1 = sys.argv[1]
    name1 = sys.argv[2]
    result_dir2 = sys.argv[3]
    name2 = sys.argv[4]
    output_dir = sys.argv[5] if len(sys.argv) > 5 else f"comparison_{name1}_vs_{name2}"

    # Check if result directories exist
    if not Path(result_dir1).exists():
        print(f"Error: Directory not found: {result_dir1}")
        sys.exit(1)

    if not Path(result_dir2).exists():
        print(f"Error: Directory not found: {result_dir2}")
        sys.exit(1)

    print("="*70)
    print("Quick Comparison: Two Datasets")
    print("="*70)
    print(f"Dataset 1: {name1} ({result_dir1})")
    print(f"Dataset 2: {name2} ({result_dir2})")
    print(f"Output: {output_dir}")
    print("="*70)
    print()

    # Run comparison tool
    cmd = [
        sys.executable,
        "compare_datasets_results.py",
        "--results", result_dir1, result_dir2,
        "--names", name1, name2,
        "--output", output_dir
    ]

    result = subprocess.run(cmd)

    if result.returncode == 0:
        print()
        print("="*70)
        print("Comparison completed successfully!")
        print("="*70)
        print(f"\nView results in: {output_dir}")
    else:
        print()
        print("Error: Comparison failed")
        sys.exit(1)

if __name__ == '__main__':
    main()
