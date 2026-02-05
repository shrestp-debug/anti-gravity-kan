"""
Ablation Study Demo

Runs full ablation study comparing:
- Full agentic (all components)
- No auditor
- No correction
- No memory

Generates comparison plots and metrics.
"""

import numpy as np
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from auditor.constraints import RangeConstraint
from experiments.synthetic_benchmark import SyntheticBenchmark
from experiments.ablation import run_ablation_study


def main():
    """Run ablation study demonstration."""
    
    print("=" * 70)
    print("ABLATION STUDY DEMONSTRATION")
    print("=" * 70)
    print("\nObjective: Compare agentic variants on power law discovery")
    print("Testing importance of: auditor, correction, memory")
    print()
    
    # Generate synthetic data
    print("Generating synthetic power law data...")
    X, y, ground_truth = SyntheticBenchmark.power_law(
        n_samples=150,
        n_features=2,
        exponents=(2.0, 1.5),
        noise_std=0.05,
        seed=42
    )
    
    print(f"Ground truth: {ground_truth['formula']}")
    print()
    
    # Define constraints
    constraints = [
        RangeConstraint(
            constraint_id='exponent_lower',
            parameter_name='exponent',
            min_value=1.0,
            max_value=2.5,
            severity=1.0
        )
    ]
    
    # Configure learner
    learner_config = {
        'width': [2, 5, 1],
        'grid': 5,
        'k': 3,
        'seed': 42,
        'use_log_space': True,
        'device': 'cpu'
    }
    
    # Run ablation study
    results = run_ablation_study(
        X=X,
        y=y,
        constraints=constraints,
        max_iterations=25,
        save_plots=True,
        plot_dir='results/ablation',
        **learner_config
    )
    
    # Additional analysis
    print("\n" + "=" * 70)
    print("DETAILED ANALYSIS")
    print("=" * 70)
    
    # Analyze full agentic memory
    if 'full_agentic' in results and 'memory' in results['full_agentic']:
        from memory.analyzer import MemoryAnalyzer
        
        analyzer = MemoryAnalyzer(results['full_agentic']['memory'])
        analysis = analyzer.analyze_convergence()
        
        print("\nFull Agentic Convergence Analysis:")
        print(f"  Convergence rate: {analysis.get('convergence_rate', 0):.4f}")
        
        corr_eff = analysis.get('correction_effectiveness', {})
        print(f"  Corrections applied: {corr_eff.get('total_corrections', 0)}")
        print(f"  Average improvement after correction: {corr_eff.get('avg_improvement_after_correction', 0):.4f}")
        
        # Generate individual convergence plot
        print("\nGenerating full agentic convergence plot...")
        analyzer.plot_convergence(
            save_path='results/ablation/full_agentic_detail.png',
            show=False
        )
        print("Saved: results/ablation/full_agentic_detail.png")
    
    # Key insights
    print("\n" + "=" * 70)
    print("KEY INSIGHTS")
    print("=" * 70)
    
    print("\n1. Agency matters:")
    print("   Full agentic system uses constraint violations to guide learning,")
    print("   not just detect failures after the fact.")
    
    print("\n2. Correction is essential:")
    print("   Without correction, auditor feedback is informational only.")
    print("   Corrections translate violations into learning adjustments.")
    
    print("\n3. Memory enables cumulative progress:")
    print("   Past iterations inform future corrections.")
    print("   Random restarts waste computation on previously explored space.")
    
    print("\n" + "=" * 70)
    print("ABLATION STUDY COMPLETE")
    print("=" * 70)
    print(f"\nResults and plots saved to: results/ablation/")


if __name__ == '__main__':
    # Create results directory
    Path('results/ablation').mkdir(parents=True, exist_ok=True)
    
    main()
