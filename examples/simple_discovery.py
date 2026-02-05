"""
Simple Discovery Example

Demonstrates the agentic symbolic discovery framework on a simple power law.
Shows both agentic convergence and non-agentic failure to satisfy constraints.
"""

import numpy as np
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from learner.kan_learner import KANLearner
from auditor.constraint_auditor import ConstraintAuditor
from auditor.constraints import RangeConstraint
from agent.controller import AgentController
from memory.iteration_log import MemoryStore
from memory.analyzer import MemoryAnalyzer
from experiments.synthetic_benchmark import SyntheticBenchmark
from experiments.comparison import run_comparison


def main():
    """Run simple discovery example."""
    
    print("=" * 70)
    print("SIMPLE AGENTIC SYMBOLIC DISCOVERY EXAMPLE")
    print("=" * 70)
    print("\nObjective: Discover y = x0^2.0 * x1^1.5 from data")
    print("Constraint: Exponents must be between 1.0 and 2.5")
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
    print(f"True exponents: {ground_truth['exponents']}")
    print()
    
    # Define constraints (domain-agnostic!)
    # No physics, no hard-coded knowledge - just generic range constraints
    constraints = [
        RangeConstraint(
            constraint_id='exponent_bounds',
            parameter_name='exponent',
            min_value=1.0,
            max_value=2.5,
            severity=1.0
        )
    ]
    
    print(f"Constraints defined: {len(constraints)}")
    print("  - Exponent range: [1.0, 2.5]")
    print()
    
    # Configure learner
    learner_config = {
        'width': [2, 5, 1],  # 2 inputs, 5 hidden, 1 output
        'grid': 5,
        'k': 3,
        'seed': 42,
        'use_log_space': True,  # Better for power laws
        'device': 'cpu'
    }
    
    # Run comparison
    comparison = run_comparison(
        X=X,
        y=y,
        constraints=constraints,
        max_iterations=20,
        **learner_config
    )
    
    # Analyze agentic memory
    if 'agentic' in comparison and 'memory' in comparison['agentic']:
        print("\n" + "=" * 70)
        print("AGENTIC MEMORY ANALYSIS")
        print("=" * 70)
        
        analyzer = MemoryAnalyzer(comparison['agentic']['memory'])
        print(analyzer.generate_report())
        
        # Plot convergence
        print("\nGenerating convergence plot...")
        analyzer.plot_convergence(
            save_path='results/simple_discovery_convergence.png',
            show=False
        )
        print("Saved: results/simple_discovery_convergence.png")
    
    # Final comparison
    print("\n" + "=" * 70)
    print("FINAL COMPARISON")
    print("=" * 70)
    
    non_ag = comparison['non_agentic']
    ag = comparison['agentic']
    
    print(f"\nNon-Agentic:")
    print(f"  Formula: {non_ag['symbolic'].get('formula', 'N/A')}")
    print(f"  Accepted: {non_ag['accepted']}")
    print(f"  Violation Score: {non_ag.get('final_feedback', {}).get('violation_score', float('inf')):.4f}")
    
    print(f"\nAgentic:")
    print(f"  Formula: {ag['final_symbolic'].get('formula', 'N/A')}")
    print(f"  Accepted: {ag['converged']}")
    print(f"  Violation Score: {ag.get('final_feedback', {}).get('violation_score', float('inf')):.4f}")
    print(f"  Iterations to converge: {ag.get('iterations', 'N/A')}")
    
    print("\n" + "=" * 70)
    print("DEMONSTRATION COMPLETE")
    print("=" * 70)
    
    if ag['converged']:
        print("\n[+] SUCCESS: Agentic approach converged to satisfy constraints!")
    else:
        print("\n[-] Note: Agentic approach did not fully converge (may need more iterations)")
    
    # Calculate scores for comparison
    non_ag_score = non_ag.get('final_feedback', {}).get('violation_score', float('inf'))
    ag_score = ag.get('final_feedback', {}).get('violation_score', float('inf'))
    
    if not non_ag['accepted'] and ag_score < non_ag_score:
        improvement = (non_ag_score - ag_score) / non_ag_score * 100
        print(f"  Agentic approach achieved {improvement:.1f}% better violation score")


if __name__ == '__main__':
    # Create results directory
    Path('results').mkdir(exist_ok=True)
    
    main()
