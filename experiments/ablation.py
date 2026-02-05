"""Ablation study framework."""

import numpy as np
from typing import Dict, Any, List

from learner.kan_learner import KANLearner
from auditor.constraint_auditor import ConstraintAuditor
from agent.controller import AgentController
from agent.corrector import RegularizationCorrector
from memory.iteration_log import MemoryStore
from memory.analyzer import MemoryAnalyzer


class NoOpCorrector:
    """Corrector that does nothing (for ablation)."""
    def compute_correction(self, violations):
        return {'type': 'reset'}  # Reset any previous corrections


def run_ablation_study(
    X: np.ndarray,
    y: np.ndarray,
    constraints: list,
    max_iterations: int = 30,
    save_plots: bool = True,
    plot_dir: str = 'results',
    **learner_kwargs
) -> Dict[str, Any]:
    """
    Run ablation study with different configurations.
    
    Variants:
    1. Full agentic (all components)
    2. No auditor (learner only, no constraints)
    3. No correction (auditor feedback ignored)
    4. No memory (fresh start each iteration - not fully implemented)
    
    Args:
        X: Input features
        y: Target values
        constraints: List of Constraint objects
        max_iterations: Maximum iterations
        save_plots: Whether to save comparison plots
        plot_dir: Directory for plots
        **learner_kwargs: KANLearner configuration
        
    Returns:
        Dictionary with all variant results
    """
    print("=" * 70)
    print("ABLATION STUDY")
    print("=" * 70)
    
    results = {}
    
    # VARIANT 1: Full agentic
    print("\n[1/4] FULL AGENTIC (all components)")
    print("-" * 70)
    
    learner_1 = KANLearner(**learner_kwargs)
    auditor_1 = ConstraintAuditor(constraints=constraints)
    memory_1 = MemoryStore()
    agent_1 = AgentController(
        learner=learner_1,
        auditor=auditor_1,
        memory=memory_1,
        max_iterations=max_iterations,
        verbose=False  # Reduce output in ablation
    )
    
    result_1 = agent_1.run(X, y, steps=100)
    results['full_agentic'] = {
        'result': result_1,
        'memory': memory_1,
        'description': 'Full agentic with all components'
    }
    
    print(f"Converged: {result_1['converged']}")
    print(f"Final violation score: {result_1['final_feedback'].get('violation_score', float('inf')):.4f}")
    print(f"Iterations: {result_1['iterations']}")
    
    # VARIANT 2: No auditor (just KAN training)
    print("\n[2/4] NO AUDITOR (learner only)")
    print("-" * 70)
    
    learner_2 = KANLearner(**learner_kwargs)
    learner_2.train(X, y, steps=100 * max_iterations)  # Same total training steps
    
    symbolic_2 = learner_2.extract_symbolic()
    # Still evaluate with auditor to compare
    auditor_eval = ConstraintAuditor(constraints=constraints)
    feedback_2 = auditor_eval.audit(symbolic_2)
    
    results['no_auditor'] = {
        'symbolic': symbolic_2,
        'feedback': feedback_2,
        'description': 'No constraint auditing'
    }
    
    print(f"Converged: {feedback_2.get('accepted', False)}")
    print(f"Final violation score: {feedback_2.get('violation_score', float('inf')):.4f}")
    
    # VARIANT 3: No correction (auditor feedback ignored)
    print("\n[3/4] NO CORRECTION (feedback ignored)")
    print("-" * 70)
    
    learner_3 = KANLearner(**learner_kwargs)
    auditor_3 = ConstraintAuditor(constraints=constraints)
    memory_3 = MemoryStore()
    
    # Use no-op corrector
    agent_3 = AgentController(
        learner=learner_3,
        auditor=auditor_3,
        corrector=NoOpCorrector(),
        memory=memory_3,
        max_iterations=max_iterations,
        verbose=False
    )
    
    result_3 = agent_3.run(X, y, steps=100)
    results['no_correction'] = {
        'result': result_3,
        'memory': memory_3,
        'description': 'Auditor present but no corrections'
    }
    
    print(f"Converged: {result_3['converged']}")
    print(f"Final violation score: {result_3['final_feedback'].get('violation_score', float('inf')):.4f}")
    print(f"Iterations: {result_3['iterations']}")
    
    # VARIANT 4: No memory (simplified - just train multiple times independently)
    print("\n[4/4] NO MEMORY (independent retraining)")
    print("-" * 70)
    
    # Simulate multiple independent training runs
    best_violation = float('inf')
    best_symbolic = None
    
    for i in range(max_iterations):
        learner_4 = KANLearner(seed=i, **{k: v for k, v in learner_kwargs.items() if k != 'seed'})
        learner_4.train(X, y, steps=100)
        symbolic = learner_4.extract_symbolic()
        feedback = ConstraintAuditor(constraints=constraints).audit(symbolic)
        
        if feedback.get('violation_score', float('inf')) < best_violation:
            best_violation = feedback.get('violation_score', float('inf'))
            best_symbolic = symbolic
            best_feedback = feedback
    
    results['no_memory'] = {
        'symbolic': best_symbolic,
        'feedback': best_feedback,
        'description': 'No persistent memory (random restarts)'
    }
    
    print(f"Converged: {best_feedback.get('accepted', False)}")
    print(f"Best violation score: {best_violation:.4f}")
    
    # Print summary
    print("\n" + "=" * 70)
    print("ABLATION SUMMARY")
    print("=" * 70)
    
    summary_data = [
        ('Full Agentic', results['full_agentic']['result']['final_feedback'].get('violation_score', float('inf')),
         results['full_agentic']['result']['converged']),
        ('No Auditor', results['no_auditor']['feedback'].get('violation_score', float('inf')),
         results['no_auditor']['feedback'].get('accepted', False)),
        ('No Correction', results['no_correction']['result']['final_feedback'].get('violation_score', float('inf')),
         results['no_correction']['result']['converged']),
        ('No Memory', results['no_memory']['feedback'].get('violation_score', float('inf')),
         results['no_memory']['feedback'].get('accepted', False))
    ]
    
    print(f"\n{'Variant':<20} {'Violation Score':<20} {'Converged':<15}")
    print("-" * 70)
    for name, score, converged in summary_data:
        print(f"{name:<20} {score:<20.4f} {'✓' if converged else '✗':<15}")
    
    # Generate comparison plot if requested
    if save_plots and 'full_agentic' in results:
        print(f"\nGenerating comparison plot -> {plot_dir}/ablation_comparison.png")
        
        analyzer = MemoryAnalyzer(results['full_agentic']['memory'])
        other_memories = {}
        
        if 'no_correction' in results:
            other_memories['No Correction'] = results['no_correction']['memory']
        
        analyzer.plot_comparison(
            other_memories,
            save_path=f'{plot_dir}/ablation_comparison.png',
            show=False
        )
    
    print("\n" + "=" * 70)
    
    return results
