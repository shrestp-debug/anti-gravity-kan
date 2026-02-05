"""Comparison of agentic vs non-agentic learning."""

import numpy as np
from typing import Dict, Any

from learner.kan_learner import KANLearner
from auditor.constraint_auditor import ConstraintAuditor
from agent.controller import AgentController
from memory.iteration_log import MemoryStore


def run_comparison(
    X: np.ndarray,
    y: np.ndarray,
    constraints: list,
    max_iterations: int = 30,
    **learner_kwargs
) -> Dict[str, Any]:
    """
    Compare agentic vs non-agentic learning on the same data.
    
    Args:
        X: Input features
        y: Target values
        constraints: List of Constraint objects
        max_iterations: Maximum iterations for agentic mode
        **learner_kwargs: Additional arguments for KANLearner
        
    Returns:
        Dictionary with comparison results
    """
    print("Running comparison: Agentic vs Non-Agentic")
    print("=" * 70)
    
    # Setup auditor
    auditor = ConstraintAuditor(constraints=constraints)
    
    # NON-AGENTIC: Just train KAN once
    print("\n[1] NON-AGENTIC MODE: Single training pass")
    print("-" * 70)
    
    non_agentic_learner = KANLearner(**learner_kwargs)
    non_agentic_learner.train(X, y, steps=200)
    non_agentic_symbolic = non_agentic_learner.extract_symbolic()
    non_agentic_feedback = auditor.audit(non_agentic_symbolic)
    
    print(f"Formula: {non_agentic_symbolic.get('formula', 'N/A')}")
    print(f"Accepted: {non_agentic_feedback.get('accepted', False)}")
    print(f"Violations: {len(non_agentic_feedback.get('violations', []))}")
    print(f"Violation Score: {non_agentic_feedback.get('violation_score', float('inf')):.4f}")
    
    # AGENTIC: Use agent controller
    print("\n[2] AGENTIC MODE: Iterative with corrections")
    print("-" * 70)
    
    agentic_learner = KANLearner(**learner_kwargs)
    agentic_memory = MemoryStore()
    agent = AgentController(
        learner=agentic_learner,
        auditor=auditor,
        memory=agentic_memory,
        max_iterations=max_iterations,
        verbose=True
    )
    
    agentic_result = agent.run(X, y, steps=100)  # Fewer steps per iteration
    
    print(f"\nFormula: {agentic_result['final_symbolic'].get('formula', 'N/A')}")
    print(f"Accepted: {agentic_result['final_feedback'].get('accepted', False)}")
    print(f"Violations: {len(agentic_result['final_feedback'].get('violations', []))}")
    print(f"Violation Score: {agentic_result['final_feedback'].get('violation_score', float('inf')):.4f}")
    print(f"Iterations: {agentic_result['iterations']}")
    
    # Summary comparison
    print("\n" + "=" * 70)
    print("COMPARISON SUMMARY")
    print("=" * 70)
    
    comparison = {
        'non_agentic': {
            'symbolic': non_agentic_symbolic,
            'final_symbolic': non_agentic_symbolic,  # Alias for consistency
            'feedback': non_agentic_feedback,
            'final_feedback': non_agentic_feedback,  # Alias for consistency
            'accepted': non_agentic_feedback.get('accepted', False),
            'violation_score': non_agentic_feedback.get('violation_score', float('inf'))
        },
        'agentic': {
            'symbolic': agentic_result['final_symbolic'],
            'final_symbolic': agentic_result['final_symbolic'],
            'feedback': agentic_result['final_feedback'],
            'final_feedback': agentic_result['final_feedback'],
            'accepted': agentic_result['converged'],
            'converged': agentic_result['converged'],
            'violation_score': agentic_result['final_feedback'].get('violation_score', float('inf')),
            'iterations': agentic_result['iterations'],
            'memory': agentic_memory
        }
    }
    
    # Determine winner
    non_ag_score = comparison['non_agentic']['violation_score']
    ag_score = comparison['agentic']['violation_score']
    
    if comparison['agentic']['accepted'] and not comparison['non_agentic']['accepted']:
        winner = "AGENTIC (converged to satisfy constraints)"
    elif ag_score < non_ag_score:
        improvement = ((non_ag_score - ag_score) / non_ag_score * 100)
        winner = f"AGENTIC ({improvement:.1f}% better violation score)"
    elif ag_score == non_ag_score:
        winner = "TIE (same violation score)"
    else:
        winner = "NON-AGENTIC (better without agency - unusual!)"
    
    print(f"\nWinner: {winner}")
    print("=" * 70)
    
    return comparison
