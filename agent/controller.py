"""Main agentic controller implementing the closed-loop discovery process."""

from typing import Dict, Any, Optional, List
import numpy as np
from tqdm import tqdm

from learner.base_learner import BaseLearner
from auditor.base_auditor import BaseAuditor
from .extractor import SymbolicExtractor
from .corrector import Corrector, RegularizationCorrector
from memory.iteration_log import MemoryStore, IterationLog


class AgentController:
    """
    Agentic controller implementing the Discover → Audit → Correct → Repeat loop.
    
    This is the core contribution: an autonomous system that uses constraint
    violations to iteratively improve symbolic discovery.
    """
    
    def __init__(
        self,
        learner: BaseLearner,
        auditor: BaseAuditor,
        corrector: Optional[Corrector] = None,
        memory: Optional[MemoryStore] = None,
        max_iterations: int = 50,
        convergence_threshold: float = 0.01,
        patience: int = 5,
        verbose: bool = True
    ):
        """
        Initialize agentic controller.
        
        Args:
            learner: Symbolic learner (e.g., KANLearner)
            auditor: Constraint auditor
            corrector: Correction strategy (default: RegularizationCorrector)
            memory: Memory store for iteration tracking (default: new MemoryStore)
            max_iterations: Maximum agent iterations
            convergence_threshold: Violation score threshold for convergence
            patience: Iterations without improvement before stopping
            verbose: Whether to print progress
        """
        self.learner = learner
        self.auditor = auditor
        self.corrector = corrector or RegularizationCorrector()
        self.memory = memory or MemoryStore()
        
        self.max_iterations = max_iterations
        self.convergence_threshold = convergence_threshold
        self.patience = patience
        self.verbose = verbose
        
        # State tracking
        self.current_iteration = 0
        self.converged = False
        self.best_violation_score = float('inf')
        self.iterations_without_improvement = 0
    
    def run(self, X: np.ndarray, y: np.ndarray, **train_kwargs) -> Dict[str, Any]:
        """
        Run the agentic discovery loop.
        
        Args:
            X: Training input features
            y: Training target values
            **train_kwargs: Additional arguments for learner.train()
            
        Returns:
            Dictionary containing:
                - 'converged': Whether constraints were satisfied
                - 'final_symbolic': Final discovered symbolic model
                - 'final_feedback': Final auditor feedback
                - 'iterations': Number of iterations run
                - 'memory': Memory store with full history
        """
        if self.verbose:
            print("=" * 70)
            print("AGENTIC SYMBOLIC DISCOVERY")
            print("=" * 70)
            print(f"Max iterations: {self.max_iterations}")
            print(f"Convergence threshold: {self.convergence_threshold}")
            print(f"Patience: {self.patience}")
            print()
        
        iterator = tqdm(range(self.max_iterations), desc="Agent Loop") if self.verbose else range(self.max_iterations)
        
        for iteration in iterator:
            self.current_iteration = iteration
            
            # STEP 1: Train/retrain the learner
            if self.verbose and not isinstance(iterator, tqdm):
                print(f"\n[Iteration {iteration}] Training learner...")
            
            training_result = self.learner.train(X, y, **train_kwargs)
            
            # STEP 2: Extract symbolic representation
            symbolic_model = SymbolicExtractor.extract(self.learner)
            
            if self.verbose and not isinstance(iterator, tqdm):
                print(f"[Iteration {iteration}] Discovered: {symbolic_model.get('formula', 'N/A')}")
            
            # STEP 3: Audit against constraints
            feedback = self.auditor.audit(symbolic_model)
            
            violation_score = feedback.get('violation_score', float('inf'))
            num_violations = len(feedback.get('violations', []))
            
            # STEP 4: Log to memory
            iteration_log = IterationLog(
                iteration=iteration,
                symbolic_model=symbolic_model,
                audit_feedback=feedback,
                training_metrics=training_result,
                correction_applied=None  # Will be set if correction is applied
            )
            
            # STEP 5: Check convergence
            converged_constraints = feedback.get('accepted', False)
            
            if violation_score < self.best_violation_score:
                self.best_violation_score = violation_score
                self.iterations_without_improvement = 0
            else:
                self.iterations_without_improvement += 1
            
            if self.verbose:
                status = "[OK] ACCEPTED" if converged_constraints else f"[X] {num_violations} violations"
                if isinstance(iterator, tqdm):
                    iterator.set_postfix({
                        'violations': num_violations,
                        'score': f'{violation_score:.3f}',
                        'status': status
                    })
                else:
                    print(f"[Iteration {iteration}] Status: {status}, Score: {violation_score:.3f}")
            
            # Check for convergence
            if converged_constraints or violation_score < self.convergence_threshold:
                self.converged = True
                self.memory.add_log(iteration_log)
                
                if self.verbose:
                    print(f"\n{'='*70}")
                    print(f"[+] CONVERGED at iteration {iteration}")
                    print(f"{'='*70}")
                
                return self._create_result(symbolic_model, feedback, iteration)
            
            # Check for patience exhaustion
            if self.iterations_without_improvement >= self.patience:
                self.memory.add_log(iteration_log)
                
                if self.verbose:
                    print(f"\n{'='*70}")
                    print(f"[-] STOPPED: No improvement for {self.patience} iterations")
                    print(f"{'='*70}")
                
                return self._create_result(symbolic_model, feedback, iteration)
            
            # STEP 6: Compute and apply correction
            if num_violations > 0:
                violations = feedback.get('violations', [])
                correction = self.corrector.compute_correction(violations)
                
                # Apply correction
                if isinstance(correction, list):
                    # Multiple corrections from CompositeCorrector
                    for corr in correction:
                        self.learner.apply_correction(corr)
                    iteration_log.correction_applied = correction
                else:
                    self.learner.apply_correction(correction)
                    iteration_log.correction_applied = correction
                
                if self.verbose and not isinstance(iterator, tqdm):
                    print(f"[Iteration {iteration}] Applied correction: {correction.get('type', 'unknown')}")
            
            # Add log to memory
            self.memory.add_log(iteration_log)
        
        # Max iterations reached without convergence
        final_symbolic = SymbolicExtractor.extract(self.learner)
        final_feedback = self.auditor.audit(final_symbolic)
        
        if self.verbose:
            print(f"\n{'='*70}")
            print(f"✗ FAILED TO CONVERGE: Reached max iterations ({self.max_iterations})")
            print(f"{'='*70}")
        
        return self._create_result(final_symbolic, final_feedback, self.max_iterations)
    
    def _create_result(self, symbolic_model: Dict[str, Any], feedback: Dict[str, Any], iterations: int) -> Dict[str, Any]:
        """Create final result dictionary."""
        return {
            'converged': feedback.get('accepted', False),
            'final_symbolic': symbolic_model,
            'final_feedback': feedback,
            'iterations': iterations,
            'memory': self.memory,
            'best_violation_score': self.best_violation_score
        }
    
    def reset(self) -> None:
        """Reset controller state."""
        self.learner.reset()
        self.memory = MemoryStore()
        self.current_iteration = 0
        self.converged = False
        self.best_violation_score = float('inf')
        self.iterations_without_improvement = 0
