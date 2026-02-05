"""Memory analyzer for convergence analysis and visualization."""

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Any, List, Optional
from pathlib import Path

from .iteration_log import MemoryStore


class MemoryAnalyzer:
    """
    Analyzer for memory store data.
    
    Provides:
    - Convergence analysis
    - Visualization
    - Comparative metrics
    """
    
    def __init__(self, memory: MemoryStore):
        """
        Initialize analyzer.
        
        Args:
            memory: MemoryStore instance to analyze
        """
        self.memory = memory
    
    def analyze_convergence(self) -> Dict[str, Any]:
        """
        Analyze convergence behavior.
        
        Returns:
            Dictionary with convergence metrics
        """
        if len(self.memory) == 0:
            return {'error': 'No data in memory'}
        
        violation_history = self.memory.get_violation_history()
        
        # Compute convergence rate
        convergence_rate = self._compute_convergence_rate(violation_history)
        
        # Detect plateaus (periods without improvement)
        plateaus = self._detect_plateaus(violation_history)
        
        # Analyze correction effectiveness
        correction_effectiveness = self._analyze_corrections()
        
        return {
            'convergence_rate': convergence_rate,
            'plateaus': plateaus,
            'correction_effectiveness': correction_effectiveness,
            'final_status': self.memory.get_statistics()
        }
    
    def _compute_convergence_rate(self, violation_history: List[float]) -> float:
        """Compute average improvement rate per iteration."""
        if len(violation_history) < 2:
            return 0.0
        
        improvements = []
        for i in range(1, len(violation_history)):
            if violation_history[i-1] > 0:
                improvement = (violation_history[i-1] - violation_history[i]) / violation_history[i-1]
                improvements.append(improvement)
        
        return np.mean(improvements) if improvements else 0.0
    
    def _detect_plateaus(self, violation_history: List[float], threshold: float = 0.01) -> List[Dict[str, int]]:
        """Detect periods where violation score doesn't improve significantly."""
        plateaus = []
        plateau_start = None
        
        for i in range(1, len(violation_history)):
            change = abs(violation_history[i] - violation_history[i-1])
            
            if change < threshold:
                if plateau_start is None:
                    plateau_start = i - 1
            else:
                if plateau_start is not None:
                    plateaus.append({
                        'start': plateau_start,
                        'end': i - 1,
                        'length': i - plateau_start
                    })
                    plateau_start = None
        
        # Close final plateau if still active
        if plateau_start is not None:
            plateaus.append({
                'start': plateau_start,
                'end': len(violation_history) - 1,
                'length': len(violation_history) - plateau_start
            })
        
        return plateaus
    
    def _analyze_corrections(self) -> Dict[str, Any]:
        """Analyze effectiveness of corrections."""
        corrections_made = 0
        improvements_after_correction = []
        
        for i, log in enumerate(self.memory.logs):
            if log.correction_applied is not None:
                corrections_made += 1
                
                # Check if violation improved in next iteration
                if i + 1 < len(self.memory.logs):
                    current_score = log.get_violation_score()
                    next_score = self.memory.logs[i + 1].get_violation_score()
                    
                    if current_score > 0:
                        improvement = (current_score - next_score) / current_score
                        improvements_after_correction.append(improvement)
        
        return {
            'total_corrections': corrections_made,
            'avg_improvement_after_correction': np.mean(improvements_after_correction) if improvements_after_correction else 0.0,
            'corrections_that_helped': sum(1 for imp in improvements_after_correction if imp > 0)
        }
    
    def plot_convergence(self, save_path: Optional[str] = None, show: bool = True) -> None:
        """
        Plot violation score over iterations.
        
        Args:
            save_path: Optional path to save plot
            show: Whether to display plot
        """
        if len(self.memory) == 0:
            print("No data to plot")
            return
        
        violation_history = self.memory.get_violation_history()
        iterations = list(range(len(violation_history)))
        
        plt.figure(figsize=(10, 6))
        plt.plot(iterations, violation_history, marker='o', linewidth=2, markersize=4)
        
        # Mark convergence point if exists
        convergence_iter = self.memory.get_convergence_iteration()
        if convergence_iter is not None:
            plt.axvline(x=convergence_iter, color='green', linestyle='--', 
                       label=f'Converged at iteration {convergence_iter}')
        
        # Mark correction points
        for log in self.memory.logs:
            if log.correction_applied is not None:
                plt.plot(log.iteration, log.get_violation_score(), 
                        'r*', markersize=10, alpha=0.6)
        
        plt.xlabel('Iteration', fontsize=12)
        plt.ylabel('Violation Score', fontsize=12)
        plt.title('Agentic Convergence: Violation Score Over Time', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.legend()
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def plot_comparison(self, other_memories: Dict[str, MemoryStore], 
                       save_path: Optional[str] = None, show: bool = True) -> None:
        """
        Plot comparison of multiple runs.
        
        Args:
            other_memories: Dict mapping labels to MemoryStore instances
            save_path: Optional path to save plot
            show: Whether to display plot
        """
        plt.figure(figsize=(12, 7))
        
        # Plot this memory
        violation_history = self.memory.get_violation_history()
        iterations = list(range(len(violation_history)))
        plt.plot(iterations, violation_history, marker='o', linewidth=2, 
                label='Main', markersize=4)
        
        # Plot other memories
        colors = plt.cm.Set2(np.linspace(0, 1, len(other_memories)))
        for (label, memory), color in zip(other_memories.items(), colors):
            if len(memory) > 0:
                vh = memory.get_violation_history()
                iters = list(range(len(vh)))
                plt.plot(iters, vh, marker='s', linewidth=2, 
                        label=label, markersize=4, color=color)
        
        plt.xlabel('Iteration', fontsize=12)
        plt.ylabel('Violation Score', fontsize=12)
        plt.title('Ablation Study: Convergence Comparison', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.yscale('log')  # Log scale often useful for violation scores
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def generate_report(self) -> str:
        """Generate text report of memory analysis."""
        stats = self.memory.get_statistics()
        analysis = self.analyze_convergence()
        
        report = []
        report.append("=" * 70)
        report.append("MEMORY ANALYSIS REPORT")
        report.append("=" * 70)
        report.append("")
        
        # Summary statistics
        report.append("SUMMARY STATISTICS:")
        report.append(f"  Total iterations: {stats['total_iterations']}")
        report.append(f"  Converged: {'Yes' if stats['converged'] else 'No'}")
        if stats['convergence_iteration'] is not None:
            report.append(f"  Convergence iteration: {stats['convergence_iteration']}")
        report.append(f"  Best violation score: {stats['best_violation_score']:.4f}")
        report.append(f"  Final violation score: {stats['final_violation_score']:.4f}")
        report.append(f"  Corrections applied: {stats['num_corrections']}")
        report.append("")
        
        # Convergence analysis
        if 'convergence_rate' in analysis:
            report.append("CONVERGENCE ANALYSIS:")
            report.append(f"  Average improvement rate: {analysis['convergence_rate']:.4f}")
            
            correction_eff = analysis['correction_effectiveness']
            report.append(f"  Correction effectiveness: {correction_eff['avg_improvement_after_correction']:.4f}")
            report.append(f"  Helpful corrections: {correction_eff['corrections_that_helped']}/{correction_eff['total_corrections']}")
            
            plateaus = analysis['plateaus']
            if plateaus:
                report.append(f"  Plateaus detected: {len(plateaus)}")
                for i, plateau in enumerate(plateaus[:3]):  # Show first 3
                    report.append(f"    Plateau {i+1}: iterations {plateau['start']}-{plateau['end']} (length: {plateau['length']})")
        
        report.append("")
        report.append("=" * 70)
        
        return "\n".join(report)
