"""Iteration logging and memory persistence."""

import json
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path


@dataclass
class IterationLog:
    """
    Log entry for a single iteration of the agentic loop.
    
    Captures everything needed to understand what happened in that iteration.
    """
    iteration: int
    symbolic_model: Dict[str, Any]
    audit_feedback: Dict[str, Any]
    training_metrics: Dict[str, Any]
    correction_applied: Optional[Dict[str, Any]] = None
    timestamp: str = None
    
    def __post_init__(self):
        """Set timestamp if not provided."""
        if self.timestamp is None:
            self.timestamp = datetime.now().isoformat()
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'IterationLog':
        """Create from dictionary."""
        return cls(**data)
    
    def get_violation_score(self) -> float:
        """Get violation score from audit feedback."""
        return self.audit_feedback.get('violation_score', float('inf'))
    
    def get_num_violations(self) -> int:
        """Get number of constraint violations."""
        return len(self.audit_feedback.get('violations', []))
    
    def is_accepted(self) -> bool:
        """Check if model was accepted by auditor."""
        return self.audit_feedback.get('accepted', False)


class MemoryStore:
    """
    Persistent memory store for iteration logs.
    
    Supports:
    - Adding iteration logs
    - Querying history
    - Analyzing convergence
    - Saving/loading from disk
    """
    
    def __init__(self, save_path: Optional[str] = None):
        """
        Initialize memory store.
        
        Args:
            save_path: Optional path to save logs (JSON file)
        """
        self.logs: List[IterationLog] = []
        self.save_path = save_path
    
    def add_log(self, log: IterationLog) -> None:
        """Add an iteration log to memory."""
        self.logs.append(log)
        
        # Auto-save if path is set
        if self.save_path:
            self.save()
    
    def get_log(self, iteration: int) -> Optional[IterationLog]:
        """Get log for specific iteration."""
        for log in self.logs:
            if log.iteration == iteration:
                return log
        return None
    
    def get_all_logs(self) -> List[IterationLog]:
        """Get all logs."""
        return self.logs.copy()
    
    def get_logs_range(self, start: int, end: int) -> List[IterationLog]:
        """Get logs within iteration range (inclusive)."""
        return [log for log in self.logs if start <= log.iteration <= end]
    
    def get_violation_history(self) -> List[float]:
        """Get violation scores over time."""
        return [log.get_violation_score() for log in self.logs]
    
    def get_convergence_iteration(self) -> Optional[int]:
        """
        Get iteration where convergence occurred (if any).
        
        Returns:
            Iteration number or None if never converged
        """
        for log in self.logs:
            if log.is_accepted():
                return log.iteration
        return None
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get summary statistics across all iterations."""
        if not self.logs:
            return {
                'total_iterations': 0,
                'converged': False,
                'convergence_iteration': None,
                'best_violation_score': float('inf'),
                'avg_violation_score': float('inf'),
                'final_accepted': False,
                'final_violation_score': float('inf'),
                'num_corrections': 0
            }
        
        violation_scores = self.get_violation_history()
        convergence_iter = self.get_convergence_iteration()
        
        return {
            'total_iterations': len(self.logs),
            'converged': convergence_iter is not None,
            'convergence_iteration': convergence_iter,
            'best_violation_score': min(violation_scores) if violation_scores else float('inf'),
            'avg_violation_score': sum(violation_scores) / len(violation_scores) if violation_scores else float('inf'),
            'final_violation_score': violation_scores[-1] if violation_scores else float('inf'),
            'final_accepted': self.logs[-1].is_accepted() if self.logs else False,
            'num_corrections': sum(1 for log in self.logs if log.correction_applied is not None)
        }
    
    def save(self, path: Optional[str] = None) -> None:
        """
        Save memory to JSON file.
        
        Args:
            path: File path (uses self.save_path if not provided)
        """
        save_path = path or self.save_path
        
        if not save_path:
            raise ValueError("No save path specified")
        
        # Ensure directory exists
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Convert logs to dictionaries
        data = {
            'logs': [log.to_dict() for log in self.logs],
            'metadata': {
                'num_logs': len(self.logs),
                'created': datetime.now().isoformat()
            }
        }
        
        # Save to file
        with open(save_path, 'w') as f:
            json.dump(data, f, indent=2)
    
    @classmethod
    def load(cls, path: str) -> 'MemoryStore':
        """
        Load memory from JSON file.
        
        Args:
            path: File path to load from
            
        Returns:
            MemoryStore instance
        """
        with open(path, 'r') as f:
            data = json.load(f)
        
        store = cls(save_path=path)
        store.logs = [IterationLog.from_dict(log_dict) for log_dict in data['logs']]
        
        return store
    
    def clear(self) -> None:
        """Clear all logs."""
        self.logs = []
    
    def __len__(self) -> int:
        """Get number of logs."""
        return len(self.logs)
    
    def __iter__(self):
        """Iterate over logs."""
        return iter(self.logs)
