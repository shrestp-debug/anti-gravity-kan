"""Abstract base class for auditors."""

from abc import ABC, abstractmethod
from typing import Dict, Any


class BaseAuditor(ABC):
    """
    Abstract interface for constraint auditors.
    
    Auditors evaluate discovered symbolic models against constraints and
    provide structured feedback for the agentic controller to act upon.
    
    Critical: Auditors do NOT make learning decisions - they only evaluate
    and suggest. The agent controller interprets and acts on feedback.
    """
    
    @abstractmethod
    def audit(self, symbolic_model: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evaluate a symbolic model against constraints.
        
        Args:
            symbolic_model: Dictionary containing:
                - 'formula': Symbolic formula string
                - 'parameters': Dict of parameter names to values
                - 'structure': Model structure information
                
        Returns:
            Structured feedback dictionary:
            {
                "accepted": bool,
                "violations": [
                    {
                        "constraint_id": str,
                        "parameter": str,
                        "current_value": float,
                        "expected_range": [min, max] or None,
                        "direction": "too_large" | "too_small" | "invalid",
                        "severity": float (0-1),
                        "suggested_adjustment": float
                    },
                    ...
                ],
                "violation_score": float,  # Overall violation magnitude
                "metadata": {
                    "num_constraints": int,
                    "num_violations": int,
                    "timestamp": str
                }
            }
        """
        pass
    
    @abstractmethod
    def add_constraint(self, constraint) -> None:
        """Add a constraint to the auditor."""
        pass
    
    @abstractmethod
    def remove_constraint(self, constraint_id: str) -> None:
        """Remove a constraint by ID."""
        pass
    
    @abstractmethod
    def get_constraints(self) -> list:
        """Get all active constraints."""
        pass
