"""Generic constraint auditor implementation."""

from typing import Dict, Any, List
from datetime import datetime

from .base_auditor import BaseAuditor
from .constraints import Constraint


class ConstraintAuditor(BaseAuditor):
    """
    Generic constraint auditor that evaluates symbolic models against
    a user-defined set of constraints.
    
    This is completely domain-agnostic - constraints are provided at runtime.
    """
    
    def __init__(self, constraints: List[Constraint] = None):
        """
        Initialize auditor with optional constraints.
        
        Args:
            constraints: List of Constraint objects
        """
        self.constraints = constraints or []
    
    def audit(self, symbolic_model: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evaluate symbolic model against all constraints.
        
        Returns structured feedback with violations and suggestions.
        """
        violations = []
        violation_score = 0.0
        
        # Evaluate each constraint
        for constraint in self.constraints:
            violation = constraint.evaluate(symbolic_model)
            
            if violation is not None:
                violations.append(violation)
                # Accumulate weighted violation score
                violation_score += violation.get('severity', 1.0)
        
        # Determine if model is accepted
        accepted = len(violations) == 0
        
        # Compile feedback
        feedback = {
            "accepted": accepted,
            "violations": violations,
            "violation_score": violation_score,
            "metadata": {
                "num_constraints": len(self.constraints),
                "num_violations": len(violations),
                "timestamp": datetime.now().isoformat()
            }
        }
        
        return feedback
    
    def add_constraint(self, constraint: Constraint) -> None:
        """Add a constraint to the auditor."""
        # Check for duplicate IDs
        existing_ids = {c.constraint_id for c in self.constraints}
        if constraint.constraint_id in existing_ids:
            raise ValueError(f"Constraint ID '{constraint.constraint_id}' already exists")
        
        self.constraints.append(constraint)
    
    def remove_constraint(self, constraint_id: str) -> None:
        """Remove a constraint by ID."""
        self.constraints = [
            c for c in self.constraints 
            if c.constraint_id != constraint_id
        ]
    
    def get_constraints(self) -> List[Constraint]:
        """Get all active constraints."""
        return self.constraints.copy()
    
    def get_constraint_summary(self) -> str:
        """Get human-readable summary of all constraints."""
        if not self.constraints:
            return "No constraints defined"
        
        summary_lines = [f"Active Constraints ({len(self.constraints)}):"]
        
        for constraint in self.constraints:
            constraint_type = type(constraint).__name__
            summary_lines.append(
                f"  - [{constraint.constraint_id}] {constraint_type} "
                f"(severity: {constraint.severity:.2f})"
            )
        
        return "\n".join(summary_lines)
