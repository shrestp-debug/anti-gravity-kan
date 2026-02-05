"""Generic constraint type definitions."""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List, Callable
from dataclasses import dataclass
import re


class Constraint(ABC):
    """Base class for all constraints."""
    
    def __init__(self, constraint_id: str, severity: float = 1.0):
        """
        Args:
            constraint_id: Unique identifier for this constraint
            severity: Weight/importance (0-1), affects violation score
        """
        self.constraint_id = constraint_id
        self.severity = max(0.0, min(1.0, severity))
    
    @abstractmethod
    def evaluate(self, symbolic_model: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Evaluate constraint against a symbolic model.
        
        Returns:
            None if satisfied, or violation dict if violated:
            {
                "constraint_id": str,
                "parameter": str,
                "current_value": Any,
                "expected_range": Optional[tuple],
                "direction": str,
                "severity": float,
                "suggested_adjustment": float
            }
        """
        pass


class RangeConstraint(Constraint):
    """
    Constraint that a parameter must fall within a specified range.
    
    Example: Exponent must be between 1.5 and 2.5
    """
    
    def __init__(
        self,
        constraint_id: str,
        parameter_name: str,
        min_value: Optional[float] = None,
        max_value: Optional[float] = None,
        severity: float = 1.0
    ):
        """
        Args:
            parameter_name: Name of parameter in symbolic model
            min_value: Minimum allowed value (None = no lower bound)
            max_value: Maximum allowed value (None = no upper bound)
        """
        super().__init__(constraint_id, severity)
        self.parameter_name = parameter_name
        self.min_value = min_value
        self.max_value = max_value
    
    def evaluate(self, symbolic_model: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Check if parameter is within range."""
        parameters = symbolic_model.get('parameters', {})
        
        # Try to find parameter by exact name or pattern matching
        param_value = None
        for param_key, value in parameters.items():
            if param_key == self.parameter_name or self.parameter_name in param_key:
                param_value = value
                break
        
        if param_value is None:
            # Try extracting from formula string
            formula = symbolic_model.get('formula', '')
            param_value = self._extract_from_formula(formula)
        
        if param_value is None:
            # Violation: Parameter not found in symbolic model
            return {
                "constraint_id": self.constraint_id,
                "parameter": self.parameter_name,
                "current_value": None,
                "expected_range": (self.min_value, self.max_value),
                "direction": "missing",
                "severity": self.severity,
                "suggested_adjustment": 0.0
            }
        
        # Check bounds
        violation = None
        
        if self.min_value is not None and param_value < self.min_value:
            violation = {
                "constraint_id": self.constraint_id,
                "parameter": self.parameter_name,
                "current_value": param_value,
                "expected_range": (self.min_value, self.max_value),
                "direction": "too_small",
                "severity": self.severity,
                "suggested_adjustment": (self.min_value - param_value) * 1.1
            }
        
        elif self.max_value is not None and param_value > self.max_value:
            violation = {
                "constraint_id": self.constraint_id,
                "parameter": self.parameter_name,
                "current_value": param_value,
                "expected_range": (self.min_value, self.max_value),
                "direction": "too_large",
                "severity": self.severity,
                "suggested_adjustment": (self.max_value - param_value) * 1.1
            }
        
        return violation
    
    def _extract_from_formula(self, formula: str) -> Optional[float]:
        """Try to extract parameter value from formula string."""
        # Simple pattern matching for common forms like x^2.5 or x**2.5
        patterns = [
            rf'{self.parameter_name}\s*=\s*([-+]?\d*\.?\d+)',
            rf'\^\s*([-+]?\d*\.?\d+)',  # x^2.5
            rf'\*\*\s*([-+]?\d*\.?\d+)',  # x**2.5
        ]
        
        for pattern in patterns:
            match = re.search(pattern, formula)
            if match:
                try:
                    return float(match.group(1))
                except (ValueError, IndexError):
                    pass
        
        return None


class MonotonicityConstraint(Constraint):
    """
    Constraint that a function must be monotonic (increasing or decreasing).
    
    Example: Output must increase with respect to variable x1
    """
    
    def __init__(
        self,
        constraint_id: str,
        variable: str,
        direction: str = 'increasing',  # 'increasing' or 'decreasing'
        severity: float = 1.0
    ):
        super().__init__(constraint_id, severity)
        self.variable = variable
        self.direction = direction
    
    def evaluate(self, symbolic_model: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Check monotonicity (simplified - requires derivative analysis).
        
        Note: Full implementation would need symbolic differentiation.
        This is a placeholder showing the interface.
        """
        # Placeholder: In real implementation, would analyze univariate functions
        # or compute numerical derivatives
        
        formula = symbolic_model.get('formula', '')
        
        # Check for trivial or unparseable formulas
        if not formula or formula in ["KAN Model", "0", "0.0"] or "Extraction failed" in formula:
             return {
                "constraint_id": self.constraint_id,
                "parameter": self.variable,
                "current_value": formula,
                "expected_range": None,
                "direction": "unparseable",
                "severity": self.severity,
                "suggested_adjustment": 0.0
            }
            
        # Heuristic: check for negative coefficients if expecting increasing
        if self.direction == 'increasing':
            if f'-{self.variable}' in formula or f'- {self.variable}' in formula:
                return {
                    "constraint_id": self.constraint_id,
                    "parameter": self.variable,
                    "current_value": "negative coefficient",
                    "expected_range": None,
                    "direction": "invalid",
                    "severity": self.severity,
                    "suggested_adjustment": 1.0  # Flip sign
                }
        
        return None


class InvarianceConstraint(Constraint):
    """
    Constraint that output must be invariant under certain transformations.
    
    Example: f(x, y) = f(y, x) for symmetry
    """
    
    def __init__(
        self,
        constraint_id: str,
        transformation_type: str,  # 'permutation', 'rotation', 'scale', etc.
        variables: List[str],
        severity: float = 1.0
    ):
        super().__init__(constraint_id, severity)
        self.transformation_type = transformation_type
        self.variables = variables
    
    def evaluate(self, symbolic_model: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Check invariance (simplified implementation).
        
        Full implementation would need to apply transformation and verify equality.
        """
        formula = symbolic_model.get('formula', '')
        
        # Heuristic: For permutation invariance, check if variables appear symmetrically
        if self.transformation_type == 'permutation' and len(self.variables) == 2:
            var1, var2 = self.variables
            # Count occurrences (very crude check)
            count1 = formula.count(var1)
            count2 = formula.count(var2)
            
            if count1 != count2:
                return {
                    "constraint_id": self.constraint_id,
                    "parameter": f"{var1},{var2}",
                    "current_value": f"asymmetric: {count1} vs {count2}",
                    "expected_range": None,
                    "direction": "invalid",
                    "severity": self.severity,
                    "suggested_adjustment": 0.0  # Structural change needed
                }
        
        return None


class RelationConstraint(Constraint):
    """
    Constraint on relationships between parameters.
    
    Example: exponent_1 must be approximately 2 * exponent_2
    """
    
    def __init__(
        self,
        constraint_id: str,
        parameter1: str,
        parameter2: str,
        relation_fn: Callable[[float, float], bool],
        description: str = "",
        severity: float = 1.0
    ):
        """
        Args:
            parameter1: First parameter name
            parameter2: Second parameter name
            relation_fn: Function that takes (param1_val, param2_val) -> bool
            description: Human-readable description of relation
        """
        super().__init__(constraint_id, severity)
        self.parameter1 = parameter1
        self.parameter2 = parameter2
        self.relation_fn = relation_fn
        self.description = description
    
    def evaluate(self, symbolic_model: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Check if parameter relationship holds."""
        parameters = symbolic_model.get('parameters', {})
        
        val1 = parameters.get(self.parameter1)
        val2 = parameters.get(self.parameter2)
        
        if val1 is None or val2 is None:
            return None  # Cannot evaluate
        
        if not self.relation_fn(val1, val2):
            return {
                "constraint_id": self.constraint_id,
                "parameter": f"{self.parameter1}, {self.parameter2}",
                "current_value": (val1, val2),
                "expected_range": None,
                "direction": "invalid",
                "severity": self.severity,
                "suggested_adjustment": 0.0  # Requires analysis
            }
        
        return None


class DimensionalConstraint(Constraint):
    """
    Constraint on dimensional consistency (unit-agnostic).
    
    Example: Left and right sides must have same dimensionality
    """
    
    def __init__(
        self,
        constraint_id: str,
        expected_dimension: Dict[str, float],  # e.g., {'length': 2, 'time': -1}
        severity: float = 1.0
    ):
        """
        Args:
            expected_dimension: Expected dimensional exponents
        """
        super().__init__(constraint_id, severity)
        self.expected_dimension = expected_dimension
    
    def evaluate(self, symbolic_model: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Check dimensional consistency (placeholder).
        
        Full implementation would require dimensional analysis framework.
        """
        # Placeholder: This is a complex constraint requiring symbolic analysis
        # In practice, would parse formula and verify dimensional homogeneity
        
        return None  # Simplified for this framework
