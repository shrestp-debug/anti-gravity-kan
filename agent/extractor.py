"""Symbolic form extractor for interpretability."""

import re
from typing import Dict, Any, List
import numpy as np


class SymbolicExtractor:
    """
    Extracts and normalizes symbolic representations from learned models.
    
    Provides a queryable structure for constraint auditing.
    """
    
    @staticmethod
    def extract(learner) -> Dict[str, Any]:
        """
        Extract symbolic form from a trained learner.
        
        Args:
            learner: Trained BaseLearner instance
            
        Returns:
            Dictionary with normalized symbolic representation
        """
        # Get raw symbolic output from learner
        raw_symbolic = learner.extract_symbolic()
        
        # Normalize and enhance
        normalized = SymbolicExtractor.normalize(raw_symbolic)
        
        return normalized
    
    @staticmethod
    def normalize(raw_symbolic: Dict[str, Any]) -> Dict[str, Any]:
        """
        Normalize symbolic representation to standard form.
        
        Makes formulas easier to parse and audit.
        """
        formula = raw_symbolic.get('formula', '')
        parameters = raw_symbolic.get('parameters', {})
        
        # Parse formula to extract additional parameters
        extracted_params = SymbolicExtractor._parse_formula(formula)
        
        # Merge with existing parameters
        all_parameters = {**parameters, **extracted_params}
        
        return {
            'formula': formula,
            'parameters': all_parameters,
            'structure': raw_symbolic.get('structure', {}),
            'confidence': raw_symbolic.get('confidence', 0.5),
            'metadata': {
                'normalized': True,
                'num_parameters': len(all_parameters)
            }
        }
    
    @staticmethod
    def _parse_formula(formula: str) -> Dict[str, float]:
        """
        Parse formula string to extract numeric parameters.
        
        Looks for patterns like:
        - x^2.5 or x**2.5 (exponents)
        - 3.14*x (coefficients)
        - exp(1.5*x) (function arguments)
        """
        parameters = {}
        
        # Pattern for exponents: x^num or x**num
        exponent_pattern = r'\^?\*?\*?\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)'
        for match in re.finditer(exponent_pattern, formula):
            try:
                value = float(match.group(1))
                if abs(value) > 0.001:  # Ignore very small values
                    param_name = f'exponent_{len([k for k in parameters.keys() if k.startswith("exponent")])}'
                    parameters[param_name] = value
            except ValueError:
                pass
        
        # Pattern for coefficients: num*x or num*
        coeff_pattern = r'([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*\*'
        for match in re.finditer(coeff_pattern, formula):
            try:
                value = float(match.group(1))
                if abs(value) > 0.001:
                    param_name = f'coefficient_{len([k for k in parameters.keys() if k.startswith("coefficient")])}'
                    parameters[param_name] = value
            except ValueError:
                pass
        
        return parameters
    
    @staticmethod
    def get_parameter(symbolic_model: Dict[str, Any], param_pattern: str) -> Any:
        """
        Get parameter value by name or pattern.
        
        Args:
            symbolic_model: Normalized symbolic model
            param_pattern: Exact name or regex pattern
            
        Returns:
            Parameter value or None if not found
        """
        parameters = symbolic_model.get('parameters', {})
        
        # Try exact match first
        if param_pattern in parameters:
            return parameters[param_pattern]
        
        # Try pattern matching
        pattern = re.compile(param_pattern)
        for param_name, value in parameters.items():
            if pattern.search(param_name):
                return value
        
        return None
