"""Optional LLM explainer (non-authoritative)."""

from typing import Dict, Any, Optional


class LLMExplainer:
    """
    Optional LLM-based explainer that paraphrases audit feedback.
    
    CRITICAL: This is NON-AUTHORITATIVE. It never decides acceptance.
    The system works fully without it - this is just for user-friendly output.
    """
    
    def __init__(self, enabled: bool = False, api_key: Optional[str] = None):
        """
        Initialize LLM explainer.
        
        Args:
            enabled: Whether LLM explanations are enabled
            api_key: API key for LLM service (OpenAI, Anthropic, etc.)
        """
        self.enabled = enabled
        self.api_key = api_key
        
        if enabled and not api_key:
            print("WARNING: LLM explainer enabled but no API key provided")
            self.enabled = False
    
    def explain_violations(self, violations: list) -> str:
        """
        Generate human-friendly explanation of violations.
        
        Args:
            violations: List of violation dictionaries from auditor
            
        Returns:
            Natural language explanation
        """
        if not self.enabled or not violations:
            return self._deterministic_explanation(violations)
        
        # In a real implementation, would call LLM API here
        # For this framework, provide deterministic explanation
        return self._deterministic_explanation(violations)
    
    def suggest_correction(self, violations: list) -> Dict[str, Any]:
        """
        Suggest potential correction strategy (NON-BINDING).
        
        The corrector always makes the final decision - this is just a suggestion.
        
        Args:
            violations: List of violations
            
        Returns:
            Suggested correction (informational only)
        """
        if not self.enabled:
            return {'type': 'none', 'reason': 'LLM explainer disabled'}
        
        # Deterministic suggestion based on violation patterns
        return self._deterministic_suggestion(violations)
    
    def _deterministic_explanation(self, violations: list) -> str:
        """Deterministic explanation without LLM."""
        if not violations:
            return "All constraints satisfied."
        
        explanations = []
        for i, v in enumerate(violations, 1):
            param = v.get('parameter', 'unknown')
            direction = v.get('direction', 'invalid')
            current = v.get('current_value', 'N/A')
            expected = v.get('expected_range', None)
            
            if expected:
                exp_str = f"[{expected[0]}, {expected[1]}]"
                explanations.append(
                    f"{i}. Parameter '{param}' is {direction} "
                    f"(current: {current}, expected: {exp_str})"
                )
            else:
                explanations.append(
                    f"{i}. Parameter '{param}' is {direction} "
                    f"(current: {current})"
                )
        
        return "Constraint violations:\n" + "\n".join(explanations)
    
    def _deterministic_suggestion(self, violations: list) -> Dict[str, Any]:
        """Deterministic correction suggestion."""
        if not violations:
            return {'type': 'none', 'reason': 'No violations'}
        
        # Suggest based on violation severity
        total_severity = sum(v.get('severity', 1.0) for v in violations)
        
        if total_severity > 2.0:
            return {
                'type': 'regularization',
                'reason': 'High severity violations - increase regularization',
                'suggested_adjustment': 0.05
            }
        else:
            return {
                'type': 'feature_scale',
                'reason': 'Moderate violations - try feature scaling',
                'suggested_scale': 0.9
            }
    
    def paraphrase_formula(self, formula: str) -> str:
        """
        Paraphrase symbolic formula in natural language.
        
        Args:
            formula: Symbolic formula string
            
        Returns:
            Natural language description
        """
        if not self.enabled:
            return f"Discovered formula: {formula}"
        
        # Deterministic paraphrasing
        # In real implementation, would use LLM for better paraphrasing
        
        # Simple pattern matching
        if '^' in formula or '**' in formula:
            return f"Power law relationship: {formula}"
        elif 'exp' in formula.lower():
            return f"Exponential relationship: {formula}"
        else:
            return f"Discovered relationship: {formula}"
