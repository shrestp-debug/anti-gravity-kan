"""Correction strategies for agentic learning."""

from abc import ABC, abstractmethod
from typing import Dict, Any, List
import numpy as np


class Corrector(ABC):
    """
    Abstract base class for correction strategies.
    
    Correctors translate auditor feedback into concrete learning modifications.
    """
    
    @abstractmethod
    def compute_correction(self, violations: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Compute correction based on constraint violations.
        
        Args:
            violations: List of violation dictionaries from auditor
            
        Returns:
            Correction dictionary compatible with learner.apply_correction()
        """
        pass


class LossReweightingCorrector(Corrector):
    """
    Corrects by reweighting training samples or features.
    
    Strategy: Features/samples involved in violations get different weights.
    """
    
    def __init__(self, base_weight: float = 1.0, penalty_factor: float = 1.5):
        """
        Args:
            base_weight: Default weight for non-violated features
            penalty_factor: How much to increase weight for violated features
        """
        self.base_weight = base_weight
        self.penalty_factor = penalty_factor
    
    def compute_correction(self, violations: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Compute sample weights based on violations.
        
        Note: This is a simplified implementation. In practice, would need
        to map violations to specific training samples.
        """
        if not violations:
            return {'type': 'loss_reweight', 'weights': None}
        
        # For now, use uniform reweighting
        # In practice, would identify which samples contribute to violations
        num_samples = 100  # Would get from learner context
        
        weights = np.ones(num_samples) * self.base_weight
        
        # Increase weights globally as a first-order correction
        # More sophisticated version would target specific samples
        avg_severity = np.mean([v.get('severity', 1.0) for v in violations])
        weights *= (1.0 + avg_severity * (self.penalty_factor - 1.0))
        
        return {
            'type': 'loss_reweight',
            'weights': weights.tolist()
        }


class RegularizationCorrector(Corrector):
    """
    Corrects by adjusting regularization strength.
    
    Strategy: Increase regularization for parameters that violate constraints.
    """
    
    def __init__(self, base_adjustment: float = 0.01, scaling_factor: float = 2.0):
        """
        Args:
            base_adjustment: Base regularization adjustment
            scaling_factor: How much to scale adjustment with severity
        """
        self.base_adjustment = base_adjustment
        self.scaling_factor = scaling_factor
    
    def compute_correction(self, violations: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Compute regularization adjustment based on violations."""
        if not violations:
            return {'type': 'regularization', 'adjustment': 0.0}
        
        # Aggregate severity across all violations
        total_severity = sum(v.get('severity', 1.0) for v in violations)
        
        # Scale adjustment by total severity
        adjustment = self.base_adjustment * total_severity * self.scaling_factor
        
        return {
            'type': 'regularization',
            'adjustment': adjustment
        }


class FeatureScalingCorrector(Corrector):
    """
    Corrects by rescaling input features.
    
    Strategy: Features implicated in violations are scaled to reduce their influence.
    """
    
    def __init__(self, scale_factor: float = 0.8):
        """
        Args:
            scale_factor: How much to scale down implicated features (< 1.0)
        """
        self.scale_factor = scale_factor
    
    def compute_correction(self, violations: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Compute feature scaling based on violations."""
        if not violations:
            return {'type': 'feature_scale', 'target_features': [], 'scale_factor': 1.0}
        
        # Extract feature indices from violated parameters
        target_features = []
        
        for violation in violations:
            param = violation.get('parameter', '')
            # Try to extract feature index (e.g., 'x0' -> 0, 'x1' -> 1)
            if 'x' in param.lower():
                import re
                match = re.search(r'x(\d+)', param.lower())
                if match:
                    feature_idx = int(match.group(1))
                    target_features.append(feature_idx)
        
        # Remove duplicates
        target_features = list(set(target_features))
        
        # Compute scale factor based on violation direction
        scale = self.scale_factor
        
        # If violations suggest values are too large, scale down more
        large_violations = sum(1 for v in violations if v.get('direction') == 'too_large')
        if large_violations > 0:
            scale *= 0.9  # Scale down even more
        
        return {
            'type': 'feature_scale',
            'target_features': target_features,
            'scale_factor': scale
        }


class CompositeCorrector(Corrector):
    """
    Combines multiple correction strategies.
    
    Applies corrections in sequence based on violation characteristics.
    """
    
    def __init__(self, correctors: List[Corrector]):
        """
        Args:
            correctors: List of corrector instances to apply
        """
        self.correctors = correctors
    
    def compute_correction(self, violations: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Compute corrections from all correctors."""
        corrections = []
        
        for corrector in self.correctors:
            correction = corrector.compute_correction(violations)
            if correction:
                corrections.append(correction)
        
        return corrections
