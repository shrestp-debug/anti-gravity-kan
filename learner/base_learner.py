"""Abstract base class for symbolic learners."""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
import numpy as np


class BaseLearner(ABC):
    """
    Abstract interface for symbolic learners.
    
    This defines the contract that all learners must follow, ensuring
    the framework remains learner-agnostic and pluggable.
    """
    
    def __init__(self, **kwargs):
        """Initialize the learner with configuration parameters."""
        self.config = kwargs
        self.is_trained = False
    
    @abstractmethod
    def train(self, X: np.ndarray, y: np.ndarray, **kwargs) -> Dict[str, Any]:
        """
        Train the learner on data.
        
        Args:
            X: Input features of shape (n_samples, n_features)
            y: Target values of shape (n_samples,)
            **kwargs: Additional training parameters
            
        Returns:
            Dictionary containing training metrics (loss, iterations, etc.)
        """
        pass
    
    @abstractmethod
    def extract_symbolic(self) -> Dict[str, Any]:
        """
        Extract symbolic representation from learned model.
        
        Returns:
            Dictionary containing:
                - 'formula': Human-readable symbolic formula (str)
                - 'parameters': Dict of parameter names to values
                - 'structure': Hierarchical structure representation
                - 'confidence': Optional confidence score
        """
        pass
    
    @abstractmethod
    def get_univariate_functions(self) -> List[Dict[str, Any]]:
        """
        Expose learned univariate functions for interpretability.
        
        Returns:
            List of dictionaries, each containing:
                - 'variable': Input variable name
                - 'function': Function representation (callable or symbolic)
                - 'description': Human-readable description
        """
        pass
    
    @abstractmethod
    def apply_correction(self, correction: Dict[str, Any]) -> None:
        """
        Modify learning process based on auditor feedback.
        
        This is the key method enabling agency - the learner can adapt
        its training strategy based on external constraint violations.
        
        Args:
            correction: Dictionary containing correction instructions:
                - 'type': Type of correction (e.g., 'loss_reweight', 'regularize')
                - 'parameters': Correction-specific parameters
                - 'target': What to correct (variable, parameter, etc.)
                - 'adjustment': Magnitude/direction of correction
        """
        pass
    
    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions on new data.
        
        Args:
            X: Input features of shape (n_samples, n_features)
            
        Returns:
            Predictions of shape (n_samples,)
        """
        pass
    
    def reset(self) -> None:
        """Reset the learner to initial state."""
        self.is_trained = False
