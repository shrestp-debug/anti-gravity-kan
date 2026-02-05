"""Synthetic benchmark data generation."""

import numpy as np
from typing import Dict, Any, Callable, Tuple


class SyntheticBenchmark:
    """
    Generator for synthetic benchmark datasets with known symbolic forms.
    
    Provides ground truth for validating symbolic discovery.
    """
    
    @staticmethod
    def power_law(
        n_samples: int = 100,
        n_features: int = 2,
        exponents: Tuple[float, ...] = (2.0,),
        noise_std: float = 0.1,
        seed: int = 42
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """
        Generate power law data: y = x1^a1 * x2^a2 * ... + noise
        
        Args:
            n_samples: Number of samples
            n_features: Number of input features
            exponents: Exponents for each feature (cycles if fewer than n_features)
            noise_std: Standard deviation of Gaussian noise
            seed: Random seed
            
        Returns:
            (X, y, ground_truth) where ground_truth contains true parameters
        """
        np.random.seed(seed)
        
        # Generate positive random features (for power law)
        X = np.random.uniform(0.5, 2.0, size=(n_samples, n_features))
        
        # Ensure we have exponents for all features
        exp_list = list(exponents)
        while len(exp_list) < n_features:
            exp_list.extend(exponents)
        exp_array = np.array(exp_list[:n_features])
        
        # Compute y = product of x_i^a_i
        y = np.prod(X ** exp_array, axis=1)
        
        # Add noise
        noise = np.random.normal(0, noise_std * np.std(y), size=n_samples)
        y_noisy = y + noise
        
        # Ground truth
        ground_truth = {
            'formula': ' * '.join([f'x{i}^{exp_array[i]:.2f}' for i in range(n_features)]),
            'exponents': exp_array.tolist(),
            'noise_std': noise_std,
            'true_y': y  # Clean y without noise
        }
        
        return X, y_noisy, ground_truth
    
    @staticmethod
    def exponential(
        n_samples: int = 100,
        n_features: int = 1,
        coefficients: Tuple[float, ...] = (1.0,),
        noise_std: float = 0.1,
        seed: int = 42
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """
        Generate exponential data: y = exp(a1*x1 + a2*x2 + ...) + noise
        
        Args:
            n_samples: Number of samples
            n_features: Number of input features
            coefficients: Coefficients for each feature
            noise_std: Standard deviation of noise
            seed: Random seed
            
        Returns:
            (X, y, ground_truth)
        """
        np.random.seed(seed)
        
        X = np.random.uniform(-1.0, 1.0, size=(n_samples, n_features))
        
        # Ensure coefficients for all features
        coeff_list = list(coefficients)
        while len(coeff_list) < n_features:
            coeff_list.extend(coefficients)
        coeff_array = np.array(coeff_list[:n_features])
        
        # Compute y = exp(sum of a_i * x_i)
        linear_combination = np.dot(X, coeff_array)
        y = np.exp(linear_combination)
        
        # Add noise
        noise = np.random.normal(0, noise_std * np.std(y), size=n_samples)
        y_noisy = y + noise
        
        ground_truth = {
            'formula': f'exp({" + ".join([f"{coeff_array[i]:.2f}*x{i}" for i in range(n_features)])})',
            'coefficients': coeff_array.tolist(),
            'noise_std': noise_std,
            'true_y': y
        }
        
        return X, y_noisy, ground_truth
    
    @staticmethod
    def polynomial(
        n_samples: int = 100,
        degree: int = 2,
        coefficients: Tuple[float, ...] = (1.0, 2.0, 1.0),
        noise_std: float = 0.1,
        seed: int = 42
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """
        Generate polynomial data: y = a0 + a1*x + a2*x^2 + ... + noise
        
        Single feature polynomial for simplicity.
        
        Args:
            n_samples: Number of samples
            degree: Polynomial degree
            coefficients: Coefficients [a0, a1, a2, ...]
            noise_std: Standard deviation of noise
            seed: Random seed
            
        Returns:
            (X, y, ground_truth)
        """
        np.random.seed(seed)
        
        X = np.random.uniform(-2.0, 2.0, size=(n_samples, 1))
        
        # Ensure enough coefficients
        coeff_list = list(coefficients)
        while len(coeff_list) < degree + 1:
            coeff_list.append(0.0)
        coeff_array = np.array(coeff_list[:degree + 1])
        
        # Compute polynomial
        y = np.zeros(n_samples)
        for i, coeff in enumerate(coeff_array):
            y += coeff * (X[:, 0] ** i)
        
        # Add noise
        noise = np.random.normal(0, noise_std * np.std(y), size=n_samples)
        y_noisy = y + noise
        
        terms = []
        for i, coeff in enumerate(coeff_array):
            if abs(coeff) > 1e-6:
                if i == 0:
                    terms.append(f'{coeff:.2f}')
                elif i == 1:
                    terms.append(f'{coeff:.2f}*x')
                else:
                    terms.append(f'{coeff:.2f}*x^{i}')
        
        ground_truth = {
            'formula': ' + '.join(terms),
            'degree': degree,
            'coefficients': coeff_array.tolist(),
            'noise_std': noise_std,
            'true_y': y
        }
        
        return X, y_noisy, ground_truth
    
    @staticmethod
    def custom(
        func: Callable[[np.ndarray], np.ndarray],
        n_samples: int = 100,
        n_features: int = 2,
        x_range: Tuple[float, float] = (0.1, 2.0),
        noise_std: float = 0.1,
        seed: int = 42,
        description: str = "custom function"
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """
        Generate data from custom function.
        
        Args:
            func: Function mapping X (n_samples, n_features) -> y (n_samples,)
            n_samples: Number of samples
            n_features: Number of input features
            x_range: Range for uniform sampling of X
            noise_std: Standard deviation of noise
            seed: Random seed
            description: Description of the function
            
        Returns:
            (X, y, ground_truth)
        """
        np.random.seed(seed)
        
        X = np.random.uniform(x_range[0], x_range[1], size=(n_samples, n_features))
        y = func(X)
        
        # Add noise
        noise = np.random.normal(0, noise_std * np.std(y), size=n_samples)
        y_noisy = y + noise
        
        ground_truth = {
            'formula': description,
            'noise_std': noise_std,
            'true_y': y
        }
        
        return X, y_noisy, ground_truth
