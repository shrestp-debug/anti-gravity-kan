"""
Custom Data Discovery Example

This script serves as a template for you to insert your own data.
The agent will attempt to discover the underlying symbolic formula 
while adhering to your defined constraints.

NO LLMs are used in the training loop - it is entirely programmatic.
"""

import numpy as np
import pandas as pd
import sys
import os
from pathlib import Path

# Add parent directory to path to import framework
sys.path.insert(0, str(Path(__file__).parent.parent))

from learner.kan_learner import KANLearner
from auditor.constraint_auditor import ConstraintAuditor
from auditor.constraints import RangeConstraint, MonotonicityConstraint
from agent.controller import AgentController
from memory.iteration_log import MemoryStore
from memory.analyzer import MemoryAnalyzer

def load_user_data(file_path=None):
    """
    TEMPLATE: Replace this with your own logic to load data.
    By default, this looks for a 'data.csv' or generates a simple example.
    """
    if file_path and os.path.exists(file_path):
        print(f"Loading data from {file_path}...")
        df = pd.read_csv(file_path)
        # Assuming last column is target, others are features
        X = df.iloc[:, :-1].values
        y = df.iloc[:, -1].values
        feature_names = df.columns[:-1].tolist()
        return X, y, feature_names
    else:
        print("No data file found. Generating a sample template CSV...")
        # Create a sample: y = 2 * x0 + 0.5 * x1^2
        X = np.random.uniform(1, 5, (200, 2))
        y = 2.0 * X[:, 0] + 0.5 * (X[:, 1]**2)
        
        df = pd.DataFrame(X, columns=['feature_1', 'feature_2'])
        df['target'] = y
        df.to_csv('my_custom_data.csv', index=False)
        print("Created 'my_custom_data.csv'. You can edit this file with your own data!")
        return X, y, ['feature_1', 'feature_2']

def main():
    # 1. Load Data
    # Pointing to the file you inserted
    DATA_PATH = 'examples/dataset_A_frozen.csv'
    X, y, feature_names = load_user_data(DATA_PATH)
    
    print(f"Data status: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Features: {feature_names}")
    
    # Subsample for faster training (remove this line to use full dataset)
    if X.shape[0] > 5000:
        print(f"Subsampling from {X.shape[0]} to 5000 samples for faster training...")
        indices = np.random.choice(X.shape[0], 5000, replace=False)
        X = X[indices]
        y = y[indices]
    
    print("-" * 50)

    # 2. Define Constraints for Wind Power Discovery
    # Power laws like P ~ v^n are common in wind turbines (typically n ≈ 2-3)
    constraints = [
        # Exponent should be in a physically reasonable range
        RangeConstraint(
            constraint_id='exponent_range',
            parameter_name='exponent',
            min_value=1.5,
            max_value=4.0,
            severity=1.0
        ),
        # Monotonicity: Power should increase as wind speed (x0) increases
        MonotonicityConstraint(
            constraint_id='increasing_speed_power',
            variable='x0', 
            direction='increasing',
            severity=1.0
        )
    ]
    print(f"Applied {len(constraints)} constraints for Wind Power discovery.")
    print(f"Constraint 1: Exponent must be between 1.5 and 4.0")
    print(f"Constraint 2: Power must increase with wind speed")

    # 3. Configure Discovery Agent
    learner = KANLearner(
        width=[X.shape[1], 5, 1], 
        grid=5,
        k=3,
        use_log_space=True # Power laws like P ~ v^3 are common in wind
    )
    
    auditor = ConstraintAuditor(constraints=constraints)
    memory = MemoryStore()
    
    agent = AgentController(
        learner=learner,
        auditor=auditor,
        memory=memory,
        max_iterations=15,
        verbose=True
    )

    # 4. Run the Discovery Loop
    print("\nStarting Discovery Agent (Training KAN + Auditing)...")
    result = agent.run(X, y, steps=20)  # Reduced from 100 for faster iteration

    # 5. Show Results
    print("\n" + "=" * 50)
    print("DISCOVERY COMPLETE")
    print("=" * 50)
    print(f"Converged: {result['converged']}")
    print(f"Final Formula: {result['final_symbolic'].get('formula', 'N/A')}")
    print(f"Violation Score: {result['final_feedback'].get('violation_score', 0):.4f}")
    
    # Analyze and Save
    analyzer = MemoryAnalyzer(memory)
    report = analyzer.generate_report()
    print("\nAnalysis Report:")
    print(report)
    
    analyzer.plot_convergence(save_path='results/custom_discovery_plot.png', show=False)
    print("\nConvergence plot saved to 'results/custom_discovery_plot.png'")

if __name__ == "__main__":
    main()
