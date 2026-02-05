"""Minimal test to isolate the error."""
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    print("Step 1: Importing modules...")
    from experiments.synthetic_benchmark import SyntheticBenchmark
    from auditor.constraints import RangeConstraint
    from experiments.comparison import run_comparison
    print("  OK")
    
    print("\nStep 2: Generating data...")
    X, y, ground_truth = SyntheticBenchmark.power_law(
        n_samples=50,
        n_features=2,
        exponents=(2.0, 1.5),
        noise_std=0.05,
        seed=42
    )
    print(f"  OK - Generated {X.shape}")
    
    print("\nStep 3: Creating constraints...")
    constraints = [
        RangeConstraint(
            constraint_id='exponent_bounds',
            parameter_name='exponent',
            min_value=1.0,
            max_value=2.5,
            severity=1.0
        )
    ]
    print("  OK")
    
    print("\nStep 4: Running comparison (this may take a minute)...")
    comparison = run_comparison(
        X=X,
        y=y,
        constraints=constraints,
        max_iterations=2,  # Very short for quick test
        width=[2, 3, 1],
        grid=3,
        k=2,
        use_log_space=True,
        device='cpu'
    )
    print("  OK")
    
    print("\nStep 5: Accessing results...")
    print(f"  Non-agentic keys: {list(comparison['non_agentic'].keys())}")
    print(f"  Agentic keys: {list(comparison['agentic'].keys())}")
    
    print("\n[SUCCESS] All steps completed!")
    
except Exception as e:
    print(f"\n[FAILURE] Error: {e}")
    traceback.print_exc()
    sys.exit(1)
