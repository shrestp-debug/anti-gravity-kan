# Agentic Symbolic Discovery Framework Using Real KAN

A **domain-agnostic** framework for autonomous discovery of interpretable symbolic relationships from data using real **Kolmogorov–Arnold Networks (KANs)** and constraint-based agency.

## 🎯 Core Concept

This framework implements a closed-loop **Discover → Audit → Correct → Repeat** cycle:

1. **Discover**: Real KAN learns symbolic relationships
2. **Audit**: External auditor evaluates against constraints  
3. **Correct**: Agent applies corrections to learning process
4. **Repeat**: Iterate until constraints satisfied

**Key Innovation**: Convergence is measured by **constraint satisfaction**, not prediction accuracy.

## 🔑 Key Features

- ✅ **Real KAN**: Uses official `pykan` library (not MLP substitute)
- ✅ **Domain-Agnostic**: Zero hard-coded physics or domain knowledge
- ✅ **Pluggable**: Learner and auditor are abstract interfaces
- ✅ **Deterministic Core**: LLM explainer is optional only
- ✅ **Memory-Driven**: Persistent iteration logging
- ✅ **Correction-Based**: Auditor feedback drives learning modifications

## 📦 Installation

```bash
# Clone or download this repository
cd anti-gravity-kan

# Install dependencies
pip install -r requirements.txt

# Note: pykan requires torch. If you don't have it:
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## 🚀 Quick Start

### Simple Discovery Example

```python
from experiments.synthetic_benchmark import SyntheticBenchmark
from experiments.comparison import run_comparison
from auditor.constraints import RangeConstraint

# Generate power law data: y = x0^2.0 * x1^1.5
X, y, ground_truth = SyntheticBenchmark.power_law(
    n_samples=150,
    n_features=2,
    exponents=(2.0, 1.5)
)

# Define constraints (no domain knowledge!)
constraints = [
    RangeConstraint(
        constraint_id='exponent_bounds',
        parameter_name='exponent',
        min_value=1.0,
        max_value=2.5
    )
]

# Run comparison: agentic vs non-agentic
comparison = run_comparison(
    X=X, y=y,
    constraints=constraints,
    max_iterations=20
)
```

### Run Example Scripts

```bash
# Simple discovery with agentic vs non-agentic comparison
python examples/simple_discovery.py

# Full ablation study
python examples/ablation_demo.py
```

## 🏗️ Architecture

```
anti-gravity-kan/
├── learner/              # Symbolic learner with KAN
│   ├── base_learner.py   # Abstract interface
│   └── kan_learner.py    # Real KAN implementation
├── auditor/              # Constraint evaluation
│   ├── base_auditor.py   # Abstract interface
│   ├── constraints.py    # Generic constraint types
│   └── constraint_auditor.py
├── agent/                # Agentic controller
│   ├── controller.py     # Main Discover-Audit-Correct loop
│   ├── corrector.py      # Correction strategies
│   └── extractor.py      # Symbolic extraction
├── memory/               # Iteration tracking
│   ├── iteration_log.py  # Per-iteration logging
│   └── analyzer.py       # Convergence analysis
├── experiments/          # Benchmarks & ablation
│   ├── synthetic_benchmark.py
│   ├── comparison.py
│   └── ablation.py
└── examples/             # Runnable demos
    ├── simple_discovery.py
    └── ablation_demo.py
```

## 🧪 Constraint Types

All constraints are **user-defined** at runtime:

- **RangeConstraint**: Parameter must be within bounds
- **MonotonicityConstraint**: Function must increase/decrease  
- **InvarianceConstraint**: Symmetry/invariance properties
- **RelationConstraint**: Relationships between parameters
- **DimensionalConstraint**: Unit consistency (placeholder)

## 🔄 How Agency Works

### Non-Agentic (Baseline)
```
Train KAN once → Extract formula → Check constraints → Done
```

### Agentic (This Framework)
```
For iteration 1..N:
    1. Train/retrain KAN
    2. Extract symbolic form
    3. Audit against constraints
    4. IF violations:
         - Compute correction (e.g., adjust regularization)
         - Apply correction to learner
    5. Log to memory
    6. Check convergence
```

**Corrections include**:
- Loss reweighting
- Regularization adjustment
- Feature scaling

## 📊 Metrics

All metrics focus on **constraint satisfaction**:

- **Violation Score**: Sum of constraint violations (lower = better)
- **Convergence Rate**: Iterations to satisfy constraints
- **Constraint Coverage**: % of constraints satisfied
- **Correction Effectiveness**: Violation reduction per correction

## 🔬 Ablation Study

The framework includes built-in ablation variants:

1. **Full Agentic**: All components active
2. **No Auditor**: Pure KAN learning (no constraints)
3. **No Correction**: Auditor present but feedback ignored
4. **No Memory**: Random restarts without history

Run with: `python examples/ablation_demo.py`

## 📝 Example Output

```
AGENTIC SYMBOLIC DISCOVERY
======================================================================
Max iterations: 20
Convergence threshold: 0.01

[Iteration 0] Training learner...
[Iteration 0] Discovered: x0^2.1*x1^1.6
[Iteration 0] Status: ✗ 1 violations, Score: 0.150
[Iteration 0] Applied correction: regularization

...

[Iteration 12] Training learner...
[Iteration 12] Discovered: x0^2.0*x1^1.5  
[Iteration 12] Status: ✓ ACCEPTED, Score: 0.005

======================================================================
✓ CONVERGED at iteration 12
======================================================================
```

## 🚫 What This Framework Does NOT Do

- ❌ No hard-coded physics equations
- ❌ No domain-specific constants
- ❌ No MLP disguised as KAN
- ❌ No LLM making correctness decisions
- ❌ No prediction accuracy as primary metric

## 🤝 Contributing

This is a research framework demonstrating constraint-based agency for symbolic discovery. Key principles:

1. **Keep it domain-agnostic**: No hard-coded domain knowledge
2. **Maintain pluggability**: Extend via interfaces, not modifications
3. **Preserve determinism**: LLM is optional only
4. **Document why, not just what**: Explain design rationale

## 📚 References

- **KAN**: [pykan library](https://github.com/KindXiaoming/pykan)
- **Kolmogorov-Arnold Representation Theorem**: Foundation for KAN architecture
- **Symbolic Regression**: Traditional approaches this framework extends with agency

## 📄 License

MIT License - see LICENSE file for details

## 🙏 Acknowledgments

- pykan library authors for the KAN implementation
- The symbolic regression and automated scientific discovery communities

---

**Philosophy**: The contribution is **agency under constraints**, not symbolic regression itself. This framework demonstrates that iterative correction based on constraint violations enables convergence even when initial discovery is incomplete.
