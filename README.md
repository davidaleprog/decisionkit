# DecisionKit

DecisionKit is a Python library for modeling and solving multistage decision problems under uncertainty.

It provides a domain specific language (DSL) to describe:

- state and action variables
- uncertain parameters
- stage and terminal objectives
- constraints
- system dynamics

The same model can then be consumed by simulation and policy layers.

## Abstract Formulation

DecisionKit targets problems of the form:

```math
\begin{aligned}
\min_{\mathbf{X}, \mathbf{U}} \quad &
\mathbb{E}\left[
\sum_{t=0}^{T-1}
L_t(\mathbf{X}_t,\mathbf{U}_t,\mathbf{W}_{t+1})
+
K(\mathbf{X}_T)
\right] \\
\text{s.t.} \quad &
\mathbf{X}_{t+1}
=
f_t(\mathbf{X}_t,\mathbf{U}_t,\mathbf{W}_{t+1}) \\
&
B_t(\mathbf{X}_t,\mathbf{U}_t,\mathbf{W}_{t+1})
\le 0
\end{aligned}
```

where:

- $\mathbf{X}_t$ is the state
- $\mathbf{U}_t$ is the decision/action
- $\mathbf{W}_{t+1}$ is uncertainty/noise
- $L_t$ is stage cost
- $K$ is terminal cost

## Core DSL

The current primitives are:

- `Variable`
- `Parameter`
- `State`
- `Constraint`
- `Objective`
- `MultiStageProblem`

### Dynamics From Callables

State dynamics are declared directly on `State` with a callable:

```python
from decisionkit.problem import State, Variable, Parameter

horizon = 10
s = State("s", size=horizon + 1)
x = Variable("x", size=horizon)
d = Parameter("d", size=horizon, uncertain=True)

def dynamic_fn(action, context, state, t):
	return state[t] + action[t] - context[t]

s.set_dynamics(dynamic_fn, action=x, context=d, horizon=horizon)
```

DecisionKit also exposes helpers to inspect callable dynamics:

- `callable_to_expr(...)`
- `characterize_callable_dynamics(...)`  -> `"constant" | "affine" | "nonlinear"`

## Problem Definition

```python
from decisionkit.problem import MultiStageProblem, Objective

problem = MultiStageProblem(
	stage_cost=stage_cost,
	final_cost=final_cost,
	constraints=constraints,
	horizon=horizon,
)
```

## End-to-End Minimal Example

```python
from decisionkit.problem import MultiStageProblem, Variable, Parameter, State, Objective
from decisionkit.simulation import Simulator

horizon = 5
x = Variable("x", size=horizon)
q = Variable("q", size=horizon)
s = State("s", size=horizon + 1)
d = Parameter("d", size=horizon, uncertain=True)

def inventory_dynamic(action, context, state, t):
	return state[t] + action[t] - q[t]

s.set_dynamics(inventory_dynamic, action=x, context=d, horizon=horizon)

constraints = [
	s[0] == 0,
	*(s[t] >= 0 for t in range(horizon)),
	*(q[t] <= s[t] for t in range(horizon)),
	*(q[t] <= d[t] for t in range(horizon)),
]

stage_cost = Objective(
	expression=sum(0.5 * x[t] ** 2 + 0.1 * s[t] ** 2 for t in range(horizon)),
	sens="minimize",
)
final_cost = Objective(expression=0, sens="minimize")

problem = MultiStageProblem(
	stage_cost=stage_cost,
	final_cost=final_cost,
	constraints=constraints,
	horizon=horizon,
)

simulator = Simulator(problem)
```

## Policies

Current public policy surface is `BasePolicy`:

```python
from decisionkit.policies import BasePolicy
```

Planned policy families include:

- MPC
- SDP / Bellman-style dynamic programming
- RL methods (for example PPO)
- data-driven optimization (for example DFL)

## Philosophy

DecisionKit aims to provide a unified interface for optimization, control, and machine learning approaches to sequential decision making.

In short:

1. Define a problem once with a compact DSL.
2. Reuse the same model for simulation and policy learning/optimization.
3. Compare approaches under a common modeling contract.
