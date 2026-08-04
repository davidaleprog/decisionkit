#%%
"""Newsvendor example integration test."""
from pathlib import Path
import sys

import pytest

# Allow running this file as notebook/script from nested folders on Windows.
cwd = Path.cwd().resolve()
for candidate in (cwd, *cwd.parents):
    if (candidate / "decisionkit").is_dir() and (candidate / "pyproject.toml").is_file():
        candidate_str = str(candidate)
        if candidate_str not in sys.path:
            sys.path.insert(0, candidate_str)
        break

from decisionkit.problem import MultiStageProblem, Variable, Parameter, State, Objective
from decisionkit.simulation import Simulator
from decisionkit.policies import DummyPolicy

# Define variables for the newsvendor problem
horizon = 31
x = Variable("x", size=31)  # Order quantity
s = State("s", size=31)  # Stock level
q = Variable("q", size=31)  # Quantity sold
d = Parameter("d", size=31)  # Demand

def inventory_dynamics(state: State, action: Variable, context: Parameter):
    return state + action - context

s.set_dynamics(inventory_dynamics, context=d, action=x, horizon=horizon)

# Constraints
constraints = [
    s[0] == 0,  # Initial stock level
    *(s[t] >= 0 for t in range(horizon)),  # Stock level must be non-negative
    *(q[t] >= 0 for t in range(horizon)),  # Quantity sold must be non-negative
]

# Objective function
sell_price = 10
order_price = 5
storage_price = 1
objective = Objective(expression=sum(sell_price*q[t] - order_price*x[t] - storage_price*s[t] for t in range(horizon)), sens="maximize")
final_cost = Objective(0, sens="minimize")


problem = MultiStageProblem(
    stage_cost=objective,
    final_cost=final_cost,
    constraints=constraints,
    horizon=horizon,
)

#%%
simulator = Simulator(problem)

result = simulator.simulate(policy=DummyPolicy(), max_episodes=100, initial_state={s: 0}, initial_context={d: [5] * horizon})

print("Total profit:", result[:][objective].sum())
print("Final stock levels:", result[-1][s])
print("Final quantities sold:", result[-1][q])
# %%
