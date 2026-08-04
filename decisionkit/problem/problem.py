from abc import ABC, abstractmethod
from dataclasses import dataclass
import inspect
from typing import Any, Callable, Mapping
from decisionkit.utils import Reward
from decisionkit.problem.expr_base import Constant, Expr, Variable, Parameter
from decisionkit.utils import Decisions

class Objective(ABC):
    """Abstract base class for optimization objectives."""

    def __init__(self, expression: Expr, sens: str = "minimize"):
        """
        Initialize the objective with an expression and a sense (minimize or maximize).
        """
        self.expression = expression
        self.sens = sens

    @property
    def parameters(self) -> set[str]:
        """Return the set of parameters involved in the objective expression."""
        return self.expression.parameters

    @property
    def variables(self) -> set[str]:
        """Return the set of variables involved in the objective expression."""
        return self.expression.variables

    def evaluate(self, uncertainty: dict, decisions: Decisions) -> Reward:
        """Compute the objective value given uncertainty realization."""

        return self.expression.evaluate({**uncertainty, **decisions})

    def __repr__(self):
        return f"{self.sens} : {self.expression}"


@dataclass(frozen=True)
class Constraint:
    """Constraint represented as `left_expr op right_expr`.

    Parsed fields keep both sides explicit so code can inspect/compile with no
    additional parsing step.
    """

    left_expr: Expr
    op: str
    right_expr: Expr

    def __post_init__(self) -> None:
        if self.op not in {"<=", ">=", "=="}:
            raise ValueError(f"Unsupported relational operator: {self.op}")

        if not isinstance(self.left_expr, Expr):
            raise TypeError(f"left_expr must be an Expr, got {type(self.left_expr)}")
        if not isinstance(self.right_expr, Expr):
            raise TypeError(f"right_expr must be an Expr, got {type(self.right_expr)}")

    @property
    def variables(self) -> set[str]:
        return self.left_expr.variables.union(self.right_expr.variables)

    @property
    def parameters(self) -> set[str]:
        return self.left_expr.parameters.union(self.right_expr.parameters)

    def is_satisfied(self, context: Mapping[str, Any]) -> bool:
        left_value = self.left_expr.evaluate(context)
        right_value = self.right_expr.evaluate(context)
        if self.op == "<=":
            return bool(left_value <= right_value)
        if self.op == ">=":
            return bool(left_value >= right_value)
        return bool(left_value == right_value)

    def parse(self) -> tuple[Expr, str, Expr]:
        """Return `(right_expr, op, left_expr)` to match parser expectations."""
        return self.right_expr, self.op, self.left_expr

    def __repr__(self):
        return f"{self.left_expr} {self.op} {self.right_expr}"

class State(Variable):
    """State variable for multi-stage problems."""

    _registry: dict[str, "State"] = {}

    def __init__(self, name: str, size: int = 1):
        super().__init__(name, size)
        self.is_state = True
        self._dynamics_constraints: list[Constraint] = []
        if "[" not in name:
            State._registry[name] = self

    def _infer_num_steps(self, horizon: int | None) -> int:
        if horizon is not None:
            if horizon <= 0:
                raise ValueError("horizon must be a positive integer.")
            return horizon

        if isinstance(self.size, int) and self.size > 1:
            return self.size - 1

        raise ValueError(
            "Cannot infer dynamics horizon for scalar state. "
            "Provide horizon when using callable dynamics."
        )

    def _invoke_dynamic_fn(
        self,
        dynamic_fn: Callable[..., Any],
        action: Any,
        context: Any,
        t: int,
    ) -> Any:
        try:
            signature = inspect.signature(dynamic_fn)
            params = signature.parameters
            if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()):
                return dynamic_fn(action=action, context=context, state=self, t=t)

            kwargs: dict[str, Any] = {}
            if "action" in params:
                kwargs["action"] = action
            if "context" in params:
                kwargs["context"] = context
            if "state" in params:
                kwargs["state"] = self
            if "t" in params:
                kwargs["t"] = t

            if kwargs:
                return dynamic_fn(**kwargs)
        except (TypeError, ValueError):
            pass

        # Positional fallback for callables that do not expose names.
        return dynamic_fn(action, context, self, t)

    def set_dynamics(
        self,
        dynamics: Callable[..., Any],
        *,
        action: Any,
        context: Any,
        horizon: int | None = None,
    ) -> None:
        if not callable(dynamics):
            raise TypeError("dynamics must be a callable with signature dynamic_fn(action, context, state, t)")

        num_steps = self._infer_num_steps(horizon)
        constraints: list[Constraint] = []
        for t in range(num_steps):
            right_expr = callable_to_expr(
                dynamics,
                action=action,
                context=context,
                state=self,
                t=t,
            )
            constraints.append(self[t + 1] == right_expr)

        for constraint in constraints:
            if not isinstance(constraint, Constraint):
                raise TypeError(f"State dynamics must contain Constraint objects, got {type(constraint)}")

        self._dynamics_constraints = constraints

    @property
    def dynamics_constraints(self) -> list[Constraint]:
        return list(self._dynamics_constraints)

    @classmethod
    def from_symbol_name(cls, symbol_name: str) -> "State | None":
        base = symbol_name.split("[", 1)[0]
        return cls._registry.get(base)


def callable_to_expr(
    dynamic_fn: Callable[..., Any],
    *,
    action: Any,
    context: Any,
    state: State,
    t: int,
) -> Expr:
    """Convert one callable dynamics step into an Expr right-hand side."""
    if not callable(dynamic_fn):
        raise TypeError("dynamic_fn must be callable")

    result = state._invoke_dynamic_fn(dynamic_fn, action=action, context=context, t=t)

    if isinstance(result, Constraint):
        next_state = state[t + 1]
        if result.op != "==":
            raise TypeError("Callable dynamics constraints must use equality (==).")

        if getattr(result.left_expr, "name", None) == getattr(next_state, "name", None):
            return result.right_expr

        if getattr(result.right_expr, "name", None) == getattr(next_state, "name", None):
            return result.left_expr

        raise TypeError(
            "Callable dynamics constraint must include the next state term "
            "as one side of the equality."
        )

    if isinstance(result, Expr):
        return result

    return Constant(result)


def characterize_callable_dynamics(
    dynamic_fn: Callable[..., Any],
    *,
    action: Any,
    context: Any,
    state: State,
    t: int,
) -> str:
    """Classify callable dynamics as constant, affine, or nonlinear."""
    expr = callable_to_expr(
        dynamic_fn,
        action=action,
        context=context,
        state=state,
        t=t,
    )
    return expr.classify()

def _extract_symbol_names(component: Any, attr_name: str) -> set[Any]:
    if component is None:
        return set()

    value = getattr(component, attr_name, None)
    if value is None:
        return set()

    if callable(value):
        try:
            value = value()
        except TypeError:
            return set()

    if isinstance(value, set):
        return set(value)

    return set()


class Problem(ABC):
    """Abstract base class for optimization problems."""

    @abstractmethod
    def __init__(self, objective: Objective, constraints: list[Constraint] = None):
        self.objective = objective
        self.constraints = constraints or []
        self.parameters = self.objective.parameters.union(
            *(c.parameters for c in self.constraints)
        )
        self.variables = self.objective.variables.union(
            *(c.variables for c in self.constraints)
        )
        self.uncertainty = {
            p for p in self.parameters if getattr(p, "uncertain", False)
        }

    def __repr__(self):
        return f"Problem(objective={self.objective}, constraints={self.constraints})"


class DeterministicProblem(Problem):
    """Concrete problem container used for generated/open-loop problems."""

    def __init__(self, objective: Objective, constraints: list[Constraint] | None = None):
        super().__init__(objective=objective, constraints=constraints)




class MultiStageProblem(Problem):
    """Abstract base class for multi-stage optimization problems."""


    def __init__(
        self,
        stage_cost: Objective,
        final_cost: Objective = None,
        constraints: list[Constraint] | None = None,
        horizon: int | None = None,
    ):
        if horizon is not None and horizon <= 0:
            raise ValueError("horizon must be a positive integer when provided.")

        if isinstance(stage_cost, Expr):
            stage_cost = Objective(expression=stage_cost, sens="minimize")
        if not isinstance(stage_cost, Objective):
            raise TypeError("stage_cost must be an Objective")

        if isinstance(final_cost, Expr):
            final_cost = Objective(expression=final_cost, sens="minimize")
        if (
            final_cost is not None
            and not isinstance(final_cost, Objective)
        ):
            raise TypeError("final_cost must be an Objective.")

        self.dynamics = None
        self.stage_cost = stage_cost
        self.final_cost = final_cost
        self.horizon = horizon
        self.user_constraints = list(constraints or [])
        self.state_dynamics_constraints = self._collect_state_dynamics_constraints()
        self.constraints = [*self.state_dynamics_constraints, *self.user_constraints]

        super().__init__(objective=stage_cost, constraints=self.constraints)

        self.variables = self._collect_variables()
        self.parameters = self._collect_parameters()
        self.uncertainty = {
            p for p in self.parameters if getattr(p, "uncertain", False)
        }

    def _collect_variables(self) -> set[Any]:
        variables = set()
        variables.update(_extract_symbol_names(self.stage_cost, "variables"))
        variables.update(_extract_symbol_names(self.final_cost, "variables"))
        for constraint in self.constraints:
            variables.update(_extract_symbol_names(constraint, "variables"))
        return variables

    def _collect_parameters(self) -> set[Any]:
        parameters = set()
        parameters.update(_extract_symbol_names(self.stage_cost, "parameters"))
        parameters.update(_extract_symbol_names(self.final_cost, "parameters"))
        for constraint in self.constraints:
            parameters.update(_extract_symbol_names(constraint, "parameters"))
        return parameters

    def _collect_state_dynamics_constraints(self) -> list[Constraint]:
        symbol_names: set[str] = set()
        symbol_names.update(_extract_symbol_names(self.stage_cost, "variables"))
        symbol_names.update(_extract_symbol_names(self.final_cost, "variables"))
        for constraint in self.user_constraints:
            symbol_names.update(_extract_symbol_names(constraint, "variables"))

        collected: list[Constraint] = []
        for symbol_name in symbol_names:
            state = State.from_symbol_name(symbol_name)
            if state is None:
                continue
            collected.extend(state.dynamics_constraints)

        # Preserve declaration order while dropping duplicates.
        deduped: list[Constraint] = []
        seen: set[str] = set()
        for constraint in collected:
            key = repr(constraint)
            if key in seen:
                continue
            seen.add(key)
            deduped.append(constraint)
        return deduped

    

    def get_olfc_problem(
        self,
        rolling_horizon,
    ):
        """Construct an open-loop feedback control (OLFC) problem for a given rolling horizon."""

        assert (
            rolling_horizon <= self.horizon
        ), "Rolling horizon cannot exceed total horizon."

        x = [Variable(f"x_{t}") for t in range(rolling_horizon + 1)]
        u = [Variable(f"u_{t}") for t in range(rolling_horizon)]
        initial_state = Parameter("initial_state")
        constraints = [x[0] == initial_state]
        constraints.extend(self.state_dynamics_constraints)

        objective = 0
        for t in range(rolling_horizon):
            context_t = Parameter(f"context_{t}")
            if callable(self.stage_cost):
                objective += self.stage_cost(state=x[t], action=u[t], context=context_t)
            elif isinstance(self.stage_cost, Objective):
                objective += self.stage_cost.expression
            else:
                objective += self.stage_cost

            for c in self.user_constraints:
                if callable(c):
                    constraints.append(c(state=x[t], action=u[t]))
                else:
                    constraints.append(c)

        if self.final_cost is not None:
            if callable(self.final_cost):
                objective += self.final_cost(x[-1])
            elif isinstance(self.final_cost, Objective):
                objective += self.final_cost.expression
            else:
                objective += self.final_cost

        objective_expr = objective if isinstance(objective, Expr) else Constant(objective)
        objective_node = Objective(expression=objective_expr, sens="minimize")
        return DeterministicProblem(objective=objective_node, constraints=constraints)
