"""Core expression AST base classes and operations."""

from __future__ import annotations

import math
from typing import Any, Callable, Iterable

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


def _as_expr(value: Any) -> "Expr":
    if isinstance(value, Expr):
        return value
    if callable(value):
        return CallableExpr(value)
    return Constant(value)


class Expr:
    """Base class for generic symbolic objective expressions."""

    def evaluate(self, context: dict[str, Any]) -> Any:
        if self.is_constant():
            return self.evaluate({})

        elif isinstance(self, Parameter):
            return self.evaluate(context)

        elif isinstance(self, Variable):
            return self.evaluate(context)
        elif isinstance(self, UnaryOp):
            return self.evaluate(context)
        elif isinstance(self, BinaryOp):
            return self.evaluate(context)
        elif isinstance(self, CallableExpr):
            return self.evaluate(context)
        else:
            raise NotImplementedError(f"Evaluation not implemented for {type(self)}")

    @property
    def variables(self) -> set[str]:
        """Return the set of variable names involved in the expression."""
        if isinstance(self, Variable):
            return {self.name}
        if isinstance(self, Parameter):
            return set()
        if isinstance(self, UnaryOp):
            return self.expr.variables
        if isinstance(self, BinaryOp):
            return self.left.variables.union(self.right.variables)
        if isinstance(self, CallableExpr):
            return self._variables
        return set()

    @property
    def parameters(self) -> set[str]:
        """Return the set of parameter names involved in the expression."""
        if isinstance(self, Parameter):
            return {self.name}
        if isinstance(self, Variable):
            return set()
        if isinstance(self, UnaryOp):
            return self.expr.parameters
        if isinstance(self, BinaryOp):
            return self.left.parameters.union(self.right.parameters)
        if isinstance(self, CallableExpr):
            return self._parameters
        return set()

    def is_affine(self) -> bool:
        if isinstance(self, (Parameter, Variable)):
            return True
        if isinstance(self, UnaryOp):
            return self.op == "neg" and self.expr.is_affine()
        if isinstance(self, BinaryOp):
            if self.op in {"add", "sub"}:
                return self.left.is_affine() and self.right.is_affine()

            left_has_vars = bool(self.left.variables)
            right_has_vars = bool(self.right.variables)

            if self.op in {"mul", "matmul"}:
                if left_has_vars and right_has_vars:
                    return False
                if left_has_vars:
                    return self.left.is_affine()
                if right_has_vars:
                    return self.right.is_affine()
                return True

            if self.op == "div":
                return self.left.is_affine() and not right_has_vars

            if self.op == "pow":
                if self.right.variables or self.right.parameters:
                    return False
                exponent = self.right.evaluate({})
                if exponent == 1:
                    return self.left.is_affine()
                if exponent == 0:
                    return True
                return False

        if isinstance(self, CallableExpr):
            return self._affine

        return False

    def is_constant(self) -> bool:
        return not self.variables

    def classify(self) -> str:
        if not self.variables:
            return "constant"
        return "affine" if self.is_affine() else "nonlinear"

    def __add__(self, other: Any) -> "Expr":
        return BinaryOp("add", self, _as_expr(other))

    def __radd__(self, other: Any) -> "Expr":
        return BinaryOp("add", _as_expr(other), self)

    def __sub__(self, other: Any) -> "Expr":
        return BinaryOp("sub", self, _as_expr(other))

    def __rsub__(self, other: Any) -> "Expr":
        return BinaryOp("sub", _as_expr(other), self)

    def __mul__(self, other: Any) -> "Expr":
        return BinaryOp("mul", self, _as_expr(other))

    def __rmul__(self, other: Any) -> "Expr":
        return BinaryOp("mul", _as_expr(other), self)

    def __matmul__(self, other: Any) -> "Expr":
        return BinaryOp("matmul", self, _as_expr(other))

    def __rmatmul__(self, other: Any) -> "Expr":
        return BinaryOp("matmul", _as_expr(other), self)

    def __truediv__(self, other: Any) -> "Expr":
        return BinaryOp("div", self, _as_expr(other))

    def __rtruediv__(self, other: Any) -> "Expr":
        return BinaryOp("div", _as_expr(other), self)

    def __pow__(self, power: Any) -> "Expr":
        return BinaryOp("pow", self, _as_expr(power))

    def __neg__(self) -> "Expr":
        return UnaryOp("neg", self)

    def abs(self) -> "Expr":
        return UnaryOp("abs", self)

    def exp(self) -> "Expr":
        return UnaryOp("exp", self)

    def log(self) -> "Expr":
        return UnaryOp("log", self)

    def __le__(self, other: Any):
        from decisionkit.problem.problem import Constraint

        return Constraint(left_expr=self, op="<=", right_expr=_as_expr(other))

    def __ge__(self, other: Any):
        from decisionkit.problem.problem import Constraint

        return Constraint(left_expr=self, op=">=", right_expr=_as_expr(other))

    def __eq__(self, other: Any):
        from decisionkit.problem.problem import Constraint

        return Constraint(left_expr=self, op="==", right_expr=_as_expr(other))

    def __repr__(self):
        if isinstance(self, Variable):
            return f"{self.name}"
        if isinstance(self, Parameter):
            return f"{self.name}"
        if isinstance(self, Constant):
            return f"{self.value}"
        if isinstance(self, UnaryOp):
            return f"{self.op} {self.expr}"
        if isinstance(self, BinaryOp):
            return self.__repr__()
        if isinstance(self, CallableExpr):
            return getattr(self.fn, "__name__", "callable_expr")
        return f"{self.__class__.__name__}"


class Constant(Expr):
    def __init__(self, value: Any):
        self.value = value

    def evaluate(self, context: dict[str, Any]) -> Any:
        return self.value

    @property
    def variables(self) -> set[str]:
        return set()

    @property
    def parameters(self) -> set[str]:
        return set()

    def is_affine(self) -> bool:
        return True


class CallableExpr(Expr):
    """Callable-backed expression root node.

    This enables objective roots that are not necessarily binary/unary expression trees.
    """

    def __init__(
        self,
        fn: Callable[..., Any],
        variables: Iterable[str] | None = None,
        parameters: Iterable[str] | None = None,
        affine: bool = False,
    ):
        self.fn = fn
        self._variables = set(variables or [])
        self._parameters = set(parameters or [])
        self._affine = affine

    def evaluate(self, context: dict[str, Any]) -> Any:
        try:
            return self.fn(context)
        except TypeError:
            return self.fn(**context)

    @property
    def variables(self) -> set[str]:
        return self._variables

    @property
    def parameters(self) -> set[str]:
        return self._parameters

    def is_affine(self) -> bool:
        return self._affine


class Symbol(Expr):
    """Base class for symbolic leaf nodes with optional indexing support."""

    def __init__(self, name: str, size: int | tuple[int, ...] = 1, **kwargs: Any):
        self.name = name
        self.size = size
        self._array = None

        if isinstance(size, tuple):
            self._array = np.empty(size, dtype=object)
            for idx in np.ndindex(size):
                idx_name = ",".join(str(i) for i in idx)
                self._array[idx] = self.__class__(f"{name}[{idx_name}]", 1, **kwargs)
        elif isinstance(size, int) and size > 1:
            self._array = np.array(
                [self.__class__(f"{name}[{i}]", 1, **kwargs) for i in range(size)], dtype=object
            )

    def __getitem__(self, idx):
        if self._array is not None:
            return self._array[idx]
        if idx == 0:
            return self
        raise IndexError(f"Scalar symbol only supports index 0, got {idx}")

    def _resolve_from_context(self, context: dict[str, Any]) -> Any:
        if self.name in context:
            return context[self.name]

        if "[" not in self.name or not self.name.endswith("]"):
            raise KeyError(self.name)

        base_name, raw_index = self.name[:-1].split("[", 1)
        if base_name not in context:
            raise KeyError(self.name)

        source = context[base_name]
        parsed_index = tuple(int(part.strip()) for part in raw_index.split(","))
        lookup_index = parsed_index[0] if len(parsed_index) == 1 else parsed_index
        return source[lookup_index]


class Variable(Symbol):
    """Symbolic decision variable for expressions."""

    def evaluate(self, context: dict[str, Any]) -> Any:
        return self._resolve_from_context(context)

    @property
    def variables(self) -> set[str]:
        if self._array is None:
            return {self.name}
        return {item.name for item in self._array.flat}

    @property
    def parameters(self) -> set[str]:
        return set()

    def is_affine(self) -> bool:
        return True


class Parameter(Symbol):
    """Symbolic parameter for expressions."""

    def __init__(self, name: str, size: int | tuple[int, ...] = 1, uncertain: bool = False):
        self.uncertain = uncertain
        super().__init__(name, size=size, uncertain=uncertain)

    def evaluate(self, context: dict[str, Any]) -> Any:
        return self._resolve_from_context(context)

    @property
    def variables(self) -> set[str]:
        return set()

    @property
    def parameters(self) -> set[str]:
        if self._array is None:
            return {self.name}
        return {item.name for item in self._array.flat}

    def is_affine(self) -> bool:
        return True


def _exp(value: Any) -> Any:
    if torch is not None and isinstance(value, torch.Tensor):
        return torch.exp(value)
    if isinstance(value, np.ndarray):
        return np.exp(value)
    return math.exp(value)


def _log(value: Any) -> Any:
    if torch is not None and isinstance(value, torch.Tensor):
        return torch.log(value)
    if isinstance(value, np.ndarray):
        return np.log(value)
    return math.log(value)


class UnaryOp(Expr):
    def __init__(self, op: str, expr: Expr):
        self.op = op
        self.expr = expr

    def evaluate(self, context: dict[str, Any]) -> Any:
        value = self.expr.evaluate(context)
        if self.op == "neg":
            return -value
        if self.op == "abs":
            return abs(value)
        if self.op == "exp":
            return _exp(value)
        if self.op == "log":
            return _log(value)
        raise ValueError(f"Unsupported unary operator: {self.op}")

    @property
    def variables(self) -> set[str]:
        return self.expr.variables

    @property
    def parameters(self) -> set[str]:
        return self.expr.parameters

    def is_affine(self) -> bool:
        return self.op == "neg" and self.expr.is_affine()


class BinaryOp(Expr):
    def __init__(self, op: str, left: Expr, right: Expr):
        self.op = op
        self.left = left
        self.right = right

    def evaluate(self, context: dict[str, Any]) -> Any:
        left_value = self.left.evaluate(context)
        right_value = self.right.evaluate(context)
        if self.op == "add":
            return left_value + right_value
        if self.op == "sub":
            return left_value - right_value
        if self.op == "mul":
            return left_value * right_value
        if self.op == "matmul":
            return left_value @ right_value
        if self.op == "div":
            return left_value / right_value
        if self.op == "pow":
            return left_value ** right_value
        raise ValueError(f"Unsupported binary operator: {self.op}")

    @property
    def variables(self) -> set[str]:
        return self.left.variables.union(self.right.variables)

    @property
    def parameters(self) -> set[str]:
        return self.left.parameters.union(self.right.parameters)

    def is_affine(self) -> bool:
        if self.op in {"add", "sub"}:
            return self.left.is_affine() and self.right.is_affine()

        left_has_vars = bool(self.left.variables)
        right_has_vars = bool(self.right.variables)

        if self.op in {"mul", "matmul"}:
            if left_has_vars and right_has_vars:
                return False
            if left_has_vars:
                return self.left.is_affine()
            if right_has_vars:
                return self.right.is_affine()
            return True

        if self.op == "div":
            return self.left.is_affine() and not right_has_vars

        if self.op == "pow":
            if self.right.variables or self.right.parameters:
                return False
            exponent = self.right.evaluate({})
            if exponent == 1:
                return self.left.is_affine()
            if exponent == 0:
                return True
            return False

        return False

    def __repr__(self):
        op_map = {
            "add": "+",
            "sub": "-",
            "mul": "*",
            "matmul": "@",
            "div": "/",
            "pow": "**",
        }
        return f"{self.left} {op_map[self.op]} {self.right}"
