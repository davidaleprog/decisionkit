import pytest
from decisionkit.problem import (
    Objective,
    Constraint,
    Problem,
    MultiStageProblem,
    State,
    Variable,
    callable_to_expr,
    characterize_callable_dynamics,
)
from decisionkit.problem.expr_base import Expr, Parameter


class _FakeExpr(Expr):
    def __init__(self, value, variables=None, parameters=None):
        self._value = value
        self._variables = set() if variables is None else set(variables)
        self._parameters = set() if parameters is None else set(parameters)
        self.last_context = None

    def evaluate(self, context):
        self.last_context = dict(context)
        return self._value

    @property
    def variables(self):
        return self._variables

    @property
    def parameters(self):
        return self._parameters

    def is_affine(self):
        return True


class _FakeParameter:
    """Mock parameter with uncertain flag for testing."""
    def __init__(self, name, uncertain=False):
        self.name = name
        self.uncertain = uncertain
    
    def __eq__(self, other):
        return isinstance(other, _FakeParameter) and self.name == other.name
    
    def __hash__(self):
        return hash(self.name)
    
    def __repr__(self):
        return f"_FakeParameter({self.name!r}, uncertain={self.uncertain})"


class _ConcreteProblem(Problem):
    """Concrete subclass of Problem for testing."""
    def __init__(self, objective, constraints=None):
        super().__init__(objective, constraints)


class _ConcreteMultiStageProblem(MultiStageProblem):
    """Concrete subclass of MultiStageProblem for testing."""

    def __init__(self, stage_cost, final_cost=None, constraints=None, horizon=None):
        super().__init__(
            stage_cost=stage_cost,
            final_cost=final_cost,
            constraints=constraints,
            horizon=horizon,
        )



@pytest.fixture
def mock_expr():
    """Mock Expr for testing."""
    return _FakeExpr(value=5.0, variables={"var1", "var2"}, parameters={"param1"})


@pytest.fixture
def mock_expr_right():
    """Mock Expr for right side of constraint."""
    return _FakeExpr(value=3.0, variables={"var3"}, parameters={"param2"})


@pytest.fixture
def dynamics():
    """Dynamics expression fixture for multi-stage tests."""
    return _FakeExpr(value=0.0, variables={"state", "action", "next_state"}, parameters={"context"})


@pytest.fixture
def stage_cost():
    """Stage cost expression fixture for multi-stage tests."""
    return _FakeExpr(value=1.5, variables={"state", "action"}, parameters={"context"})


@pytest.fixture
def final_cost():
    """Final cost expression fixture for multi-stage tests."""
    return _FakeExpr(value=2.5, variables={"terminal_state"}, parameters=set())


@pytest.fixture
def constraints():
    """Constraint list fixture for multi-stage tests."""
    left = _FakeExpr(value=1.0, variables={"state"}, parameters={"context"})
    right = _FakeExpr(value=2.0, variables={"action"}, parameters=set())
    return [Constraint(left_expr=left, op="<=", right_expr=right)]


@pytest.fixture
def horizon():
    """Planning horizon fixture for multi-stage tests."""
    return 5


class TestObjective:
    """Tests for the Objective class."""
    
    def test_objective_initialization(self, mock_expr):
        """Test Objective initialization with default and custom sense."""
        obj = Objective(expression=mock_expr, sens="minimize")
        assert obj.expression == mock_expr
        assert obj.sens == "minimize"
    
    def test_objective_initialization_maximize(self, mock_expr):
        """Test Objective initialization with maximize sense."""
        obj = Objective(expression=mock_expr, sens="maximize")
        assert obj.sens == "maximize"
    
    def test_objective_evaluate(self, mock_expr):
        """Test Objective evaluate method."""
        obj = Objective(expression=mock_expr, sens="minimize")
        uncertainty = {"param1": 1.0}
        decisions = {"var1": 2.0}
        result = obj.evaluate(uncertainty, decisions)
        assert result == 5.0
        assert mock_expr.last_context == {"param1": 1.0, "var1": 2.0}


class TestConstraint:
    """Tests for the Constraint class."""
    
    def test_constraint_initialization(self, mock_expr, mock_expr_right):
        """Test Constraint initialization with valid operator."""
        constraint = Constraint(left_expr=mock_expr, op="<=", right_expr=mock_expr_right)
        assert constraint.left_expr == mock_expr
        assert constraint.op == "<="
        assert constraint.right_expr == mock_expr_right
    
    def test_constraint_invalid_operator(self, mock_expr, mock_expr_right):
        """Test Constraint raises ValueError with invalid operator."""
        with pytest.raises(ValueError, match="Unsupported relational operator"):
            Constraint(left_expr=mock_expr, op="<", right_expr=mock_expr_right)
    
    def test_constraint_invalid_left_expr_type(self, mock_expr_right):
        """Test Constraint raises TypeError with invalid left_expr type."""
        with pytest.raises(TypeError, match="left_expr must be an Expr"):
            Constraint(left_expr="invalid", op="<=", right_expr=mock_expr_right)
    
    def test_constraint_invalid_right_expr_type(self, mock_expr):
        """Test Constraint raises TypeError with invalid right_expr type."""
        with pytest.raises(TypeError, match="right_expr must be an Expr"):
            Constraint(left_expr=mock_expr, op="<=", right_expr="invalid")
    
    def test_constraint_variables_property(self, mock_expr, mock_expr_right):
        """Test Constraint variables property combines both expressions."""
        constraint = Constraint(left_expr=mock_expr, op="<=", right_expr=mock_expr_right)
        variables = constraint.variables
        assert variables == {"var1", "var2", "var3"}
    
    def test_constraint_parameters_property(self, mock_expr, mock_expr_right):
        """Test Constraint parameters property combines both expressions."""
        constraint = Constraint(left_expr=mock_expr, op="<=", right_expr=mock_expr_right)
        parameters = constraint.parameters
        assert parameters == {"param1", "param2"}
    
    def test_constraint_is_satisfied_less_than_or_equal(self, mock_expr, mock_expr_right):
        """Test Constraint is_satisfied with <= operator."""
        constraint = Constraint(left_expr=mock_expr, op="<=", right_expr=mock_expr_right)
        context = {"param1": 1.0, "var1": 2.0}
        result = constraint.is_satisfied(context)
        assert result is False  # 5.0 <= 3.0 is False
    
    def test_constraint_is_satisfied_greater_than_or_equal(self, mock_expr, mock_expr_right):
        """Test Constraint is_satisfied with >= operator."""
        constraint = Constraint(left_expr=mock_expr, op=">=", right_expr=mock_expr_right)
        context = {"param1": 1.0, "var1": 2.0}
        result = constraint.is_satisfied(context)
        assert result is True  # 5.0 >= 3.0 is True
    
    def test_constraint_is_satisfied_equal(self, mock_expr, mock_expr_right):
        """Test Constraint is_satisfied with == operator."""
        mock_expr._value = 3.0
        constraint = Constraint(left_expr=mock_expr, op="==", right_expr=mock_expr_right)
        context = {"param1": 1.0, "var1": 2.0}
        result = constraint.is_satisfied(context)
        assert result is True  # 3.0 == 3.0 is True
    
    def test_constraint_parse(self, mock_expr, mock_expr_right):
        """Test Constraint parse method returns expressions in correct order."""
        constraint = Constraint(left_expr=mock_expr, op=">=", right_expr=mock_expr_right)
        right, op, left = constraint.parse()
        assert right == mock_expr_right
        assert op == ">="
        assert left == mock_expr


class TestProblem:
    """Tests for the Problem class."""
    
    def test_problem_initialization_with_objective_only(self, mock_expr):
        """Test Problem initialization with objective and no constraints."""
        obj = Objective(expression=mock_expr, sens="minimize")
        problem = _ConcreteProblem(objective=obj)
        
        assert problem.objective == obj
        assert problem.constraints == []
    
    def test_problem_initialization_with_objective_and_constraints(self, mock_expr, mock_expr_right):
        """Test Problem initialization with objective and constraints."""
        obj = Objective(expression=mock_expr, sens="minimize")
        constraint = Constraint(left_expr=mock_expr, op="<=", right_expr=mock_expr_right)
        
        problem = _ConcreteProblem(objective=obj, constraints=[constraint])
        
        assert problem.objective == obj
        assert len(problem.constraints) == 1
        assert problem.constraints[0] == constraint
    
    def test_problem_variables_property_aggregation(self, mock_expr, mock_expr_right):
        """Test Problem variables property aggregates from objective and constraints."""
        obj = Objective(expression=mock_expr, sens="minimize")
        constraint = Constraint(left_expr=mock_expr, op="<=", right_expr=mock_expr_right)
        
        problem = _ConcreteProblem(objective=obj, constraints=[constraint])
        
        # Variables should be union of objective variables and constraint variables
        assert problem.variables == {"var1", "var2", "var3"}
    
    def test_problem_parameters_property_aggregation(self, mock_expr, mock_expr_right):
        """Test Problem parameters property aggregates from objective and constraints."""
        obj = Objective(expression=mock_expr, sens="minimize")
        constraint = Constraint(left_expr=mock_expr, op="<=", right_expr=mock_expr_right)
        
        problem = _ConcreteProblem(objective=obj, constraints=[constraint])
        
        # Parameters should be union of objective parameters and constraint parameters
        assert problem.parameters == {"param1", "param2"}
    
    def test_problem_uncertainty_filters_uncertain_parameters(self, mock_expr):
        """Test Problem uncertainty property filters for uncertain parameters."""
        # Create fake parameters with uncertain flags
        param_certain = _FakeParameter("param_certain", uncertain=False)
        param_uncertain = _FakeParameter("param_uncertain", uncertain=True)
        
        # Create expression with both parameters
        expr_with_params = _FakeExpr(
            value=5.0,
            variables={"var1"},
            parameters={param_certain, param_uncertain}
        )
        
        obj = Objective(expression=expr_with_params, sens="minimize")
        problem = _ConcreteProblem(objective=obj)
        
        # Uncertainty should only include uncertain parameters
        assert problem.uncertainty == {param_uncertain}
    
    def test_problem_uncertainty_empty_when_no_uncertain_parameters(self, mock_expr):
        """Test Problem uncertainty is empty when no parameters are uncertain."""
        # Create fake parameters, all certain
        param1 = _FakeParameter("param1", uncertain=False)
        param2 = _FakeParameter("param2", uncertain=False)
        
        expr_with_params = _FakeExpr(
            value=5.0,
            variables={"var1"},
            parameters={param1, param2}
        )
        
        obj = Objective(expression=expr_with_params, sens="minimize")
        problem = _ConcreteProblem(objective=obj)
        
        assert problem.uncertainty == set()
    
    def test_problem_with_multiple_constraints_aggregation(self, mock_expr, mock_expr_right):
        """Test Problem aggregates parameters and variables from multiple constraints."""
        obj = Objective(expression=mock_expr, sens="minimize")
        constraint1 = Constraint(left_expr=mock_expr, op="<=", right_expr=mock_expr_right)
        
        # Create additional constraint with different parameters
        extra_expr = _FakeExpr(value=2.0, variables={"var4"}, parameters={"param3"})
        constraint2 = Constraint(left_expr=extra_expr, op=">=", right_expr=mock_expr_right)
        
        problem = _ConcreteProblem(objective=obj, constraints=[constraint1, constraint2])
        
        # Should have all variables and parameters from all sources
        assert problem.variables == {"var1", "var2", "var3", "var4"}
        assert problem.parameters == {"param1", "param2", "param3"}
    
    def test_constraint_parse(self, mock_expr, mock_expr_right):
        """Test Constraint parse method returns expressions in correct order."""
        constraint = Constraint(left_expr=mock_expr, op=">=", right_expr=mock_expr_right)
        right, op, left = constraint.parse()
        assert right == mock_expr_right
        assert op == ">="
        assert left == mock_expr




class TestMultiStageProblem:
    """Tests for multi-stage problem handling."""

    def test_state_set_dynamics_from_callable_signature(self):
        horizon = 3
        s = State("s_callable", size=horizon + 1)
        x = Variable("x_callable", size=horizon)
        q = Variable("q_callable", size=horizon)

        def dynamic_fn(action, context, state, t):
            return state[t] - context[t] + action[t]

        s.set_dynamics(dynamic_fn, action=x, context=q)

        assert len(s.dynamics_constraints) == horizon
        first = s.dynamics_constraints[0]
        assert first.op == "=="
        assert first.left_expr.name == "s_callable[1]"
        assert "s_callable[0]" in first.right_expr.variables
        assert "x_callable[0]" in first.right_expr.variables
        assert "q_callable[0]" in first.right_expr.variables

    def test_multistage_problem_collects_state_dynamics(self):
        horizon = 3
        s = State("s_test", size=horizon + 1)
        x = Variable("x_test", size=horizon)
        q = Variable("q_test", size=horizon)

        def dynamic_fn(action, context, state, t):
            return state[t] - context[t] + action[t]

        s.set_dynamics(dynamic_fn, action=x, context=q, horizon=horizon)
        stage_expr = sum(0.1 * x[t] + 0.2 * s[t] for t in range(horizon))

        problem = _ConcreteMultiStageProblem(
            stage_cost=Objective(expression=stage_expr, sens="minimize"),
            constraints=[s[0] == 0],
            horizon=horizon,
        )

        assert len(problem.state_dynamics_constraints) == horizon
        for dynamic_constraint in problem.state_dynamics_constraints:
            assert dynamic_constraint in problem.constraints



    def test_state_set_dynamics_rejects_legacy_generator_form(self):
        horizon = 3
        s = State("s_legacy", size=horizon + 1)
        x = Variable("x_legacy", size=horizon)
        q = Variable("q_legacy", size=horizon)

        with pytest.raises(TypeError, match="dynamics must be a callable"):
            s.set_dynamics(
                (s[t + 1] == (s[t] - q[t] + x[t]) for t in range(horizon)),
                action=x,
                context=q,
                horizon=horizon,
            )

    def test_callable_to_expr_from_expr_output(self):
        horizon = 3
        s = State("s_expr", size=horizon + 1)
        x = Variable("x_expr", size=horizon)
        param = Parameter("p_expr", size=horizon)

        def dynamic_fn(action, context, state, t):
            return state[t] + action[t] - context[t]

        expr = callable_to_expr(dynamic_fn, action=x, context=param, state=s, t=1)
        assert isinstance(expr, Expr)
        assert expr.variables == {"s_expr[1]", "x_expr[1]"}
        assert expr.parameters == set(["p_expr[1]"])
        assert expr.evaluate({"p_expr[1]": 2.0, "x_expr[1]": 3.0, "s_expr[1]": 4.0}) == 4.0 + 3.0 - 2.0


    def test_callable_to_expr_from_constraint_output(self):
        horizon = 3
        s = State("s_constraint", size=horizon + 1)
        x = Variable("x_constraint", size=horizon)
        q = Variable("q_constraint", size=horizon)

        def dynamic_fn(action, context, state, t):
            return state[t + 1] == (state[t] + action[t] - context[t])

        expr = callable_to_expr(dynamic_fn, action=x, context=q, state=s, t=0)
        assert isinstance(expr, Expr)
        assert "s_constraint[0]" in expr.variables
        assert "x_constraint[0]" in expr.variables
        assert "q_constraint[0]" in expr.variables

    def test_callable_to_expr_rejects_constraint_without_next_state(self):
        horizon = 3
        s = State("s_bad_constraint", size=horizon + 1)
        x = Variable("x_bad_constraint", size=horizon)
        q = Variable("q_bad_constraint", size=horizon)

        def dynamic_fn(action, context, state, t):
            return state[t] == (state[t] + action[t] - context[t])

        with pytest.raises(TypeError, match="next state term"):
            callable_to_expr(dynamic_fn, action=x, context=q, state=s, t=0)

    def test_characterize_callable_dynamics_affine_and_nonlinear(self):
        horizon = 3
        s = State("s_char", size=horizon + 1)
        x = Variable("x_char", size=horizon)
        q = Parameter("q_char", size=horizon)

        def affine_dynamic(action, context, state, t):
            return state[t] + action[t] - context[t]

        def nonlinear_dynamic(action, context, state, t):
            return state[t] * action[t]

        assert characterize_callable_dynamics(
            affine_dynamic, action=x, context=q, state=s, t=0
        ) == "affine"
        assert characterize_callable_dynamics(
            nonlinear_dynamic, action=x, context=q, state=s, t=0
        ) == "nonlinear"

    