import unittest

import numpy as np

from decisionkit.problem.problem import Constraint
from decisionkit.problem.expr_base import BinaryOp, CallableExpr, Constant, Expr, Parameter, UnaryOp, Variable

class TestVariableAndParameter(unittest.TestCase):
	def test_variable_and_parameter_evaluation(self) -> None:
		x = Variable("x")
		p = Parameter("p")

		self.assertEqual(x.evaluate({"x": 3}), 3)
		self.assertEqual(p.evaluate({"p": 7}), 7)

	def test_variable_and_parameter_metadata(self) -> None:
		x = Variable("x")
		p = Parameter("p")

		self.assertEqual(x.variables, {"x"})
		self.assertEqual(x.parameters, set())
		self.assertEqual(p.variables, set())
		self.assertEqual(p.parameters, {"p"})

	def test_parameter_uncertain_flag_default_and_explicit(self) -> None:
		certain = Parameter("certain")
		uncertain = Parameter("uncertain", uncertain=True)

		self.assertFalse(certain.uncertain)
		self.assertTrue(uncertain.uncertain)

	def test_parameter_uncertain_flag_propagates_to_indexed_symbols(self) -> None:
		p = Parameter("p", size=(2, 2), uncertain=True)

		self.assertTrue(p.uncertain)
		self.assertTrue(p[0, 0].uncertain)
		self.assertTrue(p[1, 1].uncertain)

	

class TestExpressionAst(unittest.TestCase):
	def test_constant_evaluate_and_classification(self) -> None:
		expr = Constant(5)
		self.assertEqual(expr.evaluate({}), 5)
		self.assertEqual(expr.variables, set())
		self.assertEqual(expr.parameters, set())
		self.assertTrue(expr.is_affine())
		self.assertEqual(expr.classify(), "constant")

	def test_variable_and_parameter_metadata(self) -> None:
		x = Variable("x")
		p = Parameter("p")

		self.assertEqual(x.evaluate({"x": 3}), 3)
		self.assertEqual(p.evaluate({"p": 7}), 7)
		self.assertEqual(x.variables, {"x"})
		self.assertEqual(x.parameters, set())
		self.assertEqual(p.variables, set())
		self.assertEqual(p.parameters, {"p"})

	def test_symbol_indexing_for_vector_and_scalar(self) -> None:
		x = Variable("x", size=3)
		self.assertEqual(x[0].name, "x[0]")
		self.assertEqual(x[2].name, "x[2]")

		s = Variable("s")
		self.assertIs(s[0], s)
		with self.assertRaisesRegex(IndexError, "Scalar symbol only supports index 0"):
			_ = s[1]

	def test_symbol_indexing_for_tensor_shape(self) -> None:
		p = Parameter("p", size=(2, 2))
		self.assertEqual(p[0, 1].name, "p[0,1]")
		self.assertEqual(p[1, 0].name, "p[1,0]")
		self.assertEqual(p.parameters, {"p[0,0]", "p[0,1]", "p[1,0]", "p[1,1]"})

	def test_binary_evaluation_basic_arithmetic(self) -> None:
		x = Variable("x")
		y = Variable("y")

		self.assertEqual((x + 2).evaluate({"x": 3}), 5)
		self.assertEqual((x - y).evaluate({"x": 9, "y": 4}), 5)
		self.assertEqual((x * y).evaluate({"x": 3, "y": 2}), 6)
		self.assertEqual((x / 2).evaluate({"x": 8}), 4)
		self.assertEqual((x**3).evaluate({"x": 2}), 8)

	def test_binary_evaluation_matmul(self) -> None:
		x = Variable("x")
		p = Parameter("p")
		context = {
			"x": np.array([1.0, 2.0]),
			"p": np.array([[1.0, 0.0], [0.0, 3.0]]),
		}
		result = (x @ p).evaluate(context)
		np.testing.assert_allclose(result, np.array([1.0, 6.0]))

	def test_expression_variable_and_parameter_propagation(self) -> None:
		x = Variable("x")
		y = Variable("y")
		p = Parameter("p")

		expr = x + y * p
		self.assertEqual(expr.variables, {"x", "y"})
		self.assertEqual(expr.parameters, {"p"})

	def test_unary_ops_evaluation_and_affinity(self) -> None:
		x = Variable("x")

		self.assertEqual((-x).evaluate({"x": 4}), -4)
		self.assertEqual(x.abs().evaluate({"x": -7}), 7)
		self.assertTrue(np.isclose(x.exp().evaluate({"x": 1.0}), np.e))
		self.assertTrue(np.isclose(x.log().evaluate({"x": np.e}), 1.0))

		self.assertTrue((-x).is_affine())
		self.assertFalse(x.abs().is_affine())
		self.assertFalse(x.exp().is_affine())

	def test_unary_ops_array_inputs(self) -> None:
		x = Variable("x")
		arr = np.array([0.0, 1.0, 2.0])

		np.testing.assert_allclose(x.exp().evaluate({"x": arr}), np.exp(arr))
		np.testing.assert_allclose(x.log().evaluate({"x": np.exp(arr)}), arr)

	def test_affine_classification_rules(self) -> None:
		x = Variable("x")
		y = Variable("y")
		p = Parameter("p")

		self.assertTrue((x + p).is_affine())
		self.assertTrue((x - 3).is_affine())
		self.assertTrue((x * 4).is_affine())
		self.assertTrue((x * p).is_affine())
		self.assertFalse((x * y).is_affine())
		self.assertTrue((x / 2).is_affine())
		self.assertFalse((x / y).is_affine())
		self.assertTrue((x**1).is_affine())
		self.assertTrue((x**0).is_affine())
		self.assertFalse((x**2).is_affine())
		self.assertFalse((x**p).is_affine())

	def test_classify_affine_and_nonlinear(self) -> None:
		x = Variable("x")
		self.assertEqual((x + 1).classify(), "affine")
		self.assertEqual((x * x).classify(), "nonlinear")

	def test_constraints_created_by_comparison_operators(self) -> None:
		x = Variable("x")
		p = Parameter("p")

		c1 = x <= p
		c2 = x >= 0
		c3 = x == 1

		self.assertIsInstance(c1, Constraint)
		self.assertEqual(c1.op, "<=")
		self.assertIs(c1.left_expr, x)
		self.assertIs(c1.right_expr, p)

		self.assertEqual(c2.op, ">=")
		self.assertIsInstance(c2.right_expr, Constant)
		self.assertEqual(c2.right_expr.value, 0)

		self.assertEqual(c3.op, "==")
		self.assertIsInstance(c3.right_expr, Constant)
		self.assertEqual(c3.right_expr.value, 1)

	def test_expr_operator_builders_for_mul_matmul_div_pow_and_relations(self) -> None:
		x = Variable("x")
		p = Parameter("p")

		mul_expr = Expr.__mul__(x, 4)
		self.assertIsInstance(mul_expr, BinaryOp)
		self.assertEqual(mul_expr.op, "mul")

		matmul_expr = Expr.__matmul__(x, p)
		self.assertIsInstance(matmul_expr, BinaryOp)
		self.assertEqual(matmul_expr.op, "matmul")

		div_expr = Expr.__truediv__(x, 2)
		self.assertIsInstance(div_expr, BinaryOp)
		self.assertEqual(div_expr.op, "div")

		pow_expr = Expr.__pow__(x, 3)
		self.assertIsInstance(pow_expr, BinaryOp)
		self.assertEqual(pow_expr.op, "pow")

		leq_constraint = Expr.__le__(x, p)
		geq_constraint = Expr.__ge__(x, 0)
		self.assertIsInstance(leq_constraint, Constraint)
		self.assertEqual(leq_constraint.op, "<=")
		self.assertIsInstance(geq_constraint, Constraint)
		self.assertEqual(geq_constraint.op, ">=")

	def test_expr_base_is_affine_for_mul_matmul_div_pow(self) -> None:
		x = Variable("x")
		y = Variable("y")
		p = Parameter("p")

		self.assertTrue(Expr.is_affine(x * p))
		self.assertFalse(Expr.is_affine(x * y))
		self.assertTrue(Expr.is_affine(x @ p))
		self.assertFalse(Expr.is_affine(x @ y))
		self.assertTrue(Expr.is_affine(x / 2))
		self.assertFalse(Expr.is_affine(x / y))
		self.assertTrue(Expr.is_affine(x**1))
		self.assertTrue(Expr.is_affine(x**0))
		self.assertFalse(Expr.is_affine(x**2))

	def test_binary_op_unknown_operator_raises(self) -> None:
		x = Variable("x")
		bad = BinaryOp("unknown", x, Constant(1))
		with self.assertRaisesRegex(ValueError, "Unsupported binary operator"):
			bad.evaluate({"x": 1})

	def test_unary_op_unknown_operator_raises(self) -> None:
		x = Variable("x")
		bad = UnaryOp("unknown", x)
		with self.assertRaisesRegex(ValueError, "Unsupported unary operator"):
			bad.evaluate({"x": 1})

	def test_evaluate_missing_variable_raises(self) -> None:
		x = Variable("x")
		with self.assertRaises(KeyError):
			(x + 1).evaluate({})

	def test_evaluate_missing_parameter_raises(self) -> None:
		p = Parameter("p")
		with self.assertRaises(KeyError):
			(p + 1).evaluate({})

	def test_evaluate_complex_nested_expression(self) -> None:
		x = Variable("x")
		y = Variable("y")
		p = Parameter("p")
		
		expr = (x + y) * p - 2
		result = expr.evaluate({"x": 3, "y": 4, "p": 5})
		self.assertEqual(result, 33)  # (3 + 4) * 5 - 2 = 33

	def test_evaluate_with_array_variables(self) -> None:
		x = Variable("x", size=3)
		context = {"x": np.array([1.0, 2.0, 3.0])}
		
		self.assertEqual(x[0].evaluate(context), 1.0)
		self.assertEqual(x[1].evaluate(context), 2.0)
		self.assertEqual(x[2].evaluate(context), 3.0)

	def test_evaluate_with_multidimensional_parameter(self) -> None:
		p = Parameter("p", size=(2, 2))
		context = {
			"p[0,0]": 1.0,
			"p[0,1]": 2.0,
			"p[1,0]": 3.0,
			"p[1,1]": 4.0,
		}
		
		self.assertEqual(p[0, 0].evaluate(context), 1.0)
		self.assertEqual(p[1, 1].evaluate(context), 4.0)

	def test_evaluate_constant_ignores_context(self) -> None:
		expr = Constant(42)
		self.assertEqual(expr.evaluate({}), 42)
		self.assertEqual(expr.evaluate({"x": 100}), 42)

	def test_evaluate_unary_negation(self) -> None:
		x = Variable("x")
		self.assertEqual((-x).evaluate({"x": 5}), -5)
		self.assertEqual((-x).evaluate({"x": -3}), 3)

	def test_evaluate_unary_abs(self) -> None:
		x = Variable("x")
		self.assertEqual(x.abs().evaluate({"x": -10}), 10)
		self.assertEqual(x.abs().evaluate({"x": 7}), 7)

	def test_evaluate_binary_power(self) -> None:
		x = Variable("x")
		self.assertEqual((x**2).evaluate({"x": 3}), 9)
		self.assertEqual((x**0).evaluate({"x": 5}), 1)
		self.assertTrue(np.isclose((x**0.5).evaluate({"x": 4}), 2.0))

	def test_evaluate_division_by_zero(self) -> None:
		x = Variable("x")
		with self.assertRaises(ZeroDivisionError):
			(x / x).evaluate({"x": 0})

	def test_evaluate_with_mixed_constants_and_variables(self) -> None:
		x = Variable("x")
		expr = Constant(10) + x * Constant(2)
		self.assertEqual(expr.evaluate({"x": 5}), 20)

	def test_evaluate_chain_of_operations(self) -> None:
		x = Variable("x")
		expr = ((x + 1) * 2 - 3) / 5
		self.assertEqual(expr.evaluate({"x": 4}), 1.4)  # ((4 + 1) * 2 - 3) / 5 = 7/5 = 1.4, but testing actual computation

	def test_evaluate_with_exponential_and_log(self) -> None:
		x = Variable("x")
		expr = x.exp().log()
		self.assertTrue(np.isclose(expr.evaluate({"x": 3.5}), 3.5))

	def test_is_affine_constants(self) -> None:
		expr = Constant(5)
		self.assertTrue(expr.is_affine())

	def test_is_affine_variables_and_parameters(self) -> None:
		x = Variable("x")
		p = Parameter("p")
		self.assertTrue(x.is_affine())
		self.assertTrue(p.is_affine())

	def test_is_affine_linear_operations(self) -> None:
		x = Variable("x")
		y = Variable("y")
		p = Parameter("p")

		self.assertTrue((x + y).is_affine())
		self.assertTrue((x - y).is_affine())
		self.assertTrue((x + p).is_affine())
		self.assertTrue((p - x).is_affine())
		self.assertTrue((x * p).is_affine())
		self.assertTrue((p * x).is_affine())
		self.assertTrue((x * 3).is_affine())
		self.assertTrue((5 * y).is_affine())
		self.assertTrue((x / 2).is_affine())

	def test_is_affine_nonlinear_operations(self) -> None:
		x = Variable("x")
		y = Variable("y")
		p = Parameter("p")

		self.assertFalse((x * y).is_affine())
		self.assertFalse((x / y).is_affine())
		self.assertFalse((x**2).is_affine())
		self.assertFalse((x**p).is_affine())
		self.assertFalse((x**y).is_affine())
		self.assertFalse(x.abs().is_affine())
		self.assertFalse(x.exp().is_affine())
		self.assertFalse(x.log().is_affine())

	def test_is_affine_unary_negation(self) -> None:
		x = Variable("x")
		self.assertTrue((-x).is_affine())

	def test_is_affine_complex_expressions(self) -> None:
		x = Variable("x")
		y = Variable("y")
		p = Parameter("p")

		self.assertTrue(((x + y) * p).is_affine())
		self.assertFalse(((x + y) * (x - y)).is_affine())
		self.assertTrue((2 * x + 3 * y - p).is_affine())
		self.assertFalse((x * y + 2 * x).is_affine())

	def test_callable_root_node_via_operator_coercion(self) -> None:
		x = Variable("x")

		def bias(context):
			return context["bias"]

		expr = x + bias
		self.assertIsInstance(expr.right, CallableExpr)
		self.assertEqual(expr.evaluate({"x": 2, "bias": 3}), 5)

if __name__ == "__main__":
	unittest.main()
