"""
An expression template is built and differentiated once, and its instances are bit for
bit the expressions and Jacobians built directly.
"""

from __future__ import annotations

import numpy as np

import krrood.symbolic_math.symbolic_math as sm
from giskardpy.qp.expression_templates import ExpressionTemplate
from krrood.symbolic_math.symbolic_math import FloatVariable, VariableParameters

# %% helpers


def _distance_change(
    *, joints: list[FloatVariable], point: list[FloatVariable]
) -> sm.Scalar:
    """
    :param joints: The variables the expression is differentiated by.
    :param point: The variables an instance replaces.
    :return: An expression that mixes both, with shared subexpressions.
    """
    first, second, third = joints
    x, y, z = point
    shared = sm.sin(first * second) * sm.cos(third)
    return (shared * x + sm.cos(shared + second) * y) / (1 + third**2) + shared * z


def _evaluate(
    *, expression: sm.SymbolicMathType, variables: list[FloatVariable]
) -> np.ndarray:
    """
    :return: `expression` at a fixed random point of `variables`.
    """
    point = np.random.default_rng(3).normal(size=len(variables))
    return expression.compile(
        parameters=VariableParameters.from_lists(variables), sparse=False
    )(point)


def _template(*, joints: list[FloatVariable]) -> ExpressionTemplate:
    placeholders = sm.create_float_variables(["px", "py", "pz"])
    return ExpressionTemplate(
        expression=_distance_change(joints=joints, point=placeholders),
        placeholders=placeholders,
    )


# %% instances


def test_instance_is_the_expression_built_with_its_arguments():
    joints = sm.create_float_variables(["q0", "q1", "q2"])
    arguments = sm.create_float_variables(["x", "y", "z"])

    instance = _template(joints=joints).instantiate(arguments=arguments)

    direct = _distance_change(joints=joints, point=arguments)
    variables = [*joints, *arguments]
    assert np.array_equal(
        _evaluate(expression=instance.expression, variables=variables),
        _evaluate(expression=direct, variables=variables),
    )


def test_instance_jacobian_is_the_forward_jacobian_of_the_expression_built_directly():
    joints = sm.create_float_variables(["q0", "q1", "q2"])
    arguments = sm.create_float_variables(["x", "y", "z"])

    jacobian = (
        _template(joints=joints)
        .instantiate(arguments=arguments)
        .jacobian(variables=joints)
    )

    direct = sm.Vector([_distance_change(joints=joints, point=arguments)]).jacobian(
        variables=joints, mode=sm.DifferentiationMode.FORWARD
    )
    variables = [*joints, *arguments]
    assert np.array_equal(
        _evaluate(expression=jacobian, variables=variables),
        _evaluate(expression=direct, variables=variables),
    )


def test_the_very_same_arguments_give_the_latest_instance_again():
    template = _template(joints=sm.create_float_variables(["q0", "q1", "q2"]))
    arguments = sm.create_float_variables(["x", "y", "z"])

    first = template.instantiate(arguments=arguments)
    second = template.instantiate(arguments=list(arguments))

    assert second is first


def test_other_arguments_give_a_new_instance():
    template = _template(joints=sm.create_float_variables(["q0", "q1", "q2"]))

    first = template.instantiate(arguments=sm.create_float_variables(["x", "y", "z"]))
    second = template.instantiate(arguments=sm.create_float_variables(["x", "y", "z"]))

    assert second is not first
    assert second.arguments != first.arguments


# %% jacobians


def test_template_is_differentiated_once_per_list_of_variables():
    joints = sm.create_float_variables(["q0", "q1", "q2"])
    template = _template(joints=joints)

    first = template.instantiate(arguments=sm.create_float_variables(["x", "y", "z"]))
    second = template.instantiate(arguments=sm.create_float_variables(["u", "v", "w"]))

    assert template.jacobian(variables=joints) is template.jacobian(
        variables=list(joints)
    )
    assert first.jacobian(variables=joints) is first.jacobian(variables=joints)
    assert first.jacobian(variables=joints) is not second.jacobian(variables=joints)


def test_other_differentiation_variables_give_a_fresh_jacobian():
    joints = sm.create_float_variables(["q0", "q1", "q2"])
    template = _template(joints=joints)
    instance = template.instantiate(
        arguments=sm.create_float_variables(["x", "y", "z"])
    )

    all_joints = instance.jacobian(variables=joints)
    two_joints = instance.jacobian(variables=joints[:2])

    assert all_joints.shape == (1, 3)
    assert two_joints.shape == (1, 2)
