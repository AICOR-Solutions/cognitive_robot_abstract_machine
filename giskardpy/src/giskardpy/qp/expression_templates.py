"""
Expressions built once over placeholder variables and instantiated for the variables of
each controller, so the Jacobian of an expression that recurs in every controller set-up
is differentiated once.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from uuid import UUID

from krrood.symbolic_math.symbolic_math import (
    CasadiLock,
    DifferentiationMode,
    FloatVariable,
    Matrix,
    Scalar,
    Vector,
)

# %% templates


@dataclass(kw_only=True, eq=False)
class ExpressionTemplate:
    """
    An expression over :attr:`placeholders`, whose instances replace the placeholders by
    other variables.

    Its Jacobians are differentiated in forward mode, see
    :attr:`~krrood.symbolic_math.symbolic_math.DifferentiationMode.FORWARD`, so the
    Jacobian of an instance is bit for bit the one of the expression built directly.
    """

    expression: Scalar
    """
    The expression, over :attr:`placeholders` and variables that every instance shares.
    """

    placeholders: list[FloatVariable]
    """
    The variables an instance replaces, in the order of its arguments.
    """

    _jacobians: dict[tuple[UUID, ...], Matrix] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    The Jacobian of :attr:`expression` with respect to each list of variables asked for
    so far, by the ids of the variables.
    """

    _latest_instance: ExpressionTemplateInstance | None = field(
        default=None, init=False, repr=False
    )
    """
    The instance :meth:`instantiate` returned last.
    """

    def instantiate(
        self, *, arguments: list[FloatVariable]
    ) -> ExpressionTemplateInstance:
        """
        :param arguments: The variables that replace :attr:`placeholders`, in order.
        :return: The expression with `arguments` in place of the placeholders; the latest
            instance again if it has the very same arguments.
        """
        latest = self._latest_instance
        if latest is not None and latest.has_arguments(arguments=arguments):
            return latest
        self._latest_instance = ExpressionTemplateInstance(
            template=self, arguments=arguments
        )
        return self._latest_instance

    def jacobian(self, *, variables: list[FloatVariable]) -> Matrix:
        """
        :param variables: The variables the expression is differentiated by, none of
            them a placeholder.
        :return: The Jacobian of :attr:`expression` with respect to `variables`,
            differentiated once per list of variables.
        """
        key = tuple(variable.id for variable in variables)
        with CasadiLock():
            if key not in self._jacobians:
                self._jacobians[key] = Vector([self.expression]).jacobian(
                    variables=variables, mode=DifferentiationMode.FORWARD
                )
            return self._jacobians[key]


# %% instances


@dataclass(kw_only=True, eq=False)
class ExpressionTemplateInstance:
    """
    The expression of a :class:`ExpressionTemplate` with :attr:`arguments` in place of
    its placeholders.
    """

    template: ExpressionTemplate
    """
    The template this is an instance of.
    """

    arguments: list[FloatVariable]
    """
    The variables in place of the placeholders of :attr:`template`, in order.
    """

    expression: Scalar = field(init=False)
    """
    The expression of :attr:`template` with :attr:`arguments` in place of its
    placeholders.
    """

    _jacobians: dict[tuple[UUID, ...], Matrix] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    The Jacobian of :attr:`expression` with respect to each list of variables asked for
    so far, by the ids of the variables.
    """

    def __post_init__(self) -> None:
        """
        Builds :attr:`expression` from the expression of :attr:`template`.
        """
        with CasadiLock():
            self.expression = self.template.expression.substitute(
                old_variables=self.template.placeholders,
                new_variables=self.arguments,
            )

    def has_arguments(self, *, arguments: list[FloatVariable]) -> bool:
        """
        :param arguments: Variables in place of the placeholders of :attr:`template`.
        :return: Whether they are the very variables of :attr:`arguments`, in order.
        """
        return len(arguments) == len(self.arguments) and all(
            argument is own for argument, own in zip(arguments, self.arguments)
        )

    def jacobian(self, *, variables: list[FloatVariable]) -> Matrix:
        """
        :param variables: The variables :attr:`expression` is differentiated by, none
            of them an argument.
        :return: The Jacobian of :attr:`expression` with respect to `variables`, the one
            of :attr:`template` with :attr:`arguments` in place of its placeholders.
        """
        key = tuple(variable.id for variable in variables)
        with CasadiLock():
            if key not in self._jacobians:
                self._jacobians[key] = self.template.jacobian(
                    variables=variables
                ).substitute(
                    old_variables=self.template.placeholders,
                    new_variables=self.arguments,
                )
            return self._jacobians[key]
