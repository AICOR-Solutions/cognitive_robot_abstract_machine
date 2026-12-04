"""
The templates of the expressions self collision avoidance constrains, kept across
controller set-ups so that each is built and differentiated once per kinematic chain.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass, field

from typing_extensions import Self

from giskardpy.qp.expression_templates import ExpressionTemplate
from krrood.symbolic_math.symbolic_math import FloatVariable
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
    Vector3Dimensional,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import (
    KinematicStructureEntity,
)

# %% forward kinematics signatures


@dataclass(kw_only=True, frozen=True, eq=False)
class ForwardKinematicsSignature:
    """
    The transforms the forward kinematics expression from :attr:`root` to :attr:`tip` is
    composed of, see
    :meth:`~semantic_digital_twin.world.World.compose_forward_kinematics_expression`.

    Two signatures are equal when they hold the very same transform objects, so the
    expressions composed of them are the same expression. A connection whose origin
    changes replaces one of its transforms, which makes a different signature.
    """

    root: KinematicStructureEntity
    """
    The entity the forward kinematics is relative to.
    """

    tip: KinematicStructureEntity
    """
    The entity whose pose the forward kinematics is.
    """

    inverted_transforms: tuple[HomogeneousTransformationMatrix3Dimensional, ...]
    """
    The origin expression factors of the connections from :attr:`root` up to the common
    ancestor, which the forward kinematics inverts.
    """

    transforms: tuple[HomogeneousTransformationMatrix3Dimensional, ...]
    """
    The origin expression factors of the connections from the common ancestor down to
    :attr:`tip`.
    """

    @classmethod
    def from_world(
        cls,
        *,
        world: World,
        root: KinematicStructureEntity,
        tip: KinematicStructureEntity,
    ) -> Self:
        """
        :param world: The world `root` and `tip` are in.
        :param root: The entity the forward kinematics is relative to.
        :param tip: The entity whose pose the forward kinematics is.
        :return: The signature of the forward kinematics from `root` to `tip` as `world`
            is now.
        """
        root_chain, tip_chain = world.compute_split_chain_of_connections(
            root=root, tip=tip
        )
        return cls(
            root=root,
            tip=tip,
            inverted_transforms=tuple(
                factor
                for connection in root_chain
                for factor in connection.origin_expression_factors
            ),
            transforms=tuple(
                factor
                for connection in tip_chain
                for factor in connection.origin_expression_factors
            ),
        )

    @property
    def _identities(self) -> tuple[int, ...]:
        """
        :return: The identities of everything the signature holds, with the number of
            inverted transforms telling the two chains apart.
        """
        return (
            id(self.root),
            id(self.tip),
            len(self.inverted_transforms),
            *(id(transform) for transform in self.inverted_transforms),
            *(id(transform) for transform in self.transforms),
        )

    def __hash__(self) -> int:
        """
        :return: The hash of what the signature holds, by identity.
        """
        return hash(self._identities)

    def __eq__(self, other: object) -> bool:
        """
        :return: Whether `other` is a signature holding the very same objects.
        """
        return (
            isinstance(other, ForwardKinematicsSignature)
            and self._identities == other._identities
        )


# %% templates of self collision constraints


@dataclass(kw_only=True, eq=False)
class SelfCollisionConstraintTemplates:
    """
    The templates of the expression a self collision avoidance task constrains for a
    contact between two collision groups, by the forward kinematics signature between
    the groups, see :meth:`get_template`.

    Beyond :attr:`capacity`, the least recently used template is dropped.
    """

    capacity: int = 4096
    """
    The most templates kept at once.
    """

    _templates: OrderedDict[ForwardKinematicsSignature, ExpressionTemplate] = field(
        default_factory=OrderedDict, init=False, repr=False
    )
    """
    The templates, least recently used first.
    """

    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )
    """
    Guards :attr:`_templates`; never held while a template is built.
    """

    def __len__(self) -> int:
        """
        :return: The number of templates kept.
        """
        return len(self._templates)

    def get_template(
        self,
        *,
        world: World,
        root_of_group_a: KinematicStructureEntity,
        root_of_group_b: KinematicStructureEntity,
    ) -> ExpressionTemplate:
        """
        :param world: The world both groups are in.
        :param root_of_group_a: The root of the group the first closest point is on.
        :param root_of_group_b: The root of the group the second closest point is on,
            which the expression is relative to.
        :return: The template of
            `group_b_V_contact_normal @ (group_b_T_group_a @ group_a_P_point_on_a -
            group_b_P_point_on_b)`, whose placeholders are the variables of
            :meth:`contact_variables`, built once per forward kinematics signature.
        """
        signature = ForwardKinematicsSignature.from_world(
            world=world, root=root_of_group_b, tip=root_of_group_a
        )
        with self._lock:
            template = self._templates.get(signature)
            if template is not None:
                self._templates.move_to_end(signature)
                return template
        template = self._create_template(
            group_b_T_group_a=world.compose_forward_kinematics_expression(
                root=root_of_group_b, tip=root_of_group_a
            )
        )
        with self._lock:
            self._templates[signature] = template
            while len(self._templates) > self.capacity:
                self._templates.popitem(last=False)
        return template

    @classmethod
    def _create_template(
        cls, *, group_b_T_group_a: HomogeneousTransformationMatrix3Dimensional
    ) -> ExpressionTemplate:
        """
        :param group_b_T_group_a: The forward kinematics between the roots of the groups.
        :return: The template :meth:`get_template` returns.
        """
        group_a_P_point_on_a = Point3Dimensional.create_with_variables(
            name="group_a_P_point_on_a"
        )
        group_b_P_point_on_b = Point3Dimensional.create_with_variables(
            name="group_b_P_point_on_b"
        )
        group_b_V_contact_normal = Vector3Dimensional.create_with_variables(
            name="group_b_V_contact_normal"
        )
        group_b_P_point_on_a = group_b_T_group_a @ group_a_P_point_on_a
        group_b_V_point_on_b_to_point_on_a = group_b_P_point_on_a - group_b_P_point_on_b
        return ExpressionTemplate(
            expression=group_b_V_contact_normal @ group_b_V_point_on_b_to_point_on_a,
            placeholders=cls.contact_variables(
                group_a_P_point_on_a=group_a_P_point_on_a,
                group_b_P_point_on_b=group_b_P_point_on_b,
                group_b_V_contact_normal=group_b_V_contact_normal,
            ),
        )

    @staticmethod
    def contact_variables(
        *,
        group_a_P_point_on_a: Point3Dimensional,
        group_b_P_point_on_b: Point3Dimensional,
        group_b_V_contact_normal: Vector3Dimensional,
    ) -> list[FloatVariable]:
        """
        :param group_a_P_point_on_a: The closest point on the first group, relative to
            its root, made of variables.
        :param group_b_P_point_on_b: The closest point on the second group, relative to
            its root, made of variables.
        :param group_b_V_contact_normal: The contact normal, relative to the root of the
            second group, made of variables.
        :return: Their variables, in the order of the placeholders of a template.
        """
        return [
            *group_a_P_point_on_a.free_variables(),
            *group_b_P_point_on_b.free_variables(),
            *group_b_V_contact_normal.free_variables(),
        ]
