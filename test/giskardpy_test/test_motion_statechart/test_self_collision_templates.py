"""
Self collision avoidance builds and differentiates the expression of each kinematic
chain between two collision groups once per process, and its controllers are bit for bit
the controllers it built before it kept them.
"""

from __future__ import annotations

import time
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import timedelta

import numpy as np
import pytest

import krrood.symbolic_math.symbolic_math as sm
from cramph.context import StatechartContext
from cramph.executor import StatechartExecutor
from cramph.statechart import Statechart
from giskardpy.motion_control import MotionControl
from giskardpy.motion_statechart.context import MotionControlContext
from giskardpy.motion_statechart.graph_node import EndMotion
from giskardpy.motion_statechart.monitors.monitors import LocalMinimumReached
from giskardpy.motion_statechart.tasks.collision_avoidance import (
    ExternalCollisionAvoidance,
    SelfCollisionAvoidance,
    _SelfCollisionAvoidanceTask,
)
from giskardpy.motion_statechart.tasks.self_collision_templates import (
    ForwardKinematicsSignature,
)
from giskardpy.qp.constraint import GiskardConstraint
from giskardpy.qp.constraint_collection import ConstraintCollection
from giskardpy.qp.enforcement_strategy import IntegralStrategy
from giskardpy.qp.expression_templates import ExpressionTemplate
from giskardpy.qp.qp_controller import QPController
from giskardpy.qp.qp_controller_config import QPControllerConfig
from krrood.symbolic_math.symbolic_math import VariableParameters
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.collision_checking.collision_matrix import (
    MaxAvoidedCollisionsOverride,
)
from semantic_digital_twin.collision_checking.collision_rules import (
    AllowCollisionBetweenGroups,
    AvoidCollisionBetweenGroups,
)
from semantic_digital_twin.collision_checking.collision_variable_managers import (
    AvoidedSelfContact,
    SelfCollisionVariableManager,
)
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.world_entity import (
    KinematicStructureEntity,
)

# %% set-ups


@dataclass(kw_only=True, frozen=True)
class ContactKey:
    """
    Names an avoided self contact independently of the collision groups of one set-up.
    """

    root_of_group_a: KinematicStructureEntity
    """
    The root of the group the first closest point is on.
    """

    root_of_group_b: KinematicStructureEntity
    """
    The root of the group the second closest point is on.
    """

    rank: int
    """
    The rank of the contact by distance, 0 for the closest.
    """

    @classmethod
    def from_contact(cls, *, contact: AvoidedSelfContact) -> ContactKey:
        """
        :return: The key naming `contact`.
        """
        return cls(
            root_of_group_a=contact.combination.group_a.root,
            root_of_group_b=contact.combination.group_b.root,
            rank=contact.rank,
        )


@dataclass(kw_only=True)
class SelfCollisionSetUp:
    """
    A controller set-up that avoids the self and external collisions of a robot.
    """

    executor: StatechartExecutor
    """
    The executor that compiled the set-up.
    """

    motion_control: MotionControl
    """
    The extension of :attr:`executor` that built the controller.
    """

    task: _SelfCollisionAvoidanceTask
    """
    The task avoiding the self collisions.
    """

    seconds: float
    """
    How long compiling the set-up took.
    """

    @property
    def world(self) -> World:
        """
        :return: The world the set-up was compiled in.
        """
        return self.executor.context.world

    @property
    def manager(self) -> SelfCollisionVariableManager:
        """
        :return: The self collision variable manager of the set-up.
        """
        return self.executor.context.require_extension(
            extension_type=MotionControlContext
        ).self_collision_manager

    @property
    def templates(self) -> list[ExpressionTemplate]:
        """
        :return: The template of each self collision constraint, in order.
        """
        return [
            constraint.expression_template_instance.template
            for constraint in self.task.constraint_collection.inequality_constraints
        ]

    @property
    def templates_by_contact(self) -> dict[ContactKey, ExpressionTemplate]:
        """
        :return: The template of the constraint of each avoided contact.
        """
        return {
            ContactKey.from_contact(contact=contact): template
            for contact, template in zip(self.task.avoided_contacts, self.templates)
        }

    def signature_of_contact(
        self, *, contact: AvoidedSelfContact
    ) -> ForwardKinematicsSignature:
        """
        :return: The signature of the forward kinematics the template of `contact` is
            kept by.
        """
        return ForwardKinematicsSignature.from_world(
            world=self.world,
            root=contact.combination.group_b.root,
            tip=contact.combination.group_a.root,
        )

    def directly_built_expression(self, *, contact: AvoidedSelfContact) -> sm.Scalar:
        """
        :return: The expression constrained for `contact`, built as self collision
            avoidance built it before it kept templates.
        """
        manager = self.manager
        group_b_T_group_a = self.world.compose_forward_kinematics_expression(
            root=contact.combination.group_b.root, tip=contact.combination.group_a.root
        )
        group_b_P_point_on_a = (
            group_b_T_group_a @ manager.get_group_a_P_point_on_a_symbol(contact=contact)
        )
        group_b_V_point_on_b_to_point_on_a = (
            group_b_P_point_on_a
            - manager.get_group_b_P_point_on_b_symbol(contact=contact)
        )
        return (
            manager.get_group_b_V_contact_normal_symbol(contact=contact)
            @ group_b_V_point_on_b_to_point_on_a
        )

    def directly_built_constraints(
        self, *, constraints: list[GiskardConstraint]
    ) -> list[GiskardConstraint]:
        """
        :return: `constraints` with each self collision constraint of this set-up built
            directly, as self collision avoidance built it before it kept templates.
        """
        directly_built = {
            id(constraint): self.directly_built_expression(contact=contact)
            for constraint, contact in zip(
                self.task.constraint_collection.inequality_constraints,
                self.task.avoided_contacts,
            )
        }
        return [
            (
                replace(
                    constraint,
                    expression=directly_built[id(constraint)],
                    expression_template_instance=None,
                )
                if id(constraint) in directly_built
                else constraint
            )
            for constraint in constraints
        ]

    def directly_built_controller(self) -> QPController:
        """
        :return: The controller of this set-up with its self collision constraints
            built directly, see :meth:`directly_built_constraints`.
        """
        controller = self.motion_control.qp_controller
        collection = ConstraintCollection()
        for constraint in self.directly_built_constraints(
            constraints=controller.constraint_collection._constraints
        ):
            collection.add_constraint(constraint=constraint)
        return QPController(
            config=controller.config,
            degrees_of_freedom=sorted(
                self.world.active_degrees_of_freedom,
                key=lambda degree_of_freedom: self.world.state._index[
                    degree_of_freedom.id
                ],
            ),
            constraint_collection=collection,
            world_state_symbols=controller.world_state_symbols,
            life_cycle_variables=controller.life_cycle_variables,
            float_variables=controller.float_variables,
        )

    def command(self, *, controller: QPController) -> np.ndarray:
        """
        :return: The command `controller` computes in the current state of this set-up.
        """
        return controller.compute_command(
            world_state=self.world.state._data,
            life_cycle_state=self.executor.statechart.life_cycle_state.data,
            float_variables=self.executor.context.float_variable_data.data,
        )


def _set_up(
    world: World, *, qp_controller_config: QPControllerConfig | None = None
) -> SelfCollisionSetUp:
    """
    :param world: The world of the robot.
    :param qp_controller_config: The configuration of the controller, the default if
        None.
    :return: A compiled set-up avoiding the self and external collisions of the robot.
    """
    robot = world.get_semantic_annotations_by_type(
        semantic_annotation_type=AbstractRobot
    )[0]
    motion_control = (
        MotionControl()
        if qp_controller_config is None
        else MotionControl(qp_controller_config=qp_controller_config)
    )
    executor = StatechartExecutor(
        context=StatechartContext(world=world), extensions=[motion_control]
    )
    statechart = Statechart(context=executor.context)
    self_collision_avoidance = SelfCollisionAvoidance(robot=robot)
    statechart.add_nodes(
        nodes=[
            ExternalCollisionAvoidance(robot=robot),
            self_collision_avoidance,
            local_minimum := LocalMinimumReached(),
        ]
    )
    statechart.add_node(node=EndMotion.when_true(node=local_minimum))
    start = time.perf_counter()
    executor.compile(statechart=statechart)
    seconds = time.perf_counter() - start
    return SelfCollisionSetUp(
        executor=executor,
        motion_control=motion_control,
        task=self_collision_avoidance.nodes[0],
        seconds=seconds,
    )


@pytest.fixture(params=["tracy_world_copy", "pr2_world_copy"])
def robot_world(request: pytest.FixtureRequest) -> World:
    """
    :return: The world of one of the robots whose self collisions are avoided.
    """
    return request.getfixturevalue(request.param)


def _evaluate_at_random_point(*, expression: sm.SymbolicMathType) -> np.ndarray:
    """
    :return: `expression` at a fixed random value of each of its variables.
    """
    variables = expression.free_variables()
    point = np.random.default_rng(5).normal(size=len(variables))
    return expression.compile(
        parameters=VariableParameters.from_lists(variables), sparse=False
    )(point)


# %% reuse


def test_second_set_up_reuses_the_templates_of_the_first(robot_world: World):
    first = _set_up(robot_world)
    second = _set_up(robot_world)

    assert len(second.templates) == len(first.templates) > 0
    assert all(
        reused is built for reused, built in zip(second.templates, first.templates)
    )
    assert second.seconds < first.seconds


def test_ranks_of_one_combination_share_a_template(pr2_world_copy: World):
    pr2_world_copy.collision_manager.max_avoided_bodies_rules.append(
        MaxAvoidedCollisionsOverride(
            value=2, bodies=set(pr2_world_copy.bodies_with_collision)
        )
    )

    set_up = _set_up(pr2_world_copy)

    closest, next_closest = set_up.task.avoided_contacts[:2]
    assert next_closest.combination == closest.combination
    assert set_up.templates[1] is set_up.templates[0]


# %% what a template depends on


def test_a_copied_world_builds_its_own_templates(tracy_world_copy: World):
    first = _set_up(tracy_world_copy)

    second = _set_up(deepcopy(tracy_world_copy))

    assert {id(template) for template in first.templates}.isdisjoint(
        id(template) for template in second.templates
    )


def test_a_replaced_connection_origin_rebuilds_the_templates_through_it(
    pr2_world_copy: World,
):
    first = _set_up(pr2_world_copy)
    signatures = {
        ContactKey.from_contact(contact=contact): first.signature_of_contact(
            contact=contact
        )
        for contact in first.task.avoided_contacts
    }
    connection = next(
        connection
        for connection in pr2_world_copy.connections
        if isinstance(connection, FixedConnection)
        and any(
            connection.parent_T_connection_expression in signature.transforms
            for signature in signatures.values()
        )
    )
    replaced_origin = connection.parent_T_connection_expression

    with pr2_world_copy.modify_world():
        connection.update_parent_T_connection(
            parent_T_connection=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=0.01, reference_frame=connection.parent
            )
        )
    second = _set_up(pr2_world_copy)

    first_templates = first.templates_by_contact
    second_templates = second.templates_by_contact
    through_connection = {
        key
        for key, signature in signatures.items()
        if any(
            transform is replaced_origin
            for transform in (*signature.inverted_transforms, *signature.transforms)
        )
    }
    assert through_connection
    for key, template in second_templates.items():
        assert (template is first_templates.get(key)) == (
            key not in through_connection and key in first_templates
        )


def test_a_changed_collision_matrix_changes_the_constraints_but_keeps_the_templates(
    robot_world: World,
):
    first = _set_up(robot_world)
    allowed = first.task.avoided_contacts[0].combination
    with robot_world.modify_world():
        robot_world.collision_manager.add_ignore_collision_rule(
            rule=AllowCollisionBetweenGroups(
                body_group_a=list(allowed.group_a.bodies),
                body_group_b=list(allowed.group_b.bodies),
            )
        )
    robot_world.collision_manager.update_collision_matrix()

    second = _set_up(robot_world)

    first_templates = first.templates_by_contact
    second_templates = second.templates_by_contact
    assert ContactKey.from_contact(contact=first.task.avoided_contacts[0]) not in (
        second_templates
    )
    assert second_templates.keys() < first_templates.keys()
    assert all(
        template is first_templates[key] for key, template in second_templates.items()
    )


def test_a_changed_buffer_zone_reaches_the_constraint_of_a_kept_template(
    robot_world: World,
):
    first = _set_up(robot_world)
    contact = first.task.avoided_contacts[0]
    buffer_zone_distance = 5.0
    with robot_world.modify_world():
        robot_world.collision_manager.add_default_rule(
            rule=AvoidCollisionBetweenGroups(
                buffer_zone_distance=buffer_zone_distance,
                violated_distance=0.0,
                body_group_a=list(contact.combination.group_a.bodies),
                body_group_b=list(contact.combination.group_b.bodies),
            )
        )

    second = _set_up(robot_world)
    robot_world.collision_manager.compute_collisions()

    index = [
        ContactKey.from_contact(contact=avoided)
        for avoided in second.task.avoided_contacts
    ].index(ContactKey.from_contact(contact=contact))
    second_contact = second.task.avoided_contacts[index]
    assert second.templates[index] is first.templates[0]
    assert second.manager.get_buffer_distance_symbol(contact=second_contact).evaluate()[
        0
    ] == pytest.approx(buffer_zone_distance)


# %% the controllers are those built before templates were kept


def test_template_instances_are_the_directly_built_expressions(robot_world: World):
    _set_up(robot_world)
    set_up = _set_up(robot_world)

    for constraint, contact in zip(
        set_up.task.constraint_collection.inequality_constraints,
        set_up.task.avoided_contacts,
    ):
        direct = set_up.directly_built_expression(contact=contact)
        both = sm.Vector([constraint.expression, direct])
        values = _evaluate_at_random_point(expression=both)
        assert values[0] == values[1]


def test_constraint_matrix_is_the_one_of_the_directly_built_expressions(
    robot_world: World,
):
    _set_up(robot_world)
    set_up = _set_up(robot_world)
    controller = set_up.motion_control.qp_controller
    constraints = controller.constraint_collection.get_inequality_constraint_blocks()[
        IntegralStrategy
    ]
    direct_constraints = set_up.directly_built_constraints(constraints=constraints)

    matrices = [
        IntegralStrategy(
            degrees_of_freedom=controller.active_degrees_of_freedom,
            qp_controller_config=controller.config,
            constraints=constraints_of_strategy,
        ).create_matrix()
        for constraints_of_strategy in (constraints, direct_constraints)
    ]

    values = _evaluate_at_random_point(expression=sm.vstack(matrices))
    rows = len(constraints)
    assert np.array_equal(values[:rows], values[rows:])


@pytest.mark.parametrize(
    "qp_controller_config",
    [
        QPControllerConfig.create_with_simulation_defaults(),
        QPControllerConfig(target_frequency=50, braking_time=timedelta(seconds=0.2)),
    ],
    ids=["default", "other_time_step_and_horizon"],
)
def test_commands_are_those_of_the_directly_built_controller(
    robot_world: World, qp_controller_config: QPControllerConfig
):
    _set_up(robot_world)
    set_up = _set_up(robot_world, qp_controller_config=qp_controller_config)
    for _ in range(3):
        set_up.executor.tick()
    robot_world.collision_manager.compute_collisions()

    command = set_up.command(controller=set_up.motion_control.qp_controller)
    direct_command = set_up.command(controller=set_up.directly_built_controller())

    assert np.array_equal(command, direct_command)
