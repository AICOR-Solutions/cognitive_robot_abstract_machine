"""
The Franka Mobile FR3 Duo's fingertips touching what a part rests on: while a hand comes
down onto a part lower than its fingertips' clearance and closes on it, and while it
sets the part down and lets go of it, the fingertips may touch the table under it, and
nothing else; every other motion keeps them clear of the table.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field

import numpy as np
import pytest

from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from coraplex.robot_plans.actions.core.placing import PlaceAction
from coraplex.robot_plans.plan_transformations import LetOnlyTheObjectTouchTheGripper
from cramph.composites import Sequence
from cramph.data_types import LifeCycleValue
from cramph.executor import StatechartExecutor, TickingExecutorExtension
from giskardpy.motion_statechart.tasks.collision_avoidance import (
    UpdateTemporaryCollisionRules,
)
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Pose3Dimensional,
)
from semantic_digital_twin.collision_checking.collision_rules import (
    AllowCollisionBetweenFingertipsAndSupport,
)
from semantic_digital_twin.datastructures.definitions import StaticJointState
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.robots.franka_mobile_fr3_duo import (
    FrankaMobileFR3Duo,
    FrankaMobileFR3DuoArmBody,
    FrankaMobileFR3DuoLeftArm,
)
from semantic_digital_twin.robots.robot_part_mixins import HasFingers
from semantic_digital_twin.semantic_annotations.semantic_annotations import Statue
from semantic_digital_twin.specifications.connections import (
    Connection6DoFSpecification,
)
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.geometry import Box, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

from ...plan_running import robot_extensions, run_plan
from ...semantic_digital_twin_test.test_robots.test_franka_mobile_fr3_duo import (  # noqa: F401
    TABLE_FRONT_EDGE,
    TABLE_HEIGHT,
    robot,
    spawned_world,
)

# %% a nut on a table


@dataclass(kw_only=True)
class NutOnATable:
    """
    The robot, its arms parked, in front of a table on which a nut lies beside a block.
    """

    robot: FrankaMobileFR3Duo
    """
    The robot.
    """

    table: Body
    """
    The table the nut lies on.
    """

    nut: Statue
    """
    The nut, a flat part lower than the fingertips' clearance from the table.
    """

    block: Body
    """
    A block standing beside the nut, close enough for the fingertips to reach.
    """

    nut_size: tuple[float, float, float] = (0.015, 0.015, 0.0065)
    """
    The nut's extent along x, y and z, in metres.
    """

    def grasp_from_above(self) -> GraspCandidate:
        """
        :return: The grasp coming down onto the top of the nut.
        """
        return GraspCandidate(
            graspable=self.nut,
            grasp_pose=Pose3Dimensional.from_xyz_rpy(
                z=self.nut_size[2], pitch=np.pi / 2, reference_frame=self.nut.root
            ),
        )


@pytest.fixture
def nut_on_a_table(robot: FrankaMobileFR3Duo) -> NutOnATable:  # noqa: F811
    world = robot._world
    table = BodySpecification.box(
        name="table",
        scale=Scale(x=0.6, y=1.2, z=TABLE_HEIGHT),
        origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            z=TABLE_HEIGHT / 2
        ),
    ).spawn(
        world=world,
        parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=TABLE_FRONT_EDGE + 0.3, y=0, z=0
        ),
    )
    size = NutOnATable.nut_size
    nut = BodySpecification.box(
        name="nut",
        scale=Scale(x=size[0], y=size[1], z=size[2]),
        origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(z=size[2] / 2),
        connection_specification=Connection6DoFSpecification(),
    ).spawn(
        world=world,
        parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=0.82, y=0.15, z=TABLE_HEIGHT
        ),
    )
    block = BodySpecification.box(
        name="block",
        scale=Scale(x=0.03, y=0.03, z=0.03),
        origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(z=0.015),
    ).spawn(
        world=world,
        parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=0.82, y=0.28, z=TABLE_HEIGHT
        ),
    )
    with world.modify_world():
        graspable = Statue(root=nut)
        world.add_semantic_annotation(semantic_annotation=graspable)
    for arm in robot.all_arms:
        arm.get_joint_state_by_type(state_type=StaticJointState.PARK).apply_to(
            world=world
        )
    return NutOnATable(robot=robot, table=table, nut=graspable, block=block)


# %% recording what collision avoidance checks the fingertips against


@dataclass
class FingertipChecks(TickingExecutorExtension):
    """
    Records, at the start of every tick, which bodies collision avoidance checks the
    fingertips of a hand against and whether an allowance for them is running.
    """

    hand: HasFingers
    """
    The hand whose fingertips are watched.
    """

    table: Body
    """
    The table the part lies on.
    """

    block: Body
    """
    The block beside the part.
    """

    ticks_table_unchecked: list[int] = field(default_factory=list)
    """
    The ticks at whose start a fingertip was not checked against the table.
    """

    ticks_block_unchecked: list[int] = field(default_factory=list)
    """
    The ticks at whose start a fingertip was not checked against the block.
    """

    ticks_table_unchecked_without_allowance: list[int] = field(default_factory=list)
    """
    The ticks at whose start a fingertip was not checked against the table while no
    fingertip allowance ran.
    """

    def before_tick(self, executor: StatechartExecutor) -> None:
        checks = executor.context.world.collision_manager.collision_matrix
        checked_pairs = {frozenset(check.bodies()) for check in checks.collision_checks}
        fingertips = self.hand.fingertips_with_collision
        allowance_running = any(
            node.life_cycle_state is LifeCycleValue.RUNNING
            for node in executor.statechart.nodes
            if isinstance(node, UpdateTemporaryCollisionRules)
            and any(
                isinstance(rule, AllowCollisionBetweenFingertipsAndSupport)
                for rule in node.temporary_rules
            )
        )
        if not all(frozenset({tip, self.table}) in checked_pairs for tip in fingertips):
            self.ticks_table_unchecked.append(executor.tick_count)
            if not allowance_running:
                self.ticks_table_unchecked_without_allowance.append(executor.tick_count)
        if not all(frozenset({tip, self.block}) in checked_pairs for tip in fingertips):
            self.ticks_block_unchecked.append(executor.tick_count)


def pick_and_place(scene: NutOnATable) -> tuple[Sequence, FingertipChecks]:
    """
    :return: Picking the nut up with the left hand and setting it down 15 cm further
        right on the table, and the record of the left fingertips' checks.
    """
    [arm] = scene.robot._world.get_semantic_annotations_by_type(
        semantic_annotation_type=FrankaMobileFR3DuoLeftArm
    )
    plan = Sequence(
        nodes=[
            PickUpAction(grasp_candidate=scene.grasp_from_above(), arm=arm),
            PlaceAction(
                arm=arm,
                graspable=scene.nut,
                goal_pose=Pose3Dimensional.from_xyz_rpy(
                    x=0.82,
                    y=0.0,
                    z=TABLE_HEIGHT,
                    reference_frame=scene.robot._world.root,
                ),
            ),
        ]
    )
    checks = FingertipChecks(
        hand=arm.end_effector, table=scene.table, block=scene.block
    )
    return plan, checks


# %% the allowance


def test_a_franka_hand_s_fingertips_are_its_two_finger_links(
    robot: FrankaMobileFR3Duo,  # noqa: F811
):
    for arm in robot.all_arms:
        side = arm.end_effector.side
        assert {
            body.name.name for body in arm.end_effector.fingertips_with_collision
        } == {
            side.body_name(body=FrankaMobileFR3DuoArmBody.LEFT_FINGER),
            side.body_name(body=FrankaMobileFR3DuoArmBody.RIGHT_FINGER),
        }


def test_a_franka_hand_comes_down_onto_a_nut_until_its_fingertips_reach_the_table(
    nut_on_a_table: NutOnATable,
):
    scene = nut_on_a_table
    world = scene.robot._world
    [arm] = world.get_semantic_annotations_by_type(
        semantic_annotation_type=FrankaMobileFR3DuoLeftArm
    )
    grasp = scene.grasp_from_above()
    pick_up = PickUpAction(grasp_candidate=grasp, arm=arm)
    [clearance] = [
        parameter.default
        for parameter in inspect.signature(
            PickUpAction.fingertip_overreach
        ).parameters.values()
        if parameter.name == "clearance_above_the_support"
    ]

    poses = pick_up.grasp_pose_sequence(
        reference_T_grasp=grasp.grasp_pose,
        end_effector=arm.end_effector,
        grasp_candidate=grasp,
    )

    assert arm.end_effector.lowest_fingertip_height(
        world_T_tool=world.transform(
            spatial_object=poses.grasp, target_frame=world.root
        )
    ) == pytest.approx(TABLE_HEIGHT + clearance, abs=1e-6)


def test_a_franka_hand_picks_a_nut_off_a_table_and_sets_it_down_again(
    nut_on_a_table: NutOnATable,
):
    scene = nut_on_a_table
    plan, checks = pick_and_place(scene)

    run_plan(
        plan,
        robot_extensions(scene.robot),
        collision_avoidance=True,
        plan_adaptations=[LetOnlyTheObjectTouchTheGripper()],
        extensions=[checks],
    )

    world = scene.robot._world
    position = world.compute_forward_kinematics_np(root=world.root, tip=scene.nut.root)[
        :3, 3
    ]
    assert position == pytest.approx([0.82, 0.0, TABLE_HEIGHT], abs=0.005)
    assert checks.ticks_table_unchecked != []


def test_the_fingertips_touch_the_table_only_while_coming_down_closing_or_letting_go(
    nut_on_a_table: NutOnATable,
):
    scene = nut_on_a_table
    plan, checks = pick_and_place(scene)

    run_plan(
        plan,
        robot_extensions(scene.robot),
        collision_avoidance=True,
        plan_adaptations=[LetOnlyTheObjectTouchTheGripper()],
        extensions=[checks],
    )

    assert checks.ticks_table_unchecked_without_allowance == []


def test_the_fingertips_never_touch_a_body_beside_the_nut(
    nut_on_a_table: NutOnATable,
):
    scene = nut_on_a_table
    plan, checks = pick_and_place(scene)

    run_plan(
        plan,
        robot_extensions(scene.robot),
        collision_avoidance=True,
        plan_adaptations=[LetOnlyTheObjectTouchTheGripper()],
        extensions=[checks],
    )

    assert checks.ticks_block_unchecked == []


def test_a_franka_hand_s_fingertips_stay_clear_of_a_tote_the_nut_goes_into(
    nut_on_a_table: NutOnATable,
):
    """
    A tote's floor, walls and rail are shapes of one body, so the fingertips get no
    allowance for it: setting the nut down on its floor keeps them clear of the walls.
    """
    scene = nut_on_a_table
    world = scene.robot._world
    floor_and_walls = [
        Box(
            scale=Scale(x=size[0], y=size[1], z=size[2]),
            origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=centre[0], y=centre[1], z=centre[2]
            ),
        )
        for size, centre in [
            ((0.17, 0.25, 0.017), (0, 0, 0.0085)),
            ((0.018, 0.3, 0.13), (-0.09, 0, 0.065)),
            ((0.018, 0.3, 0.13), (0.09, 0, 0.065)),
        ]
    ]
    tote = Body(
        name=PrefixedName(name="tote"),
        collision=ShapeCollection(shapes=floor_and_walls),
        visual=ShapeCollection(shapes=floor_and_walls),
    )
    with world.modify_world():
        world.add_connection(
            connection=FixedConnection(
                parent=world.root,
                child=tote,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=0.82, y=-0.15, z=TABLE_HEIGHT, reference_frame=world.root
                ),
            )
        )
    [arm] = world.get_semantic_annotations_by_type(
        semantic_annotation_type=FrankaMobileFR3DuoLeftArm
    )
    rule = AllowCollisionBetweenFingertipsAndSupport(
        hand=arm.end_effector,
        supported_object=scene.nut,
        root_pose=Pose3Dimensional.from_xyz_rpy(z=0.017, reference_frame=tote),
    )

    rule.update(world=world)

    assert rule.allowed_collision_pairs == set()
