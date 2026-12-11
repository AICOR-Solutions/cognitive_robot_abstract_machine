"""
Tracy taking a part off the table she is mounted on: where the grasp brings her closed
fingertips nearer that table than her collision rules keep them, but not into it, they
may touch it while the hand comes down onto the part and closes on it; a grasp that
keeps them farther away, a grasp reaching into the table and setting a part down keep
them clear of it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from coraplex.robot_plans.actions.core.pick_up import (
    GraspingAction,
    PickUpAction,
    ReachAction,
)
from coraplex.robot_plans.actions.core.placing import PlaceAction
from coraplex.robot_plans.plan_transformations import LetOnlyTheObjectTouchTheGripper
from giskardpy.motion_statechart.tasks.collision_avoidance import (
    UpdateTemporaryCollisionRules,
)
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Pose3Dimensional,
)
from semantic_digital_twin.collision_checking.collision_rules import (
    AllowCollisionBetweenGroups,
)
from semantic_digital_twin.datastructures.definitions import GripperState
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.robots.tracy import Tracy, TracyRightGripper
from semantic_digital_twin.semantic_annotations.semantic_annotations import Statue
from semantic_digital_twin.specifications.connections import (
    Connection6DoFSpecification,
)
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import Scale

from ...plan_running import robot_extensions, run_plan

# %% parts on Tracy's table


@dataclass(kw_only=True)
class PartsOnTracysTable:
    """
    Tracy, her arms parked, with a lying tube and a cube on the table she is mounted on,
    both within her right arm's reach.
    """

    world: World
    """
    The world holding Tracy and the parts.
    """

    robot: Tracy
    """
    Tracy.
    """

    tube: Statue
    """
    A part as low as a centrifuge tube lying on the table, long along its x-axis.
    """

    cube: Statue
    """
    A cube as Tracy's templates stack, whose grasp at its top keeps the fingertips
    farther from the table than her collision rules do.
    """

    tube_size: tuple[float, float, float] = (0.12, 0.017, 0.017)
    """
    The tube's extent along x, y and z, in metres.
    """

    cube_edge: float = 0.05
    """
    The cube's edge, in metres.
    """

    @property
    def hand(self) -> TracyRightGripper:
        """
        :return: The hand of Tracy's right arm.
        """
        return self.robot.right_arm.end_effector

    def lowest_closed_fingertip_height(self, *, grasp: GraspCandidate) -> float:
        """
        :return: The height the right hand's fingertips reach down to at the grasp,
            closed.
        """
        world_T_tool = self.world.transform(
            spatial_object=self.hand.tool_frame_goal_for_grasp(
                grasp_pose=grasp.grasp_pose
            ),
            target_frame=self.world.root,
        )
        with self.world.reset_state_context():
            self.hand.get_joint_state_by_type(state_type=GripperState.CLOSE).apply_to(
                world=self.world
            )
            return self.hand.lowest_fingertip_height(world_T_tool=world_T_tool)

    def grasp_of_the_tube(self, *, fingertip_clearance: float) -> GraspCandidate:
        """
        :param fingertip_clearance: How far, in metres, the closed fingertips are to
            stay above the table at the grasp; negative reaches into it.
        :return: The grasp coming straight down onto the tube, closing across it, at
            the height that leaves the closed fingertips that far above the table.
        """
        top = GraspCandidate(
            graspable=self.tube,
            grasp_pose=Pose3Dimensional.from_xyz_rpy(
                z=self.tube_size[2], pitch=np.pi / 2, reference_frame=self.tube.root
            ),
        )
        rise = (
            self.robot.table.top_z
            + fingertip_clearance
            - self.lowest_closed_fingertip_height(grasp=top)
        )
        return GraspCandidate(
            graspable=self.tube,
            grasp_pose=Pose3Dimensional.from_xyz_rpy(
                z=self.tube_size[2] + rise,
                pitch=np.pi / 2,
                reference_frame=self.tube.root,
            ),
        )

    def grasp_of_the_cube(self) -> GraspCandidate:
        """
        :return: The grasp coming straight down onto the top of the cube.
        """
        return GraspCandidate(
            graspable=self.cube,
            grasp_pose=Pose3Dimensional.from_xyz_rpy(
                z=self.cube_edge, pitch=np.pi / 2, reference_frame=self.cube.root
            ),
        )


def spawn_box(
    *, world: World, name: str, size: tuple[float, float, float], x: float, y: float
) -> Statue:
    """
    :return: A graspable box of `size` lying at x, y on the table of Tracy's world.
    """
    [robot] = world.get_semantic_annotations_by_type(semantic_annotation_type=Tracy)
    body = BodySpecification.box(
        name=name,
        scale=Scale(x=size[0], y=size[1], z=size[2]),
        origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(z=size[2] / 2),
        connection_specification=Connection6DoFSpecification(),
    ).spawn(
        world=world,
        parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=x, y=y, z=robot.table.top_z
        ),
    )
    with world.modify_world():
        graspable = Statue(root=body)
        world.add_semantic_annotation(semantic_annotation=graspable)
    return graspable


@pytest.fixture
def parts_on_tracys_table(tracy_context) -> PartsOnTracysTable:
    world, robot, _ = tracy_context
    tube_size = PartsOnTracysTable.tube_size
    cube_edge = PartsOnTracysTable.cube_edge
    return PartsOnTracysTable(
        world=world,
        robot=robot,
        tube=spawn_box(world=world, name="tube", size=tube_size, x=0.75, y=-0.2),
        cube=spawn_box(
            world=world,
            name="cube",
            size=(cube_edge, cube_edge, cube_edge),
            x=0.65,
            y=-0.35,
        ),
    )


def fingertip_table_allowances(
    action: ReachAction | GraspingAction | PlaceAction,
    graspable: Statue,
    lets_only_its_object_touch_the_gripper: bool = True,
) -> list[UpdateTemporaryCollisionRules]:
    """
    :return: The allowances `action` gives the fingertips to touch what `graspable`
        lies on, its gripper letting only its object touch it, or anything.
    """
    action.lets_only_its_object_touch_the_gripper = (
        lets_only_its_object_touch_the_gripper
    )
    return action.create_fingertip_support_allowances(
        end_effector=action.arm.end_effector,
        touched_object=graspable,
        root_pose=Pose3Dimensional(reference_frame=graspable.root),
    )


# %% the allowance


@pytest.mark.parametrize("lets_only_its_object_touch_the_gripper", [True, False])
@pytest.mark.parametrize("action_type", [ReachAction, GraspingAction])
def test_a_grasp_near_the_table_lets_the_fingertips_touch_it(
    parts_on_tracys_table, action_type, lets_only_its_object_touch_the_gripper
):
    scene = parts_on_tracys_table
    grasp = scene.grasp_of_the_tube(
        fingertip_clearance=Tracy.gripper_buffer_zone_distance / 2
    )
    action = action_type(grasp_candidate=grasp, arm=scene.robot.right_arm)

    [allowance] = fingertip_table_allowances(
        action, scene.tube, lets_only_its_object_touch_the_gripper
    )

    [rule] = allowance.temporary_rules
    assert isinstance(rule, AllowCollisionBetweenGroups)
    rule.update(world=scene.world)
    assert {frozenset(pair.bodies()) for pair in rule.allowed_collision_pairs} == {
        frozenset({tip, scene.robot.table.root})
        for tip in scene.hand.fingertips_with_collision
    }


def test_a_grasp_keeping_the_fingertips_clear_of_the_table_gives_no_allowance(
    parts_on_tracys_table,
):
    scene = parts_on_tracys_table
    grasp = scene.grasp_of_the_cube()
    assert (
        scene.lowest_closed_fingertip_height(grasp=grasp) - scene.robot.table.top_z
        > Tracy.gripper_buffer_zone_distance
    )
    reach = ReachAction(grasp_candidate=grasp, arm=scene.robot.right_arm)

    assert fingertip_table_allowances(reach, scene.cube) == []


def test_a_grasp_reaching_into_the_table_gives_no_allowance(parts_on_tracys_table):
    scene = parts_on_tracys_table
    grasp = scene.grasp_of_the_tube(fingertip_clearance=-0.005)
    reach = ReachAction(grasp_candidate=grasp, arm=scene.robot.right_arm)

    assert fingertip_table_allowances(reach, scene.tube) == []


def test_setting_a_part_down_on_the_table_gives_no_allowance(parts_on_tracys_table):
    scene = parts_on_tracys_table
    place = PlaceAction(
        arm=scene.robot.right_arm,
        graspable=scene.tube,
        goal_pose=Pose3Dimensional.from_xyz_rpy(
            x=0.75, y=-0.3, z=scene.robot.table.top_z, reference_frame=scene.world.root
        ),
    )

    assert fingertip_table_allowances(place, scene.tube) == []


# %% picking the tube up


@pytest.mark.parametrize("plan_adaptations", [[LetOnlyTheObjectTouchTheGripper()], []])
def test_tracy_picks_a_tube_off_her_table_with_a_grasp_near_it(
    parts_on_tracys_table, plan_adaptations
):
    scene = parts_on_tracys_table
    grasp = scene.grasp_of_the_tube(
        fingertip_clearance=Tracy.gripper_buffer_zone_distance / 2
    )

    run_plan(
        PickUpAction(grasp_candidate=grasp, arm=scene.robot.right_arm),
        robot_extensions(scene.robot),
        collision_avoidance=True,
        plan_adaptations=plan_adaptations,
    )

    assert scene.tube.root.parent_connection.parent is scene.hand.tool_frame
