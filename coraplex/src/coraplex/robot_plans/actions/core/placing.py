"""
The action that puts down what an arm holds.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from cramph.node import StatechartNode
from coraplex.robot_plans.actions.base import SequentialAction
from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from cramph.composites import Parallel
from cramph.world_access import WorldAccess
from giskardpy.motion_statechart.mixins import HasGoalPoseParameter
from coraplex.robot_plans.mixins import (
    GraspPoseSequence,
    HasArmParameter,
    HasGraspableParameter,
    HasGraspApproach,
    HasPlacingCruiseLinearVelocityParameter,
    HasTransportCruiseLinearVelocityParameter,
    HasMaxReleaseOpeningVelocityParameter,
    HasRetractCruiseLinearVelocityParameter,
    HasVariablePoses,
    MovesToolCenterPoint,
    OperatesGripper,
    ReattachesBranches,
)
from semantic_digital_twin.collision_checking.collision_matrix import CollisionRule
from semantic_digital_twin.datastructures.definitions import GripperState
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from krrood.patterns.field_metadata import JSONMetadata
from krrood_spatial_math.spatial_types import Pose3Dimensional

# %% placing a held object


@dataclass(eq=False, repr=False, kw_only=True)
class PlaceAction(
    MovesToolCenterPoint,
    OperatesGripper,
    ReattachesBranches,
    HasVariablePoses,
    SequentialAction,
    HasArmParameter,
    HasGraspableParameter,
    HasGoalPoseParameter,
    HasGraspApproach,
    HasPlacingCruiseLinearVelocityParameter,
    HasTransportCruiseLinearVelocityParameter,
    HasMaxReleaseOpeningVelocityParameter,
    HasRetractCruiseLinearVelocityParameter,
):
    """
    Puts down :attr:`graspable`, which :attr:`arm` holds, so that it ends up at
    :attr:`goal_pose` however it is held.

    The grasp is measured when the place starts, so the place can be planned before the
    object is picked up.
    """

    _tool_goals: GraspPoseSequence | None = field(
        default=None,
        init=False,
        repr=False,
        metadata=JSONMetadata(serialize=True).as_dict(),
    )
    """
    The tool frame goals releasing the object, set to the release of the grasp measured
    when this place starts.

    Sent along with the place, because a receiver does not expand it again.
    """

    def create_temporary_collision_rules(self) -> list[CollisionRule]:
        """
        :return: An allowance for the gripper of :attr:`arm` to touch the object, which
            it is around from setting it down until it has retracted, the moment the
            object is put back under the world included, see
            :meth:`create_gripper_contact_rules`.
        """
        return self.create_gripper_contact_rules(
            end_effector=self.arm.end_effector, touched_object=self.graspable
        )

    def create_steps(self) -> list[StatechartNode]:
        reference_frame = self.goal_pose.reference_frame
        self._tool_goals = GraspPoseSequence(
            pre_grasp=self.create_variable_pose(
                name="pre_grasp", reference_frame=reference_frame
            ),
            grasp=self.create_variable_pose(
                name="grasp", reference_frame=reference_frame
            ),
            retreat=self.create_variable_pose(
                name="retreat", reference_frame=reference_frame
            ),
        )
        setting_down = [
            self.tool_center_point_goal(
                target=self._tool_goals.grasp,
                arm=self.arm,
                cruise_linear_velocity=self.placing_cruise_linear_velocity,
                near_the_object=True,
            ),
            Parallel(
                nodes=[
                    self.gripper_goal_type.create_gripper_goal(
                        configuration=self.arm.end_effector.default_configuration(
                            state_type=GripperState.OPEN,
                            finger_velocity=self.max_release_opening_velocity,
                        )
                    ),
                    # Keeps the gripper in place while it opens, whatever else
                    # moves the robot meanwhile.
                    self.tool_center_point_goal(
                        target=self._tool_goals.grasp, arm=self.arm
                    ),
                ]
            ),
            *self.reattach(branch_root=self.graspable.root, new_parent=self.world.root),
        ]
        setting_down = self.create_steps_letting_the_fingertips_touch_the_support(
            steps=setting_down,
            end_effector=self.arm.end_effector,
            touched_object=self.graspable,
            root_pose=self.goal_pose,
            name="Release the object onto its support",
        )
        # A release runs the grasp backwards: down from above the target, then out
        # along the way the grasp was approached.
        return [
            self.tool_center_point_goal(
                target=self._tool_goals.retreat,
                arm=self.arm,
                cruise_linear_velocity=self.transport_cruise_linear_velocity,
            ),
            *self.create_steps_letting_the_object_touch_anything(
                steps=setting_down,
                touched_object=self.graspable,
                name="Set the object down",
            ),
            # The gripper starts out around the object it has just let go of.
            self.tool_center_point_goal(
                target=self._tool_goals.pre_grasp,
                arm=self.arm,
                cruise_linear_velocity=self.retract_cruise_linear_velocity,
                near_the_object=True,
            ),
        ]

    @property
    def variable_poses(self) -> list[Pose3Dimensional]:
        return self._tool_goals.poses

    def compute_world_access(self) -> WorldAccess:
        """
        Differs from :meth:`~cramph.node.StatechartNode.compute_world_access` in also
        reading where :attr:`graspable` is attached, since the grasp it releases is
        measured there when it starts.
        """
        return (
            super()
            .compute_world_access()
            .union_with(other=WorldAccess(read_frames=frozenset({self.graspable.root})))
        )

    def on_start(self) -> None:
        """
        Differs from :meth:`~coraplex.robot_plans.actions.base.Action.on_start` in also
        setting :attr:`_tool_goals` to the release of the grasp
        :meth:`_grasp_on_the_object` finds.
        """
        super().on_start()
        end_effector = self.arm.end_effector
        grasp = self._grasp_on_the_object()
        place_sequence = self.grasp_pose_sequence(
            reference_T_grasp=grasp.moved_to(reference_T_object=self.goal_pose),
            end_effector=end_effector,
            grasp_candidate=grasp,
        )
        for variable_pose, pose in zip(self._tool_goals.poses, place_sequence.poses):
            self.set_variable_pose(variable_pose=variable_pose, value=pose)

    def _grasp_on_the_object(self) -> GraspCandidate:
        """
        :return: The grasp :attr:`arm` has on :attr:`graspable`: the grasp of the latest
            pick-up of it before this place where the world model leaves it beside the
            gripper, as contact carries it in a running physics; else measured as both
            stand now.
        """
        end_effector = self.arm.end_effector
        object_body = self.graspable.root
        picks_of_the_object = [
            pick_up
            for pick_up in self.statechart.get_preceding_nodes_by_type(
                node=self, node_type=PickUpAction
            )
            if pick_up.grasp_candidate.graspable.root is object_body
        ]
        if object_body in end_effector.held_bodies or not picks_of_the_object:
            return GraspCandidate(
                graspable=self.graspable,
                grasp_pose=end_effector.body_T_grasp(
                    body=object_body,
                    tool_P_grasp=end_effector.tool_P_grasp_when_closed,
                ),
            )
        return picks_of_the_object[0].grasp_candidate
