"""
The grasps an object offers, independent of the robot performing them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from typing_extensions import TYPE_CHECKING

from semantic_digital_twin.exceptions import ObjectHasNoWidthWithoutCollision
from krrood_spatial_math.exceptions import (
    MissingReferenceFrameError,
    ReferenceFrameMismatchError,
)
from krrood_spatial_math.spatial_types import Pose3Dimensional

if TYPE_CHECKING:
    from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
    from semantic_digital_twin.world_description.geometry import CoordinateBounds

# %% grasp candidates


@dataclass(eq=False, kw_only=True)
class GraspCandidate:
    """
    A grasp an object offers, together with the object offering it.

    A grasp frame has its x-axis pointing the way the gripper travels toward the object,
    its y-axis along the axis the fingers close along, and its z-axis completing the
    frame. Every end effector states the same two axes in its own tool frame, as
    :attr:`~semantic_digital_twin.robots.robot_parts.EndEffector.approach_axis` and
    :attr:`~semantic_digital_twin.robots.robot_parts.EndEffector.closing_axis`, which is
    how a grasp stays independent of the robot performing it.
    """

    graspable: IsGraspable
    """
    The annotation of the object offering this grasp.
    """

    grasp_pose: Pose3Dimensional
    """
    The grasp frame relative to :attr:`graspable`'s root body, so that it stays correct
    when the object moves.
    """

    def __post_init__(self):
        """
        Checks that the grasp pose has a reference frame and that it is the root frame
        of the graspable.
        """
        if self.grasp_pose.reference_frame is None:
            raise MissingReferenceFrameError(spatial_type=self.grasp_pose)
        if self.grasp_pose.reference_frame is not self.graspable.root:
            raise ReferenceFrameMismatchError(
                expected_frame=self.graspable.root,
                actual_frame=self.grasp_pose.reference_frame,
                context="grasp pose",
            )

    @classmethod
    def from_body_origin(cls, *, graspable: IsGraspable) -> GraspCandidate:
        """
        The grasp that takes an object at the origin of its own body.

        :param graspable: The annotation of the object to be grasped.
        :return: A grasp at that object's origin.
        """
        return cls(
            graspable=graspable,
            grasp_pose=Pose3Dimensional(reference_frame=graspable.root),
        )

    @property
    def width_along_closing_axis(self) -> float:
        """
        How wide the object stands along the axis the fingers close along, in metres.

        Read as the width, seen along that axis, of the bounding box of the collision
        shapes the grasp's approach line passes through, the part the fingers close
        around, or of all the object's shapes where the line passes through none.

        :raises ObjectHasNoWidthWithoutCollision: If the object carries no collision
            geometry.
        """
        body = self.graspable.root
        if not body.has_collision():
            raise ObjectHasNoWidthWithoutCollision(object_name=body.name)
        shape_bounds = [
            box.to_array_bounds()
            for box in body.collision.bounding_box_collection_in_frame(
                reference_frame=body
            )
        ]
        closed_around = (
            self.shape_bounds_on_the_approach_line(shape_bounds=shape_bounds)
            or shape_bounds
        )
        lower = np.min([bounds.lower for bounds in closed_around], axis=0)
        upper = np.max([bounds.upper for bounds in closed_around], axis=0)
        closing_direction = self.grasp_pose.to_np()[:3, 1]
        return float(np.abs(closing_direction) @ (upper - lower))

    def shape_bounds_on_the_approach_line(
        self, *, shape_bounds: list[CoordinateBounds]
    ) -> list[CoordinateBounds]:
        """
        :param shape_bounds: The bounds of each collision shape of the object, in the
            frame of its root.
        :return: Those the line through the grasp along its approach passes through.
        """
        grasp = self.grasp_pose.to_np()
        point, approach = grasp[:3, 3], grasp[:3, 0]
        lower = np.min([bounds.lower for bounds in shape_bounds], axis=0)
        upper = np.max([bounds.upper for bounds in shape_bounds], axis=0)
        # from wherever the grasp lies, this far along the line passes every shape
        reach = np.linalg.norm(upper - lower) + np.linalg.norm(
            point - (upper + lower) / 2
        )
        return [
            bounds
            for bounds in shape_bounds
            if bounds.clip_segment(
                start=point - approach * reach, direction=approach * 2 * reach
            )
            is not None
        ]

    @property
    def world_T_grasp(self) -> Pose3Dimensional:
        """
        :return: The grasp frame in the world frame, where the object is now.
        """
        world = self.graspable.root._world
        return world.transform(spatial_object=self.grasp_pose, target_frame=world.root)

    def moved_to(self, *, reference_T_object: Pose3Dimensional) -> Pose3Dimensional:
        """
        Transform this grasp candidate to where it would be, once the object is placed.

        :param reference_T_object: The pose the object is going to have.
        :return:``reference_T_grasp``, the grasp in the same frame that pose is in.
        """
        return reference_T_object.to_coordinate_change() @ self.grasp_pose
