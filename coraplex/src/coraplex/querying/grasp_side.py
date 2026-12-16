"""
The order in which one arm of a robot with a left and a right arm tries the grasps of an
object: those approached from that arm's side first.
"""

from __future__ import annotations

from dataclasses import dataclass

from coraplex.querying.grasp_closeness import GraspsByCloseness
from krrood.entity_query_language.predicate import RenderedFields, SymbolicFunction
from krrood.entity_query_language.verbalization.fragments.base import (
    VerbalizationFragment,
)
from krrood.entity_query_language.verbalization.vocabulary.parts_of_speech import (
    FunctionVerbalizationTemplates,
)
from krrood_spatial_math.spatial_types import Vector3Dimensional
from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.robots.robot_parts import Arm
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable

# %% the grasps of an object by how nearly they come from an arm's side


@dataclass(eq=False, kw_only=True)
class GraspsFromTheArmsSide(SymbolicFunction):
    """
    The grasps an object offers, the one approached most nearly along the direction from
    :attr:`arm` to the robot's arm on its other side first, and of grasps approached
    alike the one closer to :attr:`arm` first, see :class:`GraspsByCloseness`; at most
    :attr:`number_of_grasps` of them.

    For an arm with no arm on its other side, by closeness alone.
    """

    graspable: IsGraspable
    """
    The object offering the grasps.
    """

    arm: Arm
    """
    The arm taking one of the grasps.
    """

    number_of_grasps: int | None = 3
    """
    How many of the grasps coming first are kept, all of them if None.
    """

    alignment_decimals: int = 6
    """
    How many decimals of :meth:`turn_from_across` tell two grasps apart, so grasps
    approached alike, such as those from above turned about the vertical, tie.
    """

    def __call__(self) -> list[GraspCandidate]:
        by_closeness = GraspsByCloseness(
            graspable=self.graspable,
            standing_position=Pose2Dimensional(reference_frame=self.arm.bodies[1]),
            number_of_grasps=None,
        )()
        across = self.across_the_robot()
        if across is not None:
            by_closeness.sort(
                key=lambda grasp: self.turn_from_across(grasp=grasp, across=across)
            )
        return by_closeness[: self.number_of_grasps]

    def turn_from_across(
        self, *, grasp: GraspCandidate, across: Vector3Dimensional
    ) -> float:
        """
        :param grasp: A grasp of :attr:`graspable`.
        :param across: The direction :meth:`across_the_robot` gives.
        :return: One minus the cosine of the angle between the direction `grasp`
            approaches along and `across`, to :attr:`alignment_decimals` decimals.
        """
        world = self.graspable.root._world
        # a grasp pose's x-axis is its approach
        approach = world.transform(
            spatial_object=grasp.grasp_pose, target_frame=world.root
        ).rotation_matrix.x_vector()
        return round(1.0 - float(approach @ across), self.alignment_decimals)

    def across_the_robot(self) -> Vector3Dimensional | None:
        """
        :return: The level unit direction from :attr:`arm` to the robot's arm on its
            other side, in the world's root frame, between the first bodies the two arms
            do not share, as the robot tells its left arm from its right; None when
            :attr:`arm` is not the left or the right arm of a robot that has both.
        """
        robot = self.arm._robot
        left = robot.get_left_arm_if_specified()
        right = robot.get_right_arm_if_specified()
        if left is None or right is None:
            return None
        if self.arm is not left and self.arm is not right:
            return None
        other = right if self.arm is left else left
        across = (
            other.bodies[1].global_pose.position
            - self.arm.bodies[1].global_pose.position
        )
        return Vector3Dimensional.unit_vector(
            x=across.x, y=across.y, reference_frame=across.reference_frame
        )

    @classmethod
    def _verbalization_fragment_(
        cls, *, fields: RenderedFields
    ) -> VerbalizationFragment:
        """
        :param fields: The rendered fragment for each field.
        :return: The noun phrase *"the grasps from the arm's side of <graspable> and
            <arm>"*.
        """
        return FunctionVerbalizationTemplates.possessive(
            fields["graspable"], fields["arm"], function_class=cls
        )
