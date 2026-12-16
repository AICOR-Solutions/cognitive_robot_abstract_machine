"""
How a pick-up settles on the grasp it takes, and the order in which an arm tries an
object's grasps from its own side.
"""

import numpy as np
import pytest

from coraplex.querying.grasp_closeness import GraspsByCloseness
from coraplex.querying.grasp_side import GraspsFromTheArmsSide
from coraplex.robot_plans.actions.core.pick_up import PickUpAction, ReachAction
from cramph.composites import Sequence
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.robots.robot_parts import Arm
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
from semantic_digital_twin.semantic_annotations.semantic_annotations import Milk
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from krrood_spatial_math.spatial_types import Pose3Dimensional, Vector3Dimensional
from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional

from .conftest import expand

# %% helpers


def _reach_of(pick_up: PickUpAction) -> ReachAction:
    """
    :return: The reach the expanded pick-up performs.
    """
    [reach] = pick_up.statechart.get_nodes_by_type(node_type=ReachAction)
    return reach


# %% the grasp a pick-up takes


def test_pick_up_takes_the_grasp_it_is_given(pr2_apartment_context):
    """
    A caller that settled on a grasp -- together with the pose the robot stands at, say
    -- has the pick-up take that one instead of ranking the object's grasps again.
    """
    world, view, extensions = pr2_apartment_context
    milk = world.get_semantic_annotations_by_type(semantic_annotation_type=Milk)[0]
    given = GraspCandidate(
        graspable=milk,
        grasp_pose=Pose3Dimensional.from_xyz_rpy(
            yaw=np.pi / 3, reference_frame=milk.root
        ),
    )

    pick_up = PickUpAction(grasp_candidate=given, arm=view.left_arm)
    expand(Sequence(nodes=[pick_up]), extensions)

    assert pick_up.grasp_candidate is given


def test_pick_up_reaches_for_the_grasp_it_settled_on(pr2_apartment_context):
    """
    The grasp the pick-up chose is the one its plan reaches for, so a caller's choice
    reaches the motions rather than stopping at the action.
    """
    world, view, extensions = pr2_apartment_context
    milk = world.get_semantic_annotations_by_type(semantic_annotation_type=Milk)[0]
    given = GraspCandidate(
        graspable=milk,
        grasp_pose=Pose3Dimensional.from_xyz_rpy(
            yaw=np.pi / 3, reference_frame=milk.root
        ),
    )

    pick_up = PickUpAction(grasp_candidate=given, arm=view.left_arm)
    expand(Sequence(nodes=[pick_up]), extensions)

    assert _reach_of(pick_up).grasp_candidate is given


def test_pick_up_keeps_its_grasp_even_when_it_cannot_be_reached(pr2_apartment_context):
    """
    The action takes the grasp it was given and no other.

    Quietly swapping in one that works would perform a different action than the one
    described.
    """
    world, view, extensions = pr2_apartment_context
    milk = world.get_semantic_annotations_by_type(semantic_annotation_type=Milk)[0]
    arm = view.left_arm
    view.root.parent_connection.origin = (
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=10, y=10, z=0)
    )
    world.notify_state_change()
    out_of_reach = np.linalg.norm(
        milk.root.global_pose.position.to_np()[:2]
        - view.root.global_pose.position.to_np()[:2]
    )
    assert out_of_reach > float(arm.approximate_length())
    grasp = milk.grasp_candidates()[0]

    pick_up = PickUpAction(grasp_candidate=grasp, arm=arm)
    expand(Sequence(nodes=[pick_up]), extensions)

    assert _reach_of(pick_up).grasp_candidate is grasp


# %% the grasps an arm tries from its own side


def _approach_in_world(grasp: GraspCandidate) -> Vector3Dimensional:
    """
    :return: The direction `grasp` approaches its object along, in the world's root
        frame.
    """
    world = grasp.graspable.root._world
    # a grasp pose's x-axis is its approach
    return world.transform(
        spatial_object=grasp.grasp_pose, target_frame=world.root
    ).rotation_matrix.x_vector()


def _across_from(arm: Arm, other: Arm) -> Vector3Dimensional:
    """
    :return: The level unit direction from `arm` to `other`, between the first bodies
        the two arms do not share.
    """
    across = other.bodies[1].global_pose.position - arm.bodies[1].global_pose.position
    return Vector3Dimensional.unit_vector(
        x=across.x, y=across.y, reference_frame=across.reference_frame
    )


def _closest_to(arm: Arm, graspable: IsGraspable) -> list[GraspCandidate]:
    """
    :return: Every grasp of `graspable`, the one closest to the first body of `arm`
        first.
    """
    return GraspsByCloseness(
        graspable=graspable,
        standing_position=Pose2Dimensional(reference_frame=arm.bodies[1]),
        number_of_grasps=None,
    )()


def _poses(grasps: list[GraspCandidate]) -> list[list[list[float]]]:
    """
    :return: The pose of each of `grasps`, so grasps built anew compare equal.
    """
    return [grasp.grasp_pose.to_np().tolist() for grasp in grasps]


@pytest.mark.parametrize("side", ["left", "right"])
def test_each_arm_tries_first_the_grasp_approached_from_its_own_side(
    pr2_apartment_context, side
):
    """
    Of grasps from every side, the first is the one approached most nearly along the
    direction from the arm to the other arm.
    """
    world, view, extensions = pr2_apartment_context
    milk = world.get_semantic_annotations_by_type(semantic_annotation_type=Milk)[0]
    arm, other = (
        (view.left_arm, view.right_arm)
        if side == "left"
        else (view.right_arm, view.left_arm)
    )
    across = _across_from(arm, other)

    first, *_ = GraspsFromTheArmsSide(graspable=milk, arm=arm)()

    best = max(
        float(_approach_in_world(grasp) @ across) for grasp in milk.grasp_candidates()
    )
    assert float(_approach_in_world(first) @ across) == pytest.approx(best)


def test_grasps_approached_alike_are_tried_closest_to_the_arm_first(
    pr2_apartment_context, monkeypatch
):
    """
    Grasps from above, all approached alike, come in the order of their closeness to the
    arm.
    """
    world, view, extensions = pr2_apartment_context
    milk = world.get_semantic_annotations_by_type(semantic_annotation_type=Milk)[0]
    from_above = [
        GraspCandidate(
            graspable=milk,
            grasp_pose=Pose3Dimensional.from_xyz_rpy(
                x=x, y=y, pitch=np.pi / 2, reference_frame=milk.root
            ),
        )
        for x, y in ((0.0, 0.05), (0.0, -0.05), (0.05, 0.0), (-0.05, 0.0))
    ]
    monkeypatch.setattr(milk, "grasp_candidates", lambda **_: from_above)
    arm = view.left_arm

    ranked = GraspsFromTheArmsSide(graspable=milk, arm=arm, number_of_grasps=None)()

    assert _poses(ranked) == _poses(_closest_to(arm, milk))


def test_a_robot_with_one_arm_tries_the_grasps_closest_to_it_first(
    pr2_apartment_context, monkeypatch
):
    """
    An arm without one on its other side has no side to come from, so the grasps come in
    the order of their closeness to the arm.
    """
    world, view, extensions = pr2_apartment_context
    milk = world.get_semantic_annotations_by_type(semantic_annotation_type=Milk)[0]
    arm = view.left_arm
    monkeypatch.setattr(type(view), "get_right_arm_if_specified", lambda self: None)

    ranked = GraspsFromTheArmsSide(graspable=milk, arm=arm, number_of_grasps=None)()

    assert _poses(ranked) == _poses(_closest_to(arm, milk))
