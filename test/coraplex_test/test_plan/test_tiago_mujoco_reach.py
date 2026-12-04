"""
What the arms of the Tiago of MuJoCo's own model reach, its torso raised: a hand
pointing straight down over a table in front of it, which a grasp from above needs.
"""

from __future__ import annotations

import math

import pytest

from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.validation import PlanValidation, ValidationVerdict
from coraplex.robot_plans.actions.core.robot_body import (
    MoveManipulatorAction,
    MoveTorsoAction,
)
from krrood_spatial_math.spatial_types import Pose3Dimensional
from semantic_digital_twin.datastructures.definitions import (
    StaticJointState,
    TorsoState,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.tiago import TiagoMujoco
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body

pytestmark = pytest.mark.skipif(
    not TiagoMujoco.is_description_installed(),
    reason="The MuJoCo model of the Tiago is not installed",
)

# %% reaching


def reaches_pointing_down(side: str, x: float, y: float, z: float) -> bool:
    """
    :return: Whether the arm on the side, ``Left`` or ``Right``, brings its tool to the
        point with the hand pointing down, from its parked posture with the torso
        raised first.
    """
    world = World()
    with world.modify_world():
        world.add_kinematic_structure_entity(
            kinematic_structure_entity=Body(name=PrefixedName(name="floor"))
        )
    robot = RobotSpecification(semantic_annotation_type=TiagoMujoco).spawn(world=world)
    for parked in robot.all_arms:
        parked.get_joint_state_by_type(state_type=StaticJointState.PARK).apply_to(
            world=world
        )
    validation = PlanValidation(
        world=world,
        extensions=[RobotAccess(robot=robot)],
        perception=None,
        collision_avoidance=True,
    )
    copy = validation.copied_world
    robot = copy.rebind_world_entities(obj=robot)
    [arm] = [arm for arm in robot.all_arms if side in type(arm).__name__]
    validation.check(step=MoveTorsoAction(torso_state=TorsoState.HIGH))
    goal = Pose3Dimensional.from_xyz_rpy(
        x=x, y=y, z=z, roll=0, pitch=math.pi / 2, yaw=0, reference_frame=copy.root
    )
    check = validation.check(step=MoveManipulatorAction(arm=arm, goal_pose=goal))
    return check.verdict is ValidationVerdict.VALID


def test_the_left_hand_reaches_down_over_a_table_in_front_of_the_robot():
    assert reaches_pointing_down("Left", 0.45, 0.25, 0.95)


@pytest.mark.xfail(
    strict=True,
    reason="tiago_dual.xml of iai_tiago_description gives arm_right_3_joint the range "
    "-3.53..1.57 where its URDF and the left arm give -0.79..3.93, so the right arm "
    "stops 0.37 m in front of the robot",
)
def test_the_right_hand_reaches_the_mirror_image_of_where_the_left_one_does():
    assert reaches_pointing_down("Right", 0.45, -0.25, 0.95)
