"""
The Tracy robot: its topics, controllers, joints, grippers and other robot parts.
"""

from __future__ import annotations

# %% Imports
import os
from collections import defaultdict
from dataclasses import dataclass
from enum import StrEnum
from importlib.resources import files
from pathlib import Path
from typing_extensions import Self

from krrood.patterns.classproperty import classproperty


from semantic_digital_twin.collision_checking.collision_rules import (
    AvoidCollisionBetweenGroups,
    AvoidExternalCollisions,
    AvoidSelfCollisions,
    SelfCollisionMatrixRule,
)
from semantic_digital_twin.datastructures.definitions import (
    JointName,
    GripperState,
    StaticJointState,
)
from semantic_digital_twin.datastructures.joint_state import JointState
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.robot_part_mixins import (
    HasLeftRightArm,
    HasEndEffector,
    HasMountingTable,
    HasSensors,
)
from semantic_digital_twin.robots.robot_parts import (
    AbstractRobot,
    MountingTable,
    RobotCamera,
    EndEffector,
    Finger,
)
from semantic_digital_twin.datastructures.camera_model import (
    CameraRange,
    FieldOfViewCameraModel,
)
from semantic_digital_twin.robots.robotiq_85_gripper import (
    HasParallelGripperCommandServer,
    Robotiq85Gripper,
)
from semantic_digital_twin.robots.ur10e_arm import UR10eArm
from semantic_digital_twin.datastructures.field_of_view import FieldOfView
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    RotationMatrix,
    Vector3Dimensional,
)
from semantic_digital_twin.world_description.connections import ActiveConnection1DOF
from semantic_digital_twin.world_description.world_entity import (
    KinematicStructureEntity,
)

# %% Robot parts


class TracyTopic(StrEnum):
    """
    Topics the Tracy publishes the state of its parts on.

    Each arm and each gripper runs its own controller, so each publishes its joints
    separately instead of the one topic most robots use.
    """

    LEFT_ARM_JOINT_STATES = "left_arm/joint_states"
    RIGHT_ARM_JOINT_STATES = "right_arm/joint_states"
    LEFT_GRIPPER_JOINT_STATES = "left_gripper/joint_states"
    RIGHT_GRIPPER_JOINT_STATES = "right_gripper/joint_states"


class TracyControllerManager(StrEnum):
    """
    The ros2_control controller managers of the Tracy, one per arm.
    """

    LEFT_ARM = "left_arm/controller_manager"
    RIGHT_ARM = "right_arm/controller_manager"


class TracyController(StrEnum):
    """
    The ros2_control controllers of the Tracy, as its controller managers name them.
    """

    FORWARD_VELOCITY = "forward_velocity_controller"
    """
    Commands the joint velocities of one arm; each arm's controller manager loads one.
    """


class TracyVelocityCommandTopic(StrEnum):
    """
    The topics the arms' :attr:`TracyController.FORWARD_VELOCITY` controllers take their
    joint velocity commands on, one per arm.
    """

    LEFT_ARM = "left_arm/forward_velocity_controller/commands"
    RIGHT_ARM = "right_arm/forward_velocity_controller/commands"


class TracyBody(StrEnum):
    """
    Names of the Tracy's bodies its collision rules name, as spelled in its URDF.
    """

    LEFT_UPPER_ARM = "left_upper_arm_link"
    RIGHT_UPPER_ARM = "right_upper_arm_link"
    CAMERA_POLE = "camera_pole"
    TABLE = "table"


class TracyParallelGripperCommandTopic(StrEnum):
    """
    The names the drivers of the Tracy's grippers serve their parallel gripper command
    actions under, one driver per gripper.
    """

    LEFT_GRIPPER = "left_gripper/robotiq_gripper_controller/gripper_cmd"
    RIGHT_GRIPPER = "right_gripper/robotiq_gripper_controller/gripper_cmd"


class TracyWrenchTopic(StrEnum):
    """
    The topics the force-torque sensors in the Tracy's wrists publish their wrenches on,
    one per arm, each in its arm's :class:`TracyWrenchFrame`; the arms' drivers
    broadcast them.
    """

    LEFT_ARM = "left_arm/force_torque_sensor_broadcaster/wrench"
    RIGHT_ARM = "right_arm/force_torque_sensor_broadcaster/wrench"


class TracyWrenchFrame(StrEnum):
    """
    The frames the wrenches on the :class:`TracyWrenchTopic` topics are given in, one
    per arm, as spelled in the Tracy's URDF.
    """

    LEFT_ARM = "left_tool0"
    RIGHT_ARM = "right_tool0"


class TracyJoint(JointName):
    """
    Names of the Tracy's commandable connections, as spelled in its URDF.

    Members are usable wherever a connection name is expected, so a configuration keyed by
    them stays a plain mapping of names to positions.

    ..note:: Connections that no controller commands, such as the grippers' inner knuckle
        and finger tip joints, are left out.
    """

    LEFT_SHOULDER_PAN = "left_shoulder_pan_joint"
    LEFT_SHOULDER_LIFT = "left_shoulder_lift_joint"
    LEFT_ELBOW = "left_elbow_joint"
    LEFT_WRIST_1 = "left_wrist_1_joint"
    LEFT_WRIST_2 = "left_wrist_2_joint"
    LEFT_WRIST_3 = "left_wrist_3_joint"
    LEFT_GRIPPER_LEFT_KNUCKLE = "left_robotiq_85_left_knuckle_joint"
    LEFT_GRIPPER_RIGHT_KNUCKLE = "left_robotiq_85_right_knuckle_joint"

    RIGHT_SHOULDER_PAN = "right_shoulder_pan_joint"
    RIGHT_SHOULDER_LIFT = "right_shoulder_lift_joint"
    RIGHT_ELBOW = "right_elbow_joint"
    RIGHT_WRIST_1 = "right_wrist_1_joint"
    RIGHT_WRIST_2 = "right_wrist_2_joint"
    RIGHT_WRIST_3 = "right_wrist_3_joint"
    RIGHT_GRIPPER_LEFT_KNUCKLE = "right_robotiq_85_left_knuckle_joint"
    RIGHT_GRIPPER_RIGHT_KNUCKLE = "right_robotiq_85_right_knuckle_joint"


@dataclass(eq=False, kw_only=True)
class TracyLeftGripperLeftFinger(Finger):
    """
    The left finger of Tracy's left gripper.
    """

    @classproperty
    def topic_name(cls) -> str:
        """
        The topic the gripper this finger belongs to publishes its joints on.
        """
        return TracyTopic.LEFT_GRIPPER_JOINT_STATES

    def setup_hardware_interfaces(self) -> None:
        pass

    def setup_joint_states(self) -> list[JointState]:
        return []

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="left_robotiq_85_left_knuckle_link"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="left_robotiq_85_left_finger_tip_link"
            ),
        )


@dataclass(eq=False, kw_only=True)
class TracyLeftGripperRightFinger(Finger):
    """
    The right finger of Tracy's left gripper.
    """

    @classproperty
    def topic_name(cls) -> str:
        """
        The topic the gripper this finger belongs to publishes its joints on.
        """
        return TracyTopic.LEFT_GRIPPER_JOINT_STATES

    def setup_hardware_interfaces(self) -> None:
        pass

    def setup_joint_states(self) -> list[JointState]:
        return []

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="left_robotiq_85_right_knuckle_link"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="left_robotiq_85_right_finger_tip_link"
            ),
        )


@dataclass(eq=False, kw_only=True)
class TracyRightGripperLeftFinger(Finger):
    """
    The left finger of Tracy's right gripper.
    """

    @classproperty
    def topic_name(cls) -> str:
        """
        The topic the gripper this finger belongs to publishes its joints on.
        """
        return TracyTopic.RIGHT_GRIPPER_JOINT_STATES

    def setup_hardware_interfaces(self) -> None:
        pass

    def setup_joint_states(self) -> list[JointState]:
        return []

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="right_robotiq_85_left_knuckle_link"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="right_robotiq_85_left_finger_tip_link"
            ),
        )


@dataclass(eq=False, kw_only=True)
class TracyRightGripperRightFinger(Finger):
    """
    The right finger of Tracy's right gripper.
    """

    @classproperty
    def topic_name(cls) -> str:
        """
        The topic the gripper this finger belongs to publishes its joints on.
        """
        return TracyTopic.RIGHT_GRIPPER_JOINT_STATES

    def setup_hardware_interfaces(self) -> None:
        pass

    def setup_joint_states(self) -> list[JointState]:
        return []

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="right_robotiq_85_right_knuckle_link"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="right_robotiq_85_right_finger_tip_link"
            ),
        )


@dataclass(eq=False, kw_only=True)
class TracyLeftGripper(
    Robotiq85Gripper[TracyLeftGripperLeftFinger, TracyLeftGripperRightFinger],
    HasParallelGripperCommandServer,
):
    """
    The Robotiq 85 gripper on Tracy's left arm.
    """

    @classproperty
    def parallel_gripper_command_topic(cls) -> str:
        return TracyParallelGripperCommandTopic.LEFT_GRIPPER

    @property
    def commanded_connection(self) -> ActiveConnection1DOF:
        return self.knuckle_joint

    def setup_hardware_interfaces(self) -> None:
        self._setup_hardware_interfaces_for_active_connections()

    def setup_joint_states(self) -> list[JointState]:
        left_gripper_joints = [
            self._world.get_connection_by_name(
                name=TracyJoint.LEFT_GRIPPER_LEFT_KNUCKLE
            ),
            self._world.get_connection_by_name(
                name=TracyJoint.LEFT_GRIPPER_RIGHT_KNUCKLE
            ),
        ]

        gripper_open = JointState.from_mapping(
            name=PrefixedName(name="left_gripper_open", prefix=self.name.name),
            mapping=dict(zip(left_gripper_joints, [0.0, 0.0])),
            state_type=GripperState.OPEN,
        )

        gripper_close = JointState.from_mapping(
            name=PrefixedName(name="left_gripper_close", prefix=self.name.name),
            mapping=dict(
                zip(
                    left_gripper_joints,
                    [
                        0.8,
                        -0.8,
                    ],
                )
            ),
            state_type=GripperState.CLOSE,
        )
        return [gripper_open, gripper_close]

    @property
    def approach_axis(self) -> Vector3Dimensional:
        return Vector3Dimensional.Z(reference_frame=self.tool_frame)

    @property
    def closing_axis(self) -> Vector3Dimensional:
        return Vector3Dimensional.X(reference_frame=self.tool_frame)

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="left_robotiq_85_base_link"
            ),
            tool_frame=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="l_gripper_tool_frame"
            ),
        )


@dataclass(eq=False, kw_only=True)
class TracyRightGripper(
    Robotiq85Gripper[TracyRightGripperLeftFinger, TracyRightGripperRightFinger],
    HasParallelGripperCommandServer,
):
    """
    The Robotiq 85 gripper on Tracy's right arm.
    """

    @classproperty
    def parallel_gripper_command_topic(cls) -> str:
        return TracyParallelGripperCommandTopic.RIGHT_GRIPPER

    @property
    def commanded_connection(self) -> ActiveConnection1DOF:
        return self.knuckle_joint

    def setup_hardware_interfaces(self) -> None:
        self._setup_hardware_interfaces_for_active_connections()

    def setup_joint_states(self) -> list[JointState]:
        right_gripper_joints = [
            self._world.get_connection_by_name(
                name=TracyJoint.RIGHT_GRIPPER_LEFT_KNUCKLE
            ),
            self._world.get_connection_by_name(
                name=TracyJoint.RIGHT_GRIPPER_RIGHT_KNUCKLE
            ),
        ]

        gripper_open = JointState.from_mapping(
            name=PrefixedName(name="right_gripper_open", prefix=self.name.name),
            mapping=dict(zip(right_gripper_joints, [0.0, 0.0])),
            state_type=GripperState.OPEN,
        )

        gripper_close = JointState.from_mapping(
            name=PrefixedName(name="right_gripper_close", prefix=self.name.name),
            mapping=dict(zip(right_gripper_joints, [0.8, -0.8])),
            state_type=GripperState.CLOSE,
        )

        return [gripper_open, gripper_close]

    @property
    def approach_axis(self) -> Vector3Dimensional:
        return Vector3Dimensional.Z(reference_frame=self.tool_frame)

    @property
    def closing_axis(self) -> Vector3Dimensional:
        return Vector3Dimensional.X(reference_frame=self.tool_frame)

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="right_robotiq_85_base_link"
            ),
            tool_frame=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="r_gripper_tool_frame"
            ),
        )


@dataclass(eq=False, kw_only=True)
class TracyLeftArm(UR10eArm[TracyLeftGripper]):
    """
    Tracy's left UR10e arm, ending in its left gripper.
    """

    @classproperty
    def topic_name(cls) -> str:
        """
        The topic this arm's controller publishes its joints on.
        """
        return TracyTopic.LEFT_ARM_JOINT_STATES

    def setup_hardware_interfaces(self) -> None:
        self._setup_hardware_interfaces_for_active_connections()

    def setup_joint_states(self) -> list[JointState]:
        connections = self.active_connections
        arm_park = JointState.from_mapping(
            name=PrefixedName(name="left_arm_park", prefix=self.name.name),
            mapping=dict(zip(connections, [2.62, -1.035, 1.13, -0.966, -0.88, 2.07])),
            state_type=StaticJointState.PARK,
        )
        return [arm_park]

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="table"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="left_wrist_3_link"
            ),
        )


@dataclass(eq=False, kw_only=True)
class TracyRightArm(UR10eArm[TracyRightGripper]):
    """
    Tracy's right UR10e arm, ending in its right gripper.
    """

    @classproperty
    def topic_name(cls) -> str:
        """
        The topic this arm's controller publishes its joints on.
        """
        return TracyTopic.RIGHT_ARM_JOINT_STATES

    def setup_hardware_interfaces(self) -> None:
        self._setup_hardware_interfaces_for_active_connections()

    def setup_joint_states(self) -> list[JointState]:
        connections = self.active_connections
        arm_park = JointState.from_mapping(
            name=PrefixedName(name="right_arm_park", prefix=self.name.name),
            mapping=dict(zip(connections, [3.72, -2.07, -1.17, 4.0, 0.82, 0.75])),
            state_type=StaticJointState.PARK,
        )
        return [arm_park]

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="table"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="right_wrist_3_link"
            ),
        )


@dataclass(eq=False, kw_only=True)
class TracyCamera(RobotCamera[FieldOfViewCameraModel]):
    """
    Tracy's fixed camera, rooted at an optical frame on its calibrated camera link.

    The camera link points its x-axis along the view, as a ROS body frame does, and its
    own housing encloses the link's origin.
    """

    @classproperty
    def housing_clearance(cls) -> float:
        """
        :return: How far, in metres, the housing around the camera link reaches along
            the view; nothing nearer is seen.
        """
        return 0.1

    def setup_hardware_interfaces(self) -> None:
        pass

    def setup_joint_states(self) -> list[JointState]:
        return []

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=cls.create_optical_body(
                mounting_body=robot_root._world.get_body_in_branch_by_name(
                    branch_root=robot_root, name="camera_link"
                ),
                parent_T_optical=HomogeneousTransformationMatrix3Dimensional(
                    data=RotationMatrix.from_vectors(
                        x=-Vector3Dimensional.Y(),
                        y=-Vector3Dimensional.Z(),
                        z=Vector3Dimensional.X(),
                    )
                ),
            ),
            camera_model=FieldOfViewCameraModel(
                angular_extent=FieldOfView(horizontal_angle=1.047, vertical_angle=0.785)
            ),
            camera_range=CameraRange(minimum_distance=cls.housing_clearance),
            minimal_height=0.8,
            maximal_height=1.7,
            default_camera=True,
        )


@dataclass(eq=False, kw_only=True)
class TracyTable(MountingTable):
    """
    The table Tracy's arms are bolted onto.
    """

    @property
    def top_z(self) -> float:
        """
        Height of the table top above the world root, in metres.
        """
        tabletop = max(
            self.root.collision, key=lambda shape: shape.scale.x * shape.scale.y
        )
        root_transform_table = self._world.compute_forward_kinematics_np(
            root=self._world.root, tip=self.root
        )
        return float(
            root_transform_table[2, 3]
            + tabletop.origin.to_np()[2, 3]
            + tabletop.scale.z / 2
        )


@dataclass(eq=False, kw_only=True)
class Tracy(
    AbstractRobot,
    HasLeftRightArm[TracyLeftArm, TracyRightArm],
    HasSensors[TracyCamera],
    HasMountingTable[TracyTable],
):
    """
    The dual UR10 arm setup used in the TraceBot project.

    https://vib.ai.uni-bremen.de/page/comingsoon/the-tracebot-laboratory/
    """

    @classmethod
    def get_ros_file_path(cls) -> str:
        return "package://iai_tracy_description/urdf/tracy.urdf.xacro"

    @classmethod
    def _get_root_body_name(cls) -> str:
        return "table"

    @classproperty
    def upper_arm_buffer_zone_distance(cls) -> float:
        """
        :return: How far, in metres, the upper arms keep from the camera pole and the
            table they are mounted beside: closer than the arms keep from each other,
            as the parked arms stand 2 cm from the pole.
        """
        return 0.01

    @classproperty
    def gripper_violated_distance(cls) -> float:
        """
        :return: How far, in metres, a gripper may be in an object outside Tracy before
            its motion is cancelled: the pads squeezing a cube carried by contact
            alone, before the step setting it down allows that contact.
        """
        return -0.01

    @classproperty
    def gripper_buffer_zone_distance(cls) -> float:
        """
        :return: How far, in metres, the grippers keep from everything outside Tracy and
            from its table and camera pole: closer than its arms, so a gripper holding a
            5 cm cube 1 cm below its top, its fingertips 2.5 cm above the table, still
            reaches the grasp.
        """
        return 0.015

    def _setup_collision_rules(self):
        srdf_path = os.path.join(
            Path(files("semantic_digital_twin")).parent.parent,
            "resources",
            "collision_configs",
            "tracy.srdf",
        )
        self._world.collision_manager.add_ignore_collision_rule(
            rule=SelfCollisionMatrixRule.from_collision_srdf(
                file_path=srdf_path, world=self._world
            )
        )

        # the mounts never move, so objects resting on the table are not avoided
        mounts = [
            self._world.get_body_by_name(name=TracyBody.CAMERA_POLE),
            self._world.get_body_by_name(name=TracyBody.TABLE),
        ]
        gripper_bodies = [
            body
            for end_effector in self.all_end_effectors
            for body in end_effector.bodies_with_collision
        ]
        self._world.collision_manager.extend_default_rules(
            rules=[
                AvoidExternalCollisions(
                    buffer_zone_distance=0.05,
                    violated_distance=0.0,
                    robot=self,
                    body_subset=set(self.bodies_with_collision) - set(mounts),
                ),
                AvoidExternalCollisions(
                    buffer_zone_distance=self.gripper_buffer_zone_distance,
                    violated_distance=self.gripper_violated_distance,
                    robot=self,
                    body_subset=set(gripper_bodies),
                ),
                AvoidSelfCollisions(
                    buffer_zone_distance=0.03,
                    violated_distance=0.0,
                    robot=self,
                ),
                AvoidCollisionBetweenGroups(
                    buffer_zone_distance=self.upper_arm_buffer_zone_distance,
                    violated_distance=0.0,
                    body_group_a=[
                        self._world.get_body_by_name(name=TracyBody.LEFT_UPPER_ARM),
                        self._world.get_body_by_name(name=TracyBody.RIGHT_UPPER_ARM),
                    ],
                    body_group_b=mounts,
                ),
                AvoidCollisionBetweenGroups(
                    buffer_zone_distance=self.gripper_buffer_zone_distance,
                    violated_distance=0.0,
                    body_group_a=gripper_bodies,
                    body_group_b=mounts,
                ),
            ]
        )

    def _setup_velocity_limits(self):
        """
        Slow the arms down to 1.0 rad/s at their fastest joint, keeping the joints'
        proportions.

        The grippers keep the description's own limits: a finger is no danger at that
        speed, and scaling it down with the arms would leave it too slow to close within
        a motion.
        """
        end_effector_connections = {
            connection
            for arm in self.all_arms
            for connection in arm.end_effector.active_connections
        }
        arm_connections = [
            connection
            for connection in self._one_dof_connections
            if connection not in end_effector_connections
        ]
        fastest_arm_velocity = max(
            connection.raw_dof.limits.upper.velocity for connection in arm_connections
        )
        arm_scale = min(1.0, 1.0 / fastest_arm_velocity)
        self.tighten_dof_velocity_limits_of_1dof_connections(
            new_limits={
                connection: connection.raw_dof.limits.upper.velocity
                * (arm_scale if connection in arm_connections else 1.0)
                for connection in self._one_dof_connections
            }
        )

    @property
    def all_end_effectors(self) -> list[EndEffector]:
        return [self.left_arm.end_effector, self.right_arm.end_effector]
