"""
Nodes that read a force-torque sensor from a ROS 2 topic.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from geometry_msgs.msg import WrenchStamped

from giskardpy.motion_statechart.ros2_nodes.topics import TopicSubscriberNode
from cramph.data_types import ObservationStateValue
from krrood_spatial_math.spatial_types import Vector3Dimensional


@dataclass(eq=False, repr=False, kw_only=True)
class ForceTorqueNode(TopicSubscriberNode[WrenchStamped]):
    """
    Superclass for all nodes that subscribe to a ROS topic that contains force and
    torque data.
    """

    msg_type: WrenchStamped = field(init=False, default=WrenchStamped)

    readings_in_agreement: int = 1
    """
    Consecutive readings that must meet a monitor's condition, so noise alone does not.
    """

    _readings_so_far: int = field(init=False, default=0)
    """
    Consecutive readings that have met the condition so far.
    """

    _counted_reading: WrenchStamped | None = field(init=False, default=None)
    """
    The reading counted last; ticks outrun the sensor, so a reading is counted once.
    """

    def enough_readings_agree(self, *, reading_meets_condition: bool) -> bool:
        """
        .. note:: Call once per tick; it advances the count.

        :param reading_meets_condition: Whether the current reading meets the condition.
        :return: Whether :attr:`readings_in_agreement` readings in a row met it.
        """
        if self.current_msg is not self._counted_reading:
            self._counted_reading = self.current_msg
            self._readings_so_far = (
                self._readings_so_far + 1 if reading_meets_condition else 0
            )
        return self._readings_so_far >= self.readings_in_agreement

    def on_reset(self) -> None:
        """
        Differs from :meth:`TopicSubscriberNode.on_reset` in counting the readings anew.
        """
        super().on_reset()
        self._readings_so_far = 0
        self._counted_reading = None

    def force_as_np(self) -> np.ndarray:
        return np.array(
            [
                self.current_msg.wrench.force.x,
                self.current_msg.wrench.force.y,
                self.current_msg.wrench.force.z,
            ]
        )

    def force_magnitude(self) -> float:
        return float(np.linalg.norm(self.force_as_np()))

    def torque_as_np(self) -> np.ndarray:
        return np.array(
            [
                self.current_msg.wrench.torque.x,
                self.current_msg.wrench.torque.y,
                self.current_msg.wrench.torque.z,
            ]
        )

    def torque_magnitude(self) -> float:
        return float(np.linalg.norm(self.torque_as_np()))


@dataclass(eq=False, repr=False, kw_only=True)
class ForceImpactMonitor(ForceTorqueNode):
    """
    This node checks if the force magnitude is above :attr:`force_threshold`.
    """

    force_threshold: float
    """
    The force magnitude above which this monitor observes true, in newtons.
    """

    def on_tick(self) -> ObservationStateValue | None:
        """
        :return: :attr:`ObservationStateValue.UNKNOWN` until a message arrives, then
            whether :attr:`ForceTorqueNode.readings_in_agreement` readings in a row
            exceeded :attr:`force_threshold`.
        """
        super().on_tick()
        if not self.has_msg():
            return ObservationStateValue.UNKNOWN
        if self.enough_readings_agree(
            reading_meets_condition=self.force_magnitude() > self.force_threshold
        ):
            return ObservationStateValue.TRUE
        return ObservationStateValue.FALSE


@dataclass(eq=False, repr=False, kw_only=True)
class ForceDirectionMonitor(ForceTorqueNode):
    """
    This node checks if the force along :attr:`direction` is above
    :attr:`force_threshold`, such as the push back of a part pressed into place.
    """

    direction: Vector3Dimensional
    """
    The direction in the sensor's frame along which the force is measured; only its
    sense counts, not its length.
    """

    force_threshold: float
    """
    The force along :attr:`direction` above which this monitor observes true, in
    newtons.
    """

    def force_along_direction(self) -> float:
        """
        :return: The measured force projected onto :attr:`direction`, in newtons.
        """
        direction = self.direction.to_np()[:3]
        return float(self.force_as_np() @ (direction / np.linalg.norm(direction)))

    def on_tick(self) -> ObservationStateValue | None:
        """
        :return: :attr:`ObservationStateValue.UNKNOWN` until a message arrives, then
            whether :attr:`ForceTorqueNode.readings_in_agreement` readings in a row
            exceeded :attr:`force_threshold` along :attr:`direction`.
        """
        super().on_tick()
        if not self.has_msg():
            return ObservationStateValue.UNKNOWN
        if self.enough_readings_agree(
            reading_meets_condition=self.force_along_direction() > self.force_threshold
        ):
            return ObservationStateValue.TRUE
        return ObservationStateValue.FALSE
