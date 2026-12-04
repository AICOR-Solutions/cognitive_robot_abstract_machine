"""
Tests of the statechart nodes that watch a force-torque sensor.
"""

import dataclasses
import json
from pathlib import Path

from geometry_msgs.msg import WrenchStamped
from rclpy.node import Node

from cramph.data_types import ObservationStateValue
from cramph.composites import Sequence, Parallel
from giskardpy.motion_statechart.graph_node import EndMotion
from cramph.statechart import Statechart
from giskardpy.motion_statechart.ros2_nodes.force_torque_monitor import (
    ForceDirectionMonitor,
    ForceImpactMonitor,
)
from giskardpy.motion_statechart.ros2_nodes.topics import (
    PublishOnStart,
    WaitForMessage,
)
from krrood_spatial_math.spatial_types import Vector3Dimensional
from semantic_digital_twin.world import World
from giskardpy.motion_control import MotionControl
from giskardpy.motion_statechart.ros_context import RosNodeAccess
from cramph.context import StatechartContext
from cramph.executor import RealTimePacer, StatechartExecutor


def test_a_force_impact_monitor_names_its_threshold_as_a_force():
    """
    The value is the force above which the monitor fires, not a goal error.
    """
    field_names = {field.name for field in dataclasses.fields(ForceImpactMonitor)}
    assert "force_threshold" in field_names
    assert "threshold" not in field_names


def test_force_impact_node(rclpy_node: Node) -> None:
    """
    A force impact monitor observes false while the measured force stays below its
    threshold, and true once a larger force arrives.
    """
    topic_name = "force_torque_topic"

    msg_below = WrenchStamped()

    msg_above = WrenchStamped()
    msg_above.wrench.force.x = 20.0

    statechart = Statechart(context=StatechartContext(world=World()))
    statechart.add_node(
        node=(
            parallel := Parallel(
                nodes=[
                    ForceImpactMonitor(topic_name=topic_name, force_threshold=10),
                    Sequence(
                        nodes=[
                            PublishOnStart(topic_name=topic_name, msg=msg_below),
                            WaitForMessage(
                                topic_name=topic_name, msg_type=WrenchStamped
                            ),
                            PublishOnStart(topic_name=topic_name, msg=msg_above),
                        ]
                    ),
                ]
            )
        )
    )
    statechart.add_node(node=EndMotion.when_true(node=parallel))

    json_data = statechart.to_json()
    json_str = json.dumps(json_data)
    new_json_data = json.loads(json_str)
    executor = StatechartExecutor(
        context=StatechartContext(world=World()),
        extensions=[RosNodeAccess(ros_node=rclpy_node), MotionControl()],
        pacer=RealTimePacer(),
    )
    statechart_copy = Statechart.from_json(data=new_json_data, context=executor.context)
    executor.compile(statechart=statechart_copy)

    ft_node = statechart_copy.nodes[0].nodes[0]

    executor.tick_until_end()
    statechart_copy.draw(file_name=Path("muh.pdf"))
    assert (
        statechart_copy.state_history.get_observation_history_of_node(node=ft_node)[0]
        == ObservationStateValue.UNKNOWN
    )
    assert (
        ObservationStateValue.FALSE
        in statechart_copy.state_history.get_observation_history_of_node(node=ft_node)
    )
    assert (
        statechart_copy.state_history.get_observation_history_of_node(node=ft_node)[-1]
        == ObservationStateValue.TRUE
    )


# %% the force along a direction


def wrench(*, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> WrenchStamped:
    """
    :return: A new reading of the force `x`, `y`, `z`, in newtons, and no torque.
    """
    message = WrenchStamped()
    message.wrench.force.x = x
    message.wrench.force.y = y
    message.wrench.force.z = z
    return message


def observations_of_force_monitor(
    *, rclpy_node, monitor: ForceDirectionMonitor, readings: list[WrenchStamped]
) -> list[ObservationStateValue]:
    """
    Publish `readings` one after the other, each once the monitor received the one
    before, then end, while `monitor` watches them; the statechart goes through a JSON
    round trip first, as one sent to Giskard does.

    :return: The monitor's observations, tick by tick.
    """
    topic_name = monitor.topic_name
    publishing = []
    for reading in readings:
        publishing.append(PublishOnStart(topic_name=topic_name, msg=reading))
        publishing.append(WaitForMessage(topic_name=topic_name, msg_type=WrenchStamped))
    statechart = Statechart(context=StatechartContext(world=World()))
    statechart.add_node(node=monitor)
    statechart.add_node(node=(published := Sequence(nodes=publishing)))
    statechart.add_node(node=EndMotion.when_true(node=published))
    data = json.loads(json.dumps(statechart.to_json()))
    executor = StatechartExecutor(
        context=StatechartContext(world=World()),
        extensions=[RosNodeAccess(ros_node=rclpy_node), MotionControl()],
    )
    statechart_copy = Statechart.from_json(data=data, context=executor.context)
    executor.compile(statechart=statechart_copy)
    executor.tick_until_end(timeout=5_000)
    monitor_copy = statechart_copy.nodes[0]
    return statechart_copy.state_history.get_observation_history_of_node(
        node=monitor_copy
    )


def test_a_force_direction_monitor_ignores_a_large_force_across_its_direction(
    rclpy_node,
):
    """
    Only the force along the direction counts, however large the force across it.
    """
    observations = observations_of_force_monitor(
        rclpy_node=rclpy_node,
        monitor=ForceDirectionMonitor(
            topic_name="force_across",
            direction=Vector3Dimensional.Z(),
            force_threshold=60.0,
        ),
        readings=[wrench(x=200.0, z=10.0)],
    )
    assert observations[0] == ObservationStateValue.UNKNOWN
    assert ObservationStateValue.TRUE not in observations
    assert observations[-1] == ObservationStateValue.FALSE


def test_a_force_direction_monitor_turns_true_above_its_threshold_along_its_direction(
    rclpy_node,
):
    """
    A force below the threshold along the direction keeps it false; one above turns it
    true.

    The direction's length does not matter, its sign does.
    """
    observations = observations_of_force_monitor(
        rclpy_node=rclpy_node,
        monitor=ForceDirectionMonitor(
            topic_name="force_along",
            direction=Vector3Dimensional(0, 0, -2),
            force_threshold=60.0,
        ),
        readings=[wrench(z=-59.0), wrench(z=61.0), wrench(z=-61.0)],
    )
    assert observations[0] == ObservationStateValue.UNKNOWN
    first_true = observations.index(ObservationStateValue.TRUE)
    assert ObservationStateValue.FALSE in observations[:first_true]
    assert observations[-1] == ObservationStateValue.TRUE


def test_a_force_monitor_waits_for_readings_in_agreement(rclpy_node):
    """
    A single reading above the threshold, between readings below it, does not turn a
    monitor true that asks for two readings in a row.
    """
    observations = observations_of_force_monitor(
        rclpy_node=rclpy_node,
        monitor=ForceDirectionMonitor(
            topic_name="force_in_agreement",
            direction=Vector3Dimensional.X(),
            force_threshold=60.0,
            readings_in_agreement=2,
        ),
        readings=[wrench(x=70.0), wrench(x=10.0), wrench(x=70.0)],
    )
    assert ObservationStateValue.TRUE not in observations
