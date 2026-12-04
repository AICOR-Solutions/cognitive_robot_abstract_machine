"""
The failures a plan reports when it cannot go on, or when an attempt did not work.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from typing_extensions import TYPE_CHECKING, Self

from giskardpy.motion_statechart.exceptions import (
    CollisionViolatedError,
    NoProgressError,
    SafetyConstraintViolated,
)
from cramph.exceptions import ExecutionFailure
from giskardpy.qp.exceptions import InfeasibleException
from semantic_digital_twin.robots.robot_parts import Arm, Camera, EndEffector
from krrood_spatial_math.spatial_types import Pose3Dimensional
from semantic_digital_twin.world_description.degree_of_freedom import DegreeOfFreedom
from semantic_digital_twin.world_description.world_entity import Body

if TYPE_CHECKING:
    from cramph.node import StatechartNode
    from semantic_digital_twin.world import World


@dataclass(kw_only=True)
class PlanFailure(ExecutionFailure):
    """
    Base class for all exceptions that are related to plan errors.

    Can also be raised directly as a generic plan failure.
    """

    def error_message(self) -> str:
        return "Plan failed."

    def suggest_correction(self) -> str:
        return ""


# %% what a plan can recover from


@dataclass(kw_only=True)
class MotionMadeNoProgress(PlanFailure):
    """
    Raised when a motion stopped approaching its goal.

    The chart cancels itself with a
    :class:`~giskardpy.motion_statechart.exceptions.NoProgressError`, which says this
    attempt did not work rather than that the plan cannot go on. Wrapping it where it
    crosses into a plan is what lets a plan choose an alternative by catching
    :class:`PlanFailure` alone.
    """

    no_progress: NoProgressError
    """
    The stall the motion reported, which names the tasks that stopped converging.
    """

    def error_message(self) -> str:
        return self.no_progress.error_message()

    def suggest_correction(self) -> str:
        return self.no_progress.suggest_correction()


@dataclass(kw_only=True)
class MotionExceededSimulationTimeLimit(PlanFailure):
    """
    Raised when a simulated plan ran for longer than the actions it started are allowed
    to take together.

    The chart's stall monitor ends a motion that stopped approaching its goal, but one
    that keeps creeping towards it, or that is held and so never counts as stalled,
    would tick forever without this limit.
    """

    time_limit: timedelta
    """
    The simulated time the plan was allowed.
    """

    def error_message(self) -> str:
        return (
            f"The plan did not end within {self.time_limit.total_seconds()} s of "
            f"simulated time."
        )

    def suggest_correction(self) -> str:
        return (
            "Check that every goal of the plan can be reached and that nothing holds "
            "the chart, or raise SimulatedPlanExecutor.simulation_time_per_action for "
            "actions that are meant to take this long."
        )


@dataclass(kw_only=True)
class MotionViolatedCollisionAvoidance(PlanFailure):
    """
    Raised when a motion brought bodies closer to each other than collision avoidance
    allows.

    Like :class:`MotionMadeNoProgress`, this says the attempt did not work from where it
    started rather than that the plan cannot go on, so a plan can try another candidate
    by catching :class:`PlanFailure` alone.
    """

    violation: CollisionViolatedError
    """
    The violation the motion reported, which names the body pairs that came too close.
    """

    degrees_of_freedom_moving_colliding_bodies: frozenset[DegreeOfFreedom] = frozenset()
    """
    The degrees of freedom that moved one of the bodies that came too close relative to
    the root of the world, when the violation was reported; empty if not known.
    """

    @classmethod
    def from_violation_in_world(
        cls, *, violation: CollisionViolatedError, world: World
    ) -> Self:
        """
        :param violation: The violation a motion in `world` reported.
        :param world: The world the motion ran in.
        :return: The failure, with the degrees of freedom that move the bodies that came
            too close in `world` as it is now.
        """
        bodies = {
            body
            for collision in violation.violated_collisions
            for body in (
                collision.closest_points.body_a,
                collision.closest_points.body_b,
            )
        }
        return cls(
            violation=violation,
            degrees_of_freedom_moving_colliding_bodies=frozenset(
                degree_of_freedom
                for body in bodies
                for connection in world.compute_chain_of_connections(
                    root=world.root, tip=body
                )
                for degree_of_freedom in connection.dofs
            ),
        )

    def error_message(self) -> str:
        return self.violation.error_message()

    def suggest_correction(self) -> str:
        return self.violation.suggest_correction()


@dataclass(kw_only=True)
class MotionWouldBreakSafetyLimit(PlanFailure):
    """
    Raised when a motion tried in a copy of the world broke a safety constraint of the
    robot, such as its tool leaving its workspace box.

    Unlike a running robot's
    :class:`~giskardpy.motion_statechart.exceptions.SafetyConstraintViolated`, it only
    rejects the attempt, so a plan can try another candidate, such as the other arm.
    """

    violation: SafetyConstraintViolated
    """
    The violation the motion reported, which names the constraint and how it broke it.
    """

    def error_message(self) -> str:
        """
        The message of the :attr:`violation`, unlike :meth:`PlanFailure.error_message`.
        """
        return self.violation.error_message()

    def suggest_correction(self) -> str:
        """
        Suggests another arm or place, unlike :meth:`PlanFailure.suggest_correction`.
        """
        return "Choose another arm, or a place the robot reaches inside the constraint."


@dataclass(kw_only=True)
class TargetLeftFieldOfView(PlanFailure):
    """
    Raised when a body a step is to keep in view lies outside the field of view of the
    camera watching it, whether it left during the step or was outside when it began.

    Like :class:`MotionMadeNoProgress`, this says the attempt did not work rather than
    that the plan cannot go on: the target may be found again and the step retried.
    """

    camera: Camera
    """
    The camera that lost sight of the target.
    """

    target: Body
    """
    The body that is outside the camera's field of view.
    """

    def error_message(self) -> str:
        """
        Names the target and the camera, unlike :meth:`PlanFailure.error_message`.
        """
        return (
            f"{self.target.name.name} is outside the field of view of "
            f"{self.camera.name.name}."
        )

    def suggest_correction(self) -> str:
        """
        Suggests detecting the target again, unlike
        :meth:`PlanFailure.suggest_correction`.
        """
        return (
            "Detect the target again and ground the step anew, or keep the target "
            "where the camera sees it."
        )


@dataclass(kw_only=True)
class BodyDisplacement:
    """
    How far a body lies from where a step expected it.
    """

    body: Body
    """
    The body.
    """

    distance: float
    """
    How far, in metres, it lies from where it was expected.
    """


@dataclass(kw_only=True)
class BodiesMovedSinceGrounding(PlanFailure):
    """
    Raised when bodies a step acts on lie farther from where the plan was grounded with
    them than a step accepts, so the step would act on a world that no longer holds.
    """

    displacements: list[BodyDisplacement]
    """
    The bodies that moved, and how far.
    """

    def error_message(self) -> str:
        """
        Names each body that moved and how far, unlike
        :meth:`PlanFailure.error_message`.
        """
        moved = ", ".join(
            f"{displacement.body.name.name} lies {displacement.distance * 100:.1f} cm"
            for displacement in self.displacements
        )
        return f"{moved} from where the plan was grounded."

    def suggest_correction(self) -> str:
        """
        Suggests perceiving the bodies again, unlike
        :meth:`PlanFailure.suggest_correction`.
        """
        return "Perceive the bodies again and ground the rest of the plan anew."


@dataclass(kw_only=True)
class ObjectLeftBehindByTheHand(PlanFailure):
    """
    Raised when a hand rose further than the object it was to carry rose with it, so the
    grasp did not hold the object.
    """

    held_body: Body
    """
    The body the hand was to carry.
    """

    shortfall: float
    """
    How much less, in metres, the body rose than the hand.
    """

    def error_message(self) -> str:
        """
        Names the body and how far it stayed behind the hand, unlike
        :meth:`PlanFailure.error_message`.
        """
        return (
            f"{self.held_body.name.name} stayed {self.shortfall * 100:.1f} cm behind the "
            f"hand lifting it, so the grasp did not hold it."
        )

    def suggest_correction(self) -> str:
        """
        Suggests grasping the object again, unlike
        :meth:`PlanFailure.suggest_correction`.
        """
        return "Grasp the object again, closer to its centre."


@dataclass(kw_only=True)
class MotionWasInfeasible(PlanFailure):
    """
    Raised when the motion controller found no motion that satisfies every constraint at
    once, such as when a motion starts closer to something than collision avoidance
    allows.

    Like :class:`MotionMadeNoProgress`, this says the attempt did not work from where it
    started rather than that the plan cannot go on.
    """

    infeasibility: InfeasibleException
    """
    The infeasibility the solver reported.
    """

    def error_message(self) -> str:
        return self.infeasibility.error_message()

    def suggest_correction(self) -> str:
        return self.infeasibility.suggest_correction()


@dataclass(kw_only=True)
class EmptyUnderspecified(PlanFailure):
    """
    Raised when an underspecified statement yields no action that succeeds.
    """

    node: StatechartNode
    """
    The node whose statement ran out of actions.
    """

    def error_message(self) -> str:
        return f"{self.node} ran out of actions to try."

    def suggest_correction(self) -> str:
        return "Widen the domains of the statement, or check why its actions fail."


@dataclass(kw_only=True)
class CandidateLimitReached(EmptyUnderspecified):
    """
    Raised when an underspecified step has tried as many candidates as it may without
    one of them succeeding.
    """

    candidate_limit: int
    """
    How many candidates it was allowed to try.
    """

    def error_message(self) -> str:
        return (
            f"{self.node} tried {self.candidate_limit} candidates without one of them "
            f"succeeding."
        )

    def suggest_correction(self) -> str:
        return (
            "Allow more candidates, through the step's own limit or the context's "
            "candidates_to_try, or check whether any candidate can succeed at all."
        )


@dataclass(kw_only=True)
class RobotInCollision(PlanFailure):
    """
    Thrown when the robot is in collision with the environment.
    """

    def error_message(self) -> str:
        return "The robot is in collision with the environment."

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class NavigationGoalNotReachedError(PlanFailure):
    """
    Thrown when the navigation goal is not reached.
    """

    current_pose: Pose3Dimensional
    """
    The current pose of the robot.
    """

    goal_pose: Pose3Dimensional
    """
    The goal pose of the robot.
    """

    def error_message(self) -> str:
        return f"Navigation goal not reached. Current pose: {self.current_pose}, goal pose: {self.goal_pose}"

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class BodyUnfetchable(PlanFailure):
    """
    Raised when a body cannot be fetched from an arm.
    """

    body: Body
    """
    The body that cannot be fetched.
    """

    arm: Arm
    """
    The arm from which the body cannot be fetched.
    """

    def error_message(self) -> str:
        return f"Body {self.body} not fetchable from arm {self.arm}"

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class EndEffectorDidNotReachTarget(PlanFailure):
    """
    Raised when an end effector did not reach its target during a motion.
    """

    end_effector: EndEffector
    """
    The end effector that did not reach its target.
    """

    target: Pose3Dimensional
    """
    The target pose that the end effector did not reach.
    """

    def error_message(self) -> str:
        return f"EndEffector {self.end_effector} did not reach target {self.target}"

    def suggest_correction(self) -> str:
        return ""
