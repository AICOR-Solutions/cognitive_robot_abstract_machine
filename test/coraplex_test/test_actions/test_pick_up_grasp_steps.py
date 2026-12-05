"""
A pick-up takes hold of its object through the steps of
:meth:`PickUpAction._grasp_steps`, so a pick-up that grasps its object in a way of its
own replaces only those steps.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from coraplex.plans.executors import KinematicallySimulatedPlanExecutor
from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from cramph.context import StatechartContext
from cramph.node import StatechartNode

from ..test_plan_validation import CubeOnTheTable, cube_on_the_table  # noqa: F401
from ...plan_running import statechart_of

# %% a pick-up taking hold in its own way


@dataclass(eq=False, repr=False, kw_only=True)
class PickUpRememberingItsGraspSteps(PickUpAction):
    """
    A pick-up that remembers the grasp steps it was given, as a subclass taking hold in
    its own way would build them.
    """

    grasp_steps: list[StatechartNode] = field(default_factory=list)
    """
    The steps :meth:`_grasp_steps` returned, filled once the pick-up builds its steps.
    """

    def _grasp_steps(self) -> list[StatechartNode]:
        self.grasp_steps = super()._grasp_steps()
        return self.grasp_steps


# %% the grasp steps of a pick-up


def test_a_pick_up_takes_hold_through_its_grasp_steps_then_lifts(
    cube_on_the_table: CubeOnTheTable,
):
    scene = cube_on_the_table
    executor = KinematicallySimulatedPlanExecutor(
        context=StatechartContext.with_extensions(
            world=scene.world, extensions=scene.extensions
        )
    )
    pick_up = PickUpRememberingItsGraspSteps(
        grasp_candidate=scene.top_down_grasp(), arm=scene.tracy.left_arm
    )

    executor.compile(statechart=statechart_of(executor, pick_up))

    steps = pick_up.children
    assert steps[: len(pick_up.grasp_steps)] == pick_up.grasp_steps
    assert len(steps) == len(pick_up.grasp_steps) + 1
