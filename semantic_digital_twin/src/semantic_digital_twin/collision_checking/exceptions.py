"""
Exceptions raised while checking the world for collisions.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from typing_extensions import TYPE_CHECKING

from semantic_digital_twin.exceptions import UsageError

if TYPE_CHECKING:
    from semantic_digital_twin.world_description.world_entity import Body

# %% the distances of a pair of bodies


class CollisionDistance(StrEnum):
    """
    A distance a rule avoiding collisions sets for a pair of bodies.
    """

    BUFFER_ZONE = "buffer-zone distance"
    """
    How far apart the bodies are kept where they can be.
    """

    VIOLATED = "violated distance"
    """
    How near the bodies may come before they count as colliding.
    """


@dataclass(kw_only=True)
class NoCollisionRuleForBodies(UsageError, ValueError):
    """
    Raised when a distance of a pair of bodies is asked that no rule avoiding collisions
    sets.
    """

    body_a: Body
    """
    The first body of the pair.
    """

    body_b: Body
    """
    The second body of the pair.
    """

    distance: CollisionDistance
    """
    The distance asked.
    """

    def error_message(self) -> str:
        return (
            f"No rule avoiding collisions sets the {self.distance} of "
            f"{self.body_a.name} and {self.body_b.name}."
        )

    def suggest_correction(self) -> str:
        return (
            "Ask for a pair of bodies a rule avoiding collisions checks, or add such a "
            "rule to the collision manager."
        )
