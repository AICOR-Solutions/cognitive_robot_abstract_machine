"""
Finding what a graspable object rests on, where it stands or where it is to be set down:

a table's top, a container's floor, two cradles holding it at its ends.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Pose3Dimensional,
)
from semantic_digital_twin.robots.tracy import Tracy
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
from semantic_digital_twin.specifications.connections import (
    Connection6DoFSpecification,
)
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import Box, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body
from semantic_digital_twin.world_description.connections import Connection6DoF
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName

# %% a table, a tote on it and a part


@dataclass(kw_only=True)
class PartOnATable:
    """
    A table, a tote standing on it and a small flat part lying on the table.
    """

    world: World
    """
    The world holding them.
    """

    table: Body
    """
    The table, its top :attr:`table_height` high.
    """

    tote: Body
    """
    An open box of a floor and four walls standing on the table.
    """

    part: IsGraspable
    """
    The part, lying on the table beside the tote.
    """

    table_height: float = 0.75
    """
    The height of the table's top, in metres.
    """

    tote_floor_thickness: float = 0.017
    """
    The thickness of the tote's floor, in metres.
    """


def box_at(*, size: tuple[float, float, float], x: float, y: float, z: float) -> Box:
    """
    :return: A box of `size` whose centre stands at x, y, z in its body's frame.
    """
    return Box(
        scale=Scale(x=size[0], y=size[1], z=size[2]),
        origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=x, y=y, z=z),
    )


@pytest.fixture
def part_on_a_table() -> PartOnATable:
    world = World.create_with_root_body(root_body_name="map")
    table_height = 0.75
    table = BodySpecification.box(
        name="table",
        scale=Scale(x=0.6, y=1.2, z=0.04),
        origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(z=-0.02),
    ).spawn(
        world=world,
        parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=1.0, y=0, z=table_height
        ),
    )
    walls = [
        box_at(size=(0.018, 0.3, 0.13), x=x, y=0, z=0.065) for x in (-0.09, 0.09)
    ] + [box_at(size=(0.16, 0.027, 0.13), x=0, y=y, z=0.065) for y in (-0.135, 0.135)]
    tote_shapes = [box_at(size=(0.17, 0.25, 0.017), x=0, y=0, z=0.0085), *walls]
    tote = Body(
        name=PrefixedName(name="tote"),
        collision=ShapeCollection(shapes=tote_shapes),
        visual=ShapeCollection(shapes=tote_shapes),
    )
    with world.modify_world():
        world.add_connection(
            connection=Connection6DoF.create_with_dofs(
                world=world, parent=world.root, child=tote
            )
        )
    tote.parent_connection.origin = (
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=1.0, y=0.3, z=table_height, reference_frame=world.root
        )
    )
    part = BodySpecification.box(
        name="part",
        scale=Scale(x=0.015, y=0.015, z=0.0065),
        origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(z=0.00325),
        connection_specification=Connection6DoFSpecification(),
    ).spawn(
        world=world,
        parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=0.9, y=-0.1, z=table_height
        ),
    )
    with world.modify_world():
        graspable = IsGraspable(root=part)
        world.add_semantic_annotation(semantic_annotation=graspable)
    return PartOnATable(world=world, table=table, tote=tote, part=graspable)


# %% where it stands


def test_a_part_lying_on_a_table_rests_on_the_table(part_on_a_table: PartOnATable):
    scene = part_on_a_table

    supports = scene.part.find_supporting_bodies(
        root_pose=Pose3Dimensional(reference_frame=scene.part.root)
    )

    assert supports == [scene.table]


def test_a_part_held_above_the_table_rests_on_nothing(part_on_a_table: PartOnATable):
    scene = part_on_a_table
    above = Pose3Dimensional.from_xyz_rpy(
        x=0.9, y=-0.1, z=scene.table_height + 0.02, reference_frame=scene.world.root
    )

    assert scene.part.find_supporting_bodies(root_pose=above) == []


def test_a_part_beside_a_body_does_not_rest_on_it(part_on_a_table: PartOnATable):
    """
    The tote's wall reaches past the part's underside beside it, not up to it.
    """
    scene = part_on_a_table
    beside_the_wall = Pose3Dimensional.from_xyz_rpy(
        x=1.0 - 0.09 - 0.009 - 0.0076,
        y=0.3,
        z=scene.table_height,
        reference_frame=scene.world.root,
    )

    assert scene.part.find_supporting_bodies(root_pose=beside_the_wall) == [scene.table]


# %% where it is to be set down


def test_a_part_set_down_into_a_tote_rests_on_its_floor_alone(
    part_on_a_table: PartOnATable,
):
    scene = part_on_a_table
    on_the_floor = Pose3Dimensional.from_xyz_rpy(
        z=scene.tote_floor_thickness, reference_frame=scene.tote
    )

    assert scene.part.find_supporting_bodies(root_pose=on_the_floor) == [scene.tote]


def test_a_part_set_down_across_two_cradles_rests_on_both(
    part_on_a_table: PartOnATable,
):
    scene = part_on_a_table
    cradles = [
        BodySpecification.box(
            name=f"cradle_{index}",
            scale=Scale(x=0.04, y=0.004, z=0.04),
            origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(z=0.02),
        ).spawn(
            world=scene.world,
            parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=0.8, y=y, z=scene.table_height
            ),
        )
        for index, y in enumerate((-0.005, 0.005))
    ]
    across = Pose3Dimensional.from_xyz_rpy(
        x=0.8, y=0, z=scene.table_height + 0.04, reference_frame=scene.world.root
    )

    assert set(scene.part.find_supporting_bodies(root_pose=across)) == set(cradles)


# %% the box around the object


def test_the_box_around_a_part_stays_where_the_part_stands_however_often_it_is_read(
    part_on_a_table: PartOnATable,
):
    scene = part_on_a_table
    where_it_stands = Pose3Dimensional(reference_frame=scene.part.root)

    first = scene.part.collision_bounds(root_pose=where_it_stands)
    second = scene.part.collision_bounds(root_pose=where_it_stands)

    assert second == pytest.approx(first)
    assert first[0] == pytest.approx([0.9 - 0.0075, -0.1 - 0.0075, scene.table_height])


# %% flat supports


def test_a_part_on_a_table_rests_on_a_flat_body(part_on_a_table: PartOnATable):
    scene = part_on_a_table

    supports = scene.part.find_flat_supporting_bodies(
        root_pose=Pose3Dimensional(reference_frame=scene.part.root)
    )

    assert supports == [scene.table]


def test_a_tote_whose_walls_rise_above_its_floor_is_no_flat_support(
    part_on_a_table: PartOnATable,
):
    scene = part_on_a_table
    on_the_floor = Pose3Dimensional.from_xyz_rpy(
        z=scene.tote_floor_thickness, reference_frame=scene.tote
    )

    assert scene.part.find_flat_supporting_bodies(root_pose=on_the_floor) == []


# %% the table a robot is mounted on


def part_on_tracy(*, world: World, z: float) -> IsGraspable:
    """
    :return: A small part standing in front of Tracy, its underside at height `z`.
    """
    part = BodySpecification.box(
        name="part",
        scale=Scale(x=0.015, y=0.015, z=0.0065),
        origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(z=0.00325),
        connection_specification=Connection6DoFSpecification(),
    ).spawn(
        world=world,
        parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=0.75, y=-0.2, z=z
        ),
    )
    with world.modify_world():
        graspable = IsGraspable(root=part)
        world.add_semantic_annotation(semantic_annotation=graspable)
    return graspable


def test_a_part_on_the_table_a_robot_is_mounted_on_rests_on_it(tracy_world_copy):
    [tracy] = tracy_world_copy.get_semantic_annotations_by_type(
        semantic_annotation_type=Tracy
    )
    part = part_on_tracy(world=tracy_world_copy, z=tracy.table.top_z)

    supports = part.find_supporting_bodies(
        root_pose=Pose3Dimensional(reference_frame=part.root)
    )

    assert supports == [tracy.table.root]


def test_a_part_on_another_body_of_a_robot_rests_on_nothing(tracy_world_copy):
    [tracy] = tracy_world_copy.get_semantic_annotations_by_type(
        semantic_annotation_type=Tracy
    )
    top = max(
        (
            box
            for body in tracy.right_arm.end_effector.bodies_with_collision
            for box in body.collision.bounding_box_collection_in_frame(
                reference_frame=tracy_world_copy.root
            )
        ),
        key=lambda box: box.max_z,
    )
    on_the_gripper = Pose3Dimensional.from_xyz_rpy(
        x=(top.min_x + top.max_x) / 2,
        y=(top.min_y + top.max_y) / 2,
        z=top.max_z,
        reference_frame=tracy_world_copy.root,
    )
    part = part_on_tracy(world=tracy_world_copy, z=tracy.table.top_z)

    assert part.find_supporting_bodies(root_pose=on_the_gripper) == []
