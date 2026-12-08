"""Scenic shapes for robosuite robots: their exact collision geometry.

Each supported robot's mesh, with its default gripper, ships in ``meshes/``
(built by `robot_meshes`); a robot with another gripper has its mesh built on
first use, which takes a few seconds. The meshes have 10,000 to 50,000 faces,
so checking a robot against a nearby object costs more than checking two
boxes.
"""

from __future__ import annotations

import bz2
import functools
from pathlib import Path

import trimesh

from scenic.core.distributions import distributionFunction
from scenic.core.shapes import MeshShape
from scenic.core.vectors import Vector


def meshPath(robotName: str) -> Path:
    """Where a robot's shipped mesh (default gripper) is."""
    return Path(__file__).parent / "meshes" / f"{robotName}.obj.bz2"


@functools.cache
def _robotMesh(robotName: str, gripper: str) -> trimesh.Trimesh:
    if meshPath(robotName).exists() and gripper == "default":
        with bz2.open(meshPath(robotName), "rt") as file:
            return trimesh.load(file, file_type="obj", force="mesh", process=False)
    # Imported here so that static scenes need no robosuite.
    from scenic.simulators.robosuite.simulator import _UNSUPPORTED

    for name in (robotName, gripper):
        if name in _UNSUPPORTED:
            raise ValueError(f"{name!r} is not supported: {_UNSUPPORTED[name]}")
    if not meshPath(robotName).exists():
        raise ValueError(f"{robotName!r} is not a robot the interface supports")
    from scenic.simulators.robosuite.robot_meshes import buildRobotMesh

    return buildRobotMesh(robotName, gripper)


@functools.cache
def _robotShape(robotName: str, gripper: str) -> MeshShape:
    return MeshShape(_robotMesh(robotName, gripper))


@distributionFunction(valueType=MeshShape)
def robotShape(robotName: str, gripper: str = "default") -> MeshShape:
    """A robot's shape, which `MeshShape` centers on its bounding box."""
    return _robotShape(robotName, gripper)


@distributionFunction(valueType=Vector)
def centerToRobosuiteBase(robotName: str, gripper: str = "default") -> Vector:
    """From the center of a robot's shape to its robosuite base point, in the
    robot's Scenic frame."""
    low, high = _robotMesh(robotName, gripper).bounds
    return Vector(*(-(low + high) / 2))
