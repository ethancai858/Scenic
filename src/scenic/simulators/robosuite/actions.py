"""Actions for agents in the robosuite model.

Every arm uses robosuite's OSC_POSE controller with delta input, and every
command lasts one step. Actions act on the robot's first arm unless given
``arm``, one of the robot's ``robosuiteObject.arms`` (``"right"``, or
``"left"`` on a bimanual robot).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from scenic.core.simulators import Action
from scenic.core.vectors import Vector

if TYPE_CHECKING:
    from scenic.core.object_types import Object
    from scenic.simulators.robosuite.simulator import RobosuiteSimulation


def _arm(agent: Object, arm: str | None) -> str:
    return agent.robosuiteObject.arms[0] if arm is None else arm


def endEffectorPosition(agent: Object, arm: str | None = None) -> Vector:
    """Where a robot's end effector (its gripper's grip site) is, in world coordinates."""
    robot = agent.robosuiteObject
    return Vector(*robot.sim.data.site_xpos[robot.eef_site_id[_arm(agent, arm)]])


def worldToArmBase(agent: Object, vector, arm: str | None = None) -> np.ndarray:
    """Rotate a world-frame vector into the frame an arm's commands are in.

    OSC_POSE reads its deltas in the arm's base frame, which turns with the
    robot's yaw.
    """
    controller = agent.robosuiteObject.composite_controller
    _, rotation = controller.get_controller_base_pose(_arm(agent, arm))
    return rotation.T.dot(np.array(list(vector), dtype=float))


class RobotAction(Action):
    """An action for one arm of a robot."""

    def __init__(self, arm: str | None = None) -> None:
        self.arm = arm

    def canBeTakenBy(self, agent: Object) -> bool:
        return agent.isRobot and (
            self.arm is None or self.arm in agent.robosuiteObject.arms
        )


class MoveEndEffectorAction(RobotAction):
    """Move a robot's end effector for one step (robosuite OSC_POSE, delta input).

    Args:
        translation: (dx, dy, dz) in the arm's base frame (+x is the robot's
            forward), each in [-1, 1]; 1 is the controller's maximum, 0.05 m
            per step by default. Larger values are clipped.
        rotation: axis-angle (ax, ay, az) in the arm's base frame, each in
            [-1, 1]; 1 is 0.5 rad per step by default.
        arm: The arm to move; the robot's first by default.
    """

    def __init__(
        self,
        translation: tuple[float, float, float],
        rotation: tuple[float, float, float] = (0, 0, 0),
        arm: str | None = None,
    ) -> None:
        super().__init__(arm)
        self.delta = np.array([*translation, *rotation], dtype=float)

    def applyTo(self, agent: Object, simulation: RobosuiteSimulation) -> None:
        agent._partCommands[_arm(agent, self.arm)] = self.delta


class _GripperAction(RobotAction):
    """Move a robot's gripper one step: robosuite moves it by the gripper's
    ``speed`` (0.2 of its range for the Panda) per step toward the command,
    so opening or closing fully takes several steps (the `OpenGripper` and
    `CloseGripper` behaviors). With no gripper action, the gripper holds its
    last command.

    Args:
        arm: The arm whose gripper to move; the robot's first by default.
    """

    command = None  # robosuite's gripper input: 1 closes, -1 opens

    def applyTo(self, agent: Object, simulation: RobosuiteSimulation) -> None:
        arm = _arm(agent, self.arm)
        command = np.full(agent.robosuiteObject.gripper[arm].dof, self.command)
        agent._partCommands[f"{arm}_gripper"] = command


class OpenGripperAction(_GripperAction):
    command = -1.0


class CloseGripperAction(_GripperAction):
    command = 1.0
