"""Actions for agents in the robosuite model.

Arms use robosuite's OSC_POSE controller with delta input, and every command
lasts one step; the GR1 humanoids' WHOLE_BODY_IK controller takes absolute
poses instead, which `MoveEndEffectorAction` computes from the same delta.
``arm`` names one of the robot's ``robosuiteObject.arms``; it may be left out
only for a one-armed robot.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from robosuite.controllers.composite.composite_controller import WholeBodyIK
from robosuite.models.grippers.fourier_hands import FourierLeftHand, FourierRightHand
from robosuite.models.grippers.inspire_hands import InspireLeftHand, InspireRightHand
import robosuite.utils.transform_utils as T

from scenic.core.simulators import Action
from scenic.core.vectors import Vector

if TYPE_CHECKING:
    from scenic.core.object_types import Object
    from scenic.simulators.robosuite.simulator import RobosuiteSimulation


class ManipulatorTimeout(Exception):
    """Raised when a move gives up on reaching its target."""


def _arm(agent: Object, arm: str | None) -> str:
    """The arm a command is for: ``arm`` if given, else the robot's only arm."""
    arms = agent.robosuiteObject.arms
    if arm is not None:
        if arm not in arms:
            raise ValueError(f"robot has no arm {arm!r}; its arms are {arms}")
        return arm
    if len(arms) > 1:
        raise ValueError(f"robot has arms {arms}; say which with arm=")
    return arms[0]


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


# What a command of 1 means: OSC_POSE's default goal offset, used for IK arms too.
_MAX_TRANSLATION = 0.05  # metres
_MAX_ROTATION = 0.5  # radians
# Robosuite's IK reads poses in this body's frame whichever robot it drives, so
# the simulator accepts an IK robot only as the scene's first.
_IK_BASE = "robot0_base"
# Hands whose command is a finger pose rather than a nudge: an uncommanded
# step's 0 lets the fingers relax open, so the simulator repeats the last command.
_POSE_HANDS = (FourierLeftHand, FourierRightHand, InspireLeftHand, InspireRightHand)


def usesIK(robot) -> bool:
    """Whether a robosuite robot's arms take absolute poses (WHOLE_BODY_IK)."""
    return isinstance(robot.composite_controller, WholeBodyIK)


def _endEffectorPose(robot, arm: str) -> tuple[np.ndarray, np.ndarray]:
    """An arm's grip site position and rotation matrix, in world coordinates."""
    site = robot.eef_site_id[arm]
    data = robot.sim.data
    return data.site_xpos[site].copy(), data.site_xmat[site].reshape(3, 3).copy()


def _ikBase(robot) -> tuple[np.ndarray, np.ndarray]:
    body = robot.sim.model.body_name2id(_IK_BASE)
    data = robot.sim.data
    return data.body_xpos[body], data.body_xmat[body].reshape(3, 3)


def ikCommand(robot, position: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """A world-frame pose as WHOLE_BODY_IK input: position and axis-angle in its
    base frame."""
    basePosition, baseRotation = _ikBase(robot)
    return np.concatenate(
        [
            baseRotation.T @ (position - basePosition),
            T.quat2axisangle(T.mat2quat(baseRotation.T @ rotation)),
        ]
    )


def _ikRotation(robot, command: np.ndarray) -> np.ndarray:
    """The world-frame rotation matrix of a WHOLE_BODY_IK command."""
    _, baseRotation = _ikBase(robot)
    return baseRotation @ T.quat2mat(T.axisangle2quat(command[3:]))


class RobotAction(Action):
    """An action for one arm of a robot."""

    def __init__(self, arm: str | None = None) -> None:
        self.arm = arm

    def canBeTakenBy(self, agent: Object) -> bool:
        if not agent.isRobot:
            return False
        arms = agent.robosuiteObject.arms
        return self.arm in arms if self.arm is not None else len(arms) == 1


class MoveEndEffectorAction(RobotAction):
    """Move a robot's end effector for one step (robosuite OSC_POSE, delta input).

    For a WHOLE_BODY_IK robot (the GR1 humanoids), the action sends the
    absolute pose OSC_POSE would aim for, at the same scale: the translation
    ahead of the end effector, but the rotation turned from the arm's last
    target orientation, since the hand's own lags as the IK moves the torso
    and turning from it would drift. The arm holds that pose until its next
    command.

    Args:
        translation: (dx, dy, dz) in the arm's base frame (+x is the arm
            base's forward: the robot's forward, except Baxter's arms, which
            point 45 deg outward), each in [-1, 1]; larger values are clipped.
            1 sets the controller's goal 0.05 m ahead of the end effector by
            default; the arm follows at its own pace, about 0.25 m/s for the
            Panda at any timestep.
        rotation: axis-angle (ax, ay, az) in the arm's base frame, each in
            [-1, 1]; 1 sets the goal 0.5 rad ahead by default, and the arm
            turns well short of that in one step.
        arm: The arm to move; needed only if the robot has more than one.
    """

    def __init__(
        self,
        translation: tuple[float, float, float],
        rotation: tuple[float, float, float] = (0, 0, 0),
        arm: str | None = None,
    ) -> None:
        super().__init__(arm)
        if len(translation) != 3 or len(rotation) != 3:
            raise ValueError(
                f"translation and rotation need 3 components each, not "
                f"{len(translation)} and {len(rotation)}"
            )
        self.delta = np.array([*translation, *rotation], dtype=float)

    def applyTo(self, agent: Object, simulation: RobosuiteSimulation) -> None:
        robot = agent.robosuiteObject
        arm = _arm(agent, self.arm)
        if not usesIK(robot):
            agent._partCommands[arm] = self.delta
            return
        delta = np.clip(self.delta, -1, 1)  # as OSC_POSE clips its input
        _, armRotation = robot.composite_controller.get_controller_base_pose(arm)
        position, _ = _endEffectorPose(robot, arm)
        position += armRotation @ (delta[:3] * _MAX_TRANSLATION)
        turn = T.quat2mat(T.axisangle2quat(armRotation @ (delta[3:] * _MAX_ROTATION)))
        held = simulation.holdCommands[robot][arm]
        command = ikCommand(robot, position, turn @ _ikRotation(robot, held))
        simulation.holdCommands[robot][arm] = command
        agent._partCommands[arm] = command


class _GripperAction(RobotAction):
    """Move a robot's gripper one step: robosuite moves it by the gripper's
    ``speed`` (0.2 of its range for the Panda) per step toward the command,
    so opening or closing fully takes several steps (the `OpenGripper` and
    `CloseGripper` behaviors). With no gripper action, the gripper holds its
    last command. Dexterous hands (GR1's Fourier hands, the PandaDex robots'
    Inspire hands) instead take a finger pose (the signs of the hand's
    ``grasp_qpos``) and move to it over about a second; the simulator repeats
    it until the next gripper action.

    Args:
        arm: The arm whose gripper to move; needed only if the robot has
            more than one.
    """

    command = None  # robosuite's gripper input: 1 closes, -1 opens

    def applyTo(self, agent: Object, simulation: RobosuiteSimulation) -> None:
        robot = agent.robosuiteObject
        arm = _arm(agent, self.arm)
        gripper = robot.gripper[arm]
        part = f"{arm}_gripper"
        if isinstance(gripper, _POSE_HANDS):
            command = np.sign(gripper.grasp_qpos[self.command])
            simulation.holdCommands[robot][part] = command
        else:
            command = np.full(gripper.dof, self.command)
        agent._partCommands[part] = command


class OpenGripperAction(_GripperAction):
    """Open a robot's gripper for one step."""

    command = -1.0


class CloseGripperAction(_GripperAction):
    """Close a robot's gripper for one step."""

    command = 1.0
