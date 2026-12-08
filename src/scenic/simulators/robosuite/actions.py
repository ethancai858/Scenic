"""Actions for agents in the robosuite model.

Arms use robosuite's OSC_POSE controller with delta input, and every command
lasts one step.

A part no action commands this step is not steered. An arm holds up its own
weight, but robosuite sets a delta goal from the hand's measured pose, so
any other load (a held object, a push) moves it, and it stays where it was
pushed: 1 N, about a 100 g object, moved a Panda's hand 2.7 mm in 2 s, and
the offset grows for as long as the load stays. This follows robosuite's
design, where a policy or operator commands every arm every step and
corrects it. A behavior that needs a loaded arm to stay put keeps
commanding it, as `MoveEndEffectorTo` does until it returns. A torso or head
on absolute joint-position control (Tiago's) is held at its start pose, as
robosuite's teleop does, and a gripper holds its last command.

``arm`` names one of the robot's ``robosuiteObject.arms``; it may be left out
only for a one-armed robot.
"""

from __future__ import annotations

import numpy as np
from robosuite.models.grippers.inspire_hands import InspireLeftHand, InspireRightHand

from scenic.core.object_types import Object
from scenic.core.simulators import Action
from scenic.core.vectors import Vector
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


# Hands whose command is a finger pose rather than a nudge: an uncommanded
# step's 0 lets the fingers relax open, so the simulator repeats the last command.
_POSE_HANDS = (InspireLeftHand, InspireRightHand)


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
        agent._partCommands[_arm(agent, self.arm)] = self.delta


class _GripperAction(RobotAction):
    """Move a robot's gripper one step: robosuite moves it by the gripper's
    ``speed`` (0.2 of its range for the Panda) per step toward the command,
    so opening or closing fully takes several steps (the `OpenGripper` and
    `CloseGripper` behaviors). With no gripper action, the gripper holds its
    last command. Dexterous hands (the PandaDex robots' Inspire hands) instead
    take a finger pose (the signs of the hand's ``grasp_qpos``) and move to it
    over about a second; the simulator repeats it until the next gripper
    action.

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
