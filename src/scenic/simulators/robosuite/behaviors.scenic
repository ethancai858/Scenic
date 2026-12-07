"""Behaviors for dynamic agents in robosuite.

Each behavior acts on the robot's first arm unless given ``arm`` (see
`scenic.simulators.robosuite.actions`). Moves return once the end effector
arrives and never give up on their own: to bound one, use
``do MoveEndEffectorTo(p) for 5 seconds`` or ``do ... until ...``.
"""

import numpy as np

from scenic.simulators.robosuite.actions import *

behavior _MoveGripperFully(action, arm):
    """Repeat a gripper action until robosuite's gripper command reaches its limit.

    Robosuite moves a gripper's command only part of the way per step, so one
    action does not open or close it.
    """
    robot = self.robosuiteObject
    gripper = robot.gripper[robot.arms[0] if arm is None else arm]
    while True:
        before = gripper.current_action.copy()
        take action
        if np.array_equal(gripper.current_action, before):
            return

behavior OpenGripper(arm=None):
    """Open the gripper fully."""
    do _MoveGripperFully(OpenGripperAction(arm), arm)

behavior CloseGripper(arm=None):
    """Close the gripper fully, on whatever is between its fingers."""
    do _MoveGripperFully(CloseGripperAction(arm), arm)

behavior MoveEndEffectorTo(target, tolerance=0.005, arm=None):
    """Move the end effector to a point in world coordinates, keeping the gripper as is.

    Steers straight toward ``target`` at up to the controller's maximum speed,
    slowing down within one step's travel of it, and returns once within
    ``tolerance`` metres.
    """
    maxStep = 0.05  # metres per step at a command of 1 (OSC_POSE's default)
    while True:
        error = target - endEffectorPosition(self, arm)
        if error.norm() < tolerance:
            return
        translation = np.clip(worldToArmBase(self, error, arm) / maxStep, -1, 1)
        take MoveEndEffectorAction(translation, arm=arm)

behavior PickUp(obj, height=0.1, arm=None):
    """Grasp an object at its center from above and lift it ``height`` metres.

    The gripper keeps its orientation (fingers pointing down, for robosuite's
    default pose), so the object must fit between its open fingers.
    """
    grasp = obj.position
    do OpenGripper(arm)
    do MoveEndEffectorTo(grasp + (0, 0, height), arm=arm)
    do MoveEndEffectorTo(grasp, arm=arm)
    do CloseGripper(arm)
    do MoveEndEffectorTo(grasp + (0, 0, height), arm=arm)

behavior PlaceAt(position, height=0.1, arm=None):
    """Lower a held object onto ``position``, let go, and back away upward.

    ``position`` is where the end effector releases the object: for an object
    grasped at its center, as `PickUp` does, where the object's center goes.
    """
    do MoveEndEffectorTo(position + (0, 0, height), arm=arm)
    do MoveEndEffectorTo(position, arm=arm)
    do OpenGripper(arm)
    do MoveEndEffectorTo(position + (0, 0, height), arm=arm)

behavior PickAndPlace(obj, position, height=0.1, arm=None):
    """Pick up ``obj`` and place it with its center at ``position``."""
    do PickUp(obj, height, arm)
    do PlaceAt(position, height, arm)
