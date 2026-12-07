"""Behaviors for dynamic agents in robosuite.

Generic manipulator primitives: ``arm`` is as for the actions (needed only if
the robot has more than one). Scenario-level behaviors should compose these
with ``do ...`` so the overall task, such as where to grasp an object, is
visible in the scenario file.
"""

import numpy as np

from scenic.simulators.robosuite.actions import *
from scenic.simulators.robosuite.actions import _arm

behavior _MoveGripperFully(action, arm):
    """Repeat a gripper action until robosuite's gripper command reaches its limit.

    Robosuite moves a gripper's command only part of the way per step, so one
    action does not open or close it.
    """
    gripper = self.robosuiteObject.gripper[_arm(self, arm)]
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

behavior MoveEndEffectorTo(target, tolerance=0.005, maxSteps=200, arm=None):
    """Move the end effector in a straight line to a point in world coordinates.

    Steers toward ``target`` at up to the controller's maximum speed, slowing
    down within one step's travel of it, and returns once within ``tolerance``
    metres. The gripper and the end effector's orientation are left as they
    are. Raises `ManipulatorTimeout` if not there after ``maxSteps`` steps.
    """
    maxStep = 0.05  # metres per step at a command of 1 (OSC_POSE's default)
    for step in range(maxSteps + 1):
        error = target - endEffectorPosition(self, arm)
        if error.norm() < tolerance:
            return
        if step == maxSteps:
            raise ManipulatorTimeout(
                f"MoveEndEffectorTo did not arrive within {maxSteps} steps")
        translation = np.clip(worldToArmBase(self, error, arm) / maxStep, -1, 1)
        take MoveEndEffectorAction(translation, arm=arm)
