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

behavior MoveEndEffectorTo(target, tolerance=0.001, arm=None):
    """Move the end effector in a straight line to a point in world coordinates.

    Steers toward ``target`` at up to the controller's maximum speed, slowing
    down within one step's travel of it (for stability), and returns once within ``tolerance``
    metres. The gripper and the end effector's orientation are left as they
    are.

    Raises `ManipulatorTimeout` once the target looks out of reach: when the
    end effector ends up 5 cm farther from it than its closest approach (out
    of reach, robosuite's controller can swing the arm across the table), or
    when its closest approach has not shrunk by a tenth in 3 seconds (it is
    blocked or stuck). Tuned on six arms at 10-50 Hz: no reachable target
    tripped either check.
    """
    if tolerance <= 0:
        raise ValueError(f"tolerance must be positive, not {tolerance}")
    target = Vector(*target)  # also accepts robosuite's numpy positions
    maxStep = 0.05  # metres per step at a command of 1 (OSC_POSE's default)
    window = round(3 / simulation().timestep)  # the arm's pace is set in seconds
    closest = []  # closest approach so far, after each step
    while True:
        error = target - endEffectorPosition(self, arm)
        distance = error.norm()
        if distance < tolerance:
            return
        closest.append(min(distance, closest[-1]) if closest else distance)
        if distance > closest[-1] + 0.05:
            raise ManipulatorTimeout(
                f"MoveEndEffectorTo moving away: {distance * 1000:.1f} mm from the "
                f"target after getting within {closest[-1] * 1000:.1f} mm")
        if len(closest) > window and closest[-1] > 0.9 * closest[-1 - window]:
            raise ManipulatorTimeout(
                f"MoveEndEffectorTo stalled {closest[-1] * 1000:.1f} mm from the target")
        translation = np.clip(worldToArmBase(self, error, arm) / maxStep, -1, 1)
        take MoveEndEffectorAction(translation, arm=arm)
