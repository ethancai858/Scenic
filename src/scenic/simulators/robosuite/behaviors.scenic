"""Behaviors for dynamic agents in robosuite."""

import numpy as np

from scenic.simulators.robosuite.actions import *

behavior _MoveGripperFully(action):
    """Repeat a gripper action until robosuite's gripper command reaches its limit.

    Robosuite moves a gripper's command only part of the way per step, so one
    action does not open or close it.
    """
    gripper = self.robosuiteObject.gripper[self.robosuiteObject.arms[0]]
    while True:
        before = gripper.current_action.copy()
        take action
        if np.array_equal(gripper.current_action, before):
            return

behavior OpenGripper():
    """Open the gripper fully."""
    do _MoveGripperFully(OpenGripperAction())

behavior CloseGripper():
    """Close the gripper fully."""
    do _MoveGripperFully(CloseGripperAction())
