"""Behaviors for dynamic agents in robosuite."""

import numpy as np

try:
    from scenic.simulators.robosuite.actions import *
except ModuleNotFoundError:
    pass    # ignore; error will be caught later if user attempts to run a simulation

behavior _MoveGripperFully(action):
    """Repeat a gripper action until the gripper stops moving.

    Robosuite moves a gripper only part of the way per step, so one action
    does not open or close it.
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
