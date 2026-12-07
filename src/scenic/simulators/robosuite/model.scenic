"""Scenic world model for robosuite.

A scene needs exactly one `Table`, one or more `Robot` objects, and any
number of `Cube` boxes; the simulator builds a robosuite env from it for each
simulation. Defaults match robosuite's Lift task.

Robosuite's tasks are rebuilt as Scenic scenarios in examples/robosuite/
(lift.scenic, stack.scenic), each recording its task's reward, e.g.
``record (1 if cube.position.z > 0.84 else 0) as reward``.
"""

from scenic.simulators.robosuite.behaviors import *

try:
    from scenic.simulators.robosuite.simulator import RobosuiteSimulator
    from scenic.simulators.robosuite.actions import *
except ModuleNotFoundError:
    # to allow generating static scenes without having robosuite installed
    from scenic.core.simulators import SimulatorInterfaceWarning
    import warnings
    warnings.warn('the "robosuite" package is not installed; '
                  'will not be able to run dynamic simulations',
                  SimulatorInterfaceWarning)

    def RobosuiteSimulator(*args, **kwargs):
        raise RuntimeError('the "robosuite" package is required to run simulations '
                           'from this scenario')

param render = True
simulator RobosuiteSimulator(render=globalParameters.render)

class RobosuiteObject:
    """Abstract class for robosuite objects.

    Properties:
        robosuiteObject (dynamic): Set during simulations to the robosuite
            ``Robot`` for a Robot, or the ``BoxObject`` for a Cube
            (None for the Table).
    """
    robosuiteObject: None
    isRobot: False
    isTable: False

class Robot(RobosuiteObject):
    """A robot arm, e.g. Panda.

    Its position is where robosuite places the robot's base (on the floor for
    the default mount), and it faces along its yaw like any Scenic object.
    Only the base yaw is used; robot bases cannot be pitched or rolled.
    ``robosuiteName`` is the robosuite robot type, e.g. ``"Sawyer"``.
    """
    robosuiteName: "Panda"
    gripper: "default"
    isRobot: True
    width: 0.2
    length: 0.2
    height: 1.0

class Table(RobosuiteObject):
    """The table top. Defaults are Lift's table: 0.8 x 0.8 x 0.05 m, top at z = 0.8."""
    isTable: True
    width: 0.8
    length: 0.8
    height: 0.05
    position: (0, 0, 0.775)
    friction: (1.0, 0.005, 0.0001)

class Cube(RobosuiteObject):
    """A free box."""
    width: 0.04
    length: 0.04
    height: 0.04
    rgba: (1, 0, 0, 1)
