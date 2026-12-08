"""Scenic world model for robosuite.

A scene needs exactly one `Table` and one or more `Robot` objects; every other
object is a `FreeObject` that the robots can manipulate. The simulator builds
a robosuite env from the scene for each simulation. Defaults match robosuite's
Lift task.

Free objects come in three kinds, each sized by its Scenic width, length and
height (so sizes can be random):

* primitives: `Box`, `Ball`, `Cylinder`;
* robosuite's mesh objects: `Bottle`, `Can`, `Lemon`, `Milk`, `Bread`,
  `Cereal`, `SquareNut`, `RoundNut`;
* any MJCF object file: `XMLObject` with ``xmlFile`` set.

Robots support the actions and behaviors automatically imported from
:obj:`scenic.simulators.robosuite.actions` and
:obj:`scenic.simulators.robosuite.behaviors`.

Robosuite's tasks are rebuilt as Scenic scenarios in examples/robosuite/
(lift.scenic, stack.scenic), each recording its task's reward, e.g.
``record (1 if cube.position.z > 0.84 else 0) as reward``.

The model defines these global parameters, whose default values can be overridden
in scenarios using the ``param`` statement or on the command line using the
:option:`--param` option:

Global Parameters:
    render (bool): Whether to open robosuite's on-screen viewer. Default true.
    real_time (bool): Whether to make each step last at least its timestep, so
        the viewer plays at real speed rather than as fast as it can. Default false.

Robosuite simulates physics at 500 Hz, so use a timestep of 1/f seconds for
an f that divides 500 (1, 2, 4, 5, 10, 20, 25, 50, 100, 125, 250 or 500 Hz);
the default is 1/20 s, robosuite's own. Robosuite may simulate less time per
step than Scenic counts for other timesteps, and Scenic warns when it does.
"""

from scenic.simulators.robosuite.behaviors import *

try:
    from scenic.simulators.robosuite.simulator import RobosuiteSimulator    # for use in scenarios
    import robosuite.models.objects as _objects
    import scenic.simulators.robosuite.utils as _utils
except ModuleNotFoundError:
    # to allow generating static scenes without having robosuite installed
    from scenic.core.simulators import SimulatorInterfaceWarning
    import warnings
    warnings.warn('the "robosuite" package is not installed; '
                  'will not be able to run dynamic simulations',
                  SimulatorInterfaceWarning)

    def RobosuiteSimulator(*args, **kwargs):
        """Dummy simulator to allow compilation without the 'robosuite' package.

        :meta private:
        """
        raise RuntimeError('the "robosuite" package is required to run simulations '
                           'from this scenario')

param render = 1
param real_time = 0
simulator RobosuiteSimulator(
    render=bool(globalParameters.render),
    real_time=bool(globalParameters.real_time),
)

class RobosuiteObject:
    """Abstract class for robosuite objects.

    Properties:
        robosuiteObject (dynamic): Set during simulations to the robosuite
            ``Robot`` for a Robot, or the ``MujocoObject`` for a FreeObject
            (None for the Table).
        isRobot (bool): Whether this object is a `Robot`. Default false.
        isTable (bool): Whether this object is the `Table`. Default false.
    """
    robosuiteObject: None
    isRobot: False
    isTable: False

class Robot(RobosuiteObject):
    """A robot, any of robosuite's (``robosuite.ALL_ROBOTS``) but those NOTES.md
    lists as unsupported, which the simulator rejects.

    Its base is the bottom of its Scenic box, so ``new Robot on (x, y, 0)``
    stands it on the floor, and it faces along its yaw like any Scenic object.
    Only the base yaw is used; robot bases cannot be pitched or rolled.

    Properties:
        robosuiteName (str): The robosuite robot type, e.g. ``"Sawyer"``.
        gripper (str): The robosuite gripper type, or ``"default"`` for the
            robot's own.
    """
    robosuiteName: "Panda"
    gripper: "default"
    isRobot: True
    width: 0.2
    length: 0.2
    height: 1.0

class Table(RobosuiteObject):
    """The table top. Defaults are Lift's table: 0.8 x 0.8 x 0.05 m, top at z = 0.8.

    Properties:
        friction (tuple): MuJoCo (sliding, torsional, rolling) friction of the
            table top. Default is Lift's.
    """
    isTable: True
    width: 0.8
    length: 0.8
    height: 0.05
    position: (0, 0, 0.775)
    friction: (1.0, 0.005, 0.0001)

class FreeObject(RobosuiteObject):
    """Abstract class for objects the robots can move (they get a free joint).

    The object's Scenic box (position, width, length, height) is its collision
    geometry's bounding box in MuJoCo. Primitives take their RGB or RGBA
    ``color`` (default red) and the physics properties below; mesh objects
    keep their own textures and physics.

    Properties:
        friction (tuple): Primitives only. MuJoCo (sliding, torsional, rolling)
            friction; a contact uses the larger of its two objects' values.
            Default is MuJoCo's.
        density (float): Primitives only. Density in kg/m^3, which sets the
            mass. Default is robosuite's, water's.
    """

    def robosuiteModel(self, name):
        """The robosuite ``MujocoObject`` for this object, at its Scenic size."""
        raise NotImplementedError

# Primitives

class Box(FreeObject):
    """A box; Lift's cube by default."""
    width: 0.04
    length: 0.04
    height: 0.04
    color: (1, 0, 0, 1)
    friction: (1.0, 0.005, 0.0001)
    density: 1000

    def robosuiteModel(self, name):
        return _objects.BoxObject(name=name, rgba=[*self.color, 1][:4],
                                  friction=self.friction, density=self.density,
                                  size=[self.width / 2, self.length / 2, self.height / 2])

class Ball(FreeObject):
    """A ball; its diameter is its width (length and height follow it)."""
    shape: SpheroidShape()
    width: 0.04
    length: self.width
    height: self.width
    color: (1, 0, 0, 1)
    friction: (1.0, 0.005, 0.0001)
    density: 1000

    def robosuiteModel(self, name):
        return _objects.BallObject(name=name, rgba=[*self.color, 1][:4],
                                   friction=self.friction, density=self.density,
                                   size=[self.width / 2])

class Cylinder(FreeObject):
    """An upright cylinder; its diameter is its width (length follows it)."""
    shape: CylinderShape()
    width: 0.04
    length: self.width
    height: 0.08
    color: (1, 0, 0, 1)
    friction: (1.0, 0.005, 0.0001)
    density: 1000

    def robosuiteModel(self, name):
        return _objects.CylinderObject(name=name, rgba=[*self.color, 1][:4],
                                       friction=self.friction, density=self.density,
                                       size=[self.width / 2, self.height / 2])

# Objects from MJCF files

class XMLObject(FreeObject):
    """An object from an MJCF file, scaled per axis to its width, length and height.

    The file must follow robosuite's object conventions (see
    https://robosuite.ai/docs/modules/objects.html). Give the object's size
    with ``with width ...`` etc.; Scenic cannot read it from the file.

    Properties:
        xmlFile (str): Path to the MJCF file.
    """
    xmlFile: None

    def unscaledModel(self, name):
        """The object at the file's own size."""
        return _objects.MujocoXMLObject(self.xmlFile, name=name)

    def robosuiteModel(self, name):
        model = self.unscaledModel(name)
        size, _ = _utils.collisionBox(model)
        model.set_scale([self.width / size[0], self.length / size[1],
                         self.height / size[2]])
        return model

class RobosuiteXMLObject(XMLObject):
    """One of robosuite's own mesh objects, by class name.

    Default sizes below are each object's unscaled collision box.

    Properties:
        robosuiteClass (str): Class in ``robosuite.models.objects``,
            e.g. ``"BottleObject"``.
    """
    robosuiteClass: None

    def unscaledModel(self, name):
        return getattr(_objects, self.robosuiteClass)(name=name)

class Bottle(RobosuiteXMLObject):
    robosuiteClass: "BottleObject"
    width: 0.0551
    length: 0.0585
    height: 0.16

class Can(RobosuiteXMLObject):
    robosuiteClass: "CanObject"
    width: 0.05
    length: 0.05
    height: 0.08

class Lemon(RobosuiteXMLObject):
    robosuiteClass: "LemonObject"
    width: 0.0675
    length: 0.04
    height: 0.04

class Milk(RobosuiteXMLObject):
    robosuiteClass: "MilkObject"
    width: 0.0397
    length: 0.0397
    height: 0.144

class Bread(RobosuiteXMLObject):
    robosuiteClass: "BreadObject"
    width: 0.048
    length: 0.04
    height: 0.048

class Cereal(RobosuiteXMLObject):
    robosuiteClass: "CerealObject"
    width: 0.1
    length: 0.03
    height: 0.15

class SquareNut(RobosuiteXMLObject):
    """The NutAssembly task's square nut; its handle points along +x."""
    robosuiteClass: "SquareNutObject"
    width: 0.123
    length: 0.0875
    height: 0.02

class RoundNut(RobosuiteXMLObject):
    """The NutAssembly task's round nut; its handle points along +x.

    Its ring is made of rotated boxes, which robosuite cannot scale unevenly,
    so it scales uniformly: set its width and the rest follow.
    """
    robosuiteClass: "RoundNutObject"
    width: 0.1391
    length: self.width * 0.1077 / 0.1391
    height: self.width * 0.02 / 0.1391

    def robosuiteModel(self, name):
        model = self.unscaledModel(name)
        model.set_scale(self.width / 0.1391)
        return model
