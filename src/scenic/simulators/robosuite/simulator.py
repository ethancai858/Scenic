"""Dynamic simulator interface for robosuite.

Each simulation builds a new robosuite env from its scene (`ScenicRobosuiteEnv`):
the Table becomes the arena, Robots are placed where Scenic puts them, and
every other object is a FreeObject that builds its own robosuite object.
Every robot keeps robosuite's default controller (GR1FixedLowerBody gets
GR1's, since its own isn't in pip robosuite): OSC_POSE arms, or for the GR1
humanoids WHOLE_BODY_IK, which must drive the scene's first Robot. Other
controllers are rejected, as are the robots and hands in `_UNSUPPORTED` (see
NOTES.md). A scene needs at least one Robot and exactly one unrotated Table.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING
import warnings

import numpy as np
from robosuite import macros
from robosuite.controllers import load_composite_controller_config
from robosuite.controllers.parts.generic.joint_pos import JointPositionController
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.arenas import TableArena
from robosuite.models.tasks import ManipulationTask

from scenic.core.simulators import Simulation, Simulator, SimulatorInterfaceWarning
from scenic.core.vectors import Vector
from scenic.simulators.robosuite.actions import _endEffectorPose, ikCommand, usesIK
from scenic.simulators.robosuite.utils import (
    collisionBox,
    robosuiteToScenicOrientation,
    robosuiteToScenicPosition,
    scenicToRobosuitePosition,
    scenicToRobosuiteQuaternion,
    scenicToRobosuiteRobotYaw,
)

if TYPE_CHECKING:
    from scenic.core.object_types import Object
    from scenic.core.scenarios import Scene


def _robotsIn(scene: Scene) -> list[Object]:
    return [obj for obj in scene.objects if obj.isRobot]


def _isLoose(obj: Object) -> bool:
    """Loose objects move freely, so their state is read back from MuJoCo
    (everything but robots and the table)."""
    return not (obj.isRobot or obj.isTable)


def _physicsStepsIn(timestep: float) -> int:
    """How many physics steps robosuite runs per env step, as env.step counts them."""
    # Robosuite gets control_freq = 1 / timestep and steps 1 / control_freq,
    # which isn't always the same float as timestep (e.g. 0.11).
    return int((1 / (1 / timestep)) / macros.SIMULATION_TIMESTEP)


def _simulatesExactly(timestep: float) -> bool:
    return math.isclose(_physicsStepsIn(timestep) * macros.SIMULATION_TIMESTEP, timestep)


def _checkTimestep(timestep: float) -> None:
    """Warn about a timestep robosuite would silently shorten.

    Robosuite fills each env step with whole physics steps and drops any
    remainder, so Scenic's clock would run ahead of MuJoCo's.
    """
    if _simulatesExactly(timestep):
        return
    physics = macros.SIMULATION_TIMESTEP
    physicsRate = round(1 / physics)
    steps = _physicsStepsIn(timestep)
    rates = [f for f in range(1, physicsRate + 1) if physicsRate % f == 0]
    slower = [f for f in rates if f < 1 / timestep][-1:]
    faster = [f for f in rates if f > 1 / timestep][:1]
    suggestions = " or ".join(f"1/{f}" for f in slower + faster)
    warnings.warn(
        f"robosuite runs int((1 / control_freq) / {physics:g}) physics steps per "
        f"step, with control_freq = 1 / timestep; for timestep {timestep:g} that is "
        f"{steps}, so each step simulates {steps * physics:g} s, not {timestep:g} s. "
        f"Use timestep = 1/f "
        f"where f divides {physicsRate} (robosuite's physics rate in Hz), "
        f"e.g. {suggestions}",
        SimulatorInterfaceWarning,
    )


_BORROWED_HAND = (
    "a dexterous hand fits only the robot it comes with (GR1, PandaDexRH/LH); "
    "on another robot's wrist its fingers start inside the arm"
)
# Robots and grippers the interface can't drive, with why.
_UNSUPPORTED = {
    "SpotWithArm": "it falls over with its legs uncommanded, in robosuite's own tasks too",
    "SpotArm": "robosuite can't build it",
    "LeggedManipulatorModel": "robosuite can't build it",
    "FourierRightHand": _BORROWED_HAND,
    "FourierLeftHand": _BORROWED_HAND,
    "InspireRightHand": _BORROWED_HAND,
    "InspireLeftHand": _BORROWED_HAND,
}


# Robots whose default controller robosuite's pip package lacks (it lives in
# robosuite.examples), with the robot whose default they get instead.
_CONTROLLER_OF = {"GR1FixedLowerBody": "GR1"}


def _controllerConfig(robotName: str) -> dict:
    """The composite controller config a robot is built with."""
    config = load_composite_controller_config(
        robot=_CONTROLLER_OF.get(robotName, robotName)
    )
    if config["type"] == "WHOLE_BODY_IK":
        # Robosuite's IK moves the joints dq * ik_integration_dt per solve, and
        # dq pulls each joint toward its rest pose by its nullspace weight times
        # its angle: at the default 0.1, 50 times the torso roll's angle, so the
        # torso flips every step (a 4 mm wobble at 10 Hz) unless its 0.02 rad
        # per-solve clip stops it, and that clip leaves the other hand
        # compensating for torso motion that never comes (a 2 cm stray). A
        # smaller dt scales the pull down; the clips keep their per-solve
        # sizes (0.4 rad for the arms, raised to 0.2 for the torso).
        ik = config["composite_controller_specific_configs"]
        ik["ik_integration_dt"] = 0.02
        ik["ik_max_dq"] = 20.0
        ik["ik_max_dq_torso"] = 10.0
    return config


def _checkScene(scene: Scene) -> None:
    """Reject a scene the interface can't build, before robosuite tries."""
    tables = [obj for obj in scene.objects if obj.isTable]
    if len(tables) != 1:
        raise ValueError(f"a robosuite scene needs exactly one Table, not {len(tables)}")
    table = tables[0]
    if (table.yaw, table.pitch, table.roll) != (0, 0, 0):
        raise ValueError("robosuite's table can't be rotated; leave the Table's orientation at 0")
    robots = _robotsIn(scene)
    if not robots:
        raise ValueError("a robosuite scene needs at least one Robot")
    for index, obj in enumerate(robots):
        for name in (obj.robosuiteName, obj.gripper):
            if name in _UNSUPPORTED:
                raise ValueError(f"{name!r} is not supported: {_UNSUPPORTED[name]}")
        _checkArmControllers(obj.robosuiteName, first=index == 0)


def _checkArmControllers(robotName: str, first: bool) -> None:
    """Reject a robot whose default controller the actions can't drive.

    The actions send end-effector pose changes, which OSC_POSE arms read
    directly and WHOLE_BODY_IK (the GR1 humanoids) as absolute poses. The IK
    reads robot0's base frame and grip sites whichever robot it drives, so it
    works only for the scene's first Robot.
    """
    config = _controllerConfig(robotName)
    if config["type"] == "WHOLE_BODY_IK":
        if not first:
            raise ValueError(
                f"robot {robotName!r} must be the scene's first Robot: its "
                "WHOLE_BODY_IK controller reads the first robot's base frame"
            )
        return
    for arm in ("right", "left"):
        part = config["body_parts"].get(arm)
        if part is not None and part["type"] != "OSC_POSE":
            raise ValueError(
                f"robot {robotName!r} has a {part['type']} {arm} arm under "
                f"{config['type']}; only OSC_POSE arms and WHOLE_BODY_IK are supported"
            )


class ScenicRobosuiteEnv(ManipulationEnv):
    """A robosuite env whose model is built from a Scenic scene.

    Robosuite builds the MuJoCo model in ``_load_model``, which the env's
    constructor calls; robosuite's own tasks override it the same way.
    """

    def __init__(self, scene: Scene, **kwargs) -> None:
        self.scene = scene
        super().__init__(**kwargs)

    def _load_model(self) -> None:
        super()._load_model()  # loads the robots

        self.robotFor = dict(zip(_robotsIn(self.scene), self.robots))
        for obj, robot in self.robotFor.items():
            # Scenic positions the robot's box center; robosuite, its base,
            # which for the GR1 humanoids is the pelvis, 0.95 m up.
            baseHeight = robot.robot_model.base_xpos_offset["empty"][2]
            base = obj.position - (0, 0, obj.height / 2 - baseHeight)
            robot.robot_model.set_base_xpos(scenicToRobosuitePosition(base))
            robot.robot_model.set_base_ori([0, 0, scenicToRobosuiteRobotYaw(obj.yaw)])

        table = next(obj for obj in self.scene.objects if obj.isTable)
        arena = TableArena(
            table_full_size=(table.width, table.length, table.height),
            table_friction=table.friction,
            table_offset=scenicToRobosuitePosition(
                table.position + (0, 0, table.height / 2)  # top of the table
            ),
        )

        self.freeObjects = {
            obj: obj.robosuiteModel(f"object{i}")
            for i, obj in enumerate(self.scene.objects)
            if _isLoose(obj)
        }
        # Scenic positions an object's box center; robosuite, its root body.
        self.boxCenters = {
            obj: Vector(*collisionBox(model)[1])
            for obj, model in self.freeObjects.items()
        }

        self.model = ManipulationTask(
            mujoco_arena=arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=list(self.freeObjects.values()),
        )

    def reward(self, action=None) -> float:
        return 0.0  # scenarios record their own reward


class RobosuiteSimulator(Simulator):
    """The robosuite simulator; each simulation builds its own env.

    Args:
        render (bool): Whether to open an on-screen viewer.
    """

    def __init__(self, render: bool = True) -> None:
        super().__init__()
        self.render = render

    def createSimulation(self, scene: Scene, **kwargs) -> RobosuiteSimulation:
        return RobosuiteSimulation(scene, render=self.render, **kwargs)


class RobosuiteSimulation(Simulation):
    """Subclass of `Simulation` for robosuite."""

    def __init__(
        self, scene: Scene, *, render: bool, timestep: float | None, **kwargs
    ) -> None:
        self.render = render
        self.env = None
        timestep = 0.05 if timestep is None else timestep  # robosuite's 20 Hz
        _checkTimestep(timestep)
        _checkScene(scene)
        super().__init__(scene, timestep=timestep, **kwargs)

    def setup(self) -> None:
        robots = _robotsIn(self.scene)
        self.env = ScenicRobosuiteEnv(
            self.scene,
            robots=[obj.robosuiteName for obj in robots],
            gripper_types=[obj.gripper for obj in robots],
            controller_configs=[_controllerConfig(obj.robosuiteName) for obj in robots],
            has_renderer=self.render,
            has_offscreen_renderer=False,
            use_camera_obs=False,
            control_freq=1 / self.timestep,
            ignore_done=True,  # Scenic decides when an episode ends
            hard_reset=False,  # the env is built for this scene; don't rebuild it
        )
        self.env.reset()  # robosuite starts every episode with reset()
        # Sent for each part with no command this step; actions update them.
        self.holdCommands = {robot: self._startHold(robot) for robot in self.env.robots}
        # Parts on delta joint-position control (GR1FloatingBody's torso and
        # head) read 0 as "stay where you are", which lets the arms drag them
        # along; step() steers them back to these start poses instead.
        self.jointStarts = {
            robot: {
                part: (controller, self.env.sim.data.qpos[controller.qpos_index].copy())
                for part, controller in robot.composite_controller.part_controllers.items()
                if isinstance(controller, JointPositionController)
                and controller.input_type == "delta"
            }
            for robot in self.env.robots
            if not usesIK(robot)  # WHOLE_BODY_IK drives these parts itself
        }
        super().setup()  # calls createObjectInSimulator for each object

    def _startHold(self, robot) -> dict[str, np.ndarray]:
        """Commands holding a robot's parts that read robosuite's 0 as a target."""
        if usesIK(robot):
            # Its arms take absolute poses (and move the torso): hold the hands.
            return {
                arm: ikCommand(robot, *_endEffectorPose(robot, arm)) for arm in robot.arms
            }
        # Parts on absolute joint-position control (Tiago's torso and head)
        # read an uncommanded step's 0 as "go to 0", so hold their start pose.
        return {
            part: self.env.sim.data.qpos[controller.qpos_index].copy()
            for part, controller in robot.composite_controller.part_controllers.items()
            if getattr(controller, "input_type", None) == "absolute"
        }

    def createObjectInSimulator(self, obj: Object) -> None:
        # Robots and the table are already in the env's model.
        if obj.isRobot:
            obj.robosuiteObject = self.env.robotFor[obj]
            # This step's commands per robot part ("right", "right_gripper", ...),
            # filled by actions; a part with no command gets robosuite's 0, or
            # its hold command (joint-position parts, IK arms, and dexterous
            # hands).
            obj._partCommands = {}
            return
        if obj.isTable:
            return

        model = self.env.freeObjects[obj]
        obj.robosuiteObject = model
        center = self.env.boxCenters[obj].rotatedBy(obj.orientation)
        qpos = np.concatenate(
            [
                scenicToRobosuitePosition(obj.position - center),
                scenicToRobosuiteQuaternion(obj.orientation),
            ]
        )
        self.env.sim.data.set_joint_qpos(model.joints[0], qpos)
        self.env.sim.forward()

    def step(self) -> None:
        qpos = self.env.sim.data.qpos
        for robot, starts in self.jointStarts.items():
            for part, (controller, start) in starts.items():
                # A delta command of 1 moves output_max (symmetric by default).
                offset = (start - qpos[controller.qpos_index]) / controller.output_max
                self.holdCommands[robot][part] = np.clip(offset, -1, 1)
        robots = self.env.robotFor  # in env.robots order, as env.step expects
        action = np.concatenate(
            [
                robot.create_action_vector(self.holdCommands[robot] | obj._partCommands)
                for obj, robot in robots.items()
            ]
        )
        for obj in robots:
            obj._partCommands = {}  # like robosuite, every command lasts one step
        self.env.step(action)  # also refreshes the viewer when render=True

    def getProperties(self, obj: Object, properties: set[str]) -> dict[str, object]:
        if not _isLoose(obj):
            # Robot bases and the table are fixed in place.
            return {prop: getattr(obj, prop) for prop in properties}

        data = self.env.sim.data
        body = obj.robosuiteObject.root_body
        orientation = robosuiteToScenicOrientation(data.get_body_xquat(body))
        yaw, pitch, roll = obj.parentOrientation.localAnglesFor(orientation)
        center = self.env.boxCenters[obj].rotatedBy(orientation)
        angularVelocity = data.get_body_xvelr(body)
        velocity = robosuiteToScenicPosition(
            data.get_body_xvelp(body) + np.cross(angularVelocity, center)
        )
        angularVelocity = robosuiteToScenicPosition(angularVelocity)
        return dict(
            position=robosuiteToScenicPosition(data.get_body_xpos(body)) + center,
            velocity=velocity,
            speed=velocity.norm(),
            angularVelocity=angularVelocity,
            angularSpeed=angularVelocity.norm(),
            yaw=yaw,
            pitch=pitch,
            roll=roll,
        )

    def destroy(self) -> None:
        if self.env is not None:  # None if setup failed before making it
            self.env.close()
