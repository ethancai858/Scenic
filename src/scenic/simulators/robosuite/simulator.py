"""Dynamic simulator interface for robosuite.

Each simulation builds a new robosuite env from its scene (`ScenicRobosuiteEnv`):
the Table becomes the arena, Robots are placed where Scenic puts them, and
every other object is a FreeObject that builds its own robosuite object.
Every robot keeps robosuite's default controller; robots whose arms aren't
OSC_POSE are rejected, as are the robots and hands in `_UNSUPPORTED`, the GR1
humanoids among them (see NOTES.md). A scene needs at least one Robot and
exactly one unrotated Table.
"""

from __future__ import annotations

import math
import time
import warnings

import numpy as np
from robosuite import macros
from robosuite.controllers import load_composite_controller_config
from robosuite.controllers.parts.generic.joint_pos import JointPositionController
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.arenas import TableArena
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.mjcf_utils import array_to_string

from scenic.core.object_types import Object
from scenic.core.scenarios import Scene
from scenic.core.simulators import Simulation, Simulator, SimulatorInterfaceWarning
from scenic.core.vectors import Vector
from scenic.simulators.robosuite.utils import (
    collisionBox,
    robosuiteToScenicOrientation,
    robosuiteToScenicPosition,
    scenicToRobosuitePosition,
    scenicToRobosuiteQuaternion,
    scenicToRobosuiteRobotYaw,
)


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
    "a dexterous hand fits only the robot it comes with (PandaDexRH/LH); "
    "on another robot's wrist its fingers start inside the arm"
)
_GR1 = "the GR1 humanoids each need their own controller workarounds (see NOTES.md)"
_FOURIER_HAND = "it comes only with the GR1 humanoids, which aren't supported"
# Robots and grippers the interface can't drive, with why.
_UNSUPPORTED = {
    "SpotWithArm": "it falls over with its legs uncommanded, in robosuite's own tasks too",
    "GR1": _GR1,
    "GR1ArmsOnly": _GR1,
    "GR1FixedLowerBody": _GR1,
    "GR1FloatingBody": _GR1,
    "FourierRightHand": _FOURIER_HAND,
    "FourierLeftHand": _FOURIER_HAND,
    "InspireRightHand": _BORROWED_HAND,
    "InspireLeftHand": _BORROWED_HAND,
}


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
    for obj in robots:
        for name in (obj.robosuiteName, obj.gripper):
            if name in _UNSUPPORTED:
                raise ValueError(f"{name!r} is not supported: {_UNSUPPORTED[name]}")
        _checkArmsAreOscPose(obj.robosuiteName)


def _checkArmsAreOscPose(robotName: str) -> None:
    """Reject a robot whose default arm controller isn't OSC_POSE.

    The actions send end-effector pose changes, which only OSC_POSE reads.
    """
    config = load_composite_controller_config(robot=robotName)
    for arm in ("right", "left"):
        part = config["body_parts"].get(arm)
        if part is not None and part["type"] != "OSC_POSE":
            raise ValueError(
                f"robot {robotName!r} has a {part['type']} {arm} arm; only "
                "robots whose arms use OSC_POSE are supported"
            )


def _controllerConfig(robotName: str) -> dict:
    """The robot's default controller config, with every joint-position torso
    and head on absolute input (NOTES.md, "Uncommanded parts")."""
    config = load_composite_controller_config(robot=robotName)
    for part in ("torso", "head"):
        partConfig = config["body_parts"].get(part)
        if partConfig is not None and partConfig["type"] == "JOINT_POSITION":
            partConfig["input_type"] = "absolute"
    return config


class ScenicRobosuiteEnv(ManipulationEnv):
    """A robosuite env whose model is built from a Scenic scene.

    Robosuite builds the MuJoCo model in ``_load_model``, which the env's
    constructor calls; robosuite's own tasks override it the same way. Every
    object's starting pose goes into the model, so ``reset()`` returns the
    env to the scene.

    Objects go into the env here, not one at a time in
    `RobosuiteSimulation.createObjectInSimulator` as in other interfaces,
    because MuJoCo compiles the model once: a body can't be added to it
    afterwards without rebuilding the env. So the whole scene is built before
    Scenic's per-object hook runs, and that hook only attaches the handles
    kept here (``robotFor``, ``freeObjects``) to the Scenic objects.
    """

    def __init__(self, scene: Scene, **kwargs) -> None:
        self.scene = scene
        super().__init__(**kwargs)

    def _load_model(self) -> None:
        super()._load_model()  # loads the robots

        self.robotFor = dict(zip(_robotsIn(self.scene), self.robots))
        for obj, robot in self.robotFor.items():
            # Scenic positions the robot's shape's center; robosuite, its base.
            base = obj.position + obj.centerToRobosuiteBase.rotatedBy(obj.orientation)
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
        # A free joint starts, and resets, at its body's pose in the model.
        for obj, model in self.freeObjects.items():
            center = self.boxCenters[obj].rotatedBy(obj.orientation)
            root = model.get_obj()
            root.set("pos", array_to_string(scenicToRobosuitePosition(obj.position - center)))
            root.set("quat", array_to_string(scenicToRobosuiteQuaternion(obj.orientation)))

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
        real_time (bool): Whether to make each step last at least its timestep,
            so the viewer plays at real speed.
    """

    def __init__(self, render: bool = True, real_time: bool = False) -> None:
        super().__init__()
        self.render = render
        self.real_time = real_time

    def createSimulation(self, scene: Scene, **kwargs) -> RobosuiteSimulation:
        return RobosuiteSimulation(
            scene, render=self.render, real_time=self.real_time, **kwargs
        )


class RobosuiteSimulation(Simulation):
    """Subclass of `Simulation` for robosuite."""

    def __init__(
        self,
        scene: Scene,
        *,
        render: bool,
        real_time: bool,
        timestep: float | None,
        **kwargs,
    ) -> None:
        self.render = render
        self.real_time = real_time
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
        # The command each part gets on a step no action commands it. For most
        # parts that is robosuite's 0 ("don't move"), but a torso or head on
        # absolute joint-position input reads 0 as "go to joint angle 0", so it
        # keeps resending its start goal, as robosuite's teleop does for the
        # torso (Device.get_torso_action). Dexterous-hand actions add entries.
        self.holdCommands = {
            robot: {
                part: controller.goal_qpos.copy()  # reset() set it to the start pose
                for part, controller in robot.composite_controller.part_controllers.items()
                if isinstance(controller, JointPositionController)
                and controller.input_type == "absolute"
            }
            for robot in self.env.robots
        }
        super().setup()  # calls createObjectInSimulator for each object

    def createObjectInSimulator(self, obj: Object) -> None:
        # Every object is already in the env's model, in its starting pose.
        # Only the attributes are set here: Scenic proxies obj just before this
        # call, so they land on this simulation's copy. Set in the env, they
        # would stay on the scene's objects after the env closes.
        if obj.isRobot:
            obj.robosuiteObject = self.env.robotFor[obj]
            # This step's commands per robot part ("right", "right_gripper", ...),
            # filled by actions; a part with no command gets robosuite's 0, or
            # its hold command (absolute joint-position parts and dexterous
            # hands).
            obj._partCommands = {}
        elif _isLoose(obj):
            obj.robosuiteObject = self.env.freeObjects[obj]

    def step(self) -> None:
        start = time.monotonic()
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
        if self.real_time:
            time.sleep(max(0, self.timestep - (time.monotonic() - start)))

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
