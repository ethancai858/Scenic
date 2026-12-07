"""Dynamic simulator interface for robosuite.

Each simulation builds a new robosuite env from its scene (`ScenicRobosuiteEnv`):
the Table becomes the arena, Robots are placed where Scenic puts them, and
every other object is a FreeObject that builds its own robosuite object.
Every robot arm uses robosuite's OSC_POSE controller.

The interface assumes a valid scene rather than checking it: at least one
Robot and exactly one unrotated Table.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from robosuite import macros
from robosuite.controllers import (
    load_composite_controller_config,
    load_part_controller_config,
)
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.arenas import TableArena
from robosuite.models.tasks import ManipulationTask

from scenic.core.simulators import Simulation, Simulator
from scenic.core.vectors import Vector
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
    return int(timestep / macros.SIMULATION_TIMESTEP)


def _simulatesExactly(timestep: float) -> bool:
    return math.isclose(_physicsStepsIn(timestep) * macros.SIMULATION_TIMESTEP, timestep)


def _checkTimestep(timestep: float) -> None:
    """Reject a timestep robosuite would silently shorten.

    Robosuite fills each env step with whole physics steps and drops any
    remainder, so Scenic's clock would run ahead of MuJoCo's.
    """
    if _simulatesExactly(timestep):
        return
    physics = macros.SIMULATION_TIMESTEP
    steps = _physicsStepsIn(timestep)
    nearby = [
        round(n * physics, 6)
        for n in range(max(1, steps - 2), steps + 4)
        if _simulatesExactly(round(n * physics, 6))
    ]
    below = [t for t in nearby if t < timestep][-1:]
    above = [t for t in nearby if t > timestep][:1]
    suggestions = " or ".join(f"{t:g}" for t in below + above)
    whole = round(timestep / physics)
    why = (
        f" ({timestep:g} s is {whole} physics steps, but floating-point "
        f"division gives just under {whole}, which int() rounds down)"
        if math.isclose(whole * physics, timestep)
        else ""
    )
    raise ValueError(
        f"robosuite cannot simulate a timestep of {timestep:g} s exactly. "
        f"Each Scenic step runs whole physics steps of {physics:g} s "
        f"(robosuite.macros.SIMULATION_TIMESTEP), and robosuite counts "
        f"int({timestep:g} / {physics:g}) = {steps} of them, which simulates "
        f"only {steps * physics:g} s{why}, so MuJoCo would fall behind Scenic's "
        f"clock every step. Use a timestep robosuite simulates exactly, such "
        f"as {suggestions} s: simulator.simulate(scene, timestep={(below + above)[0]:g}). "
        f"Robosuite's default 0.05 s (20 Hz) always works."
    )


def _oscPoseControllerConfig(robotName: str) -> dict:
    """The robot's default controller, with every arm set to OSC_POSE.

    The actions send end-effector pose changes, which only OSC_POSE reads.
    Unfinished: other arm controllers are not supported, and robots whose
    default arm controller is not OSC_POSE (the GR1 humanoids) are untested.
    """
    config = load_composite_controller_config(robot=robotName)
    for arm in ("right", "left"):
        if arm in config["body_parts"]:
            gripper = config["body_parts"][arm]["gripper"]
            config["body_parts"][arm] = load_part_controller_config(
                default_controller="OSC_POSE"
            ) | {"gripper": gripper}
    return config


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
            # Scenic positions the robot's box center; robosuite, its base.
            base = obj.position - (0, 0, obj.height / 2)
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
        super().__init__(scene, timestep=timestep, **kwargs)

    def setup(self) -> None:
        robots = _robotsIn(self.scene)
        self.env = ScenicRobosuiteEnv(
            self.scene,
            robots=[obj.robosuiteName for obj in robots],
            gripper_types=[obj.gripper for obj in robots],
            controller_configs=[
                _oscPoseControllerConfig(obj.robosuiteName) for obj in robots
            ],
            has_renderer=self.render,
            has_offscreen_renderer=False,
            use_camera_obs=False,
            control_freq=1 / self.timestep,
            ignore_done=True,  # Scenic decides when an episode ends
            hard_reset=False,  # the env is built for this scene; don't rebuild it
        )
        self.env.reset()  # robosuite starts every episode with reset()
        super().setup()  # calls createObjectInSimulator for each object

    def createObjectInSimulator(self, obj: Object) -> None:
        # Robots and the table are already in the env's model.
        if obj.isRobot:
            obj.robosuiteObject = self.env.robotFor[obj]
            # This step's commands per robot part ("right", "right_gripper", ...),
            # filled by actions; a part with no command gets robosuite's 0.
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
        robots = self.env.robotFor  # in env.robots order, as env.step expects
        action = np.concatenate(
            [
                robot.create_action_vector(obj._partCommands)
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
