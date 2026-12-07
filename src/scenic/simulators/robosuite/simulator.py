"""Dynamic simulator interface for robosuite.

Each simulation builds a new robosuite env from its scene (`ScenicRobosuiteEnv`):
the Table becomes the arena, Robots are placed where Scenic puts them, and
every other object is a FreeObject that builds its own robosuite object.
Every robot arm uses robosuite's OSC_POSE controller. A scenario defines its task's reward in Scenic, e.g.
``record (cube.position.z > 0.84) as reward``; see examples/robosuite/.

The interface assumes a valid scene rather than checking it: at least one
Robot and exactly one unrotated Table.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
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
    """Loose objects are the ones Scenic places and tracks (everything but robots and the table)."""
    return not (obj.isRobot or obj.isTable)


def _oscPoseControllerConfig(robotName: str) -> dict:
    """The robot's default controller, with every arm set to OSC_POSE."""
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

        for robot, obj in zip(self.robots, _robotsIn(self.scene)):
            robot.robot_model.set_base_xpos(scenicToRobosuitePosition(obj.position))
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
            # Scene robots and env robots are in the same order.
            obj.robosuiteObject = self.env.robots[_robotsIn(self.scene).index(obj)]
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
        robots = _robotsIn(self.scene)  # in env.robots order
        action = np.concatenate(
            [
                obj.robosuiteObject.create_action_vector(obj._partCommands)
                for obj in robots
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
