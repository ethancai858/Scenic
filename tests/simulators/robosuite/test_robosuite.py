import math
import os
import textwrap

import numpy as np
import pytest

pytest.importorskip("robosuite")

import scenic
from scenic.core.errors import InvalidScenarioError
from scenic.core.simulators import SimulatorInterfaceWarning, TerminationType
from scenic.simulators.robosuite.actions import ManipulatorTimeout
from scenic.simulators.robosuite.simulator import RobosuiteSimulation
from scenic.simulators.robosuite.utils import collisionBox

EXAMPLES = os.path.join(os.path.dirname(__file__), "..", "..", "..", "examples")


def simulate(code, maxSteps):
    scenario = scenic.scenarioFromString(textwrap.dedent(code), params={"render": False})
    return run(scenario, maxSteps)


def simulateExample(name, maxSteps):
    path = os.path.join(EXAMPLES, "robosuite", name)
    return run(scenic.scenarioFromFile(path, params={"render": False}), maxSteps)


def run(scenario, maxSteps):
    scene, _ = scenario.generate(maxIterations=100)
    simulator = scenario.getSimulator()
    try:
        return simulator.simulate(scene, maxSteps=maxSteps)
    finally:
        simulator.destroy()


@pytest.fixture
def endEffectorPath(monkeypatch):
    path = []
    step = RobosuiteSimulation.step

    def recordingStep(self):
        step(self)
        robot = self.env.robots[0]
        path.append(self.env.sim.data.site_xpos[robot.eef_site_id["right"]].copy())

    monkeypatch.setattr(RobosuiteSimulation, "step", recordingStep)
    return path


def test_cube_starts_at_scenic_pose_and_rests_on_table():
    simulation = simulate(
        """
        model scenic.simulators.robosuite.model
        new Table
        new Robot on (-0.56, 0, 0), facing -90 deg
        cube = new Box at (0.1, 0.1, 0.85), facing 30 deg
        record initial cube.position as start
        record final cube.position as end
        record final cube.yaw as yaw
        """,
        maxSteps=60,
    )
    records = simulation.result.records
    assert tuple(records["start"]) == pytest.approx((0.1, 0.1, 0.85))
    # Table top is at z = 0.8 and the cube is 0.04 m tall.
    assert tuple(records["end"]) == pytest.approx((0.1, 0.1, 0.82), abs=1e-3)
    assert records["yaw"] == pytest.approx(math.radians(30), abs=1e-3)


# Sizes are random and uneven, about 0.7-1.3 times each class's default.
# Uniformly scaled classes (Ball, RoundNut) take only a width.
@pytest.mark.parametrize(
    "cls, size, rolls",
    [
        (
            "Box",
            "with width Range(0.03, 0.05), with length Range(0.05, 0.07), with height Range(0.02, 0.06)",
            False,
        ),
        ("Ball", "with width Range(0.03, 0.06)", True),
        ("Cylinder", "with width Range(0.03, 0.05), with height Range(0.05, 0.1)", False),
        (
            "Bottle",
            "with width Range(0.04, 0.07), with length Range(0.04, 0.07), with height Range(0.12, 0.2)",
            False,
        ),
        (
            "Can",
            "with width Range(0.035, 0.065), with length Range(0.035, 0.065), with height Range(0.06, 0.1)",
            False,
        ),
        (
            "Lemon",
            "with width Range(0.05, 0.085), with length Range(0.03, 0.05), with height Range(0.03, 0.05)",
            True,
        ),
        (
            "Milk",
            "with width Range(0.03, 0.05), with length Range(0.03, 0.05), with height Range(0.1, 0.18)",
            False,
        ),
        (
            "Bread",
            "with width Range(0.035, 0.06), with length Range(0.03, 0.05), with height Range(0.035, 0.06)",
            False,
        ),
        (
            "Cereal",
            "with width Range(0.07, 0.13), with length Range(0.04, 0.06), with height Range(0.1, 0.15)",
            False,
        ),
        (
            "SquareNut",
            "with width Range(0.09, 0.16), with length Range(0.06, 0.11), with height Range(0.015, 0.025)",
            False,
        ),
        ("RoundNut", "with width Range(0.1, 0.18)", False),
    ],
)
def test_free_object_of_random_size_rests_on_table_where_placed(cls, size, rolls):
    simulation = simulate(
        f"""
        model scenic.simulators.robosuite.model
        new Table
        new Robot on (-0.56, 0, 0), facing -90 deg
        # 5 mm above the table top, which is at z = 0.8.
        obj = new {cls} {size}, facing 30 deg, on (0.05, -0.05, 0.805)
        record initial (obj.width, obj.length, obj.height) as size
        record final obj.position as end
        """,
        maxSteps=40,
    )
    records = simulation.result.records
    width, length, height = records["size"]
    (model,) = simulation.env.freeObjects.values()

    assert tuple(collisionBox(model)[0]) == pytest.approx(
        (width, length, height), rel=1e-3
    )
    if rolls:
        # A round object can roll onto its narrower side.
        assert records["end"].z - min(length, height) / 2 == pytest.approx(0.8, abs=2e-3)
    else:
        assert records["end"].z - height / 2 == pytest.approx(0.8, abs=2e-3)
        assert tuple(records["end"])[:2] == pytest.approx((0.05, -0.05), abs=3e-3)


def test_lift_example_matches_robosuite_lift(monkeypatch):
    import robosuite

    lift = robosuite.make(
        "Lift",
        robots="Panda",
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
    )
    liftBase = lift.sim.data.body_xpos[
        lift.sim.model.body_name2id(lift.robots[0].robot_model.root_body)
    ].copy()
    lift.close()

    # Keep the env open after the run so the test can inspect it.
    monkeypatch.setattr(RobosuiteSimulation, "destroy", lambda self: None)
    env = simulateExample("lift.scenic", maxSteps=1).env
    base = env.sim.data.body_xpos[
        env.sim.model.body_name2id(env.robots[0].robot_model.root_body)
    ]
    # Scenic leaves a 0.05 mm contact gap under objects placed `on` something.
    assert base == pytest.approx(liftBase, abs=1e-4)
    assert env.model.mujoco_arena.table_offset == pytest.approx((0, 0, 0.8))
    env.close()


def test_stack_example_cubes_settle_on_table_unstacked():
    simulation = simulateExample("stack.scenic", maxSteps=30)
    _, _, cubeA, cubeB = simulation.result.trajectory[-1]
    # The table top is at z = 0.8; cubeA is 4 cm tall and cubeB 5 cm.
    assert cubeA.z == pytest.approx(0.82, abs=1e-3)
    assert cubeB.z == pytest.approx(0.825, abs=1e-3)
    assert simulation.result.records["reward"][-1][1] == 0


@pytest.mark.parametrize(
    "position, facing, direction",
    [("(-0.56, 0, 0)", "-90 deg", (1, 0, 0)), ("(0, -0.56, 0)", "0 deg", (0, 1, 0))],
)
def test_end_effector_moves_toward_robot_forward(
    endEffectorPath, position, facing, direction
):
    simulate(
        f"""
        model scenic.simulators.robosuite.model
        behavior Forward():
            while True:
                take MoveEndEffectorAction((1, 0, 0))
        new Table
        ego = new Robot on {position}, facing {facing}, with behavior Forward
        """,
        maxSteps=15,
    )
    moved = endEffectorPath[-1] - endEffectorPath[0]
    assert np.dot(moved / np.linalg.norm(moved), direction) > 0.95


def tableAndRobot():
    scenario = scenic.scenarioFromString(
        textwrap.dedent(
            """
            model scenic.simulators.robosuite.model
            new Table
            new Robot on (-0.56, 0, 0), facing -90 deg
            """
        ),
        params={"render": False},
    )
    scene, _ = scenario.generate(maxIterations=100)
    return scene, scenario.getSimulator()


@pytest.mark.parametrize("timestep", [0.05, 0.02])
def test_mujoco_time_matches_scenic_time(monkeypatch, timestep):
    scene, simulator = tableAndRobot()
    monkeypatch.setattr(RobosuiteSimulation, "destroy", lambda self: None)
    simulation = simulator.simulate(scene, maxSteps=30, timestep=timestep)
    assert simulation.env.sim.data.time == pytest.approx(30 * timestep)


# Not whole 0.002 s physics steps; a multiple robosuite's float division
# undercounts; shorter than one physics step.
@pytest.mark.parametrize(
    "timestep, suggestion",
    [
        (1 / 30, "e.g. 1/25 or 1/50"),
        (0.086, "e.g. 1/10 or 1/20"),
        (0.001, "e.g. 1/500"),
    ],
)
def test_timestep_robosuite_cannot_simulate_warns(timestep, suggestion):
    scene, simulator = tableAndRobot()
    with pytest.warns(SimulatorInterfaceWarning, match=suggestion):
        simulator.simulate(scene, maxSteps=1, timestep=timestep)


def test_robot_whose_arms_are_not_osc_pose_is_rejected():
    with pytest.raises(ValueError, match="OSC_POSE"):
        simulate(
            """
            model scenic.simulators.robosuite.model
            new Table
            ego = new Robot on (-0.66, 0, 0), with robosuiteName "GR1FixedLowerBody"
            """,
            maxSteps=1,
        )


def test_close_gripper_closes_fingers():
    simulation = simulate(
        """
        model scenic.simulators.robosuite.model
        behavior Grip():
            do CloseGripper()
            while True:
                wait
        new Table
        ego = new Robot on (-0.56, 0, 0), facing -90 deg, with behavior Grip
        """,
        maxSteps=40,
    )
    robot = simulation.env.robots[0]
    assert robot.gripper["right"].current_action == pytest.approx([-1, 1])


def test_gripper_command_lasts_one_step():
    simulation = simulate(
        """
        model scenic.simulators.robosuite.model
        behavior GripOnce():
            take CloseGripperAction()
            while True:
                wait
        new Table
        ego = new Robot on (-0.56, 0, 0), facing -90 deg, with behavior GripOnce
        """,
        maxSteps=20,
    )
    # Like a robosuite action of 0, no command holds the gripper; one close
    # command moves the Panda gripper by its speed, 0.2.
    robot = simulation.env.robots[0]
    assert robot.gripper["right"].current_action == pytest.approx([-0.2, 0.2])


# A robot facing 0 deg has its base frame turned 90 deg from the world frame,
# so these catch a move computed in the wrong frame.
@pytest.mark.parametrize(
    "position, facing", [("(-0.56, 0, 0)", "-90 deg"), ("(0, -0.56, 0)", "0 deg")]
)
def test_move_end_effector_to_reaches_world_point(position, facing):
    simulation = simulate(
        f"""
        model scenic.simulators.robosuite.model
        behavior Reach():
            do MoveEndEffectorTo((0.05, 0.1, 0.95))
            terminate simulation
        new Table
        ego = new Robot on {position}, facing {facing}, with behavior Reach
        record final endEffectorPosition(ego) as reached
        """,
        maxSteps=100,
    )
    assert simulation.result.terminationType == TerminationType.terminatedByBehavior
    assert tuple(simulation.result.records["reached"]) == pytest.approx(
        (0.05, 0.1, 0.95), abs=0.001
    )


def test_arm_argument_moves_only_that_arm_and_gripper():
    simulation = simulate(
        """
        model scenic.simulators.robosuite.model
        behavior RaiseLeft():
            while True:
                take MoveEndEffectorAction((0, 0, 1), arm="left"), CloseGripperAction("left")
        new Table
        ego = new Robot on (-0.66, 0, 0), facing -90 deg, with robosuiteName "Baxter",
            with behavior RaiseLeft
        record initial endEffectorPosition(ego, "left") as leftStart
        record final endEffectorPosition(ego, "left") as leftEnd
        record initial endEffectorPosition(ego, "right") as rightStart
        record final endEffectorPosition(ego, "right") as rightEnd
        """,
        maxSteps=10,
    )
    records = simulation.result.records
    assert records["leftEnd"].z - records["leftStart"].z > 0.05
    assert (records["rightEnd"] - records["rightStart"]).norm() < 0.01
    grippers = simulation.env.robots[0].gripper
    assert grippers["left"].current_action == pytest.approx([1, -1])  # closed
    assert grippers["right"].current_action == pytest.approx([0, 0])


@pytest.mark.parametrize(
    "robot, action",
    [
        ("", 'CloseGripperAction(arm="left")'),  # the Panda has only a right arm
        (', with robosuiteName "Baxter"', "CloseGripperAction()"),  # which arm?
    ],
)
def test_action_without_a_definite_arm_is_rejected(robot, action):
    with pytest.raises(InvalidScenarioError):
        simulate(
            f"""
            model scenic.simulators.robosuite.model
            behavior Grip():
                take {action}
            new Table
            ego = new Robot on (-0.66, 0, 0), facing -90 deg{robot},
                with behavior Grip
            """,
            maxSteps=2,
        )


def test_move_end_effector_to_accepts_numpy_target():
    simulation = simulate(
        """
        model scenic.simulators.robosuite.model
        import numpy as np
        behavior Reach():
            do MoveEndEffectorTo(np.array([0.05, 0.1, 0.95]))
            terminate simulation
        new Table
        ego = new Robot on (-0.56, 0, 0), facing -90 deg, with behavior Reach
        record final endEffectorPosition(ego) as reached
        """,
        maxSteps=100,
    )
    assert tuple(simulation.result.records["reached"]) == pytest.approx(
        (0.05, 0.1, 0.95), abs=0.001
    )


@pytest.mark.parametrize(
    "arguments, message",
    [("tolerance=0", "tolerance must be positive"), ('arm="left"', "no arm 'left'")],
)
def test_move_end_effector_to_rejects_bad_arguments(arguments, message):
    with pytest.raises(ValueError, match=message):
        simulate(
            f"""
            model scenic.simulators.robosuite.model
            behavior Reach():
                do MoveEndEffectorTo((0.05, 0.1, 0.95), {arguments})
            new Table
            ego = new Robot on (-0.56, 0, 0), facing -90 deg, with behavior Reach
            """,
            maxSteps=5,
        )


def test_move_end_effector_to_unreachable_point_times_out():
    with pytest.raises(ManipulatorTimeout):
        simulate(
            """
            model scenic.simulators.robosuite.model
            behavior Reach():
                do MoveEndEffectorTo((2, 0, 0.9))
            new Table
            ego = new Robot on (-0.56, 0, 0), facing -90 deg, with behavior Reach
            """,
            maxSteps=200,
        )


# The two task tests compose the primitives the way a scenario would: grasp
# the cube at its center from 10 cm above, as a person would script it.


def test_scripted_grasp_completes_lift():
    # Lift's scene with the robot turned 90 deg; Lift's reward is the cube
    # 4 cm above the table top.
    simulation = simulate(
        """
        model scenic.simulators.robosuite.model
        behavior Lift():
            grasp = cube.position
            do OpenGripper()
            do MoveEndEffectorTo(grasp + (0, 0, 0.1))
            do MoveEndEffectorTo(grasp)
            do CloseGripper()
            do MoveEndEffectorTo(grasp + (0, 0, 0.1))
            terminate simulation
        new Table
        ego = new Robot on (0, -0.56, 0), facing 0 deg, with behavior Lift
        cube = new Box at (Range(-0.03, 0.03), Range(-0.03, 0.03), 0.83),
            facing Range(0, 360) deg
        record final cube.position.z as cubeZ
        """,
        maxSteps=200,
    )
    assert simulation.result.terminationType == TerminationType.terminatedByBehavior
    assert simulation.result.records["cubeZ"] > 0.84


def test_scripted_pick_and_place_completes_stack():
    simulation = simulate(
        """
        model scenic.simulators.robosuite.model
        behavior Stack():
            grasp = cubeA.position
            release = cubeB.position + (0, 0, 0.045)  # cubeA's center on cubeB
            do OpenGripper()
            do MoveEndEffectorTo(grasp + (0, 0, 0.1))
            do MoveEndEffectorTo(grasp)
            do CloseGripper()
            do MoveEndEffectorTo(grasp + (0, 0, 0.1))
            do MoveEndEffectorTo(release + (0, 0, 0.1))
            do MoveEndEffectorTo(release)
            do OpenGripper()
            do MoveEndEffectorTo(release + (0, 0, 0.1))
            terminate simulation
        new Table
        ego = new Robot on (-0.56, 0, 0), facing -90 deg, with behavior Stack
        cubeA = new Box at (Range(-0.08, 0.08), Range(-0.08, 0.08), 0.83),
            facing Range(0, 360) deg
        cubeB = new Box with width 0.05, with length 0.05, with height 0.05,
            at (Range(-0.08, 0.08), Range(-0.08, 0.08), 0.835),
            facing Range(0, 360) deg
        require (distance from cubeA to cubeB) > 0.08
        record final cubeA.position - cubeB.position as offset
        """,
        maxSteps=400,
    )
    assert simulation.result.terminationType == TerminationType.terminatedByBehavior
    # Stack's success (examples/robosuite/stack.scenic): cubeA (4 cm) resting
    # on cubeB (5 cm), its center within 2.5 cm of cubeB's horizontally.
    offset = simulation.result.records["offset"]
    assert offset.z == pytest.approx(0.045, abs=0.005)
    assert (offset.x, offset.y) == pytest.approx((0, 0), abs=0.025)
