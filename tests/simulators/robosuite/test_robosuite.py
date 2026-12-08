import math
import os
import textwrap

import numpy as np
import pytest

pytest.importorskip("robosuite")

from robosuite.models.objects import MujocoXMLObject

import scenic
from scenic.core.errors import InvalidScenarioError
from scenic.core.simulators import SimulatorInterfaceWarning, TerminationType
from scenic.simulators.robosuite.actions import ManipulatorTimeout
from scenic.simulators.robosuite.simulator import RobosuiteSimulation
from scenic.simulators.robosuite.utils import collisionBox

EXAMPLES = os.path.join(os.path.dirname(__file__), "..", "..", "..", "examples")


def simulate(code, maxSteps, timestep=None):
    scenario = scenic.scenarioFromString(textwrap.dedent(code), params={"render": False})
    return run(scenario, maxSteps, timestep)


def simulateExample(name, maxSteps):
    path = os.path.join(EXAMPLES, "robosuite", name)
    return run(scenic.scenarioFromFile(path, params={"render": False}), maxSteps)


def run(scenario, maxSteps, timestep=None):
    scene, _ = scenario.generate(maxIterations=100)
    simulator = scenario.getSimulator()
    try:
        return simulator.simulate(scene, maxSteps=maxSteps, timestep=timestep)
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
        maxSteps=200 if rolls else 40,  # one standing on its narrow side rolls a while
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
        (0.11, "e.g. 1/5 or 1/10"),  # 1 / (1 / 0.11) is a hair under 0.11
    ],
)
def test_timestep_robosuite_cannot_simulate_warns(timestep, suggestion):
    scene, simulator = tableAndRobot()
    with pytest.warns(SimulatorInterfaceWarning, match=suggestion):
        simulator.simulate(scene, maxSteps=1, timestep=timestep)


@pytest.mark.parametrize(
    "scene, message",
    [
        (
            'new Table\nnew Robot on (-0.66, 0, 0), with gripper "FourierRightHand"',
            "fits only",
        ),
        ('new Table\nnew Robot on (-0.9, 0, 0), with robosuiteName "SpotWithArm"', "falls over"),
        (
            'new Table\nnew Robot on (0.56, 0, 0)\nnew Robot on (-0.55, 0, 0), with robosuiteName "GR1"',
            "first Robot",
        ),
        ("new Table facing 30 deg\nnew Robot on (-0.8, 0, 0)", "can't be rotated"),
        ("new Robot", "exactly one Table"),
    ],
)
def test_scene_the_interface_cannot_build_is_rejected(scene, message):
    with pytest.raises(ValueError, match=message):
        simulate("model scenic.simulators.robosuite.model\n" + scene, maxSteps=1)


def test_failed_setup_raises_its_own_error_and_next_simulation_runs():
    with pytest.raises(AssertionError, match="NoSuchGripper"):
        simulate(
            """
            model scenic.simulators.robosuite.model
            new Table
            new Robot on (-0.56, 0, 0), facing -90 deg, with gripper "NoSuchGripper"
            """,
            maxSteps=1,
        )
    scene, simulator = tableAndRobot()
    assert simulator.simulate(scene, maxSteps=1) is not None


def test_idle_tiago_holds_its_torso():
    simulation = simulate(
        """
        model scenic.simulators.robosuite.model
        new Table
        ego = new Robot on (-0.9, 0, 0), facing -90 deg, with robosuiteName "Tiago"
        record initial endEffectorPosition(ego, "right") as start
        record final endEffectorPosition(ego, "right") as end
        """,
        maxSteps=20,
    )
    records = simulation.result.records
    assert (records["end"] - records["start"]).norm() < 0.002


def test_collision_box_is_in_root_body_frame():
    # The slab's root body is turned 90 deg about y in the XML.
    path = os.path.join(os.path.dirname(__file__), "rotated_slab.xml")
    size, _ = collisionBox(MujocoXMLObject(path, name="slab"))
    assert tuple(size) == pytest.approx((0.1, 0.04, 0.02))


# The gripper's command ramps per step but its fingers move in seconds, so at
# 500 Hz the command saturates long before the fingers have moved.
@pytest.mark.parametrize("timestep", [0.05, 0.002])
def test_gripper_behaviors_return_with_fingers_moved(timestep):
    simulation = scenic.scenarioFromString(
        textwrap.dedent(
            """
            model scenic.simulators.robosuite.model
            behavior Grip():
                do OpenGripper()
                take CloseGripperAction()  # one step: record the open fingers
                do CloseGripper()
                terminate simulation
            new Table
            ego = new Robot on (-0.56, 0, 0), facing -90 deg, with behavior Grip
            """
        ),
        params={"render": False},
    )
    scene, _ = simulation.generate(maxIterations=100)
    simulator = simulation.getSimulator()
    fingers = []
    step = RobosuiteSimulation.step

    def recordingStep(self):
        step(self)
        robot = self.env.robots[0]
        fingers.append(self.env.sim.data.qpos[robot._ref_gripper_joint_pos_indexes["right"]][0])

    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(RobosuiteSimulation, "step", recordingStep)
            simulator.simulate(scene, maxSteps=round(5 / timestep), timestep=timestep)
    finally:
        simulator.destroy()
    # The Panda's fingers are about 0.04 open and 0 closed; they start at 0.021.
    assert max(fingers) > 0.035
    assert fingers[-1] < 0.005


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


def test_move_end_effector_to_resumes_after_interrupt_moves_arm():
    simulation = simulate(
        """
        model scenic.simulators.robosuite.model
        behavior Reach():
            try:
                do MoveEndEffectorTo((0.1, 0, 0.85))
            interrupt when simulation().currentTime == 15:
                do MoveEndEffectorTo((-0.1, 0, 1.1))
            terminate simulation
        new Table
        ego = new Robot on (-0.56, 0, 0), facing -90 deg, with behavior Reach
        record final endEffectorPosition(ego) as reached
        """,
        maxSteps=200,
    )
    assert tuple(simulation.result.records["reached"]) == pytest.approx(
        (0.1, 0, 0.85), abs=0.001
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


# GR1's open Fourier thumb sticks out below the palm, so the hand rolls -210
# deg about the robot's forward axis to lay the thumb level beside the palm,
# comes straight down with the cube between palm and thumb, and closing pins
# the cube against the index finger. With the hand rolled, the IK can't bring
# it below about z = 0.92, so the table is raised 10 cm.
def test_scripted_gr1_grasp_lifts_cube():
    simulation = simulate(
        """
        model scenic.simulators.robosuite.model
        tableTop = 0.9
        behavior RollHand(angle):  # in equal steps of at most 0.5 rad (a command of 1)
            steps = int(abs(angle) / 0.5) + 1
            for _ in range(steps):
                take MoveEndEffectorAction((0, 0, 0), (angle / steps / 0.5, 0, 0), arm="right")
        behavior PickUp():
            for _ in range(20):  # start from rest, as the grasp was tuned
                wait
            do OpenGripper(arm="right")
            do RollHand(-210 deg)
            grasp = cube.position + (-0.07, 0.055, 0.016)
            do MoveEndEffectorTo(grasp + (0, 0, 0.08), tolerance=0.003, arm="right")
            do MoveEndEffectorTo(grasp, tolerance=0.003, arm="right")
            do CloseGripper(arm="right")
            do MoveEndEffectorTo(grasp + (0, 0, 0.1), tolerance=0.005, arm="right")
            for _ in range(20):
                wait
            terminate simulation
        new Table at (0, 0, tableTop - 0.025)
        cube = new Box at (Range(-0.25, -0.23), Range(-0.325, -0.305), tableTop + 0.021)
        ego = new Robot on (-0.55, 0, 0), facing -90 deg, with robosuiteName "GR1",
            with behavior PickUp
        record initial cube.position.z as start
        record final cube.position.z as end
        """,
        maxSteps=400,
    )
    records = simulation.result.records
    assert simulation.result.terminationType == TerminationType.terminatedByBehavior
    assert records["end"] - records["start"] > 0.05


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


# The GR1 humanoids' WHOLE_BODY_IK takes absolute hand poses, which the actions
# compute and hold. GR1 turns its torso to help; GR1ArmsOnly can't, so its
# reach is shorter.
# Robosuite's default IK settings made GR1's torso flip every step: hands
# sagged 1.5 cm in the first second and wobbled 4 mm at 10 Hz, 13 mm at 5 Hz.
@pytest.mark.parametrize(
    "robot, timestep",
    [("GR1", 0.05), ("GR1", 0.1), ("GR1", 0.2), ("GR1FixedLowerBody", 0.05)],
)
def test_idle_gr1_holds_its_hands(robot, timestep):
    simulation = simulate(
        f"""
        model scenic.simulators.robosuite.model
        new Table
        ego = new Robot on (-0.55, 0, 0), facing -90 deg, with robosuiteName "{robot}"
        record endEffectorPosition(ego, "right") as hand
        """,
        maxSteps=round(3 / timestep),
        timestep=timestep,
    )
    hand = [position for _, position in simulation.result.records["hand"]]
    assert hand[0].z > 1.05  # its pelvis is 0.95 m up, standing on the floor
    assert max((position - hand[0]).norm() for position in hand) < 0.001


# The left-arm case turns the robot (robosuite yaw 90 deg). GR1FixedLowerBody
# gets GR1's controller (its own isn't in pip robosuite). With robosuite's
# default IK settings the other hand strayed about 2 cm during a reach.
_FACING_TABLE = "(-0.55, 0, 0), facing -90 deg"


@pytest.mark.parametrize(
    "robot, place, arm, other, target, timestep",
    [
        ("GR1", _FACING_TABLE, "right", "left", (-0.2, -0.3, 1.0), 0.05),
        ("GR1", _FACING_TABLE, "right", "left", (-0.2, -0.3, 1.0), 0.1),
        ("GR1", _FACING_TABLE, "right", "left", (-0.2, -0.3, 1.0), 0.2),
        ("GR1ArmsOnly", _FACING_TABLE, "right", "left", (-0.2, -0.2, 1.0), 0.05),
        ("GR1FixedLowerBody", _FACING_TABLE, "right", "left", (-0.2, -0.3, 1.0), 0.05),
        ("GR1", "(0, -0.55, 0), facing 0 deg", "left", "right", (-0.3, -0.2, 1.0), 0.05),
    ],
)
def test_gr1_reaches_world_point_and_other_hand_holds(
    robot, place, arm, other, target, timestep
):
    simulation = simulate(
        f"""
        model scenic.simulators.robosuite.model
        behavior Reach():
            do MoveEndEffectorTo({target}, arm="{arm}")
            for _ in range(20):
                wait
            terminate simulation
        new Table
        ego = new Robot on {place}, with robosuiteName "{robot}", with behavior Reach
        record endEffectorPosition(ego, "{other}") as other
        record final endEffectorPosition(ego, "{arm}") as reached
        """,
        maxSteps=round(10 / timestep),
        timestep=timestep,
    )
    records = simulation.result.records
    other = [position for _, position in records["other"]]
    assert simulation.result.terminationType == TerminationType.terminatedByBehavior
    assert tuple(records["reached"]) == pytest.approx(target, abs=0.002)
    assert max((position - other[0]).norm() for position in other) < 0.002


def test_gr1_hand_turns_about_arm_base_axis():
    simulation = simulate(
        """
        model scenic.simulators.robosuite.model
        behavior Turn():
            for _ in range(40):
                wait
            for _ in range(5):
                take MoveEndEffectorAction((0, 0, 0), (0, 0, 0.2), arm="right")
            for _ in range(20):
                wait
            terminate simulation
        def hand(robot):
            return robot.sim.data.site_xmat[robot.eef_site_id["right"]].reshape(3, 3).copy()
        def armAxis(robot):
            _, armBase = robot.composite_controller.get_controller_base_pose("right")
            return armBase[:, 2]
        new Table
        ego = new Robot on (-0.55, 0, 0), facing -90 deg, with robosuiteName "GR1",
            with behavior Turn
        record initial armAxis(ego.robosuiteObject) as armAxis
        record hand(ego.robosuiteObject) as rotations
        record endEffectorPosition(ego, "right") as positions
        """,
        maxSteps=100,
    )
    records = simulation.result.records
    positions = [position for _, position in records["positions"]]
    rotations = [rotation for _, rotation in records["rotations"]]
    assert (positions[-1] - positions[39]).norm() < 0.002
    # Five commands of 0.2 turn the target 5 * 0.2 * 0.5 rad about the arm
    # base's z axis.
    turn = rotations[-1] @ rotations[39].T
    angle = math.acos((np.trace(turn) - 1) / 2)
    axis = [turn[2, 1] - turn[1, 2], turn[0, 2] - turn[2, 0], turn[1, 0] - turn[0, 1]]
    assert angle == pytest.approx(0.5, abs=0.02)
    assert np.dot(axis / np.linalg.norm(axis), records["armAxis"]) > 0.99


# Dexterous hands: GR1's Fourier hands and the PandaDex robots' Inspire hands.
# Their finger joints start at 0 (straight); closed on nothing, the mean bend
# stops near 1 (Fourier) or 0.88 (Inspire, whose thumb joints stop sooner).
# With no command the fingers relax open, so the hand must hold its last one.
_HANDS = [
    ("GR1", "(-0.55, 0, 0), facing -90 deg", "right", 0.9),
    ("PandaDexRH", "(-0.66, 0, 0)", "right", 0.8),
    # A one-armed robot, so its arm is "right" though its hand is a left one.
    ("PandaDexLH", "(-0.66, 0, 0)", "right", 0.8),
]


@pytest.mark.parametrize("robot, place, arm, closed", _HANDS)
@pytest.mark.parametrize("then", ["wait", "open"])
def test_dexterous_hand_holds_its_last_command(robot, place, arm, closed, then):
    then = f'do OpenGripper(arm="{arm}")' if then == "open" else "wait"
    low, high = (closed, 1.6) if then == "wait" else (0, 0.1)
    simulation = simulate(
        f"""
        model scenic.simulators.robosuite.model
        behavior Grip():
            do CloseGripper(arm="{arm}")
            {then}
            for _ in range(20):
                wait
            terminate simulation
        def fingers(robot):  # mean bend, leaving out the thumb's rotation
            return robot.sim.data.qpos[robot._ref_gripper_joint_pos_indexes["{arm}"][1:]].mean()
        new Table
        ego = new Robot on {place}, with robosuiteName "{robot}", with behavior Grip
        record final fingers(ego.robosuiteObject) as fingers
        """,
        maxSteps=300,
    )
    assert simulation.result.terminationType == TerminationType.terminatedByBehavior
    assert low < simulation.result.records["fingers"] < high


def test_gr1_and_panda_both_reach_their_points():
    simulation = simulate(
        """
        model scenic.simulators.robosuite.model
        behavior ReachGR1():
            do MoveEndEffectorTo((-0.2, -0.3, 1.0), arm="right")
        behavior ReachPanda():
            do MoveEndEffectorTo((0.1, 0.0, 1.0))
        new Table
        ego = new Robot on (-0.55, 0, 0), facing -90 deg, with robosuiteName "GR1",
            with behavior ReachGR1
        panda = new Robot on (0.56, 0, 0), facing 90 deg, with behavior ReachPanda
        record final endEffectorPosition(ego, "right") as gr1
        record final endEffectorPosition(panda) as panda
        """,
        maxSteps=150,
    )
    records = simulation.result.records
    assert tuple(records["gr1"]) == pytest.approx((-0.2, -0.3, 1.0), abs=0.002)
    assert tuple(records["panda"]) == pytest.approx((0.1, 0.0, 1.0), abs=0.002)


# GR1FloatingBody's robosuite config puts its torso on delta joint-position
# control; left that way, a reach drags the torso (about 9 mrad here) and the
# other hand with it.
def test_gr1_floating_body_reach_leaves_torso_and_other_hand():
    simulation = simulate(
        """
        model scenic.simulators.robosuite.model
        behavior Reach():
            do MoveEndEffectorTo((-0.222, -0.29, 1.024), arm="right")
            for _ in range(40):
                wait
            terminate simulation
        def torso(robot):
            controller = robot.composite_controller.part_controllers["torso"]
            return robot.sim.data.qpos[controller.qpos_index].copy()
        new Table
        ego = new Robot on (-0.55, 0, 0), facing -90 deg,
            with robosuiteName "GR1FloatingBody", with behavior Reach
        record initial endEffectorPosition(ego, "left") as leftStart
        record final endEffectorPosition(ego, "left") as leftEnd
        record initial torso(ego.robosuiteObject) as torsoStart
        record final torso(ego.robosuiteObject) as torsoEnd
        """,
        maxSteps=300,
    )
    records = simulation.result.records
    assert simulation.result.terminationType == TerminationType.terminatedByBehavior
    assert np.abs(records["torsoEnd"] - records["torsoStart"]).max() < 0.003
    assert (records["leftEnd"] - records["leftStart"]).norm() < 0.0015
