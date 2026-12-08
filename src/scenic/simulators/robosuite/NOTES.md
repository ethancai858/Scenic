# robosuite interface: notes

## Built for robosuite's existing modules

The interface was written against the robots, grippers and objects that ship
with robosuite, using their default controller configs. Custom robots,
grippers or controller setups will probably not work without changes: the
code assumes things those built-in modules happen to share, such as arms named
`right`/`left` under OSC_POSE, and grippers that
respond to an open/close sign (or the dexterous hands' `grasp_qpos`).

## Robot shapes

A `Robot`'s shape is its exact collision geometry: the union of the convex
hulls of its MuJoCo collision geoms (MuJoCo collides a mesh geom as its hull)
in robosuite's start pose, which is the same every episode. The meshes ship in
`meshes/`, one per supported robot with its default gripper, built by
`robot_meshes.py`. Run `python -m scenic.simulators.robosuite.robot_meshes`
after a robosuite upgrade; `test_shipped_mesh_matches_a_fresh_build` fails
until you do. A robot given another `gripper` has its mesh built when first
used (about 2 s).

- **Placement.** Like every Scenic object, a Robot's `position` is its
  shape's bounding-box center. `centerToRobosuiteBase` is the vector from
  there to robosuite's base point (what `set_base_xpos` places), in the
  robot's own frame. `robotPositionFor(base, yaw, robosuiteName)` gives the
  `position` that puts the base point at `base`. Only the height goes in
  `baseOffset`, because `on` doesn't turn `baseOffset` with the object.
- **Shrink.** Each hull is shrunk 1 mm, so that robosuite's flush layouts
  (Lift's Panda pedestal against the table) don't count as overlaps. Without
  it, Scenic is up to 0.34 mm stricter than MuJoCo, from the 32-sided polygon
  drawn around each cylinder. With it, Scenic lets objects come about 1 mm
  closer than MuJoCo does, and up to 7 mm closer at the sharp edge of the
  Panda hand. `test_robot_shapes.py` checks this against MuJoCo's own
  distances for every robot, turned 30 deg.
- **Start pose only.** The shape keeps the arms where they start. Scenic
  checks placements before the simulation runs, and the arms move after.

**A possible source of inefficiency.** The meshes have 10,000 to 50,000
faces. Scenic tests bounding boxes first, so a robot far from everything
costs about the same as a box. A robot near other objects costs a mesh check
each time. Measured on an M-series Mac:

| Scene (20 scenes each) | Exact meshes | 0.6 x 0.6 x 1.2 m boxes |
|---|---|---|
| A Panda at a random spot near the table, with a cube on it | 13.5 ms per try | 0.5 ms |
| A Panda, a Tiago and a Spot at random spots near the table | 59 ms per try | 0.4 ms |

Loading a mesh the first time takes 23 ms (Panda) to 92 ms (Tiago). If a
scene that rejects many samples becomes slow, a robot's
`shape` can be replaced with a `BoxShape`, at the cost of the 17-33 cm that a
box loses around the pedestal and the arms.

## Dexterous hands

The PandaDex robots' Inspire hands take a finger pose (`SimpleGripController`),
not a nudge like the other grippers. With no command the fingers relax open
within about a second. The gripper actions therefore send the signs of the
hand's `grasp_qpos` (open rotates the thumb across and straightens the
fingers; close bends them), and the simulator repeats the last one.
`OpenGripper`/`CloseGripper` already wait for the finger joints to stop, so
they work unchanged. The hands only fully open or close.

## The GR1 humanoids: not supported

`GR1`, `GR1ArmsOnly`, `GR1FixedLowerBody` and `GR1FloatingBody` are rejected,
with their Fourier hands. Each needed its own workaround to behave like the
other robots, and together they made a large share of the interface's code:

- **Arm control.** All but `GR1FloatingBody` drive their arms with
  `WHOLE_BODY_IK`, which takes each hand's absolute pose, not OSC_POSE's
  per-step change. The actions converted every move to a pose and the
  simulator re-sent each arm's last pose every step, or the hands went to
  the base.
- **First robot only.** Robosuite's IK reads targets in `robot0_base` and
  drives the `gripper0_*` sites whichever robot it belongs to, so a GR1 had
  to be the scene's first Robot.
- **IK tuning.** At robosuite's default settings the torso flipped every
  step: the hands sagged 1.5 cm and wobbled 4 mm at 10 Hz and 13 mm at 5 Hz.
  The simulator had to lower `ik_integration_dt` and rescale the clips.
- **Missing controller.** `GR1FixedLowerBody`'s default, `WHOLE_BODY_MINK_IK`,
  isn't in the pip package, so it borrowed GR1's.
- **Torso drift.** `GR1FloatingBody` has OSC_POSE arms, but its torso and
  head are on delta joint-position control: each push from the arms became
  the new pose, and one reach moved the other hand 3.4 cm. The simulator
  switched them to absolute input.
- **Base height.** A GR1's robosuite base is its pelvis, 0.95 m up, not its
  bottom like every other robot's.
- **Grasping.** The Fourier hands' open thumb sticks out below the palm; a
  cube grasp worked only with the hand rolled -210 deg and the table raised
  to 0.9 m. A held torso limited reaches to about 14-18 cm.

The last version with GR1 support is commit d18333fc.

## Other robots and hands rejected

`RobosuiteSimulation` raises a `ValueError` for these (`_UNSUPPORTED` in
`simulator.py`), before robosuite builds anything:

- `SpotWithArm`: with its legs uncommanded it falls over, base height 0.48 m
  to 0.12 m in 40 steps, in robosuite's own Lift too. `SpotWithArmFloating`
  works.
- `SpotArm`, `LeggedManipulatorModel`: in `robosuite.ALL_ROBOTS`, which
  lists every registered robot model class, but not robots: `SpotArm` is the
  arm the Spot robots mount, `LeggedManipulatorModel` the GR1 models' base
  class. Neither is in `ROBOT_CLASS_MAPPING`, so `robosuite.make` raises
  `KeyError`.
- The GR1 humanoids and their Fourier hands (above).
- The Inspire hands named as a robot's `gripper` (`InspireRightHand`,
  `InspireLeftHand`). They fit only the robots they come with: on a Panda's
  wrist the fingers start inside the arm, and closing stops at a mean bend
  of 0.59 instead of about 1. `PandaDexRH`/`PandaDexLH` still get their own
  hands by default.

A scene also needs exactly one Table, unrotated (robosuite's table arena has
no orientation), and at least one Robot.
