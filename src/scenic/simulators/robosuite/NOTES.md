# robosuite interface: design notes

These notes record the design choices behind the robosuite interface, and the
measurements behind them, for anyone maintaining or extending it.

## Built for robosuite's existing modules

The interface was written against the robots, grippers and objects that ship
with robosuite, using their default controller configs. Custom robots,
grippers or controller setups will probably not work without changes: the
code assumes things those built-in modules happen to share, such as arms named
`right`/`left` under OSC_POSE, and grippers that respond to an open/close
sign.

Many design choices follow how today's robots behave in simulation, not a
general rule:

- The actions send OSC_POSE's per-step pose change, because every supported
  robot's default arm controller is OSC_POSE.
- The dexterous hands relax open without a command, so the simulator repeats
  their last command.
- Some robots and robot-gripper pairs are rejected because they don't fit
  this design and would need hardcoded workarounds:
  - The GR1 humanoids (see "Humanoids: left out by design"). Among other
    problems, placement assumes a robot's base point is at its bottom, and a
    GR1's base point is its pelvis.
  - `SpotWithArm`, which falls over.
  - The Inspire hands on any robot but their own (`PandaDexRH`,
    `PandaDexLH`).

A custom robot, or a robosuite upgrade that changes a robot's defaults, can
break any of these assumptions without an error. Check such a robot in a real
simulation before relying on it, and expect it to need changes.

## A fresh MuJoCo model for every scene

Each new simulation builds and compiles its own MuJoCo model from its scene.
The interface assumes scenarios vary fundamental object properties, such as
shape, size, mass, or which objects and robots exist, that MuJoCo fixes once
the model is compiled. Without that assumption, scenes differing only in
values MuJoCo can set at reset (poses, colors) could share one compiled model,
reuse its data across simulations and skip the compile after the first, which
would save about 25% of the run time of a 300-step simulation.

## Robot shapes

A `Robot`'s shape is its exact collision geometry: the union of the convex
hulls of its MuJoCo collision geoms in robosuite's start pose, which is the
same every episode. `meshes/robot_meshes.py` builds a robot's mesh the first
time it is used (1-5 s), and `meshes/robot_shapes.py` caches it in
`~/.cache/scenic/robosuite`, as Isaac caches its converted assets. The cache
key holds robosuite's and MuJoCo's versions and a digest of `robot_meshes.py`,
so upgrading either or changing the builder rebuilds the meshes; old keys'
folders are left behind.

Each hull is shrunk 1 mm, so that robosuite's flush layouts (Lift's Panda
pedestal against the table) don't count as overlaps.

**A possible source of inefficiency.** The meshes have 9,000 to 41,000
faces. Scenic tests bounding boxes first, so a robot far from everything
costs about the same as a box. A robot near other objects costs a mesh check
each time. Measured on an M-series Mac under load (load average 16), so
expect less on an idle one:

| Scene (20 scenes each) | Exact meshes | 0.6 x 0.6 x 1.2 m boxes |
|---|---|---|
| A Panda at a random spot near the table, with a cube on it | 15-20 ms per try | 0.6 ms |
| A Panda, a Tiago and a Spot at random spots near the table | 67-79 ms per try | 0.6 ms |

Loading a cached mesh takes 34 ms (Panda) to 137 ms (Tiago). If a scene that
rejects many samples becomes slow, a robot's `shape` can be replaced with a
`BoxShape`, at the cost of the 17-33 cm that a box loses around the pedestal
and the arms.

## Uncommanded parts

robosuite assumes a policy or operator commands every part every step, and
corrects what drifts. Scenic's actions command only some parts on some
steps. Each robot keeps robosuite's default controller config, except that
torsos and heads go on absolute input (`_absoluteTorsoAndHeadConfig`), and
what an uncommanded part does follows from that config:

- **Arms** (OSC_POSE, delta input) are not held. A delta goal is the hand's
  measured pose plus the delta, so with a 0 command the arm holds up its own
  weight (0.00 mm over 50 s idle) but gives way to any other load and stays
  where it was pushed. On a Panda, 2 s of 1 / 5 / 20 N moved the hand
  2.7 / 23 / 99 mm, and the offset grows for as long as the load stays.
  Following robosuite's design, a behavior that needs a loaded arm to stay
  put keeps commanding it; the simulator adds no arm hold. `HoldPosition`
  is that behavior: it steers the hand back to where it started every step.
  Steering alone (a goal at the target) leaves an offset that grows with the
  load, 3.2 mm for a 0.5 kg cube on a Panda, so it adds an integral term
  (gain 0.05), which brings the offset to 0.00 mm within about 100 steps. The
  integral is capped at one step's travel (5 cm), so a blocked arm does not
  push ever harder. Idle for 300 steps, that cube sank the hand 165 mm; held,
  0.02 mm. Orientation is left free, as in `MoveEndEffectorTo` (the hand
  turned 1.1 deg in 30 s under that cube). A robot runs one behavior, so a
  two-armed robot cannot yet hold one arm while another behavior moves the
  other.
- **Torsos and heads on joint-position control** are put on absolute input,
  which robosuite's Tiago config already uses. On delta input, as with the
  arms, the goal follows the measured pose, so the arms' reaction drags the
  torso and head away. Absolute input reads 0 as "go to joint angle 0": with
  all-zero actions Tiago's torso fell from 0.057 to 0. So the simulator
  resends the controller's start goal (`holdCommands`), as robosuite's teleop
  does for the torso (`Device.get_torso_action`).
- **Grippers** hold their last command; the dexterous hands need theirs
  repeated (see "Dexterous hands").

## Behaviors

- **`OpenGripper`/`CloseGripper`.** robosuite moves a gripper's command only
  part of the way per step, so one action doesn't open or close it. The ramp
  counts steps but the fingers move in seconds, so at high control rates the
  command reaches its limit before the fingers have moved; the behaviors wait
  for both. "Stopped" (no finger joint moves more than 1 mm or 1 mrad in
  0.1 s) was reached by every gripper at 10-500 Hz, open, closed, or closed
  on an object.
- **`MoveEndEffectorTo` timeouts.** Out of reach, robosuite's controller can
  swing the arm across the table, so the behavior gives up once the end
  effector is 5 cm farther from the target than its closest approach. It also
  gives up when the closest approach hasn't shrunk by a tenth in 3 s (blocked
  or stuck).

## Robot joints: not readable from the scenario

A Robot's joint positions and velocities are not Scenic properties.
`getProperties` returns a robot's properties unchanged, since its base is
fixed, and `Robot` declares no joint property for it to fill. So `require`,
`record` and the scenario's own code can't see the arm's pose. Behaviors and
monitors can read it from the robosuite robot in `self.robosuiteObject`, as
`_MoveGripperFully` does for the finger joints. The `PrintJoints` monitor
uses this: `require monitor PrintJoints(ego)` prints the arm joints every
step (a Panda's 7 angles in radians) while the robot runs its own behavior.
It is a monitor rather than a behavior because a robot runs one behavior, so
it would have to give up its own to run this one.

`qvel[robot._ref_joint_vel_indexes]` gives the velocities, and
`_ref_gripper_joint_pos_indexes[arm]` the gripper's joints. Exposing them as
properties would need a dynamic `Robot` property (e.g. `jointPositions`) and
a robot branch in `getProperties`, with a choice of how to split multi-arm
robots' joints by arm.

## Viewer

The on-screen viewer uses MuJoCo's free camera (`render_camera=None`), which
the mouse can rotate, pan and zoom; robosuite's default, `frontview`, locks
it. `frontview` looks along x at one robot, so in scenes with robots facing
each other along x the near robot hides the far one. robosuite reads
`render_camera` only to set up the on-screen viewer, so headless runs are
unchanged. The free camera opens on robosuite's `DEFAULT_FREE_CAM` (2 m from
(0, 0, 1), 20° down); a run's view isn't reproducible once dragged.
robosuite's named cameras stay selectable from the viewer's panel. A camera
option can come when a scenario needs a fixed view (e.g. recording).

## Dexterous hands

The PandaDex robots' Inspire hands take a finger pose (`SimpleGripController`),
not a nudge like the other grippers. With no command the fingers relax open
within about a second. The gripper actions therefore send the signs of the
hand's `grasp_qpos` (open rotates the thumb across and straightens the
fingers; close bends them), and the simulator repeats the last one.
`OpenGripper`/`CloseGripper` already wait for the finger joints to stop, so
they work unchanged. The hands only fully open or close.

## Humanoids: left out by design

Leaving out humanoids is a deliberate design choice, not a gap waiting to be
filled. robosuite's only humanoids are the GR1s: `GR1`, `GR1ArmsOnly`,
`GR1FixedLowerBody` and `GR1FloatingBody`. They are rejected, along with
their Fourier hands. The interface once supported them, but each variant
needed its own workaround to behave like the other robots, and together the
workarounds made up a large share of the interface's code. Leaving them out
keeps the interface small. Every other robot drives its arms through
OSC_POSE, so the actions stay simple. Revisit this only if a scenario needs a
humanoid. The workarounds were:

- **Arm control.** All but `GR1FloatingBody` drive their arms with
  `WHOLE_BODY_IK`, which takes each hand's absolute pose, not OSC_POSE's
  per-step change. The actions converted every move to a pose and the
  simulator re-sent each arm's last pose every step, or the hands went to
  the base.
- **First robot only.** robosuite's IK reads targets in `robot0_base` and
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

`_unsupportedReason` in `simulator.py` names these, and a `ValueError` with
its reason is raised when the Robot's shape is built and again when a
simulation is created, before robosuite builds anything:

- `SpotWithArm`: with its legs uncommanded it falls over, base height 0.48 m
  to 0.12 m in 40 steps, in robosuite's own Lift too. `SpotWithArmFloating`
  works.
- The GR1 humanoids and their Fourier hands, left out by design (above).
- The Inspire hands (`InspireRightHand`, `InspireLeftHand`) as the `gripper`
  of any robot but their own (`PandaDexRH`, `PandaDexLH`, which get them by
  default). On a Panda's wrist the fingers start inside the arm, and closing
  stops at a mean bend of 0.59 instead of about 1.

A scene also needs exactly one Table, unrotated (robosuite's table arena has
no orientation), and at least one Robot.

## Future work: dexterous hands

- **Inspire hands on other robots.** To support `InspireRightHand` and
  `InspireLeftHand` on robots other than their own PandaDex robot, the hand
  has to be mounted so the fingers start clear of the wrist, and closing has
  to reach a full bend.
- **Partial grasps.** The Inspire hands can only open or close fully. Finger
  poses between the two, or per finger, would need a new gripper action.
