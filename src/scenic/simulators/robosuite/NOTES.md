# robosuite interface: notes

## Built for robosuite's existing modules

The interface was written against the robots, grippers and objects that ship
with robosuite, using their default controller configs. Custom robots,
grippers or controller setups will probably not work without changes: the
code assumes things those built-in modules happen to share, such as arms named
`right`/`left` under OSC_POSE (or GR1's WHOLE_BODY_IK), and grippers that
respond to an open/close sign (or the dexterous hands' `grasp_qpos`).

## The GR1 humanoids

`GR1`, `GR1ArmsOnly` and `GR1FixedLowerBody` are supported. `GR1FloatingBody` has OSC_POSE arms
on a torso and head under delta joint-position control, which read an
uncommanded 0 as "stay where you are": a reach dragged the torso along and
the other hand strayed up to 3.4 cm. The simulator steers such parts back to
their start pose each step (`jointStarts`; PandaOmron's torso too). With the
torso held, a right-hand reach lands up to about 14 cm from the start pose;
further, OSC_POSE nears the straight elbow and the reach fails with
`ManipulatorTimeout`. `GR1FixedLowerBody`'s default controller,
`WHOLE_BODY_MINK_IK`, lives in `robosuite.examples`, which the pip package
doesn't ship, so the simulator gives it GR1's `WHOLE_BODY_IK` config
(`_CONTROLLER_OF`); robosuite drops the config's legs and base, which it
lacks.

- **Arm control.** GR1's default controller is `WHOLE_BODY_IK`
  (`robosuite/controllers/config/robots/default_gr1.json`). It takes each
  hand's absolute pose in the robot's base frame, and moves the torso and legs
  as well as the arms to reach it. An uncommanded step's 0 would send both
  hands to the base, so the simulator holds each arm's last target
  (`holdCommands`), starting from where the hands start.
  `MoveEndEffectorAction` keeps OSC_POSE's meaning: the target is the
  translation ahead of the hand, at OSC_POSE's scale (0.05 m and 0.5 rad for a
  command of 1). The rotation turns the last target's orientation, not the
  hand's: the hand's orientation lags while the torso moves, and turning from
  it drifted 11 to 17 degrees over one reach.
- **First robot only.** Robosuite's IK reads targets in `robot0_base` and
  drives the `gripper0_*` grip sites whichever robot it belongs to
  (`robosuite/utils/ik_utils.py`, `default_gr1.json`'s `ref_name`). A GR1
  must therefore be the scene's first Robot, and `RobosuiteSimulation`
  rejects one that isn't. Other robots can follow it.
- **Base height.** A GR1's base is its pelvis, 0.95 m up (robosuite's
  `base_xpos_offset`), so the simulator raises every robot's base by that
  offset (0 for the others) and `new Robot on (x, y, 0)` stands a GR1 on the
  floor.
- **Grippers.** The Fourier hands, like the PandaDex robots' Inspire hands,
  take a finger pose (`SimpleGripController`), not a nudge like the other
  grippers. With no command the fingers relax open
  within about a second. The gripper actions therefore send the signs of the
  hand's `grasp_qpos` (open rotates the thumb across and straightens the
  fingers; close bends them), and the simulator repeats the last one.
  `OpenGripper`/`CloseGripper` already wait for the finger joints to stop, so
  they work unchanged; closing takes about 3 s.

Measured limits, from runs at 20 Hz unless noted:

- **GR1ArmsOnly reaches only about 10 cm** from its start pose with the
  hand's orientation fixed: 20 cm forward stalls about 17 mm short. Freeing
  the orientation didn't help. GR1 uses its torso and reaches further, but not
  across to the table's centerline from (-0.55, 0).
- **While one GR1 hand moves, the other strays** up to about 4 cm as the IK
  turns the torso. It settles back on its target, to under 0.1 mm, within
  about 2 s of the move ending.
- **At 10 Hz and below, GR1's hands oscillate** about 4 mm around a held
  target, so `MoveEndEffectorTo`'s default 1 mm tolerance can stall. They
  settle at 20 Hz and above.
- **A GR1's hands sag up to 1 cm in its first second** and then return to
  their start pose. A move in that time aims from the sagging hand, as OSC_POSE
  would.
- **A GR1 grasp needs the hand rolled and the table raised.** With the start
  orientation, the palm reaches 4 cm below and 10 cm ahead of the grip site
  and lands on the cube, while the thumb stays above it. Rolled -210 deg about
  the robot's forward axis, the open thumb lies level beside the palm, and
  `test_scripted_gr1_grasp_lifts_cube` lifts a 4 cm cube 10 cm (10 of 10
  prototype runs). Rolled, the IK can't bring the hand below about z = 0.92,
  so that test raises the table top to 0.9 m; at 0.8 m the hand stalls and
  then drifts. +180 deg settles 5 cm off target where -180 deg doesn't. The
  grasp was tried only with an axis-aligned cube near (-0.24, -0.315) and the
  robot facing +x; the thumb clears the cube by about 3 mm.
- **Scenarios can only turn the hand relative to its last target**, not to a
  set orientation, and the dexterous hands only fully open or close.

## Other robots and hands rejected

`RobosuiteSimulation` raises a `ValueError` for these (`_UNSUPPORTED` in
`simulator.py`), before robosuite builds anything:

- `SpotWithArm`: with its legs uncommanded it falls over, base height 0.48 m
  to 0.12 m in 40 steps, in robosuite's own Lift too. `SpotWithArmFloating`
  works.
- `SpotArm`, `LeggedManipulatorModel`: in `robosuite.ALL_ROBOTS`, but
  robosuite can't build them (`robosuite.make` raises `KeyError`).
- The dexterous hands named as a robot's `gripper` (`FourierRightHand`,
  `FourierLeftHand`, `InspireRightHand`, `InspireLeftHand`). Each fits only
  the robot it comes with: on a Panda's wrist the fingers start inside the
  arm, and closing stops at a mean bend of 0.59 instead of about 1. GR1 and
  `PandaDexRH`/`PandaDexLH` still get their own hands by default.

A scene also needs exactly one Table, unrotated (robosuite's table arena has
no orientation), and at least one Robot.
