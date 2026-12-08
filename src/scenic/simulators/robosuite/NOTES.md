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
on a torso and head that its robosuite config puts under delta joint-position
control. A delta command is a change of joint angle, so an uncommanded 0
means "stay wherever you are now": each step's push from the arms became the
new pose, the torso tilted about 9 mrad over one reach, and the other hand,
mounted on it, strayed up to 3.4 cm. `_controllerConfig` switches torsos and
heads on joint-position control to absolute input, as robosuite's own Tiago
config does. An absolute command is a target joint angle, which the
controller's PD servo (stiffness kp) tracks: the joint still gives under
load, but springs back instead of drifting. The simulator holds that target at
the start pose (`holdCommands`), like an uncommanded arm. Over the same reach
the torso now stays within 0.4 mrad and the other hand within 0.6 mm.
PandaOmron's torso gets the same setting; its stiff lift joint drifted only
0.02 mm without it. With the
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
- **IK settings.** Robosuite's IK moves the joints `dq * ik_integration_dt`
  per solve, and `dq` pulls each joint toward its rest pose by its nullspace
  weight times its angle. At the default 0.1 that pull is 50 times the torso
  roll's angle, so the torso flipped every step: the hands sagged 1.5 cm in the
  first second and wobbled 4 mm at 10 Hz and 13 mm at 5 Hz. The torso's
  0.02 rad per-solve clip bounded that but left the other hand compensating
  for torso motion that never came, so it strayed about 2 cm during a reach.
  `_controllerConfig` sets `ik_integration_dt` to 0.02 and keeps the clips'
  per-solve sizes (0.4 rad for the arms, the torso's raised to 0.2): hands
  now hold within 0.1 mm from 2 Hz to 50 Hz, and stray under 1 mm.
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

- **GR1ArmsOnly reaches about 18 cm** from its start pose, with the arm then
  nearly straight; 20 cm forward stalls 17 mm short, within 1 mm of the best
  any arm pose gets (a least-squares search from 40 starts, orientation held
  or free). Reaches near the limit are slow: 18 cm takes about 6.5 s. GR1 uses
  its torso and reaches further, but not across to the table's centerline
  from (-0.55, 0).

- **A GR1 grasp needs the hand rolled and the table raised.** With the start
  orientation, the palm reaches 4 cm below and 10 cm ahead of the grip site
  and lands on the cube, while the thumb stays above it. Rolled -210 deg about
  the robot's forward axis, the open thumb lies level beside the palm, and
  `test_scripted_gr1_grasp_lifts_cube` lifts a 4 cm cube 10 cm (10 of 10
  prototype runs). Rolled, the IK can't bring the hand below about z = 0.92,
  so that test raises the table top to 0.9 m; at 0.8 m the hand stalls
  3.5 mm short of the grasp pose, and at 0.85 m 6 mm. +180 deg settles 5 cm off target where -180 deg doesn't. The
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
