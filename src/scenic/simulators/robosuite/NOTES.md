# robosuite interface: notes

## Built for robosuite's existing modules

The interface was written against the robots, grippers and objects that ship
with robosuite, using their default controller configs. Custom robots,
grippers or controller setups will probably not work without changes: the
code assumes things those built-in modules happen to share, such as OSC_POSE
arms named `right`/`left` and grippers that respond to an open/close sign.

## Unsupported on purpose: the GR1 humanoids

The interface targets robosuite's single- and two-arm manipulators. The GR1
humanoids (`GR1`, `GR1FixedLowerBody`, `GR1ArmsOnly`, …) are left out for now.
They need their own implementation, for two reasons:

- **Arm control.** `simulator.py` keeps each robot's default controller, and
  the actions in `actions.py` assume its arms are OSC_POSE. That holds for
  every robosuite robot except the humanoids: GR1's default composite
  controller is `WHOLE_BODY_IK` with joint-position arms
  (`robosuite/controllers/config/robots/default_gr1.json`). Humanoids and any
  other robot whose arms aren't OSC_POSE are not supported yet, and
  `RobosuiteSimulation` rejects them with a `ValueError`.
- **Grippers.** GR1 uses the Fourier dexterous hands
  (`robosuite/models/grippers/fourier_hands.py`). They don't fit the
  open/close gripper actions:
  - `OpenGripper`/`CloseGripper` (`behaviors.scenic`) wait for
    `gripper.current_action` to stop changing and the finger joints to stop
    moving. The Fourier hands never update `current_action` and, like the
    Inspire hands below, probably don't hold a command, so the hand may drift
    back once the behavior returns. Not run.
  - `OpenGripperAction` sends -1 to all six degrees of freedom. The hands'
    `grasp_qpos` keeps the last one at +3 in both the open and closed poses,
    so all -1 is probably not "open". This comes from reading the code and
    hasn't been run.

Every other robosuite gripper except the Inspire hands responds only to the
sign of its command (the plain `RobotiqThreeFingerGripper` also uses its size,
which only changes speed), so open/close covers them.

Supporting GR1 would mean picking its arm controller, telling when a gripper
has finished moving without relying on `current_action`, and getting per-gripper
open/close command vectors (for example from `grasp_qpos`).

## Other robots and hands rejected

`RobosuiteSimulation` raises a `ValueError` for these (`_UNSUPPORTED` in
`simulator.py`), before robosuite builds anything:

- `SpotWithArm`: with its legs uncommanded it falls over, base height 0.48 m
  to 0.12 m in 40 steps, in robosuite's own Lift too. `SpotWithArmFloating`
  works.
- `SpotArm`, `LeggedManipulatorModel`: in `robosuite.ALL_ROBOTS`, but
  robosuite can't build them (`robosuite.make` raises `KeyError`).
- `PandaDexRH`, `PandaDexLH`, and the `InspireRightHand`/`InspireLeftHand`
  grippers: the Inspire hands never update `current_action` and don't hold a
  command, so the next step's 0 sends the hand back toward neutral. Closing
  one would need the command re-sent every step.
- The Fourier hands, as above.

A scene also needs exactly one Table, unrotated (robosuite's table arena has
no orientation), and at least one Robot.
