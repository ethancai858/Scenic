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
  - `OpenGripper`/`CloseGripper` (`behaviors.scenic`) stop once
    `gripper.current_action` stops changing. The Fourier hands never update
    `current_action`, so these behaviors return after one step, before the
    hand has moved.
  - `OpenGripperAction` sends -1 to all six degrees of freedom. The hands'
    `grasp_qpos` keeps the last one at +3 in both the open and closed poses,
    so all -1 is probably not "open". This comes from reading the code and
    hasn't been run.

Every other robosuite gripper responds only to the sign of its command (the
plain `RobotiqThreeFingerGripper` also uses its size, which only changes
speed), so open/close covers them.

Supporting GR1 would mean picking its arm controller, telling when a gripper
has finished moving without relying on `current_action`, and getting per-gripper
open/close command vectors (for example from `grasp_qpos`).
