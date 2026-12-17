# Kutra URDF v2: corrected model for retraining

This is the corrected URDF of Kutra, a 12-DOF quadruped, plus notes for whoever (human or agent) retrains the walking policy. Read all of this before changing the training code.

```
kutra_description/        ROS 2 (ament_cmake) package: urdf/kutra.urdf, meshes/*.stl, launch/display.launch.py
mass_report.json          per-link mass and what it is made of
make_urdf_v2.py           the generator (needs the FreeCAD inputs from the main project; here for reference)
deploy_contract/          how a trained policy must be exported so the Gazebo teleop stack can run it
```

View it: put `kutra_description` in a colcon workspace, build, then `ros2 launch kutra_description display.launch.py`.

## What changed from v1 (the URDF the current policy was trained on)

v1 was Jay's SolidWorks SW2URDF export. Its FR and BL shoulder frames are rotated 180° (gimbal lock), so the knees sit 105 to 160 mm from where they are in the CAD. All its limits are 0, and its masses are too small. **A policy trained on v1 does not transfer to v2.** Retrain from scratch.

| | v1 (old training) | v2 (this) |
|---|---|---|
| Geometry | SW2URDF, FR/BL shoulder wrong, knee pivots wrong | FreeCAD rebuild; hips/shoulders on the SolidWorks coordinate systems, **knees moved to the real pivot** (below) |
| Axis signs | differ per leg | **the same on every leg** (below) |
| Mass | 3.62 kg, PLA 30% from link meshes | **5.30 kg**, computed per part (below) |
| Joint limits | 0 in the URDF, ±0.5 / ±1.2 rad assumed in training | ±0.5236 hip, ±1.5708 shoulder/knee (still placeholders) |
| Effort / velocity | 6 N·m assumed, no speed limit | **3.32 N·m, 4.27 rad/s** at the joint |
| Feet | found from mesh vertices in build_model.py | `<LEG>_foot` fixed links with a 12 mm sphere collision |

## Knee pivot fix (2nd commit)

SolidWorks' `<leg>_knee_cs` is **not on the real knee axis**: it is 43 mm off on FR and 11–13 mm off on FL, BR and BL. v1 (Jay's export), the first commit of this repo and the old training all inherited this.

The real axis was measured in FreeCAD. It is where the lower leg's gear ring is concentric with the upper leg's 608 bearing (0.0 mm apart on every joint). Each knee joint now sits on that axis, and the lower-leg mesh, inertia and foot were re-expressed in the moved frame.

Result: on all four legs, upper = 125 mm (shoulder to knee) and lower = 125 mm (knee to foot). Before the fix the lower-leg lengths came out as 166, 112, 136 and 136 mm.

Hips and shoulders were already within 0.2 mm and are unchanged.

## Frames and conventions

- Base frame `base_link`: **+z up, forward = −y**. The front legs (FR, FL) are at y ≈ −0.105 m and the back legs at y ≈ +0.276 m. The old training also walked toward −y.
- **Naming caveat.** In a right-handed frame with z up and forward = −y, robot-left is +x. FR and BR are at +x, so geometrically they are on the **left**. Either the L/R labels are swapped or the CAD is mirrored. The names were kept as they are. Settle this before mapping joints to real servos.
- Joint order everywhere: `FR, FL, BR, BL` × `hip, shoulder, knee`.
- Axes (checked by moving each joint +0.1 rad):
  - every `*_hip` turns about the forward axis (−y): +q moves each foot toward +x
  - every `*_shoulder` and `*_knee` turns about +x: +q moves each foot toward +y (backward)
  - Flipped compared with the FreeCAD URDF: FR_shoulder, FR_knee, BR_hip, BR_shoulder, BR_knee, BL_hip. The trot ranges in the main project's FREECAD_ASSEMBLY.md use the old signs, so negate them for those joints.
- q = 0 is the CAD pose: front knees bend forward and back knees bend backward, with every foot about 166 mm below its shoulder. The IK stance (foot 180 mm below the shoulder, within the joint limits) comes out symmetric: shoulder/knee ≈ (+0.046, −0.16) rad on the front legs and (−0.047, +0.16) rad on the back legs.
- Joints are driven at the output. Each servo drives its joint through a 32:56 gear pair, so the servo angle is 1.75 × the joint angle. The URDF models the joint side only. The hardware layer applies the ×1.75 and the sign of each servo.

## Mass model (computed per solid from the FreeCAD assembly)

- **Printed parts:** PLA, 1240 kg/m³, 50% rectilinear infill, 1.2 mm walls/top/bottom (3 × 0.4 mm). Mass = ρ·(0.5·V + 0.5·min(A·t, V)). The inertia uses the same solid + shell split, so it is a real inertia tensor of the infilled part, not a scaled copy.
- **Servos:** the 12 servo bodies in the CAD (32.5 cm³, 20 × 45 × 54 mm) are set to **60 g each**. We don't have DS2312 data, so the numbers are a **DS3218 stand-in** (21.5 kg·cm and 0.14 s/60° at 6.8 V). Joint effort = 2.11 N·m × 1.75 × 0.9 gear efficiency = 3.32 N·m. Joint speed = 7.48 / 1.75 = 4.27 rad/s.
- **Bearings:** the 40 bearings (608-size, 22 × 7 mm) are 12 g each.
- **Not included:** battery, electronics, wiring, screws. The 8 mm rods and the shafts are counted as PLA; if they are steel or aluminium, the body is heavier.
- Per link: base 1.859 kg (4 hip servos), hip 0.354, upper 0.325, lower 0.180 kg.

## Retraining suggestions (MuJoCo + NumPy PPO, the `kutra_mujoco` project)

1. **build_model.py**
   - Point it at `kutra_description/urdf/kutra.urdf`.
   - **Delete the PLA mass recompute.** The URDF masses and inertias are now correct and are the single source of truth.
   - Use the `<LEG>_foot` sphere geoms for contact instead of searching for mesh tips.
   - Keep the trunk box, or derive one from the base mesh bounds.
   - Set the actuator `forcerange` from the URDF `effort` (3.32), not 6. Keep position servos (kp ≈ 25, kv ≈ 0.8); retune if it can't stand at 3.32 N·m.
   - Re-solve the standing stance with the new axes. Check that all 4 stance vectors look alike now that the signs match. If they don't, something is wrong.
2. **Speed limit.** MuJoCo has no joint speed limit. Model the servo torque–speed curve in env.py at each substep: `tau_max = effort * clip(1 - |qd|/4.27, 0, 1)`. Without it the policy will learn motions the real servos can't make.
3. **Forward-speed command (needed for teleop).**
   - Add `cmd` (m/s) as the **last** observation element (OBS = 51).
   - Sample it per episode in [0, 0.5], sometimes exactly 0.
   - Track it in the reward: replace `self.cmd` with a per-env array.
   - Scale the reference trot stride by `cmd / CMD_MAX`.
   - In env.py set `CMD_IN_OBS = True`, `CMD_MAX = 0.5` (or your max) and `FORWARD_AXIS = '-y'`. `deploy_contract/policy_runtime.py` already does this when `cmd_in_obs` is true.
   - Turning (yaw rate) comes later. Navigation needs it, so leave room for a second command.
4. **Domain randomisation**, so the policy survives Gazebo and later hardware:
   - foot friction 0.5–1.25
   - link masses ±15%, plus 0–0.5 kg on the base (battery)
   - motor strength ±20%
   - kp/kv ±20%
   - 0–20 ms action latency
   - the random pushes it already has
5. **Observation.** v1 reads the base's linear velocity and height. Gazebo can supply them (ground-truth odometry), so this is fine for sim teleop. A real robot can't, so a hardware-bound policy must drop them or learn an estimator.
6. **Keep the observation order** of v1's `env.obs()` (plus `cmd` at the end). If you change it, update `deploy_contract/policy_runtime.py` to match and say so.

## What to hand back (the deploy contract)

The Gazebo side runs any policy exported in this format:

1. `python export_policy.py models/policy_best.pkl export/v2`. It writes `policy.npz` (MLP weights + observation normaliser) and `policy.json` (joint order, stance q0, base_z, kp/kv/torque, dt = 0.02, gait, `cmd_in_obs`, `cmd_max`).
2. `python test_parity.py export/v2` must print `parity OK`. It replays the training env against `policy_runtime.py`.
3. Send back `export/v2/` and the exact URDF you trained with.

On the deployment machine: `ros2 launch kutra_gazebo sim.launch.py model:=v2`. Its Gazebo setup has:
- 1 ms DART physics
- each joint driven by a PD (Gazebo JointPositionController, p = kp, d = kv, clamped at max_torque), with the policy running at 50 Hz
- contacts only at the foot spheres and the trunk box, μ = 1
- forward speed from `/cmd_vel.linear.x` (keyboard, gamepad, later Nav2)

## Open items

- Real DS2312 torque and speed; then update `SERVO_*` in make_urdf_v2.py and regenerate.
- The L/R naming question above.
- Real joint ranges, and the materials of the rods and shafts.
- Battery and electronics mass and position.
