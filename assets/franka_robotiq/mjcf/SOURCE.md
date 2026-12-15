# Franka + Robotiq Assets

This directory collects public URDF/Xacro references for a Franka/Panda arm
with a Robotiq 2F-85 gripper.

## Primary Source

- Repository: https://github.com/peterdavidfagan/franka_robotiq
- Local copy: `upstream/peterdavidfagan_franka_robotiq/franka_robotiq_description`
- Key file: `upstream/peterdavidfagan_franka_robotiq/franka_robotiq_description/urdf/robot.urdf.xacro`
- Standard asset entry: `urdf/franka_robotiq.urdf.xacro`

The primary Xacro attaches Robotiq to the Panda flange:

```xml
<xacro:include filename="$(find franka_description)/robots/panda_arm.xacro"/>
<xacro:include filename="$(find robotiq_description)/urdf/robotiq_2f_85_macro.urdf.xacro"/>
<xacro:robotiq_gripper ... parent="$(arg arm_id)_link8">
  <origin xyz="0 0 0" rpy="0 0 ${radians(0)}" />
</xacro:robotiq_gripper>
```

It depends on external ROS packages:

- `franka_description`
- `robotiq_description`

## Additional References

- `references/peter_robotiq_gripper.xacro`
  - MoveIt gripper-only config from the same `peterdavidfagan/franka_robotiq` repository.
- `urdf/robotiq_gripper_moveit_reference.xacro`
  - Standard-layout copy of `references/peter_robotiq_gripper.xacro`.
- `references/soibkhon_robotiq_mounted_on_panda.urdf.xacro`
  - Source repository: https://github.com/soibkhon/franka_robotiq_gripper
  - Shows an explicit fixed adapter joint:
- `urdf/franka_robotiq_adapter_reference.urdf.xacro`
  - Standard-layout copy of `references/soibkhon_robotiq_mounted_on_panda.urdf.xacro`.

```xml
<joint name="panda_robotiq_attachment_joint" type="fixed">
  <origin xyz="0 0 0.025" rpy="0 0 -0.7853"/>
  <parent link="panda_link8"/>
  <child link="cylinder_link"/>
</joint>
```

## Notes For This Repo

This directory now contains a self-contained local URDF entry:

- `urdf/franka_robotiq.urdf`

The local URDF combines:

- Franka Panda arm geometry and kinematics from
  `frankarobotics/franka_ros/franka_description`.
- Robotiq 2F-85 geometry and kinematics from the existing local
  `assets/robotiq_2f_85` asset, originally from ROS-Industrial / Robotiq.

All mesh paths in `urdf/franka_robotiq.urdf` are relative paths into this
directory's `meshes/visual` and `meshes/collision` folders, matching the style
of `assets/robotiq_2f_85/urdf/robotiq2F85_local.urdf`.

The original Xacro references are still preserved under `urdf/*.xacro`,
`references/`, and `upstream/` for provenance.

For fitting the current `"robotic arm"` masks, a full Franka+Robotiq URDF is
preferable to the gripper-only URDF.  For gripper-only fitting, regenerate masks
that cover only the Robotiq gripper.

## DROID Frame Consistency

The DROID H5 data verifies the wrist camera pose in the dataset's own gripper
frame, not the Franka-to-Robotiq mechanical mount:

- `observation/camera_extrinsics/11744905_left_gripper_offset`
- `observation/camera_extrinsics/11744905_right_gripper_offset`

Across the current local `data/droid` sample, the left stream mean is:

```text
[-0.07964493, 0.03995454, 0.01261243, -0.33272541, 0.00297082, -1.58565992]
```

and the right stream mean is:

```text
[-0.07805763, -0.02663287, 0.02182701, -0.33595295, -0.01083836, -1.57662492]
```

These are DROID 6-vectors `(x, y, z, roll, pitch, yaw)` with scipy Euler
`xyz` rotation in radians, interpreted as
`T_wrist_camera_in_droid_gripper_frame`.  The values are constant within an
episode and vary slightly across episodes/calibrations.  This interpretation
comes from upstream DROID:

```python
extrinsics[cam_id + "_gripper_offset"] = extrinsics[cam_id]
extrinsics[cam_id] = change_pose_frame(extrinsics[cam_id], gripper_pose)
```

where `change_pose_frame` computes `R_new = R_frame @ R_pose` and
`t_new = R_frame @ t_pose + t_frame`.  Recomputing local
`11744905_left/right` with
`observation/robot_state/cartesian_position` and `*_gripper_offset` matches the
stored H5 camera extrinsics to floating-point precision.

The public Xacro files above expose candidate mechanical mounts only:

- `peter_direct`: `panda_link8 -> robotiq_arg2f_base_link` at identity.
- `soibkhon_adapter`: `panda_link8 -> robotiq_arg2f_base_link` with
  `xyz=(0, 0, 0.051)` and `rpy=(0, 0, -0.7853)`.

Neither candidate is proven by the DROID H5 fields alone.  For the current CEI
wrist pipeline, use the DROID gripper frame as the root for gripper-only
fitting, or provide an explicit calibrated transform from
`droid_gripper_frame` to the chosen URDF root before using a full
Franka+Robotiq model.

Machine-readable candidates are recorded in `mount_candidates.json`.
