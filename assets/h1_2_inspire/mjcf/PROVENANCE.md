# h1_2_inspire MJCF provenance

Built by `scripts/build_h1_2_inspire.py` from unitreerobotics/unitree_ros commit `157ff950351e5f535e03c5d85a16b7d594b3dbcc`, `robots/h1_2_description/h1_2.xml` and its meshes (BSD-3, Unitree; `assets/h1_2/LICENSE`).

* fixed base: pelvis at 0.15 0.2 0.25 m, yaw 0 deg, forward pitch 20 deg, under a static `h1_2_mount` body at the world origin, on a 7 cm-radius stand; legs and pelvis geometry removed
* right arm in natural table-manipulation ranges: {'right_shoulder_pitch_joint': (-2.2, 0.6), 'right_shoulder_roll_joint': (-1.3, 0.38), 'right_shoulder_yaw_joint': (-1.6, 1.6), 'right_wrist_roll_joint': (-2.0, 2.0)}
* waist and left arm fixed (left arm parked: {'left_shoulder_pitch_joint': -0.48, 'left_shoulder_roll_joint': 0.351, 'left_shoulder_yaw_joint': -0.0, 'left_elbow_joint': 1.558, 'left_wrist_roll_joint': 1.154, 'left_wrist_pitch_joint': -0.219, 'left_wrist_yaw_joint': 0.984}, left hand joints 0.25 rad)
* right Inspire hand: 6 actuated joints (R_thumb_proximal_yaw_joint, R_thumb_proximal_pitch_joint, R_index_proximal_joint, R_middle_proximal_joint, R_ring_proximal_joint, R_pinky_proximal_joint) and joint equality couplings and ranges from Inspire's hand description (as the SPACES ur7e_inspirehand)
