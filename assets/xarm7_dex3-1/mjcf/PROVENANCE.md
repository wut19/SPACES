# xarm7_dex3-1 MJCF provenance

Built by `scripts/build_xarm7_dex3_1.py` from MuJoCo Menagerie commit `370c43965323c0944b433b202aac5058b5f907a9`:

* arm: `ufactory_xarm7/xarm7_nohand.xml` and its meshes (BSD-3, UFACTORY; `assets/xarm7/LICENSE`)
* hand: the right Dex3-1 of `unitree_g1/g1_with_hands.xml` and its meshes (BSD-3, Unitree; `assets/dex3_1/LICENSE`)

Mount: the palm frame (hand axis +x, palm back face at x = 0) at the xArm7 flange (link7 origin, tool axis +z), hand +x along tool +z (quat `0.7071068 0 -0.7071068 0`), no adapter. Change MOUNT_QUAT / add an offset in the builder for a real mount.
