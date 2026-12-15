# tidybot_leaphand MJCF provenance

Built by `scripts/build_tidybot_leaphand.py` from google-deepmind/mujoco_menagerie commit `eea4c7431b63da8278b0ff31638e0b0e941cec0e`, `stanford_tidybot/tidybot.xml` and its meshes: the TidyBot base (MIT, Stanford IPRL; `assets/tidybot/LICENSE`) and the Kinova Gen3 (BSD-3, Kinova; `assets/gen3/LICENSE`, from Menagerie's kinova_gen3), with the LEAP Hand of `assets/ur7e_leaphand` (the SPACES model; palm subtree and meshes unchanged) in place of the Robotiq 2F-85.

* parked base: centre at x +0.000 m, y +0.000 m on the floor of the table-less scene (z = 0.0), heading 0 deg; a static body under `tidybot_mount` at the world origin; geometry massless
* arm riser column: 0 cm
* Gen3 joints `gen3_joint_1..7`; continuous joints limited to +-2 pi; armature 0.1 (Menagerie's kinova_gen3)
* LEAP palm on the flange with the UR7e-LEAP's tool0 offset; Robotiq, base and wrist cameras dropped
