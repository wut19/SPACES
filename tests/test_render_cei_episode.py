import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from spaces.rendering.render_cei_episode import (
    _composite_name,
    _deliver_view_artifacts,
    _load_bind_pose,
    _read_camera_intrinsics,
    _write_camera_config,
    _write_camera_configs,
)


class BindPoseTest(unittest.TestCase):
    def test_uses_case_capture_pose(self):
        """The bind pose comes from the case layout, under a RELOCATABLE asset root.

        Everything for one embodiment now lives at
        ``<asset_root>/<case>/{mjcf,data,robogs}/``. The root being a parameter is the part
        that matters: layout paths were briefly made absolute against the repo's own
        assets/, which silently ignored any caller passing a different root, because
        ``Path("/a") / "/b"`` is ``/b``. This fixture is outside the repo, so it fails if
        that regresses.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bind_path = (
                root
                / "franka_leap"
                / "data"
                / "initial_poses"
                / "franka_leap_initial.npy"
            )
            bind_path.parent.mkdir(parents=True)
            expected = np.linspace(-1.0, 1.0, 23, dtype=np.float32)
            np.save(bind_path, expected)

            resolved_path, actual = _load_bind_pose(
                "franka_leap", root, trajectory_dim=23
            )

            self.assertEqual(resolved_path, bind_path.resolve())
            np.testing.assert_array_equal(actual, expected)
            # the root really is honoured, not just coincidentally correct
            self.assertTrue(str(resolved_path).startswith(str(root.resolve())))

    def test_rejects_trajectory_dimension_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            bind_path = Path(tmp) / "bind.npy"
            np.save(bind_path, np.zeros(23, dtype=np.float32))

            with self.assertRaisesRegex(SystemExit, "23 joints.*trajectory has 22"):
                _load_bind_pose(
                    "franka_leap",
                    Path(tmp),
                    trajectory_dim=22,
                    override=bind_path,
                )


class FixedCameraTest(unittest.TestCase):
    def test_droid_camera_config_is_self_contained(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            extrinsic_path = root / "extrinsic.json"
            intrinsics_path = root / "intrinsics.json"
            extrinsic_path.write_text(json.dumps({
                "T_cam_in_urdf_root": np.eye(4).tolist(),
                "intrinsics": {
                    "fx": 400.0,
                    "fy": 410.0,
                    "cx": 320.0,
                    "cy": 240.0,
                    "width": 640,
                    "height": 480,
                },
            }))

            K, width, height = _read_camera_intrinsics(extrinsic_path, intrinsics_path)
            output_path = root / "camera.json"
            _write_camera_config(output_path, "ext1", np.eye(4), K, width, height)
            view = json.loads(output_path.read_text())["views"]["ext1"]

            self.assertEqual(view["width"], 640)
            self.assertEqual(view["height"], 480)
            np.testing.assert_array_equal(np.asarray(view["K"]), K)
            np.testing.assert_array_equal(np.asarray(view["camtoworld"]), np.eye(4))


class MultiCameraTest(unittest.TestCase):
    """One eval pass, several cameras: the payload carries every view and the
    artifacts still land per camera.

    This is what makes the deform amortisation safe to use in the pipeline: the
    saving comes from rasterising both views from one deformed frame, but nothing
    downstream may notice -- ``<render_dir>/composite_over_inpainted.mp4`` is what
    the orchestrator's resume probe, the dashboard matrix and finalize all read.
    """

    def test_config_holds_every_view_with_its_own_pose(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "eval_camera_cei.json"
            K1 = np.diag([400.0, 410.0, 1.0]); K1[0, 2], K1[1, 2] = 320.0, 240.0
            K2 = np.diag([500.0, 510.0, 1.0]); K2[0, 2], K2[1, 2] = 300.0, 220.0
            T2 = np.eye(4); T2[0, 3] = 1.25
            _write_camera_configs(out, [
                {"view": "cei_ext1", "T": np.eye(4), "K": K1, "width": 640, "height": 480},
                {"view": "cei_ext2", "T": T2, "K": K2, "width": 320, "height": 240},
            ])
            views = json.loads(out.read_text())["views"]
            self.assertEqual(sorted(views), ["cei_ext1", "cei_ext2"])
            np.testing.assert_array_equal(np.asarray(views["cei_ext1"]["K"]), K1)
            np.testing.assert_array_equal(np.asarray(views["cei_ext2"]["K"]), K2)
            np.testing.assert_array_equal(np.asarray(views["cei_ext2"]["camtoworld"]), T2)
            self.assertEqual((views["cei_ext2"]["width"], views["cei_ext2"]["height"]),
                             (320, 240))

    def test_single_view_config_is_unchanged(self):
        """The one-camera payload must stay byte-identical to the old writer."""
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.json", Path(tmp) / "b.json"
            K = np.eye(3)
            _write_camera_config(a, "cei_ext1", np.eye(4), K, 640, 480)
            _write_camera_configs(b, [{"view": "cei_ext1", "T": np.eye(4), "K": K,
                                       "width": 640, "height": 480}])
            self.assertEqual(a.read_text(), b.read_text())

    def test_composite_name_is_canonical_for_one_camera(self):
        # One camera may stage IN its own output dir, so the name must already be
        # the canonical one there; several cameras share a staging dir and are
        # renamed on the way out.
        self.assertEqual(_composite_name("ext1", 1), "composite_over_inpainted.mp4")
        self.assertNotEqual(_composite_name("ext1", 2), _composite_name("ext2", 2))

    def test_each_camera_gets_its_own_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp) / "stage"
            (stage / "videos").mkdir(parents=True)
            for cam in ("ext1", "ext2"):
                (stage / f"cei_{cam}").mkdir()
                (stage / f"cei_{cam}" / "deform_robot_step000.png").write_text("f")
                (stage / "videos" / f"cei_{cam}_deform_robot.mp4").write_text(cam)
                (stage / f"composite_{cam}.mp4").write_text(f"composite-{cam}")
            for name in ("eval_camera_cei.json", "bind_pose.npy", "trajectory.npy"):
                (stage / name).write_text("shared")

            finals = {}
            for cam in ("ext1", "ext2"):
                finals[cam] = Path(tmp) / "renders" / f"franka_leap_{cam}"
                _deliver_view_artifacts(stage, finals[cam], f"cei_{cam}", cam, 2,
                                        keep_frames=False)

            for cam in ("ext1", "ext2"):
                d = finals[cam]
                # the canonical name every consumer keys on, holding THIS camera's video
                self.assertEqual((d / "composite_over_inpainted.mp4").read_text(),
                                 f"composite-{cam}")
                self.assertEqual((d / "videos" / f"cei_{cam}_deform_robot.mp4").read_text(),
                                 cam)
                self.assertTrue((d / "eval_camera_cei.json").is_file())
                # ...and NOT the other camera's
                other = "ext2" if cam == "ext1" else "ext1"
                self.assertFalse((d / "videos" / f"cei_{other}_deform_robot.mp4").exists())
                self.assertFalse((d / f"composite_{other}.mp4").exists())
                # frames are intermediates: discarded unless asked for
                self.assertFalse((d / f"cei_{cam}").exists())

            _deliver_view_artifacts(stage, Path(tmp) / "kept", "cei_ext1", "ext1", 2,
                                    keep_frames=True)
            self.assertTrue((Path(tmp) / "kept" / "cei_ext1"
                             / "deform_robot_step000.png").is_file())


if __name__ == "__main__":
    unittest.main()
