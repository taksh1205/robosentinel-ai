import importlib.util
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "portable_manifest", ROOT / "scripts" / "portable_manifest.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ManifestTests(unittest.TestCase):
    def test_synthetic_one_window(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            frames = root / "frames" / "window_000"
            frames.mkdir(parents=True)
            (frames / "frame_000.jpg").write_bytes(b"FAKE IMAGE FOR MANIFEST TEST ONLY")
            csv = root / "labels.csv"
            csv.write_text(
                "window_id,raining,snow,broken_road,curb_present,obstacle_present,on_grass,stuck,label,notes\n0,0,0,0,1,1,0,0,1,obstacle present\n"
            )
            manifest = module.build_manifest(root / "frames", csv)
            self.assertEqual(len(manifest), 1)
            self.assertIn("anomaly state", manifest[0]["conversations"][1]["value"])
            self.assertIn("obstacle present", manifest[0]["conversations"][1]["value"])

    def test_invalid_label_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "frames").mkdir()
            csv = root / "labels.csv"
            csv.write_text(
                "window_id,raining,snow,broken_road,curb_present,obstacle_present,on_grass,stuck,label,notes\n0,0,0,0,0,0,0,0,5,bad\n"
            )
            with self.assertRaises(ValueError):
                module.build_manifest(root / "frames", csv)


if __name__ == "__main__":
    unittest.main()
