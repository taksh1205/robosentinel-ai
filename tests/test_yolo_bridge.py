"""YOLO annotation conversion, without video footage or model downloads."""

import unittest

from robot_attention.yolo_bridge import observations_from_yolo, parse_yolo_labels


class YoloBridgeTests(unittest.TestCase):
    def test_two_boxes_convert_to_valid_centers(self):
        data = "0 0.5 0.5 0.2 0.4\n1 0.3 0.4 0.2 0.2\n"
        out = observations_from_yolo(
            text=data,
            class_names=["person", "tree"],
            video_id="video-01",
            frame_id="frame-02",
            context="sidewalk",
            robot_center=(0.5, 0.7),
        )
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0].category, "person")
        self.assertEqual(out[1].robot_y, 0.7)
        self.assertFalse(out[0].hazard)

    def test_bad_class_or_bbox_rejected(self):
        for line in ("2 .5 .5 .2 .2", "0 .98 .5 .2 .2", "0 .5 .5 -.2 .2", "0 abc .2 .2 .2"):
            with self.subTest(line=line), self.assertRaises(ValueError):
                parse_yolo_labels(line, ["person"])

    def test_empty_annotations(self):
        self.assertEqual(parse_yolo_labels("", ["person"]), [])


if __name__ == "__main__":
    unittest.main()
