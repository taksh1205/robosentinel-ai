"""Offline video research adapter. Motion regions are not semantic detections."""

import math

import cv2


class MotionDetector:
    name = "frame_difference"

    def __init__(self):
        self.previous = None

    def __call__(self, frame):
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        previous, self.previous = self.previous, gray
        if previous is None:
            return []
        mask = cv2.threshold(cv2.absdiff(previous, gray), 25, 255, cv2.THRESH_BINARY)[1]
        mask = cv2.dilate(mask, None, iterations=2)
        contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        return [
            ("motion_region", tuple(map(int, cv2.boundingRect(c))), None)
            for c in contours
            if cv2.contourArea(c) >= 80
        ]


class YoloDetector:
    name = "yolo_local_weights"

    def __init__(self, weights):
        from pathlib import Path

        if not Path(weights).is_file():
            raise ValueError("Local weights required")
        from ultralytics import YOLO

        self.model = YOLO(weights)

    def __call__(self, frame):
        result = self.model.predict(frame, verbose=False)[0]
        return [
            (
                result.names[int(c)],
                (int(x), int(y), max(1, int(X) - int(x)), max(1, int(Y) - int(y))),
                float(p),
            )
            for (x, y, X, Y), c, p in zip(
                result.boxes.xyxy.cpu().tolist(),
                result.boxes.cls.cpu().tolist(),
                result.boxes.conf.cpu().tolist(),
            )
        ]


class Tracker:
    def __init__(self, max_gap=2, max_distance=0.15):
        self.active = {}
        self.next_id = 0
        self.max_gap = max_gap
        self.max_distance = max_distance

    def update(self, detections, index, width, height):
        self.active = {k: v for k, v in self.active.items() if index - v[0] <= self.max_gap}
        used = set()
        output = []
        for category, (x, y, w, h), confidence in sorted(detections, key=lambda d: (d[0], d[1])):
            center = ((x + w / 2) / width, (y + h / 2) / height)
            candidates = [
                (math.dist(center, v[2]), k)
                for k, v in self.active.items()
                if k not in used and v[1] == category
            ]
            distance, k = min(candidates, default=(float("inf"), None))
            if distance > self.max_distance:
                k = self.next_id
                self.next_id += 1
            previous = self.active.get(k)
            used.add(k)
            self.active[k] = (index, category, center)
            output.append(
                dict(
                    track_id=k,
                    category=category,
                    box=[x, y, w, h],
                    center=list(center),
                    detector_confidence=confidence,
                    displacement=math.dist(center, previous[2]) if previous else None,
                )
            )
        return output


def analyze(path, detector=None, stride=1, max_frames=300):
    if stride < 1 or max_frames < 1:
        raise ValueError("Positive frame limits required")
    detector = detector or MotionDetector()
    tracker = Tracker()
    cap = cv2.VideoCapture(str(path))
    frames = []
    index = 0
    try:
        if not cap.isOpened():
            raise ValueError("Cannot open video")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Invalid video FPS")
        while len(frames) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if index % stride == 0:
                h, w = frame.shape[:2]
                objects = tracker.update(detector(frame), len(frames), w, h)
                frames.append(dict(frame=index, seconds=index / fps, objects=objects))
            index += 1
        if not frames:
            raise ValueError("No decodable frames")
    finally:
        cap.release()
    return dict(
        detector=detector.name,
        scope="Image-plane observations only; no collision or safety inference",
        fps=fps,
        stride=stride,
        frames=frames,
    )
