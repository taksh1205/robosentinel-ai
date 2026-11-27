"""Single-pass bounded video scoring with separate calibrated novelty and known-class signals.
Review only; never a robot control or safety decision.
"""

import math

import cv2

from .conformal import NormalCalibrator
from .review_model import score
from .video import MotionDetector, Tracker
from .visual_memory import Memory, embed


def analyze_review_video(
    path,
    encoder,
    classifier,
    references,
    calibration,
    *,
    alpha=0.05,
    stride=1,
    max_frames=300,
    batch_size=16,
    detector=None,
):
    """Use Bonferroni allocation for two review channels, not independent probabilities.

    Calibration must contain independent normal observations representative of deployment.
    Frame-wise guarantees require exchangeability; no video-wide guarantee is claimed.
    """
    if not 0 < alpha < 1 or min(stride, max_frames, batch_size) < 1:
        raise ValueError("Invalid review budget or frame limits")
    if len(calibration) < math.ceil(2 / alpha) - 1:
        raise ValueError("Insufficient calibration samples for allocated review budget")
    memory = Memory(embed(encoder, references), [f"reference-{i}" for i in range(len(references))])

    def novelty(vectors):
        return [memory.query(v, 1)[0]["distance"] for v in vectors]

    cal_n = NormalCalibrator(novelty(embed(encoder, calibration)))
    cal_c = NormalCalibrator(score(classifier, calibration))
    detector = detector or MotionDetector()
    tracker = Tracker()
    cap = cv2.VideoCapture(str(path))
    frames = []
    images = []
    pending = []
    events = []
    current = None

    def flush():
        if not images:
            return
        vs = embed(encoder, images)
        logits = score(classifier, images)
        for f, v, logit in zip(pending, vs, logits):
            matches = memory.query(v)
            n = matches[0]["distance"]
            p = cal_n.pvalue(n)
            q = cal_c.pvalue(float(logit))
            channels = [
                name for name, value in [("novelty", p), ("known_class", q)] if value <= alpha / 2
            ]
            f.update(
                novelty=n,
                known_class_logit=float(logit),
                novelty_pvalue=p,
                known_class_pvalue=q,
                reference_matches=matches,
                review_channels=channels,
                review=bool(channels),
            )
            frames.append(f)
        images.clear()
        pending.clear()

    try:
        if not cap.isOpened():
            raise ValueError("Cannot open video")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Invalid video FPS")
        index = 0
        while len(frames) + len(pending) < max_frames:
            ok, im = cap.read()
            if not ok:
                break
            if index % stride == 0:
                h, w = im.shape[:2]
                objects = tracker.update(detector(im), len(frames) + len(pending), w, h)
                pending.append(dict(frame=index, seconds=index / fps, objects=objects))
                images.append(im)
                if len(images) == batch_size:
                    flush()
            index += 1
        flush()
    finally:
        cap.release()
    if not frames:
        raise ValueError("No decodable frames")
    for f in frames:
        if f["review"]:
            if current is None:
                current = dict(
                    start_seconds=f["seconds"], end_seconds=f["seconds"], frames=0, channels=[]
                )
            current["end_seconds"] = f["seconds"]
            current["frames"] += 1
            current["channels"] = sorted(set(current["channels"] + f["review_channels"]))
        elif current is not None:
            events.append(current)
            current = None
    if current is not None:
        events.append(current)
    return dict(
        scope="Offline visual review only; known-class logits and novelty are not hazard probabilities. Frame-wise calibration assumes exchangeability; correlated frames preclude video-wide guarantees.",
        alpha=alpha,
        channel_alpha=alpha / 2,
        calibration_count=len(calibration),
        fps=fps,
        stride=stride,
        detector=detector.name,
        frames=frames,
        events=events,
    )
