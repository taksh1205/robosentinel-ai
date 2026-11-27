#!/usr/bin/env python3
"""Clean semantic detector (logits-based) for 5-frame smoke test.

This script reuses the image-token alignment logic from
`run_frame_anomaly_detection.py` (only the working parts) and implements a
deterministic logits-based Stage A/B classifier.

It strictly loads the processor from the base model (not from the adapter)
and then loads the PEFT adapter into the base model.

Outputs a JSON and CSV with per-frame fields requested by the user.
"""
import argparse
import json
from pathlib import Path
from typing import List, Dict, Optional

import torch
from transformers import AutoProcessor, AutoModelForCausalLM
from peft import PeftModel
from PIL import Image


DEFAULT_IM_START_TOKEN = "<|im_start|>"
DEFAULT_IM_END_TOKEN = "<|im_end|>"
DEFAULT_IMAGE_TOKEN = "<|image_pad|>"

SEMANTIC_LABELS = [
    "normal",
    "collision_bushes",
    "fire_truck_conflict",
    "car_collision",
    "train_impact",
    "stairs_fall",
    "hole_fall",
    "stuck_near_trash_can",
    "bike_wall_squeeze_collision",
    "hose_flip",
    "curb_path_drop",
    "failed_climb_flip",
    "unknown_anomaly",
]

# Alias map: natural-language phrases per semantic class
ALIAS_MAP = {
    'normal': [
        "normal delivery robot scene",
        "robot moving normally",
        "safe robot navigation",
    ],
    'collision_bushes': [
        "collision with bushes",
        "robot hits bushes",
        "robot runs into bushes",
        "bush collision",
    ],
    'fire_truck_conflict': [
        "fire truck conflict",
        "robot near fire truck",
        "robot crossing in front of fire truck",
        "emergency vehicle conflict",
    ],
    'car_collision': [
        "car collision",
        "vehicle collision",
        "car turn collision",
    ],
    'train_impact': [
        "robot is hit by train",
        "robot on train track",
        "train impact",
    ],
    'stairs_fall': [
        "robot falls down stairs",
        "stairs fall",
        "robot on stairs",
        "fall on steps",
        "stair edge fall",
    ],
    'hole_fall': [
        "robot falls into hole",
        "hole in road",
        "ground hole fall",
        "road hole hazard",
    ],
    'stuck_near_trash_can': [
        "robot stuck near trash can",
        "trash can obstacle",
        "blocked by trash can",
        "robot navigation stuck",
    ],
    'bike_wall_squeeze_collision': [
        "robot squeezed between bike and wall",
        "bike wall collision",
        "collision with bike",
        "narrow gap collision",
    ],
    'hose_flip': [
        "robot hits hose",
        "hose obstacle",
        "robot flips over hose",
        "water hose collision",
    ],
    'curb_path_drop': [
        "curb drop",
        "sidewalk edge drop",
        "robot falls off curb",
        "path edge fall",
    ],
    'failed_climb_flip': [
        "failed climb",
        "robot tries to climb curb",
        "robot flips while climbing",
        "slope climb failure",
    ],
    'unknown_anomaly': [
        "unknown unsafe anomaly",
        "abnormal robot failure",
        "unsafe robot scene",
    ],
}


def build_image_prompt_text(use_n: int, visible: str) -> str:
    return DEFAULT_IM_START_TOKEN + " " + " ".join([DEFAULT_IMAGE_TOKEN] * use_n) + " " + DEFAULT_IM_END_TOKEN + "\n" + visible


def parse_seconds_from_filename(name: str) -> Optional[int]:
    import re

    m = re.search(r"(\d{1,4})", name)
    if not m:
        return None
    try:
        return int(m.group(1))
    except Exception:
        return None


def find_frame_near(frames_root: Path, video: str, target_sec: Optional[int]) -> Optional[Path]:
    base = frames_root / video
    if not base.exists():
        return None
    candidates = sorted(list(base.rglob("*.jpg")))
    if not candidates:
        return None
    if target_sec is None:
        return candidates[len(candidates) // 2]
    best = None
    best_diff = None
    for p in candidates:
        s = parse_seconds_from_filename(p.name)
        if s is None:
            continue
        diff = abs(s - target_sec)
        if best is None or diff < best_diff:
            best = p
            best_diff = diff
    if best:
        return best
    return candidates[len(candidates) // 2]


def score_candidates(model, tokenizer, base_inputs: Dict, candidates: List[List[int]]) -> List[float]:
    """Batch-score candidate token id sequences by summing next-token log-probs."""
    device = next(model.parameters()).device
    base_ids = base_inputs["input_ids"][0].to(device)
    base_len = base_ids.shape[0]
    pad_id = getattr(tokenizer, "pad_token_id", None) or getattr(tokenizer, "eos_token_id", None) or 0

    seqs = []
    for cand in candidates:
        seq = torch.tensor(list(cand), dtype=base_ids.dtype, device=device)
        full = torch.cat([base_ids, seq], dim=0)
        seqs.append(full)

    max_len = max(s.shape[0] for s in seqs)
    batch_size = len(seqs)
    batch_ids = torch.full((batch_size, max_len), pad_id, dtype=base_ids.dtype, device=device)
    attn = torch.zeros_like(batch_ids)
    for i, s in enumerate(seqs):
        L = s.shape[0]
        batch_ids[i, :L] = s
        attn[i, :L] = 1

    model_inputs = {"input_ids": batch_ids, "attention_mask": attn}
    # replicate processor tensors along batch dim where applicable
    for k, v in base_inputs.items():
        if k in ("input_ids", "attention_mask"):
            continue
        if isinstance(v, torch.Tensor):
            model_inputs[k] = v.repeat(batch_size, *([1] * (v.dim() - 1))).to(device)
        else:
            model_inputs[k] = v

    with torch.no_grad():
        out = model(**model_inputs)
    logits = out.logits

    scores = []
    for i, cand in enumerate(candidates):
        s_val = 0.0
        for offset, tid in enumerate(cand):
            pos = base_len + offset
            idx = max(0, pos - 1)
            lp = torch.log_softmax(logits[i, idx, :], dim=-1)
            try:
                s_val += float(lp[int(tid)].item())
            except Exception:
                s_val += float(lp[0].item())
        scores.append(s_val)
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-frames", type=int, default=5)
    ap.add_argument("--targeted", action='store_true', help='Run the exact 10-frame targeted list of known anomalies')
    ap.add_argument("--semantic-mode", choices=['raw_sum','length_normalized','class_prompt_normalized','object_keyword_normalized'], default='length_normalized', help='Semantic scoring mode to use')
    ap.add_argument("--anomaly-threshold", type=float, default=0.0)
    args = ap.parse_args()

    MODEL_ID = args.model_id
    ADAPTER = args.adapter
    FRAMES_ROOT = Path(args.frames)
    OUT_DIR = Path(args.out)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # Load processor from base model only (do NOT load from adapter)
    try:
        processor = AutoProcessor.from_pretrained(MODEL_ID, local_files_only=True)
        print("Loaded processor from local cache")
    except Exception:
        processor = AutoProcessor.from_pretrained(MODEL_ID)

    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        raise RuntimeError("Processor must provide a tokenizer")

    # Load base model and then adapter into it
    base = AutoModelForCausalLM.from_pretrained(MODEL_ID, trust_remote_code=True)
    base.to(device); base.eval()
    model = base
    try:
        model = PeftModel.from_pretrained(base, ADAPTER, is_trainable=False)
        model.to(device); model.eval(); print("Loaded adapter into base model")
    except Exception as e:
        print("Adapter load failed, using base model:", e)
        model = base

    # If targeted mode is requested, use the exact filepaths + ground-truths
    targeted_map = {
        # robot_video5
        'robot_video5/window_000/frame_002.jpg': 'normal',
        'robot_video5/window_003/frame_001.jpg': 'collision_bushes',
        # robot_video6
        'robot_video6/window_000/frame_002.jpg': 'fire_truck_conflict',
        'robot_video6/window_002/frame_002.jpg': 'car_collision',
        'robot_video6/window_004/frame_002.jpg': 'stairs_fall',
        'robot_video6/window_007/frame_002.jpg': 'hole_fall',
        'robot_video6/window_010/frame_002.jpg': 'stuck_near_trash_can',
        'robot_video6/window_012/frame_002.jpg': 'bike_wall_squeeze_collision',
        # robot_video7
        'robot_video7/window_003/frame_000.jpg': 'hose_flip',
        'robot_video7/window_011/frame_002.jpg': 'curb_path_drop',
    }

    selected = []
    if args.targeted:
        # build absolute paths for the targeted files
        for rel_path, gt in targeted_map.items():
            p = FRAMES_ROOT / rel_path
            selected.append((rel_path.split('/')[0], None, p, gt))
        # limit to max-frames if requested
        selected = selected[: args.max_frames]
    else:
        # Desired frames prioritized on robot_video5/6/7; we'll take first N as requested
        desired = [
            ("robot_video5", 2),
            ("robot_video7", 3),
            ("robot_video5", 14),
            ("robot_video6", 2),
            ("robot_video7", 47),
            ("robot_video6", 22),
            ("robot_video6", 37),
            ("robot_video6", 53),
            ("robot_video7", 15),
            ("robot_video7", 60),
        ]

        for vid, sec in desired[: args.max_frames]:
            p = find_frame_near(FRAMES_ROOT, vid, sec)
            selected.append((vid, sec, p, None))

    results = []

    # Additional candidate maps for new modes
    CLASS_PROMPT_MAP = {
        'normal': ["The scene is normal."],
        'collision_bushes': ["The anomaly is a collision with bushes."],
        'fire_truck_conflict': ["The anomaly is a fire truck conflict."],
        'car_collision': ["The anomaly is a car collision."],
        'train_impact': ["The anomaly is a train impact."],
        'stairs_fall': ["The anomaly is the robot falling down stairs.", "The robot falls down stairs."],
        'hole_fall': ["The robot falls into a hole."],
        'stuck_near_trash_can': ["The robot is stuck near a trash can."],
        'bike_wall_squeeze_collision': ["The robot is squeezed between a bike and wall.", "The robot is in a narrow gap collision."],
        'hose_flip': ["The robot flips over a hose.", "The robot collides with a hose."],
        'curb_path_drop': ["The robot drops off a curb.", "The robot falls off a curb."],
        'failed_climb_flip': ["The robot fails to climb and flips.", "The robot flips while trying to climb."],
        'unknown_anomaly': ["An unknown anomaly is present."]
    }

    OBJECT_KEYWORD_MAP = {
        'normal': ["normal", "normal path", "no anomaly"],
        'collision_bushes': ["bushes collision", "robot hits bushes", "bushes obstacle"],
        'fire_truck_conflict': ["fire truck", "emergency vehicle", "fire truck conflict"],
        'car_collision': ["car collision", "vehicle collision", "car turn collision"],
        'train_impact': ["train impact", "train track impact", "robot near train"],
        'stairs_fall': ["stairs", "stair fall", "robot falls on stairs", "steps fall"],
        'hole_fall': ["hole", "road hole", "robot falls into hole"],
        'stuck_near_trash_can': ["trash can", "stuck near trash", "blocked by trash can"],
        'bike_wall_squeeze_collision': ["bike wall", "bike wall squeeze", "narrow gap collision"],
        'hose_flip': ["hose", "hose flip", "robot flips over hose"],
        'curb_path_drop': ["curb", "curb drop", "sidewalk edge drop"],
        'failed_climb_flip': ["failed climb", "climb flip", "robot flips while climbing"],
        'unknown_anomaly': ["unknown anomaly", "unusual robot failure"]
    }

    def get_candidates_for_sem(sem_label: str, mode: str) -> List[str]:
        if mode == 'raw_sum' or mode == 'length_normalized':
            return ALIAS_MAP.get(sem_label, [sem_label.replace('_', ' ')])
        elif mode == 'class_prompt_normalized':
            return CLASS_PROMPT_MAP.get(sem_label, [sem_label.replace('_', ' ')])
        elif mode == 'object_keyword_normalized':
            return OBJECT_KEYWORD_MAP.get(sem_label, [sem_label.replace('_', ' ')])
        else:
            return ALIAS_MAP.get(sem_label, [sem_label.replace('_', ' ')])

    def score_candidates_with_metric(tok_phrase_list: List[List[int]], metric: str = 'norm') -> List[float]:
        # tok_phrase_list is list of token id lists
        scores = []
        for tokids in tok_phrase_list:
            if len(tokids) == 0:
                scores.append(float('-inf'))
                continue
            try:
                raw = score_candidates(model, tokenizer, base_inputs, [tokids])[0]
            except Exception as e:
                print('Candidate scoring error', e)
                raw = float('-inf')
            if metric == 'raw':
                scores.append(float(raw))
            else:
                scores.append(float(raw) / max(1, len(tokids)))
        return scores

    for i, item in enumerate(selected, start=1):
        # item is either (vid, sec, path, gt) when targeted or (vid, sec, path, None)
        if len(item) == 4:
            vid, sec, img_p, forced_gt = item
        else:
            vid, sec, img_p = item
            forced_gt = None
        if img_p is None:
            print(f"[{i}] No frame for {vid} at {sec}s")
            continue
        print(f"[{i}/{len(selected)}] Processing {img_p}")
        try:
            img = Image.open(img_p).convert('RGB')
            img = img.resize((336, 336))
            proc_out = processor(text=[''], images=[img], padding=False, return_tensors='pt')

            image_grid = proc_out.get('image_grid_thw')
            n_patches = None
            if image_grid is not None:
                try:
                    th = int(image_grid[0][1].item())
                    tw = int(image_grid[0][2].item())
                    n_patches = th * tw
                except Exception:
                    n_patches = None

            merge_size = 1
            try:
                ip = getattr(processor, 'image_processor', None)
                if ip is not None and hasattr(ip, 'merge_size'):
                    merge_size = int(getattr(ip, 'merge_size') or 1)
            except Exception:
                merge_size = 1

            try:
                cfg_merge = None
                if hasattr(model, 'config') and hasattr(model.config, 'vision_config'):
                    vc = model.config.vision_config
                    cfg_merge = getattr(vc, 'spatial_merge_size', None)
                if (merge_size is None or int(merge_size) <= 1) and cfg_merge:
                    merge_size = int(cfg_merge)
            except Exception:
                pass

            if n_patches is not None and merge_size > 1:
                try:
                    effective_patches = max(1, n_patches // (merge_size * merge_size))
                    use_n = effective_patches
                except Exception:
                    use_n = n_patches
            else:
                use_n = n_patches if n_patches is not None else 144

            visible = 'Classify this frame as normal or anomaly. Reply with a single word.'
            img_tokens_text = build_image_prompt_text(use_n, visible)
            tokenized = tokenizer(img_tokens_text, return_tensors='pt')

            inputs = {'input_ids': tokenized['input_ids'], 'attention_mask': tokenized.get('attention_mask')}
            for k, v in proc_out.items():
                if k in inputs:
                    continue
                inputs[k] = v

        except Exception as e:
            print('Prepare error for', img_p, e)
            results.append({
                'filepath': str(img_p),
                'ground_truth': None,
                'predicted_main': 'unknown',
                'semantic_label': 'unknown',
                'score_normal': None,
                'score_anomaly': None,
                'delta': None,
            })
            continue

        # Move tensors to device
        base_inputs = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}

        # Stage A: score 'normal' vs 'anomaly' using aliases.
        try:
            # score normal aliases and take max using selected semantic mode
            normal_aliases = get_candidates_for_sem('normal', args.semantic_mode)
            normal_tok_ids = [tokenizer.encode(a, add_special_tokens=False) for a in normal_aliases]
            metric = 'raw' if args.semantic_mode == 'raw_sum' else 'norm'
            normal_scores = score_candidates_with_metric(normal_tok_ids, metric=metric)
            score_normal = float(max(normal_scores)) if normal_scores else float('-inf')

            # For anomaly score, compute the best candidate score across all non-normal semantic classes
            best_sem = None
            best_sem_score = float('-inf')
            best_alias = None
            for sem in [lbl for lbl in SEMANTIC_LABELS if lbl != 'normal']:
                candidates = get_candidates_for_sem(sem, args.semantic_mode)
                alias_token_ids = [tokenizer.encode(a, add_special_tokens=False) for a in candidates]
                scores = score_candidates_with_metric(alias_token_ids, metric=metric)
                for aid, s in zip(candidates, scores):
                    if s is None:
                        continue
                    if s > best_sem_score:
                        best_sem_score = s
                        best_sem = sem
                        best_alias = aid
            score_anomaly = float(best_sem_score) if best_sem is not None else float('-inf')
            # delta
            delta = score_anomaly - score_normal
        except Exception as e:
            print('Scoring error for', img_p, e)
            score_normal = None
            score_anomaly = None
            delta = None

        if delta is None:
            predicted_main = 'unknown'
            semantic_label = 'unknown'
            winning_alias = None
            semantic_score = None
        else:
            predicted_main = 'anomaly' if delta > args.anomaly_threshold else 'normal'
            if predicted_main == 'anomaly':
                # Stage B: score semantic labels (exclude 'normal') using alias phrases
                try:
                    best_sem = None
                    best_sem_score = float('-inf')
                    best_alias = None
                    best_sem_score_normalized = float('-inf')
                    metric = 'raw' if args.semantic_mode == 'raw_sum' else 'norm'
                    for sem in [lbl for lbl in SEMANTIC_LABELS if lbl != 'normal']:
                        candidates = get_candidates_for_sem(sem, args.semantic_mode)
                        alias_token_ids = [tokenizer.encode(a, add_special_tokens=False) for a in candidates]
                        scores = score_candidates_with_metric(alias_token_ids, metric=metric)
                        # pick best alias by metric for this class
                        top_idx = int(max(range(len(scores)), key=lambda j: scores[j]))
                        top_score = scores[top_idx]
                        top_alias = candidates[top_idx]
                        # raw score for reporting
                        try:
                            top_raw = score_candidates(model, tokenizer, base_inputs, [tokenizer.encode(top_alias, add_special_tokens=False)])[0]
                        except Exception:
                            top_raw = float('-inf')
                        # decide global best using normalized score when metric=='norm'
                        compare_score = top_score if metric == 'norm' else (top_raw / max(1, len(tokenizer.encode(top_alias, add_special_tokens=False))))
                        if compare_score > best_sem_score_normalized:
                            best_sem_score_normalized = compare_score
                            best_sem_score = top_raw
                            best_sem = sem
                            best_alias = top_alias
                    if best_sem is None:
                        semantic_label = 'unknown'
                        semantic_score = None
                        semantic_score_normalized = None
                        winning_alias = None
                    else:
                        semantic_label = best_sem
                        semantic_score = float(best_sem_score)
                        semantic_score_normalized = float(best_sem_score_normalized)
                        winning_alias = best_alias
                except Exception as e:
                    print('Semantic alias scoring failed for', img_p, e)
                    semantic_label = 'unknown'
                    semantic_score = None
                    semantic_score_normalized = None
                    winning_alias = None
            else:
                semantic_label = 'normal'
                semantic_score = None
                semantic_score_normalized = None
                winning_alias = None

            # determine ground truth: forced if targeted, else None (could be inferred from path)
            gt = forced_gt if forced_gt is not None else None
            # compute correctness
            correct = False
            if gt is None:
                correct = False
            else:
                if gt == 'normal' and predicted_main == 'normal':
                    correct = True
                elif gt != 'normal' and predicted_main == 'anomaly' and semantic_label == gt:
                    correct = True

            rec = {
                'filepath': str(img_p),
                'ground_truth': gt,
                'predicted_main': predicted_main,
                'semantic_label': semantic_label,
                'winning_alias': winning_alias,
                'score_normal': score_normal,
                'score_anomaly': score_anomaly,
                'delta': delta,
                'semantic_score': semantic_score,
                'semantic_score_normalized': semantic_score_normalized,
                'correct': correct,
            }
        results.append(rec)
        print('Result:', rec)

    # Write outputs
    out_json = OUT_DIR / 'results.json'
    out_csv = OUT_DIR / 'results.csv'
    out_sum = OUT_DIR / 'summary.txt'
    with open(out_json, 'w', encoding='utf-8') as jf:
        json.dump(results, jf, indent=2)
    with open(out_csv, 'w', encoding='utf-8') as cf:
        cf.write('filepath,ground_truth,predicted_main,semantic_label,winning_alias_or_prompt,score_normal,score_anomaly,delta,semantic_score_raw,semantic_score_normalized,correct\n')
        for r in results:
            cf.write(','.join([
                f'"{r.get("filepath","")}"',
                str(r.get('ground_truth','') or ''),
                r.get('predicted_main','') or '',
                r.get('semantic_label','') or '',
                (r.get('winning_alias') or ''),
                str(r.get('score_normal','') or ''),
                str(r.get('score_anomaly','') or ''),
                str(r.get('delta','') or ''),
                str(r.get('semantic_score','') or ''),
                str(r.get('semantic_score_normalized','') or ''),
                str(r.get('correct','') or ''),
            ]) + '\n')

    # Write a short summary
    normal_correct = sum(1 for r in results if r.get('ground_truth') == 'normal' and r.get('predicted_main') == 'normal')
    anomaly_detected = sum(1 for r in results if r.get('predicted_main') == 'anomaly')
    semantic_correct = sum(1 for r in results if r.get('ground_truth') not in (None, 'normal') and r.get('semantic_label') == r.get('ground_truth'))
    accuracy = sum(1 for r in results if r.get('correct')) / max(1, len(results))
    from collections import Counter
    wrong_labels = [r.get('semantic_label') for r in results if r.get('ground_truth') not in (None, 'normal') and not r.get('correct')]
    most_common_wrong = Counter(wrong_labels).most_common(1)
    most_common_wrong_label = most_common_wrong[0][0] if most_common_wrong else ''
    with open(out_sum, 'w', encoding='utf-8') as sf:
        sf.write(f'Mode: {args.semantic_mode}\n')
        sf.write(f'Frames: {len(results)}\n')
        sf.write(f'Accuracy: {accuracy:.3f}\n')
        sf.write(f'Normal correct: {normal_correct}\n')
        sf.write(f'Anomaly detected count: {anomaly_detected}\n')
        sf.write(f'Semantic correct count: {semantic_correct}\n')
        sf.write(f'Most common wrong label: {most_common_wrong_label}\n')
        sf.write('Notes: per-frame details in results.csv and results.json\n')

    print('Wrote', out_json, out_csv)


if __name__ == '__main__':
    main()
