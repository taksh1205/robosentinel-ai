#!/usr/bin/env python3
"""Deterministic frame-level anomaly detection runner.

Saves results as JSON and CSV, copies images into predicted folders, and prints simple metrics.

Usage:
    python3 scripts/run_frame_anomaly_detection.py \
        --model-id lmms-lab/LLaVA-OneVision-1.5-4B-Base \
        --adapter outputs/anomaly_run_quick_test \
        --frames robot_anomaly_project/dataset/frames \
        --out outputs/run_frame_anomaly_detection
"""
import argparse
import json
import os
import re
import shutil
from pathlib import Path
from typing import Dict, List, Optional

import torch
from transformers import AutoProcessor, AutoModelForCausalLM
from peft import PeftModel
import builtins
import sys
import os
import getpass

# Prevent any accidental interactive behavior when this script is run in a
# terminal that might forward stdin or prompt the user. We override common
# interactive entrypoints so the script runs in pure batch mode and never
# blocks waiting for input.
builtins.input = lambda *a, **k: ""
getpass.getpass = lambda *a, **k: ""
try:
    # Close any real stdin and replace with /dev/null so reads return EOF.
    try:
        sys.stdin.close()
    except Exception:
        pass
    sys.stdin = open(os.devnull, "r")
except Exception:
    # If anything goes wrong here, continue — we don't want to stop the run.
    pass

# repo utility used elsewhere in scripts
try:
    from src.dataset.data_utils import get_image_info
except Exception:
    # fallback if script is run outside of PYTHONPATH=ds
    def get_image_info(p, *_, **__):
        from PIL import Image
        return Image.open(p).convert('RGB')


DEFAULT_IM_START_TOKEN = "<|im_start|>"
DEFAULT_IM_END_TOKEN = "<|im_end|>"
DEFAULT_IMAGE_TOKEN = "<|image_pad|>"


def build_prompt() -> str:
    # Build a prompt that includes model image sentinel tokens plus the visible
    # '<image>' instruction line requested by the user. This keeps the visible
    # prompt while ensuring the model receives the image placeholder token it
    # expects so image features align with image tokens.
    return f"{DEFAULT_IM_START_TOKEN} {DEFAULT_IMAGE_TOKEN} {DEFAULT_IM_END_TOKEN}\n<image>\nRespond with ONLY one word: normal or anomaly."


def normalize_prediction(text: str) -> str:
    text = (text or "").lower()
    # try to find explicit token
    # Prefer explicit words; do NOT default to anomaly on errors
    if re.search(r"\bnormal\b", text):
        return "normal"
    if re.search(r"\banomaly\b", text):
        return "anomaly"
    # map common synonyms conservatively
    if re.search(r"\banomalous\b", text):
        return "anomaly"
    if re.search(r"\bno\b", text) and not re.search(r"\banomaly\b", text):
        return "normal"
    if re.search(r"\byes\b", text) and not re.search(r"\bnormal\b", text):
        return "anomaly"
    return "unknown"


def get_ground_truth_from_path(p: Path) -> Optional[str]:
    parts = [s.lower() for s in p.parts]
    if "normal" in parts:
        return "normal"
    if "anomaly" in parts or "anomalous" in parts:
        return "anomaly"
    return None


def compute_metrics(results: List[Dict]) -> Dict[str, float]:
    # compute metrics for anomaly class (anomaly as positive)
    tp = fp = fn = 0
    for r in results:
        gt = r.get("ground_truth")
        pred = r.get("predicted")
        if gt is None:
            continue
        if pred == "anomaly" and gt == "anomaly":
            tp += 1
        if pred == "anomaly" and gt == "normal":
            fp += 1
        if pred == "normal" and gt == "anomaly":
            fn += 1
        # unknown counts as neither TP nor TN -> hurts precision/recall implicitly
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", required=True, help="Base HF model id/path")
    ap.add_argument("--adapter", required=False, default=None, help="PEFT adapter dir (optional)")
    ap.add_argument("--frames", required=True, help="Directory containing frame subfolders (normal/anomaly)")
    ap.add_argument("--out", required=True, help="Output directory to write JSON/CSV and predicted folders")
    ap.add_argument("--max-new-tokens", type=int, default=3)
    ap.add_argument("--logits-classify", action='store_true', help="Use logits-scoring classifier (normal vs anomaly) instead of free-form generation")
    ap.add_argument("--score-delta", type=float, default=0.0, help="Decision threshold: require score(anomaly)-score(normal) > delta to predict anomaly")
    ap.add_argument("--sweep-delta", action='store_true', help="If set, run an automatic sweep over preset delta values and write per-delta results")
    ap.add_argument("--sweep-deltas", type=str, default=None, help="Optional comma-separated list of deltas to sweep (overrides default list). e.g. '2.0,2.25,2.5'")
    ap.add_argument("--prompt-text", type=str, default=None, help="Override the visible prompt text (visible '<image>...' part)")
    ap.add_argument("--max-images", type=int, default=0, help="Limit to first N images (0 = no limit)")
    ap.add_argument("--device", default=None, help="torch device (auto-detect if not provided)")
    args = ap.parse_args()

    MODEl_ID = args.model_id
    ADAPTER = args.adapter
    FRAMES_DIR = Path(args.frames)
    OUT_DIR = Path(args.out)
    MAX_NEW_TOKENS = int(args.max_new_tokens)
    MAX_IMAGES = int(args.max_images)

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    print("Device:", device)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pred_folders = {"normal": OUT_DIR / "predicted_normal", "anomaly": OUT_DIR / "predicted_anomaly", "unknown": OUT_DIR / "predicted_unknown"}
    for p in pred_folders.values():
        p.mkdir(parents=True, exist_ok=True)

    print("Loading processor (try adapter local -> model local -> network)...")
    processor = None
    # prefer processor saved alongside the adapter (local) to avoid remote downloads
    if ADAPTER:
        try:
            processor = AutoProcessor.from_pretrained(ADAPTER, local_files_only=True, trust_remote_code=False)
            print(f"Processor loaded from adapter dir: {ADAPTER}")
            processor.image_processor.merge_size = 1 
        except Exception:
            processor = None
    if processor is None:
        try:
            processor = AutoProcessor.from_pretrained(MODEl_ID, local_files_only=True, trust_remote_code=False)
            print(f"Processor loaded from local model cache: {MODEl_ID}")
            processor.image_processor.merge_size = 1 
        except Exception as e:
            print("Local-only processor load failed (or missing). Falling back to network - this may take time or require connectivity.")
            processor = AutoProcessor.from_pretrained(MODEl_ID, local_files_only=False, trust_remote_code=False)
            print("Processor loaded from network")

    print("Loading base model (using low_cpu_mem_usage=True to reduce peak memory)...")
    # low_cpu_mem_usage reduces peak RAM when loading large HF models on CPU
    try:
        base = AutoModelForCausalLM.from_pretrained(MODEl_ID, trust_remote_code=True, low_cpu_mem_usage=True)
    except TypeError:
        # older transformers may not support low_cpu_mem_usage arg
        base = AutoModelForCausalLM.from_pretrained(MODEl_ID, trust_remote_code=True)
    base.to(device)
    base.eval()
    print("Base model loaded")

    model = base
    if ADAPTER:
        # try to load a PEFT adapter
        try:
            model = PeftModel.from_pretrained(base, ADAPTER, is_trainable=False)
            model.to(device)
            model.eval()
            print(f"Loaded PEFT adapter from {ADAPTER}")
        except Exception as e:
            print("Failed to load adapter, using base model. Error:", e)
            model = base

    prompt = build_prompt()
    # if user passed a visible prompt override, use it for the visible portion
    visible_prompt_override = args.prompt_text
    use_logits = bool(args.logits_classify)
    SCORE_DELTA = float(args.score_delta)
    SWEEP = bool(args.sweep_delta)

    # gather images
    img_paths = [p for p in FRAMES_DIR.rglob("*.jpg")] + [p for p in FRAMES_DIR.rglob("*.png")]
    img_paths = sorted(set(img_paths))
    print(f"Found {len(img_paths)} images under {FRAMES_DIR}")
    if MAX_IMAGES > 0:
        img_paths = img_paths[:MAX_IMAGES]
        print(f"Limiting to first {MAX_IMAGES} images for a fast test")

    results = []
    # store per-image raw scores when using logits mode to allow threshold sweeps
    score_records = []  # list of dicts: {image, ground_truth, score_normal, score_anomaly}

    for i, img_p in enumerate(img_paths, 1):
        print(f"[{i}/{len(img_paths)}] Processing {img_p}")
        try:
            # load and resize image manually to avoid processor reshape errors
            from PIL import Image
            img = Image.open(img_p).convert("RGB")
            img = img.resize((336, 336))

            # First use the processor to obtain pixel_values and image grid info
            # Note: some processors expect a `text` argument even when we're only
            # interested in pixel_values/image_grid_thw. Provide an empty string
            # so the processor's text handling code doesn't attempt to iterate None.
            proc_outputs = processor(text=[''], images=[img], padding=False, return_tensors='pt')

            # Determine number of image patches (features)
            image_grid = proc_outputs.get('image_grid_thw')
            n_patches = None
            if image_grid is not None:
                # image_grid_thw is [batch, th, tw]
                try:
                    th = int(image_grid[0][1].item())
                    tw = int(image_grid[0][2].item())
                    n_patches = th * tw
                except Exception:
                    n_patches = None

            # Some processors use a merge_size (e.g., 2) which reduces the number
            # of image tokens expected by the model. Compute effective token count
            # by dividing by merge_size^2 when available.
            merge_size = 1
            try:
                ip = getattr(processor, 'image_processor', None)
                if ip is not None and hasattr(ip, 'merge_size'):
                    merge_size = int(getattr(ip, 'merge_size') or 1)
            except Exception:
                merge_size = 1
            # If processor's merge_size is not set or equals 1, try to read the
            # model's vision config (spatial_merge_size) which is what the model
            # expects when merging patches internally.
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
                    # use effective_patches for token count (what model expects)
                    n_patches_for_tokens = effective_patches
                except Exception:
                    n_patches_for_tokens = n_patches
            else:
                n_patches_for_tokens = n_patches

            # Build input_ids that contain exactly one image pad token per patch.
            tokenizer = getattr(processor, 'tokenizer', None)
            if tokenizer is None:
                raise RuntimeError('Processor has no tokenizer attached; cannot build input_ids')

            if n_patches is None:
                # fallback: if we cannot determine patches, use a small default repetition
                n_patches = 144

            # Construct special-image-token sequence using the merge-size-adjusted
            # token count (n_patches_for_tokens). The processor may report the
            # raw number of patches (n_patches) while the model expects fewer
            # image tokens after spatial merging (n_patches_for_tokens).
            use_n = n_patches_for_tokens if (n_patches_for_tokens is not None) else n_patches
            # use the visible prompt from CLI if provided, otherwise fall back
            # to the default visible prompt used previously
            visible = visible_prompt_override if visible_prompt_override is not None else '<image>\nRespond with ONLY one word: normal or anomaly.\nAnswer:'
            img_tokens_text = DEFAULT_IM_START_TOKEN + ' ' + ' '.join([DEFAULT_IMAGE_TOKEN] * use_n) + ' ' + DEFAULT_IM_END_TOKEN + '\n' + visible
            print('DEBUG: n_patches=', n_patches, 'n_patches_for_tokens=', n_patches_for_tokens, 'using_tokens=', use_n, 'merge_size=', merge_size)
            print('DEBUG: tokenizer=', tokenizer)
            try:
                tokenized = tokenizer(img_tokens_text, return_tensors='pt')
            except Exception as e:
                print('Tokenization failed for constructed image-token prompt:', e)
                raise

            # Merge tokenized text with processor pixel outputs
            inputs = {
                'input_ids': tokenized['input_ids'],
                'attention_mask': tokenized.get('attention_mask'),
            }
            # include processor outputs (pixel_values, etc.)
            for k, v in proc_outputs.items():
                if k in inputs:
                    continue
                inputs[k] = v

        except Exception as e:
            import traceback
            print("Processor/prepare error for", img_p, e)
            print(traceback.format_exc())
            results.append({"image": str(img_p), "error": str(e), "predicted": "unknown", "raw_text": ""})
            continue

        # move tensors to device
        inputs = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}

        # If logits-classify mode is requested, score two candidate labels using
        # the model's token logits instead of free-form generation.
        pred = 'unknown'
        raw = ''
        if use_logits:
            # stable short visible prompt per requirements
            visible = '<image>\nClassify this delivery robot scene.\nAnswer:'

            # Rebuild tokenized prompt with the canonical visible prompt so scoring
            # conditions match exactly what will be scored.
            img_tokens_text = DEFAULT_IM_START_TOKEN + ' ' + ' '.join([DEFAULT_IMAGE_TOKEN] * use_n) + ' ' + DEFAULT_IM_END_TOKEN + '\n' + visible
            tokenized = tokenizer(img_tokens_text, return_tensors='pt')
            # merge again with proc outputs
            inputs = {
                'input_ids': tokenized['input_ids'],
                'attention_mask': tokenized.get('attention_mask')
            }
            for k, v in proc_outputs.items():
                if k in inputs:
                    continue
                inputs[k] = v
            inputs = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}

            # prepare candidate text variants; include leading-space variants
            candidates = ["normal", " anomaly"]
            # helper to get token ids for a candidate string (no special tokens)
            def cand_token_ids(text: str):
                # use tokenizer to produce ids without adding special tokens
                ids = tokenizer.encode(text, add_special_tokens=False)
                return ids

            # function to compute total log-prob of a token id sequence under the model
            def score_token_ids(base_inputs, token_id_list):
                total_logprob = 0.0
                # make a copy of input_ids tensor
                cur_input_ids = base_inputs['input_ids']
                # ensure dims: (1, seq_len)
                for tid in token_id_list:
                    # run forward to get logits for next token (pass input_ids and other tensors)
                    with torch.no_grad():
                        out = model(input_ids=cur_input_ids, **{k: v for k, v in base_inputs.items() if k != 'input_ids'})
                    logits = out.logits  # (batch, seq_len, vocab)
                    # take logits for last position
                    last_logits = logits[:, -1, :]
                    log_probs = torch.log_softmax(last_logits, dim=-1)
                    lp = float(log_probs[0, tid].item())
                    total_logprob += lp
                    # append tid to cur_input_ids for next-step conditioning
                    cur_input_ids = torch.cat([cur_input_ids, torch.tensor([[tid]], device=cur_input_ids.device)], dim=1)
                return total_logprob

            # tokenize candidates and score them
            cand_scores = {}
            for c in candidates:
                ids = cand_token_ids(c)
                if len(ids) == 0:
                    cand_scores[c] = float('-inf')
                    continue
                try:
                    score = score_token_ids(inputs, ids)
                except Exception as e:
                    print('Scoring failed for', c, 'error:', e)
                    score = float('-inf')
                cand_scores[c] = score

            # choose best candidate by score (but DO NOT finalize decision here if sweep is requested)
            # map back to canonical labels — consider both plain and leading-space tokenizations
            score_normal = max(cand_scores.get('normal', float('-inf')), cand_scores.get(' normal', float('-inf')))
            score_anomaly = max(cand_scores.get('anomaly', float('-inf')), cand_scores.get(' anomaly', float('-inf')))
            # record raw scores for later thresholding
            raw_scores_text = f"score(normal)={score_normal:.4f} score(anomaly)={score_anomaly:.4f}"
            print(f"SCORES: {raw_scores_text}")

            # save scores for sweep/thresholding later
            score_records.append({
                'image': str(img_p),
                'ground_truth': get_ground_truth_from_path(img_p),
                'score_normal': float(score_normal),
                'score_anomaly': float(score_anomaly),
                'raw_scores_text': raw_scores_text,
            })

            # apply provided threshold immediately when not sweeping
            if not SWEEP:
                delta = score_anomaly - score_normal
                if delta > SCORE_DELTA:
                    pred = 'anomaly'
                else:
                    pred = 'normal'
        else:
            # --- Generation: run deterministic generation (previously we experimented
            # with a constrained logits-processor; that was reverted). Keep generation
            # simple and deterministic to allow prompt ablation experiments.
            with torch.no_grad():
                try:
                    gen = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, num_beams=1)
                except Exception as e:
                    print("Generation error for", img_p, e)
                    results.append({"image": str(img_p), "error_gen": str(e)})
                    continue

            # Decode only the newly generated tokens (slice off the input prompt tokens).
            raw = ""
            try:
                # gen may be a tensor or a tuple (sequences, scores)
                gen_seq = gen[0] if isinstance(gen, (tuple, list)) else gen
                if isinstance(gen_seq, torch.Tensor):
                    input_len = None
                    if 'input_ids' in inputs and isinstance(inputs['input_ids'], torch.Tensor):
                        input_len = inputs['input_ids'].shape[1]
                    # if we can, slice off the input tokens to get only generated tokens
                    if input_len is not None and gen_seq.shape[1] > input_len:
                        gen_part = gen_seq[:, input_len:]
                    else:
                        gen_part = gen_seq
                    # if empty after slicing, fall back to whole sequence
                    if gen_part.numel() == 0:
                        gen_part = gen_seq
                    # prefer tokenizer when available
                    tokenizer = getattr(processor, 'tokenizer', None)
                    if tokenizer is not None:
                        raw = tokenizer.batch_decode(gen_part, skip_special_tokens=True)[0]
                    else:
                        raw = processor.batch_decode(gen_part, skip_special_tokens=True)[0]
                else:
                    # fallback: try batch_decode directly
                    tokenizer = getattr(processor, 'tokenizer', None)
                    if tokenizer is not None:
                        raw = tokenizer.batch_decode(gen_seq, skip_special_tokens=True)[0]
                    else:
                        raw = processor.batch_decode(gen_seq, skip_special_tokens=True)[0]
            except Exception as e:
                try:
                    # last-ditch fallback
                    tokenizer = getattr(processor, 'tokenizer', None)
                    if tokenizer is not None:
                        raw = tokenizer.batch_decode(gen, skip_special_tokens=True)[0]
                    else:
                        raw = processor.batch_decode(gen, skip_special_tokens=True)[0]
                except Exception as e2:
                    raw = ""
                    print("Decode failed for", img_p, e2)

            # debug: print raw model output before parsing
            print("RAW OUTPUT:", raw)
            pred = normalize_prediction(raw)
            gt = get_ground_truth_from_path(img_p)
            correct = (gt == pred)
            print(f"GT: {gt} | PRED: {pred} | CORRECT: {correct}")

            # copy image to predicted folder
            try:
                dst = pred_folders.get(pred, pred_folders['unknown']) / img_p.name
                shutil.copy2(img_p, dst)
            except Exception as e:
                print("Failed to copy image to predicted folder:", e)

            rec = {"image": str(img_p), "predicted": pred, "raw_text": raw or raw_scores_text, "ground_truth": gt, "correct": correct}
            results.append(rec)

    # If sweep mode was requested, run threshold sweep over stored score_records
    if SWEEP:
        # allow an optional custom sweep list passed via CLI (comma-separated)
        if args.sweep_deltas:
            try:
                deltas = [float(x.strip()) for x in args.sweep_deltas.split(',') if x.strip()]
            except Exception:
                print('Invalid --sweep-deltas format; falling back to defaults')
                deltas = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0]
        else:
            deltas = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0]
        summary_rows = []
        # ensure output dir exists
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        for d in deltas:
            delta_results = []
            for rec in score_records:
                gt = rec.get('ground_truth')
                delta_val = rec.get('score_anomaly', 0.0) - rec.get('score_normal', 0.0)
                pred = 'anomaly' if delta_val > d else 'normal'
                correct = (gt == pred)
                delta_results.append({
                    'image': rec.get('image'),
                    'predicted': pred,
                    'ground_truth': gt,
                    'raw_text': rec.get('raw_scores_text'),
                    'correct': correct,
                })

            # write per-delta JSON/CSV
            safe_d = str(d).replace('.', '_')
            json_path = OUT_DIR / f"results_delta_{safe_d}.json"
            csv_path = OUT_DIR / f"results_delta_{safe_d}.csv"
            with open(json_path, 'w', encoding='utf-8') as jf:
                json.dump(delta_results, jf, indent=2)
            with open(csv_path, 'w', encoding='utf-8') as cf:
                cf.write("image,predicted,ground_truth,raw_text\n")
                for r in delta_results:
                    img = r.get('image','')
                    pred = r.get('predicted','')
                    gt = r.get('ground_truth','')
                    raw = (r.get('raw_text') or '').replace('\n',' ').replace('"','""')
                    cf.write(f'"{img}","{pred}","{gt}","{raw}"\n')

            metrics = compute_metrics(delta_results)
            summary_rows.append({
                'delta': d,
                'precision': metrics.get('precision', 0.0),
                'recall': metrics.get('recall', 0.0),
                'f1': metrics.get('f1', 0.0),
                'tp': metrics.get('tp', 0),
                'fp': metrics.get('fp', 0),
                'fn': metrics.get('fn', 0),
                'normal_count': sum(1 for r in delta_results if r.get('predicted') == 'normal'),
                'anomaly_count': sum(1 for r in delta_results if r.get('predicted') == 'anomaly'),
            })
            print(f"Wrote delta={d} results: {json_path} and {csv_path}")

        # write summary CSV
        summary_path = OUT_DIR / "summary.csv"
        with open(summary_path, 'w', encoding='utf-8') as sf:
            sf.write('delta,precision,recall,f1,tp,fp,fn,normal_count,anomaly_count\n')
            for s in summary_rows:
                sf.write(f"{s['delta']},{s['precision']},{s['recall']},{s['f1']},{s['tp']},{s['fp']},{s['fn']},{s['normal_count']},{s['anomaly_count']}\n")

        # print table and best delta by F1
        best = max(summary_rows, key=lambda x: x['f1']) if summary_rows else None
        print('\nDelta sweep results:')
        for s in summary_rows:
            print(f"delta={s['delta']}: precision={s['precision']:.3f} recall={s['recall']:.3f} f1={s['f1']:.3f} tp={s['tp']} fp={s['fp']} fn={s['fn']}")
        if best:
            print(f"\nBEST DELTA by F1: {best['delta']} (f1={best['f1']:.3f})")
        else:
            print("No sweep results available")

        # additionally, export per-image score table to CSV for analysis
        try:
            per_image_csv = OUT_DIR / 'per_image_scores.csv'
            with open(per_image_csv, 'w', encoding='utf-8') as pf:
                pf.write('image,ground_truth,score_normal,score_anomaly\n')
                for r in score_records:
                    img = r.get('image','')
                    gt = r.get('ground_truth','')
                    sn = r.get('score_normal',0.0)
                    sa = r.get('score_anomaly',0.0)
                    pf.write(f'"{img}","{gt}",{sn:.6f},{sa:.6f}\n')
            print(f'Wrote per-image scores to: {per_image_csv}')
        except Exception as e:
            print('Failed to write per-image scores CSV:', e)

        # Identify borderline cases and false positives/negatives for the best delta
        try:
            if best:
                best_delta = float(best['delta'])
                proximity = 0.25  # define "borderline" as within 0.25 of decision boundary
                borderline = []
                false_positives = []
                false_negatives = []
                for rec in score_records:
                    img = rec.get('image')
                    gt = rec.get('ground_truth')
                    sn = float(rec.get('score_normal', 0.0))
                    sa = float(rec.get('score_anomaly', 0.0))
                    delta_val = sa - sn
                    # predicted under best delta
                    pred = 'anomaly' if delta_val > best_delta else 'normal'
                    if gt is not None:
                        if pred == 'anomaly' and gt == 'normal':
                            false_positives.append({'image': img, 'ground_truth': gt, 'score_normal': sn, 'score_anomaly': sa, 'delta': delta_val})
                        if pred == 'normal' and gt == 'anomaly':
                            false_negatives.append({'image': img, 'ground_truth': gt, 'score_normal': sn, 'score_anomaly': sa, 'delta': delta_val})
                    # borderline check
                    if abs(delta_val - best_delta) <= proximity:
                        borderline.append({'image': img, 'ground_truth': gt, 'score_normal': sn, 'score_anomaly': sa, 'delta': delta_val})

                # write lists
                bp = OUT_DIR / 'borderline_cases.json'
                fpj = OUT_DIR / 'false_positives.json'
                fnj = OUT_DIR / 'false_negatives.json'
                with open(bp, 'w', encoding='utf-8') as fbp:
                    json.dump(borderline, fbp, indent=2)
                with open(fpj, 'w', encoding='utf-8') as ffp:
                    json.dump(false_positives, ffp, indent=2)
                with open(fnj, 'w', encoding='utf-8') as ffn:
                    json.dump(false_negatives, ffn, indent=2)

                print(f'Borderline cases (within {proximity} of delta={best_delta}): {len(borderline)} -> {bp}')
                print(f'False positives (best delta={best_delta}): {len(false_positives)} -> {fpj}')
                print(f'False negatives (best delta={best_delta}): {len(false_negatives)} -> {fnj}')
        except Exception as e:
            print('Failed to compute borderline/FP/FN lists:', e)

    else:
        # write JSON and CSV for single-run results
        json_path = OUT_DIR / "results.json"
        csv_path = OUT_DIR / "results.csv"
        with open(json_path, 'w', encoding='utf-8') as jf:
            json.dump(results, jf, indent=2)
        with open(csv_path, 'w', encoding='utf-8') as cf:
            # header
            cf.write("image,predicted,ground_truth,raw_text\n")
            for r in results:
                img = r.get('image','')
                pred = r.get('predicted','')
                gt = r.get('ground_truth','')
                raw = (r.get('raw_text') or '').replace('\n',' ').replace('"','""')
                cf.write(f'"{img}","{pred}","{gt}","{raw}"\n')

        print(f"Wrote results: {json_path} and {csv_path}")

        # compute metrics
        metrics = compute_metrics(results)
        print("Metrics (anomaly as positive):")
        print(json.dumps(metrics, indent=2))

        # summary counts
        from collections import Counter
        c = Counter([r.get('predicted') for r in results])
        print("Prediction counts:", dict(c))


if __name__ == '__main__':
    main()
