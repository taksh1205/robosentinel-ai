import os
import torch
from transformers import AutoProcessor, AutoModelForCausalLM
from peft import PeftModel
from src.dataset.data_utils import get_image_info

MODEL_ID = 'lmms-lab/LLaVA-OneVision-1.5-4B-Base'
BASELINE_CHECKPOINT = MODEL_ID
FT_CHECKPOINT = 'outputs/robot_anomaly_multi_video/checkpoint-20'

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# tokens used by dataset
DEFAULT_IM_START_TOKEN = "<|im_start|>"
DEFAULT_IM_END_TOKEN = "<|im_end|>"
DEFAULT_IMAGE_TOKEN = "<|image_pad|>"

# Two images: one normal, one anomaly (user-specified)
IMGS = [
    'robot_anomaly_project/extracted_frames/robot_video2/window_000/frame_000.jpg',  # normal
    'robot_anomaly_project/extracted_frames/robot_video4/window_001/frame_002.jpg',  # anomaly
]
IMGS = [p for p in IMGS if os.path.exists(p)]
if len(IMGS) == 0:
    raise SystemExit('No images found for comparison; check paths')

OUT_PATH = 'outputs/robot_anomaly_multi_video/comparison_tiny.txt'
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

print('Using device:', DEVICE)
print('Images:', IMGS)
print('Writing results to:', OUT_PATH)

print('Loading processor...')
processor = AutoProcessor.from_pretrained(MODEL_ID, local_files_only=False, trust_remote_code=False)
print('Processor loaded')

# Load baseline model
print('Loading baseline model...')
baseline = AutoModelForCausalLM.from_pretrained(BASELINE_CHECKPOINT, trust_remote_code=True)
baseline.to(DEVICE)
baseline.eval()
print('Baseline loaded')

# Load fine-tuned PEFT adapter
print('Loading fine-tuned checkpoint (PEFT) from', FT_CHECKPOINT)
try:
    ft = PeftModel.from_pretrained(baseline, FT_CHECKPOINT, is_trainable=False)
    ft.to(DEVICE)
    ft.eval()
    print('Fine-tuned PEFT loaded')
except Exception as e:
    print('Failed loading PEFT adapter:', e)
    ft = None

# generation settings (tiny, deterministic)
GEN_KW = dict(max_new_tokens=5, do_sample=False)

with open(OUT_PATH, 'w', encoding='utf-8') as fout:
    for img_path in IMGS:
        fout.write(f'Image: {img_path}\n')
        fout.flush()
        prompt = f"{DEFAULT_IM_START_TOKEN}user\n{DEFAULT_IMAGE_TOKEN}\n{DEFAULT_IM_END_TOKEN}\n{DEFAULT_IM_START_TOKEN}assistant\n"
        try:
            image_input = get_image_info(img_path, None, None, None, None)
            inputs = processor(text=[prompt], images=[image_input], padding=False, do_resize=False, return_tensors='pt')
        except Exception as e:
            fout.write(f'Processor call failed: {e}\n\n')
            continue

        # Move tensors to device
        inputs = {k: (v.to(DEVICE) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}

        # Baseline
        print('[baseline] generating...', flush=True)
        fout.write('[baseline] generating...\n')
        try:
            with torch.no_grad():
                outputs = baseline.generate(**inputs, **GEN_KW)
            text = processor.batch_decode(outputs, skip_special_tokens=True)[0]
            fout.write('baseline: ' + text.replace('\n', ' ') + '\n')
        except Exception as e:
            fout.write('baseline generate failed: ' + str(e) + '\n')
        fout.write('[baseline] done\n')
        fout.flush()
        print('[baseline] done', flush=True)

        # Fine-tuned
        if ft is not None:
            print('[fine-tuned] generating...', flush=True)
            fout.write('[fine-tuned] generating...\n')
            try:
                with torch.no_grad():
                    outputs = ft.generate(**inputs, **GEN_KW)
                text = processor.batch_decode(outputs, skip_special_tokens=True)[0]
                fout.write('fine-tuned: ' + text.replace('\n', ' ') + '\n')
            except Exception as e:
                fout.write('fine-tuned generate failed: ' + str(e) + '\n')
            fout.write('[fine-tuned] done\n')
            fout.flush()
            print('[fine-tuned] done', flush=True)

        fout.write('\n')

print('Comparison complete. Results saved to', OUT_PATH)
