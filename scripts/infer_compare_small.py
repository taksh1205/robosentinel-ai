import os
import torch
from transformers import AutoProcessor, AutoModelForCausalLM
from peft import PeftModel
from src.dataset.data_utils import get_image_info

# Configuration
MODEL_ID = 'lmms-lab/LLaVA-OneVision-1.5-4B-Base'
CHECKPOINT = 'outputs/robot_anomaly_multi_video/checkpoint-20'
OUTFILE = 'outputs/robot_anomaly_multi_video/comparison_small.txt'

# Deterministic generation settings
MAX_NEW_TOKENS = 8
DO_SAMPLE = False

# device
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Using device:', device)

# tokens used by dataset
DEFAULT_IM_START_TOKEN = "<|im_start|>"
DEFAULT_IM_END_TOKEN = "<|im_end|>"
DEFAULT_IMAGE_TOKEN = "<|image_pad|>"

# 4 representative images (2 normal, 2 anomaly) across video2/3/4
# Normal (no): video2/window_000/frame_000.jpg, video3/window_000/frame_000.jpg
# Anomaly (yes): video2/window_002/frame_002.jpg, video4/window_000/frame_003.jpg
IMG_ROOT = 'robot_anomaly_project/extracted_frames'
imgs = [
    os.path.join(IMG_ROOT, 'robot_video2/window_000/frame_000.jpg'),
    os.path.join(IMG_ROOT, 'robot_video3/window_000/frame_000.jpg'),
    os.path.join(IMG_ROOT, 'robot_video2/window_002/frame_002.jpg'),
    os.path.join(IMG_ROOT, 'robot_video4/window_000/frame_003.jpg'),
]
imgs = [p for p in imgs if os.path.exists(p)]
if len(imgs) < 4:
    print('Warning: not all sample images exist. Found:', imgs)

# ensure output directory exists
os.makedirs(os.path.dirname(OUTFILE), exist_ok=True)

print('Loading processor...')
processor = AutoProcessor.from_pretrained(MODEL_ID, local_files_only=False, trust_remote_code=False)
print('Processor loaded')

print('Loading baseline model...')
baseline = AutoModelForCausalLM.from_pretrained(MODEL_ID, trust_remote_code=True)
baseline.to(device)
baseline.eval()
print('Baseline loaded')

print('Loading fine-tuned PEFT checkpoint:', CHECKPOINT)
try:
    ft = PeftModel.from_pretrained(baseline, CHECKPOINT, is_trainable=False)
    ft.to(device)
    ft.eval()
    print('Fine-tuned PEFT loaded')
except Exception as e:
    print('Failed loading PEFT adapter:', e)
    ft = None

# helper to run generate and decode (deterministic)
def gen_and_decode(model):
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=DO_SAMPLE)
    text = processor.batch_decode(out, skip_special_tokens=True)[0]
    return text

# Run inference and write results
with open(OUTFILE, 'w', encoding='utf-8') as f:
    for img_path in imgs:
        print('\n--- Image:', img_path)
        prompt = f"{DEFAULT_IM_START_TOKEN}user\n{DEFAULT_IMAGE_TOKEN}\n{DEFAULT_IM_END_TOKEN}\n{DEFAULT_IM_START_TOKEN}assistant\n"
        try:
            image_input = get_image_info(img_path, None, None, None, None)
            inputs = processor(text=[prompt], images=[image_input], padding=False, do_resize=False, return_tensors='pt')
        except Exception as e:
            print('Processor call failed for', img_path, e)
            continue

        # Move tensors to device
        inputs = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}

        # Baseline
        try:
            baseline_out = gen_and_decode(baseline)
        except Exception as e:
            baseline_out = f'ERROR: {e}'

        # Fine-tuned
        if ft is not None:
            try:
                ft_out = gen_and_decode(ft)
            except Exception as e:
                ft_out = f'ERROR: {e}'
        else:
            ft_out = 'NO_PEFT_LOADED'

        # Print minimal info
        print('image:', img_path)
        print('baseline:', baseline_out)
        print('fine-tuned:', ft_out)

        # Save to file
        f.write(f'image: {img_path}\n')
        f.write(f'baseline: {baseline_out}\n')
        f.write(f'fine-tuned: {ft_out}\n')
        f.write('\n')

print('\nDone. Results saved to', OUTFILE)
