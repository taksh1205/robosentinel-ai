import os
import torch
from transformers import AutoProcessor, AutoModelForCausalLM
from peft import PeftModel
from src.dataset.data_utils import get_image_info

MODEL_ID = 'lmms-lab/LLaVA-OneVision-1.5-4B-Base'
BASELINE_CHECKPOINT = MODEL_ID
FT_DIR = 'outputs/robot_anomaly_multi_video_strict'

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# generation settings
GEN_KW = dict(max_new_tokens=3, do_sample=False)

# select 4 test images (2 normal, 2 anomaly) plus 1 held-out from robot_video1 if available
TEST_IMAGES = [
    'robot_anomaly_project/extracted_frames/robot_video2/window_000/frame_000.jpg',
    'robot_anomaly_project/extracted_frames/robot_video2/window_002/frame_002.jpg',
    'robot_anomaly_project/extracted_frames/robot_video3/window_004/frame_003.jpg',
    'robot_anomaly_project/extracted_frames/robot_video4/window_001/frame_002.jpg',
]
# ensure files exist
TEST_IMAGES = [p for p in TEST_IMAGES if os.path.exists(p)]
# try to add a held-out from robot_video1
hold = 'robot_anomaly_project/extracted_frames/robot_video1/window_000/frame_000.jpg'
if os.path.exists(hold):
    TEST_IMAGES.append(hold)

OUT_PATH = os.path.join(FT_DIR, 'comparison_strict.txt')
os.makedirs(FT_DIR, exist_ok=True)

print('Using device:', DEVICE)
print('Test images:', TEST_IMAGES)
print('Writing to:', OUT_PATH)

print('Loading processor...')
processor = AutoProcessor.from_pretrained(MODEL_ID, local_files_only=False, trust_remote_code=False)
print('Processor loaded')

print('Loading baseline model...')
baseline = AutoModelForCausalLM.from_pretrained(BASELINE_CHECKPOINT, trust_remote_code=True)
baseline.to(DEVICE)
baseline.eval()
print('Baseline loaded')

# find latest checkpoint inside FT_DIR
ckpts = [os.path.join(FT_DIR,d) for d in os.listdir(FT_DIR) if d.startswith('checkpoint') and os.path.isdir(os.path.join(FT_DIR,d))]
ckpts = sorted(ckpts, key=lambda x: os.path.getmtime(x))
if len(ckpts)==0:
    latest_ckpt = FT_DIR
else:
    latest_ckpt = ckpts[-1]
print('Using fine-tuned checkpoint:', latest_ckpt)

try:
    ft = PeftModel.from_pretrained(baseline, latest_ckpt, is_trainable=False)
    ft.to(DEVICE)
    ft.eval()
    print('Fine-tuned PEFT loaded')
except Exception as e:
    print('Failed to load PEFT adapter:', e)
    ft = None

with open(OUT_PATH,'w',encoding='utf-8') as fout:
    for img in TEST_IMAGES:
        fout.write(f'Image: {img}\n')
        # Use the same multimodal prompt tokens used during training so the
        # processor and model create matching image tokens/features.
        DEFAULT_IM_START_TOKEN = "<|im_start|>"
        DEFAULT_IM_END_TOKEN = "<|im_end|>"
        DEFAULT_IMAGE_TOKEN = "<|image_pad|>"

        prompt = (
            f"{DEFAULT_IM_START_TOKEN}user\n"
            f"{DEFAULT_IMAGE_TOKEN}\n"
            f"on_grass: 0\n"
            f"stuck: 0\n"
            f"Question: Is the robot in an anomaly state? Answer only yes or no.\n"
            f"{DEFAULT_IM_END_TOKEN}\n"
            f"{DEFAULT_IM_START_TOKEN}assistant\n"
        )
        try:
            image_input = get_image_info(img, None, None, None, None)
            inputs = processor(text=[prompt], images=[image_input], padding=False, do_resize=False, return_tensors='pt')
        except Exception as e:
            fout.write('Processor error: '+str(e)+'\n')
            continue
        inputs = {k:(v.to(DEVICE) if isinstance(v, torch.Tensor) else v) for k,v in inputs.items()}

        fout.write('[baseline] generating...\n')
        with torch.no_grad():
            out = baseline.generate(**inputs, **GEN_KW)
        text = processor.batch_decode(out, skip_special_tokens=True)[0]
        fout.write('baseline: '+text.replace('\n',' ')+'\n')
        fout.write('[baseline] done\n')

        if ft is not None:
            fout.write('[fine-tuned] generating...\n')
            with torch.no_grad():
                out = ft.generate(**inputs, **GEN_KW)
            text = processor.batch_decode(out, skip_special_tokens=True)[0]
            fout.write('fine-tuned: '+text.replace('\n',' ')+'\n')
            fout.write('[fine-tuned] done\n')

        fout.write('\n')

print('Comparison finished. Saved to', OUT_PATH)
