import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_DIR = os.path.join(BASE_DIR, "dataset")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

IMAGES_DIR = os.path.join(DATASET_DIR, "images")
AUDIO_DIR = os.path.join(DATASET_DIR, "audio")
VIDEO_DIR = os.path.join(DATASET_DIR, "video")

OUTPUT_IMAGES_DIR = os.path.join(OUTPUTS_DIR, "images")
OUTPUT_AUDIO_DIR = os.path.join(OUTPUTS_DIR, "audio")
OUTPUT_VIDEO_DIR = os.path.join(OUTPUTS_DIR, "video")
OUTPUT_FRAMES_DIR = os.path.join(OUTPUT_VIDEO_DIR, "frames")

for d in [IMAGES_DIR, AUDIO_DIR, VIDEO_DIR, OUTPUT_IMAGES_DIR, OUTPUT_AUDIO_DIR, OUTPUT_VIDEO_DIR, OUTPUT_FRAMES_DIR]:
    os.makedirs(d, exist_ok=True)

IMAGE_PATH = os.path.join(IMAGES_DIR, "sample.jpg")
AUDIO_PATH = os.path.join(AUDIO_DIR, "sample.wav")
VIDEO_PATH = os.path.join(VIDEO_DIR, "sample.mp4")