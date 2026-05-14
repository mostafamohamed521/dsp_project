import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageEnhance
import os
import random
from config import IMAGE_PATH, OUTPUT_IMAGES_DIR

def create_sample_image():
    img = np.ones((300, 400, 3), dtype=np.uint8) * 120
    cv2.rectangle(img, (50, 50), (350, 250), (0, 255, 0), -1)
    cv2.circle(img, (200, 150), 50, (255, 0, 0), -1)
    cv2.putText(img, "DSP", (150, 280), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.imwrite(IMAGE_PATH, img)
    return img

def add_salt_pepper_noise(gray_img, noise_ratio=0.05):
    noisy = gray_img.copy()
    num_pixels = int(noise_ratio * gray_img.size)
    for _ in range(num_pixels):
        r = random.randint(0, gray_img.shape[0] - 1)
        c = random.randint(0, gray_img.shape[1] - 1)
        noisy[r, c] = 0 if random.random() < 0.5 else 255
    return noisy

def run_cv2_operations():
    if not os.path.exists(IMAGE_PATH):
        img = create_sample_image()
    else:
        img = cv2.imread(IMAGE_PATH)
    
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    cv2.imwrite(os.path.join(OUTPUT_IMAGES_DIR, "cv2_original.jpg"), img_rgb)
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cv2.imwrite(os.path.join(OUTPUT_IMAGES_DIR, "cv2_grayscale.jpg"), gray)
    
    resized = cv2.resize(img, (150, 150))
    resized_rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    cv2.imwrite(os.path.join(OUTPUT_IMAGES_DIR, "cv2_resized.jpg"), resized_rgb)
    
    h, w = img.shape[:2]
    crop = img[30:h-30, 30:w-30]
    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    cv2.imwrite(os.path.join(OUTPUT_IMAGES_DIR, "cv2_cropped.jpg"), crop_rgb)
    
    rotated = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    rotated_rgb = cv2.cvtColor(rotated, cv2.COLOR_BGR2RGB)
    cv2.imwrite(os.path.join(OUTPUT_IMAGES_DIR, "cv2_rotated.jpg"), rotated_rgb)
    
    flipped = cv2.flip(img, 1)
    flipped_rgb = cv2.cvtColor(flipped, cv2.COLOR_BGR2RGB)
    cv2.imwrite(os.path.join(OUTPUT_IMAGES_DIR, "cv2_flipped.jpg"), flipped_rgb)
    
    edges = cv2.Canny(gray, 100, 200)
    cv2.imwrite(os.path.join(OUTPUT_IMAGES_DIR, "cv2_edges.jpg"), edges)
    
    _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    cv2.imwrite(os.path.join(OUTPUT_IMAGES_DIR, "cv2_threshold.jpg"), thresh)
    
    b, g, r = cv2.split(img)
    merged_bgr = cv2.merge((b, g, r))
    merged_rgb = cv2.cvtColor(merged_bgr, cv2.COLOR_BGR2RGB)
    cv2.imwrite(os.path.join(OUTPUT_IMAGES_DIR, "cv2_split_merge.jpg"), merged_rgb)
    
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    cv2.imwrite(os.path.join(OUTPUT_IMAGES_DIR, "cv2_hsv.jpg"), hsv)
    
    noisy = add_salt_pepper_noise(gray, 0.05)
    cv2.imwrite(os.path.join(OUTPUT_IMAGES_DIR, "cv2_salt_pepper.jpg"), noisy)
    
    denoised = cv2.medianBlur(noisy, 3)
    cv2.imwrite(os.path.join(OUTPUT_IMAGES_DIR, "cv2_median_filtered.jpg"), denoised)
    
    plt.figure(figsize=(10, 8))
    plt.subplots_adjust(hspace=0.4, wspace=0.4)
    plt.suptitle("CV2 Image Processing", fontsize=10)
    
    plt.subplot(3, 4, 1); plt.imshow(img_rgb); plt.title("Original", fontsize=6); plt.axis('off')
    plt.subplot(3, 4, 2); plt.imshow(gray, cmap='gray'); plt.title("Grayscale", fontsize=6); plt.axis('off')
    plt.subplot(3, 4, 3); plt.imshow(resized_rgb); plt.title("Resized", fontsize=6); plt.axis('off')
    plt.subplot(3, 4, 4); plt.imshow(crop_rgb); plt.title("Cropped", fontsize=6); plt.axis('off')
    plt.subplot(3, 4, 5); plt.imshow(rotated_rgb); plt.title("Rotated", fontsize=6); plt.axis('off')
    plt.subplot(3, 4, 6); plt.imshow(flipped_rgb); plt.title("Flipped", fontsize=6); plt.axis('off')
    plt.subplot(3, 4, 7); plt.imshow(edges, cmap='gray'); plt.title("Canny", fontsize=6); plt.axis('off')
    plt.subplot(3, 4, 8); plt.imshow(thresh, cmap='gray'); plt.title("Threshold", fontsize=6); plt.axis('off')
    plt.subplot(3, 4, 9); plt.imshow(merged_rgb); plt.title("Split/Merge", fontsize=6); plt.axis('off')
    plt.subplot(3, 4, 10); plt.imshow(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)); plt.title("HSV", fontsize=6); plt.axis('off')
    plt.subplot(3, 4, 11); plt.imshow(noisy, cmap='gray'); plt.title("Salt&Pepper", fontsize=6); plt.axis('off')
    plt.subplot(3, 4, 12); plt.imshow(denoised, cmap='gray'); plt.title("Median Filter", fontsize=6); plt.axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_IMAGES_DIR, "cv2_all_plot.png"), dpi=150)
    plt.show()

def run_pillow_operations():
    if not os.path.exists(IMAGE_PATH):
        create_sample_image()
    pil_img = Image.open(IMAGE_PATH).convert('RGB')
    
    pil_img.save(os.path.join(OUTPUT_IMAGES_DIR, "pillow_original.jpg"))
    gray_pil = pil_img.convert('L')
    gray_pil.save(os.path.join(OUTPUT_IMAGES_DIR, "pillow_grayscale.jpg"))
    resized_pil = pil_img.resize((150, 150))
    resized_pil.save(os.path.join(OUTPUT_IMAGES_DIR, "pillow_resized.jpg"))
    crop_box = (30, 30, pil_img.width - 30, pil_img.height - 30)
    cropped_pil = pil_img.crop(crop_box)
    cropped_pil.save(os.path.join(OUTPUT_IMAGES_DIR, "pillow_cropped.jpg"))
    rotated_pil = pil_img.rotate(90)
    rotated_pil.save(os.path.join(OUTPUT_IMAGES_DIR, "pillow_rotated.jpg"))
    flipped_pil = pil_img.transpose(Image.FLIP_LEFT_RIGHT)
    flipped_pil.save(os.path.join(OUTPUT_IMAGES_DIR, "pillow_flipped.jpg"))
    r, g, b = pil_img.split()
    merged_pil = Image.merge('RGB', (r, g, b))
    merged_pil.save(os.path.join(OUTPUT_IMAGES_DIR, "pillow_split_merge.jpg"))
    inverted_pil = Image.fromarray(255 - np.array(pil_img))
    inverted_pil.save(os.path.join(OUTPUT_IMAGES_DIR, "pillow_inverted.jpg"))
    enhancer = ImageEnhance.Brightness(pil_img)
    bright_pil = enhancer.enhance(1.5)
    bright_pil.save(os.path.join(OUTPUT_IMAGES_DIR, "pillow_brightness.jpg"))
    
    plt.figure(figsize=(10, 5))
    plt.subplots_adjust(hspace=0.3, wspace=0.3)
    plt.suptitle("Pillow Image Processing", fontsize=10)
    
    plt.subplot(2, 5, 1); plt.imshow(pil_img); plt.title("Original", fontsize=6); plt.axis('off')
    plt.subplot(2, 5, 2); plt.imshow(gray_pil, cmap='gray'); plt.title("Grayscale", fontsize=6); plt.axis('off')
    plt.subplot(2, 5, 3); plt.imshow(resized_pil); plt.title("Resized", fontsize=6); plt.axis('off')
    plt.subplot(2, 5, 4); plt.imshow(cropped_pil); plt.title("Cropped", fontsize=6); plt.axis('off')
    plt.subplot(2, 5, 5); plt.imshow(rotated_pil); plt.title("Rotated", fontsize=6); plt.axis('off')
    plt.subplot(2, 5, 6); plt.imshow(flipped_pil); plt.title("Flipped", fontsize=6); plt.axis('off')
    plt.subplot(2, 5, 7); plt.imshow(merged_pil); plt.title("Split/Merge", fontsize=6); plt.axis('off')
    plt.subplot(2, 5, 8); plt.imshow(inverted_pil); plt.title("Inverted", fontsize=6); plt.axis('off')
    plt.subplot(2, 5, 9); plt.imshow(bright_pil); plt.title("Brightness", fontsize=6); plt.axis('off')
    plt.subplot(2, 5, 10); plt.axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_IMAGES_DIR, "pillow_all_plot.png"), dpi=150)
    plt.show()

def run():
    run_cv2_operations()
    run_pillow_operations()