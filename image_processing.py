import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageEnhance, ImageOps
import os
import random
from config import IMAGE_PATH, OUTPUT_IMAGES_DIR

def add_salt_pepper_noise(gray_img):
    row, col = gray_img.shape
    noisy = gray_img.copy()
    number_of_pixels = random.randint(300, 10000)
    for i in range(number_of_pixels):
        y_coord = random.randint(0, row - 1)
        x_coord = random.randint(0, col - 1)
        noisy[y_coord, x_coord] = 0
    number_of_pixels = random.randint(300, 10000)
    for i in range(number_of_pixels):
        y_coord = random.randint(0, row - 1)
        x_coord = random.randint(0, col - 1)
        noisy[y_coord, x_coord] = 255
    return noisy

def run_cv2_operations():
    if not os.path.exists(IMAGE_PATH):
        print(f"Error: Image not found at {IMAGE_PATH}")
        return
    img = cv2.imread(IMAGE_PATH)  # BGR
    
    cv2.imwrite(os.path.join(OUTPUT_IMAGES_DIR, "cv2_original.jpg"), img)
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cv2.imwrite(os.path.join(OUTPUT_IMAGES_DIR, "cv2_grayscale.jpg"), gray)
    
    resized = cv2.resize(img, (150, 150))
    cv2.imwrite(os.path.join(OUTPUT_IMAGES_DIR, "cv2_resized.jpg"), resized)
    
    h, w = img.shape[:2]
    crop = img[30:h-30, 30:w-30]
    cv2.imwrite(os.path.join(OUTPUT_IMAGES_DIR, "cv2_cropped.jpg"), crop)
    
    rotated = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    cv2.imwrite(os.path.join(OUTPUT_IMAGES_DIR, "cv2_rotated.jpg"), rotated)
    
    flipped = cv2.flip(img, 1)
    cv2.imwrite(os.path.join(OUTPUT_IMAGES_DIR, "cv2_flipped.jpg"), flipped)
    
    _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    cv2.imwrite(os.path.join(OUTPUT_IMAGES_DIR, "cv2_threshold.jpg"), thresh)
    
    b, g, r = cv2.split(img)
    merged_bgr = cv2.merge((b, g, r))
    cv2.imwrite(os.path.join(OUTPUT_IMAGES_DIR, "cv2_split_merge.jpg"), merged_bgr)
    
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    cv2.imwrite(os.path.join(OUTPUT_IMAGES_DIR, "cv2_hsv.jpg"), hsv)
    H, S, V = cv2.split(hsv)
    cv2.imwrite(os.path.join(OUTPUT_IMAGES_DIR, "cv2_hue.jpg"), H)
    cv2.imwrite(os.path.join(OUTPUT_IMAGES_DIR, "cv2_saturation.jpg"), S)
    cv2.imwrite(os.path.join(OUTPUT_IMAGES_DIR, "cv2_value.jpg"), V)
    
    inv_gray = 255 - gray
    cv2.imwrite(os.path.join(OUTPUT_IMAGES_DIR, "cv2_invert_gray.jpg"), inv_gray)
    
    noisy = add_salt_pepper_noise(gray)
    cv2.imwrite(os.path.join(OUTPUT_IMAGES_DIR, "cv2_salt_pepper.jpg"), noisy)
    
    denoised = cv2.medianBlur(noisy, 3)
    cv2.imwrite(os.path.join(OUTPUT_IMAGES_DIR, "cv2_median_filtered.jpg"), denoised)
    
    plt.figure(figsize=(12, 10))
    plt.subplots_adjust(hspace=0.4, wspace=0.4)
    plt.suptitle("CV2 Image Processing", fontsize=12)
    
    # عند العرض فقط نستخدم RGB
    plt.subplot(4, 4, 1); plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); plt.title("Original"); plt.axis('off')
    plt.subplot(4, 4, 2); plt.imshow(gray, cmap='gray'); plt.title("Grayscale"); plt.axis('off')
    plt.subplot(4, 4, 3); plt.imshow(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)); plt.title("Resized"); plt.axis('off')
    plt.subplot(4, 4, 4); plt.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)); plt.title("Cropped"); plt.axis('off')
    plt.subplot(4, 4, 5); plt.imshow(cv2.cvtColor(rotated, cv2.COLOR_BGR2RGB)); plt.title("Rotated"); plt.axis('off')
    plt.subplot(4, 4, 6); plt.imshow(cv2.cvtColor(flipped, cv2.COLOR_BGR2RGB)); plt.title("Flipped"); plt.axis('off')
    plt.subplot(4, 4, 7); plt.imshow(thresh, cmap='gray'); plt.title("Threshold"); plt.axis('off')
    plt.subplot(4, 4, 8); plt.imshow(cv2.cvtColor(merged_bgr, cv2.COLOR_BGR2RGB)); plt.title("Split/Merge"); plt.axis('off')
    plt.subplot(4, 4, 9); plt.imshow(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)); plt.title("HSV"); plt.axis('off')
    plt.subplot(4, 4, 10); plt.imshow(H, cmap='gray'); plt.title("Hue"); plt.axis('off')
    plt.subplot(4, 4, 11); plt.imshow(S, cmap='gray'); plt.title("Saturation"); plt.axis('off')
    plt.subplot(4, 4, 12); plt.imshow(V, cmap='gray'); plt.title("Value"); plt.axis('off')
    plt.subplot(4, 4, 13); plt.imshow(inv_gray, cmap='gray'); plt.title("Inverted Gray"); plt.axis('off')
    plt.subplot(4, 4, 14); plt.imshow(noisy, cmap='gray'); plt.title("Salt&Pepper"); plt.axis('off')
    plt.subplot(4, 4, 15); plt.imshow(denoised, cmap='gray'); plt.title("Median Filter"); plt.axis('off')
    plt.subplot(4, 4, 16); plt.axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_IMAGES_DIR, "cv2_all_plot.png"), dpi=150)
    plt.show()

def run_pillow_operations():
    if not os.path.exists(IMAGE_PATH):
        print(f"Error: Image not found at {IMAGE_PATH}")
        return
    pil_img = Image.open(IMAGE_PATH).convert('RGB')  # Pillow يستخدم RGB طبيعي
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
    
    plt.figure(figsize=(12, 8))
    plt.subplots_adjust(hspace=0.4, wspace=0.4)
    plt.suptitle("Pillow Image Processing", fontsize=12)
    
    plt.subplot(3, 4, 1); plt.imshow(pil_img); plt.title("Original"); plt.axis('off')
    plt.subplot(3, 4, 2); plt.imshow(gray_pil, cmap='gray'); plt.title("Grayscale"); plt.axis('off')
    plt.subplot(3, 4, 3); plt.imshow(resized_pil); plt.title("Resized"); plt.axis('off')
    plt.subplot(3, 4, 4); plt.imshow(cropped_pil); plt.title("Cropped"); plt.axis('off')
    plt.subplot(3, 4, 5); plt.imshow(rotated_pil); plt.title("Rotated"); plt.axis('off')
    plt.subplot(3, 4, 6); plt.imshow(flipped_pil); plt.title("Flipped"); plt.axis('off')
    plt.subplot(3, 4, 7); plt.imshow(merged_pil); plt.title("Split/Merge"); plt.axis('off')
    plt.subplot(3, 4, 8); plt.imshow(inverted_pil); plt.title("Inverted"); plt.axis('off')
    plt.subplot(3, 4, 9); plt.imshow(bright_pil); plt.title("Brightness"); plt.axis('off')
    plt.subplot(3, 4, 10); plt.axis('off')
    plt.subplot(3, 4, 11); plt.axis('off')
    plt.subplot(3, 4, 12); plt.axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_IMAGES_DIR, "pillow_all_plot.png"), dpi=150)
    plt.show()

def run():
    run_cv2_operations()
    run_pillow_operations()
