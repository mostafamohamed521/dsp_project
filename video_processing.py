import cv2
import os
from config import VIDEO_PATH, OUTPUT_VIDEO_DIR, OUTPUT_FRAMES_DIR

def run():
    if not os.path.exists(VIDEO_PATH):
        print(f"Error: Video file not found at {VIDEO_PATH}")
        print("Please put your video file in dataset/video/sample.mp4")
        return

    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        print("Error: Cannot open video file.")
        return

    print("Video file opened successfully!")
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Total frames: {frame_count}, FPS: {fps}, Resolution: {width}x{height}")

    ret, frame = cap.read()
    if ret:
        cv2.imshow('First Frame - Original Video', frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        print("Failed to capture first frame.")
        cap.release()
        return

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    os.makedirs(OUTPUT_FRAMES_DIR, exist_ok=True)
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_filename = os.path.join(OUTPUT_FRAMES_DIR, f"frame_{frame_idx:04d}.jpg")
        cv2.imwrite(frame_filename, frame)
        frame_idx += 1
    print(f"Extracted {frame_idx} frames to {OUTPUT_FRAMES_DIR}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(
        os.path.join(OUTPUT_VIDEO_DIR, 'output_with_text.avi'),
        fourcc, fps, (width, height)
    )

    while True:
        ret, frame = cap.read()
        if not ret:
            print("End of video or error occurred.")
            break
        cv2.putText(frame, 'DSP Project - Mansoura University', (10, height - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        out.write(frame)

    out.release()
    cap.release()
    cv2.destroyAllWindows()

    print(f"Video with text saved to: {os.path.join(OUTPUT_VIDEO_DIR, 'output_with_text.avi')}")

    cap = cv2.VideoCapture(VIDEO_PATH)
    print("Playing video with live display. Press 'q' to stop.")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("End of video.")
            break
        cv2.imshow('Playing Video', frame)
        if cv2.waitKey(25) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()
