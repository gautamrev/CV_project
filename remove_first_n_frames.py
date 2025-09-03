import cv2

def remove_frames(input_path, output_path, frames_to_remove=20):
    # Open the input video
    cap = cv2.VideoCapture(input_path)
    
    if not cap.isOpened():
        print(f"Error: Cannot open video file {input_path}")
        return
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    
    # Open the output video writer
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Skip the first frames_to_remove frames
    frame_count = 0
    while frame_count < frames_to_remove:
        ret, _ = cap.read()
        if not ret:
            print("Warning: Video has fewer frames than the specified frames to remove.")
            break
        frame_count += 1

    # Write the remaining frames to the output video
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        out.write(frame)
    
    # Release resources
    cap.release()
    out.release()
    print(f"Video saved successfully at {output_path}")

# Example usage
input_video = "Best ultimate frisbee play ever_.mp4"
output_video = "sample1-cropped.mp4"
remove_frames(input_video, output_video)
