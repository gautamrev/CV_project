Overall Folder Structure
final_project/: A simpler implementation using basic template matching.
frisbee_tracking/: A more advanced system using deep learning (YOLO for object detection, custom CNN for classification, and OpenCV tracking).
Additional files: Documentation (Read Me.txt, Final_report B.Tech.docx), PDFs, and group project files.
1. final_project/ (Basic Template Matching Approach)
This project implements frisbee tracking using OpenCV's template matching. It's less robust but simpler to understand and run.

Key Files:
frisbee-tracker.py: Main tracking script.

Loads a video and template image of the frisbee.
Performs template matching on each frame using cv2.matchTemplate with normalized cross-correlation.
Draws a bounding box, trajectory line (up to 30 points), and confidence score on detected frisbees.
Saves output video and displays real-time tracking.
Includes a create_template function to extract a template from a specific frame and ROI.
frisbee2.py: Improved version of the tracker.

Similar to frisbee-tracker.py but with enhancements:
Lower confidence threshold (0.5 vs 0.8) for better detection.
Distance check to filter out false positives (max 150 pixels from last position).
Longer trajectory (100 points).
read_frame.py: Utility to extract frames.

Reads the input video and saves the first 100 frames as JPEG images in the frames/ folder.
Simple loop using cv2.VideoCapture and cv2.imwrite.
remove_first_n_frames.py: Video preprocessing utility.

Removes the first 20 frames from the input video (likely to skip irrelevant starting content).
Uses cv2.VideoCapture and cv2.VideoWriter to create a cropped output video.
frames/: Contains 100 extracted frame images (frame0.jpg to frame99.jpg).

templates/: Stores the template image (template.png) used for matching.

Videos: Input ("Best ultimate frisbee play ever_.mp4") and output ("frisbee_tracking_output.mp4").

Workflow:
Extract frames or preprocess video if needed.
Create a template from a specific frame.
Run template matching on each frame to track the frisbee.
Visualize trajectory and save output.
2. frisbee_tracking/ (Advanced Deep Learning Approach)
This project uses modern computer vision techniques for more accurate and robust tracking.

Key Files:
main.py: Entry point for the tracking pipeline.

Loads YOLO detector and optional Keras classifier.
Processes video frame-by-frame:
Uses YOLO to detect potential frisbees.
If Keras is enabled, verifies detections with the custom classifier.
Initializes an OpenCV tracker (KCF) on confirmed detections.
Tracks the frisbee until failure, then falls back to detection.
Saves output video with bounding boxes.
yolo_detector.py: Wrapper for YOLOv5 object detection.

Loads a pre-trained YOLOv5 model (yolov5s.pt).
Detects objects in frames and returns bounding boxes, labels, and confidences.
Uses PyTorch and the local yolov5/ repository.
keras_model.py: Custom CNN classifier for frisbee verification.

Loads a trained Keras model (frisbee_model.h5).
Preprocesses cropped detections (resize to 64x64, normalize).
Classifies as frisbee or not-frisbee using a simple CNN.
preprocessing.py: Basic frame preprocessing.

Resizes frames to 640x480 for consistent processing.
frisbee_utils.py: Utility functions.

draw_bbox: Draws bounding boxes and labels on frames.
save_results: Saves processed frames to output directory.
tracking.py: Tracker initialization.

Creates a CSRT tracker (though main.py uses KCF instead).
train_frisbee_model.py: Training script for the Keras classifier.

Builds a CNN with Conv2D, MaxPooling, Dense layers.
Uses ImageDataGenerator for data augmentation.
Trains on dataset/train/ and validates on dataset/valid/.
Saves the model to model/frisbee_model.h5.
