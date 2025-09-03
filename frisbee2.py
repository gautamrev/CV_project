import cv2
import numpy as np

def track_frisbee(video_path, template_path, output_path=None):
    """
    Track a frisbee in a video using template matching and save the output.
    
    Args:
        video_path (str): Path to the video file
        template_path (str): Path to the template image of the frisbee
        output_path (str): Path to save the output video (optional)
    """
    # Read the video
    cap = cv2.VideoCapture(video_path)
    
    # Get video properties
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    # Set up video writer if output path is provided
    writer = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
    
    # Read the template
    template = cv2.imread(template_path)
    template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    w, h = template_gray.shape[::-1]
    
    # Initialize trajectory tracking
    trajectory = []
    max_trajectory_points = 100  # Number of points to show in trajectory
    last_position = None  # Last known position of the frisbee
    max_distance = 150  # Maximum allowed distance between detections
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        # Convert frame to grayscale
        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply template matching
        result = cv2.matchTemplate(frame_gray, template_gray, cv2.TM_CCOEFF_NORMED)
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)
        
        # If the match is strong enough, draw a rectangle and update trajectory
        threshold = 0.5
        if max_val >= threshold:
            top_left = max_loc
            bottom_right = (top_left[0] + w, top_left[1] + h)
            
            # Calculate center point of detection
            center_x = top_left[0] + w // 2
            center_y = top_left[1] + h // 2
            
            # Check if the detection is close to the last known position
            if last_position:
                distance = np.sqrt((center_x - last_position[0])**2 + (center_y - last_position[1])**2)
                if distance > max_distance:
                    continue  # Skip detection if it's too far
            
            last_position = (center_x, center_y)
            trajectory.append(last_position)
            
            # Keep only recent trajectory points
            if len(trajectory) > max_trajectory_points:
                trajectory.pop(0)
            
            # Draw trajectory
            for i in range(1, len(trajectory)):
                cv2.line(frame, trajectory[i-1], trajectory[i], (0, 0, 255), 2)
            
            # Draw rectangle around frisbee
            cv2.rectangle(frame, top_left, bottom_right, (0, 255, 0), 2)
            
            # Draw center point
            cv2.circle(frame, last_position, 3, (255, 0, 0), -1)
            
            # Add text showing match confidence
            cv2.putText(frame, f"Confidence: {max_val:.2f}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                       1, (0, 255, 0), 2)
        
        # Write frame to output video if writer exists
        if writer:
            writer.write(frame)
        
        # Display the frame
        cv2.imshow('Frisbee Tracking', frame)
        
        # Break the loop if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Clean up
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

# Example usage remains the same
def create_template(video_path, frame_number, roi):
    """
    Create a template from a specific frame in the video.
    
    Args:
        video_path (str): Path to the video file
        frame_number (int): Frame number to extract template from
        roi (tuple): Region of interest (x, y, w, h)
    
    Returns:
        numpy.ndarray: Template image
    """
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        raise ValueError("Could not read frame")
    
    x, y, w, h = roi
    template = frame[y:y+h, x:x+w]
    return template

# Example usage
if __name__ == "__main__":
    # Create a template from the first frame
    video_path = "Best ultimate frisbee play ever_.mp4"

    template = create_template(video_path, 
                             frame_number=20, 
                             roi=(321,127, 60, 80))
  # Adjust ROI as needed
    
    # Save the template
    cv2.imwrite("./templates/templates.png", template)
    
    # Track the frisbee and save output
    track_frisbee(video_path, 
                  "./templates/templates.png", 
                  output_path="frisbee_tracking_output_1.mp4")
