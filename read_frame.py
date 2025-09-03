import cv2

vidObj = cv2.VideoCapture("Best ultimate frisbee play ever_.mp4") 
  
    # Used as counter variable 
count = 0

# checks whether frames were extracted 
success = 1

while success: 

    # vidObj object calls read 
    # function extract frames 
    success, image = vidObj.read() 

    # Saves the frames with frame-count 
    cv2.imwrite("./frames/frame%d.jpg" % count, image) 

    count += 1

    if count == 100:
        break
