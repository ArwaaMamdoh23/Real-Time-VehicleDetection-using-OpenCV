import cv2
import numpy as np

# Initialize background subtractor
bg_subtractor = cv2.createBackgroundSubtractorMOG2()

# Open video file
cap = cv2.VideoCapture(r'C:/Users/arwaa/Desktop/AAi Project/0522 (1)(1).mp4')  # Change to your video file path using forward slashes

# Create video writer object for saving the output
fourcc = cv2.VideoWriter_fourcc(*'XVID')
output_video = cv2.VideoWriter('output_video.avi', fourcc, 30.0, (int(cap.get(3)), int(cap.get(4))))

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    # Apply background subtraction
    fg_mask = bg_subtractor.apply(frame)
    
    # Threshold to get binary mask
    _, binary_mask = cv2.threshold(fg_mask, 240, 255, cv2.THRESH_BINARY)
    
    # Apply morphology operations to remove noise
    kernel = np.ones((5,5),np.uint8)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
    
    # Find contours of detected motion
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Draw bounding boxes around detected motion
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > 100:  # Adjust area threshold as needed
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
    
    # Display original frame
    cv2.imshow('Original', frame)
    
    # Display motion detection result
    cv2.imshow('Motion Detection', binary_mask)
    
    # Write processed frame to output video
    output_video.write(frame)
    
    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cap.release()
output_video.release()
cv2.destroyAllWindows()
