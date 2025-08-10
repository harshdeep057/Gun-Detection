import numpy as np
import cv2
import imutils
import datetime
import winsound


gun_cascade = cv2.CascadeClassifier('cascade.xml')

camera = cv2.VideoCapture(0)


firstFrame = None
gun_detected_frames = 0
GUN_DETECT_THRESHOLD = 5  # Number of frames to confirm detection
is_alert_active = False

while True:
    
    ret, frame = camera.read()

    
    if not ret:
        break

    
    frame = imutils.resize(frame, width=500)
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    gray = cv2.GaussianBlur(gray, (21, 21), 0)

    
    if firstFrame is None:
        firstFrame = gray
        continue

    
    frameDelta = cv2.absdiff(firstFrame, gray)
    
    thresh = cv2.threshold(frameDelta, 25, 255, cv2.THRESH_BINARY)[1]
    # Dilate the thresholded image to fill in holes
    thresh = cv2.dilate(thresh, None, iterations=2)
    # Find contours on the thresholded image
    cnts = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)

    
    motion_detected = False
    for c in cnts:
        # Ignore small contours
        if cv2.contourArea(c) > 500:
            motion_detected = True
            break
            
    gun = []
    # Only run the expensive detection if motion is detected
    if motion_detected:
        gun = gun_cascade.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=15, 
            minSize=(150, 150) 
        )

    
    if len(gun) > 0:
        gun_detected_frames += 1
        
        if gun_detected_frames >= GUN_DETECT_THRESHOLD and not is_alert_active:
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"!!! Gun detected at {timestamp} !!!")
            winsound.Beep(5000, 1000)  
            is_alert_active = True
    else:
        gun_detected_frames = 0
        is_alert_active = False

    
    for (x, y, w, h) in gun:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)  # Red rectangle for alerts

    # Display the security feed
    cv2.imshow("Security Feed", frame)
    key = cv2.waitKey(1) & 0xFF

    # Exit the loop on 'q' key press
    if key == ord('q'):
        break


camera.release()
cv2.destroyAllWindows()