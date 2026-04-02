
from ultralytics import YOLO

print("running YOLO model...")
# Load a pre-trained or custom model
#model = YOLO('/Users/macbook/Desktop/CPSC_4420/cup_test.jpg') # Replace with your model file

model = YOLO("yolo11n.pt")


#/Users/macbook/Desktop/CPSC_4420/cup_test.jpg
#cup_test.jpg
# Run inference on an image, a folder of images, or a video
results = model.predict(source='/Users/macbook/Desktop/CPSC_4420/water_bottle.jpg', save=True, conf=0.2)



#video down XXXXXXXXXX



from ultralytics import YOLO
import cv2 as cv
#pip install opencv-python ultralytics numpy pillow matplotlib pyyamlv
print("hello world")
#Press 'q' to quit

#Open CV boiler plate code to open the camera and display the feed in a window.
# Create a VideoCapture object, argument 0 for default camera
cap = cv.VideoCapture(0)

# Check if the camera opened successfully
if not cap.isOpened():
    print("Cannot open camera")
    exit()

print("Camera opened successfully. Press 'q' to quit.")

while True:
    # Capture frame-by-frame
    ret, frame = cap.read()

    # If frame is read correctly ret is True
    if not ret:
        print("Can't receive frame (stream end?). Exiting ...")
        break

    # Display the resulting frame
    cv.imshow('Camera Feed', frame)

    # Break the loop when 'q' key is pressed
    if cv.waitKey(1) & 0xFF == ord('q'):
        break

# When everything done, release the capture and destroy windows
cap.release()
cv.destroyAllWindows()
