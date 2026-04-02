from ultralytics import YOLO
import cv2 as cv

print("Project starting")
model = YOLO("yolo11n.pt")
# other model that could be useful "yolov8n.pt"
print("Opening camera...")
cap = cv.VideoCapture(0)

if not cap.isOpened():
    print("Camera couldn't open, please fix")
    exit()

print("Camera opened successfully. Press 'q' to quit.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Can't receive frame. Exiting...")
        break

    #Run YOLO on the frame
    results = model(frame, conf=0.30, verbose=False)

    #Get detections
    boxes = results[0].boxes

    for box in boxes:
        #Bounding box coordinates
        x1, y1, x2, y2 = box.xyxy[0]
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

        #Class ID and confidence
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])

        # Convert class ID to label name
        label = model.names[cls_id]

        # Draw rectangle, green color
        cv.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Draw label text above the box
        text = f"{label} {conf:.2f}"
        cv.putText(
            frame,text,
            (x1, max(y1 - 10, 20)),
            cv.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),#blue font
            2
        )

    cv.imshow("YOLO Object Detection", frame)

    if cv.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv.destroyAllWindows()