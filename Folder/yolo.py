from ultralytics import YOLO
import cv2
import cvzone

# Load the YOLOv8 model (use yolov8n.pt for smaller model or yolov8s/YOLOv8m for better accuracy)
model = YOLO("yolov8m.pt")  # You can also use yolov8s.pt, yolov8m.pt, etc.

# Open webcam or video
cap = cv2.VideoCapture(0)  # Use "video.mp4" for video file

# Object count
total_objects = 0

while True:
    success, frame = cap.read()
    if not success:
        break

    results = model(frame, stream=True)

    count = 0  # Object count for this frame

    for r in results:
        boxes = r.boxes

        for box in boxes:
            # Extract coordinates
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            confidence = float(box.conf[0])
            class_id = int(box.cls[0])
            label = model.names[class_id]

            # Draw bounding box and label
            cvzone.cornerRect(frame, (x1, y1, x2 - x1, y2 - y1), l=9, rt=2)
            cvzone.putTextRect(frame, f"{label} {confidence:.2f}", (x1, y1 - 10), scale=1, thickness=1)

            count += 1

    # Display total objects per frame
    cvzone.putTextRect(frame, f'Total Objects: {count}', (20, 40), scale=2, thickness=2, colorR=(0, 255, 0))

    cv2.imshow("Object Counting", frame)
    
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
