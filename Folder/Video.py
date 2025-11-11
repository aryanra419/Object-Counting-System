import cv2
import numpy as np
from ultralytics import YOLO

# Load YOLOv8 model
model = YOLO("yolov8m.pt")  

# Load video
video_path = "input_video.mp4" 
cap = cv2.VideoCapture("C:\\Users\\ar543\\Downloads\\WhatsApp Video 2025-05-27 at 00.07.50_61679beb.mp4")

# Output video writer
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
out = cv2.VideoWriter('counted_output.avi', cv2.VideoWriter_fourcc(*'XVID'), fps, (width, height))

# Store object center points to track counts
object_centers = []
object_count = 0
distance_threshold = 50  

def is_new_object(center, existing_centers):
    for ec in existing_centers:
        if np.linalg.norm(np.array(center) - np.array(ec)) < distance_threshold:
            return False
    return True

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=0.5)[0]
    annotated_frame = frame.copy()

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0]) 
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        label = model.names[cls_id]

        # Calculate center of the box
        center_x = int((x1 + x2) / 2)
        center_y = int((y1 + y2) / 2)
        center = (center_x, center_y)

        # Count new object
        if is_new_object(center, object_centers):
            object_centers.append(center)
            object_count += 1

        # Draw bounding box and label
        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.circle(annotated_frame, center, 5, (255, 0, 0), -1)
        cv2.putText(annotated_frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    # Show count
    cv2.putText(annotated_frame, f"Total Objects Counted: {object_count}",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

    cv2.imshow("Object Counting", annotated_frame)
    out.write(annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
