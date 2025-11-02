import cv2
from ultralytics import YOLO

model_path = 'runs/detect/yolov11s_new_dataset_augmented3/weights/best.pt'


CONFIDENCE_THRESHOLD = 0.5 

try:
    model = YOLO(model_path)
except Exception as e:
    print(f"Error loading model: {e}")
    print(f"Please check if the file exists at: {model_path}")
    exit()

cap = cv2.VideoCapture(0) #opens default camera change if needed

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("Webcam opened. Press 'q' to quit.")

while True:
    # Read a new frame from the webcam
    ret, frame = cap.read()
    if not ret:
        print("Error: Failed to grab frame.")
        break
    results = model(frame, conf=CONFIDENCE_THRESHOLD)

    annotated_frame = results[0].plot()

    cv2.imshow("Fire Extinguisher Detection", annotated_frame)


    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()