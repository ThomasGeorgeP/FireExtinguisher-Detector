import cv2
from ultralytics import YOLO

model_path = 'runs/detect/yolov11s_new_dataset_augmented3/weights/best.pt'


CONFIDENCE_THRESHOLD = 0.5 

# Load your custom-trained model
try:
    model = YOLO(model_path)
except Exception as e:
    print(f"Error loading model: {e}")
    print(f"Please check if the file exists at: {model_path}")
    exit()

# Open a connection to the webcam (0 is usually the default camera)
cap = cv2.VideoCapture(0)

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

    # Run detection on the current frame
    # 'results' is a list of detection objects
    results = model(frame, conf=CONFIDENCE_THRESHOLD)

    # The 'plot()' method automatically draws all boxes and labels on the frame
    annotated_frame = results[0].plot()

    # Display the resulting frame
    cv2.imshow("Fire Extinguisher Detection", annotated_frame)

    # Break the loop and quit when 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the webcam and close all windows
cap.release()
cv2.destroyAllWindows()