import cv2
import os
import glob
from ultralytics import YOLO
from tkinter import filedialog
from tkinter import Tk

# --- THIS IS THE PATH TO YOUR NEW MODEL ---
model_path = '/home/thomasgp/Documents/Coding/Python/codechef 25/runs/detect/yolov11s_fire_extinguisher3/weights/best.pt'

# --- SET A REASONABLE DISPLAY WIDTH ---
MAX_DISPLAY_WIDTH = 600  # Max width in pixels for the display window
# -------------------------------------

CONFIDENCE_THRESHOLD = 0.5
IMAGE_EXTENSIONS = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")

# --- 1. Load the model (only once) ---
try:
    model = YOLO(model_path)
except Exception as e:
    print(f"Error loading model: {e}")
    exit()

# --- 2. Ask the user to select a folder ---
print("Opening folder selection dialog...")
Tk().withdraw()
folder_path = filedialog.askdirectory(title="Select a Folder of Images")

if not folder_path:
    print("No folder selected. Exiting.")
    exit()

print(f"Folder selected: {folder_path}")

# --- 3. Get a list of all images in that folder ---
image_paths = []
for ext in IMAGE_EXTENSIONS:
    image_paths.extend(glob.glob(os.path.join(folder_path, ext)))

if not image_paths:
    print(f"No images found in {folder_path}")
    exit()

print(f"Found {len(image_paths)} images. Starting prediction...")
print("Press 'q' to quit, or any other key to see the next image.")

# --- 4. Loop through each image ---
for img_path in image_paths:
    image = cv2.imread(img_path)
    if image is None:
        print(f"Could not read image: {img_path}")
        continue

    # Run detection on the FULL-RESOLUTION image
    results = model(image, conf=CONFIDENCE_THRESHOLD)

    # Draw boxes on the image
    annotated_image = results[0].plot()

    # --- 5. RESIZE THE IMAGE FOR DISPLAY ---
    (h, w) = annotated_image.shape[:2]
    
    # Check if the width is greater than our max
    if w > MAX_DISPLAY_WIDTH:
        # Calculate the ratio and new dimensions
        r = MAX_DISPLAY_WIDTH / float(w)
        new_height = int(h * r)
        
        # Resize the image
        display_image = cv2.resize(annotated_image, 
                                   (MAX_DISPLAY_WIDTH, new_height), 
                                   interpolation=cv2.INTER_AREA)
    else:
        # No resizing needed
        display_image = annotated_image
    # ---------------------------------------

   # Get the filename to show in the window title
    filename = os.path.basename(img_path)

    # Define a CONSTANT window name
    WINDOW_NAME = "Fire Extinguisher Detection"
    
    # Show the RESIZED image in the SAME window every time
    cv2.imshow(WINDOW_NAME, display_image)
    
    # Optionally, update the window's title bar to show the new filename
    cv2.setWindowTitle(WINDOW_NAME, f"Prediction: {filename}")
    # --- 6. Wait for a keypress ---
    key = cv2.waitKey(0)
    
    if key == ord('q'):
        print("'q' pressed. Exiting loop.")
        break

# --- 7. Clean up all windows ---
cv2.destroyAllWindows()
print("Prediction complete.")