import cv2
import os
import glob
from ultralytics import YOLO

model_path = 'runs/detect/yolov11s_final3/weights/last.pt'


MAX_DISPLAY_WIDTH = 800  #change here for window size


CONFIDENCE_THRESHOLD = 0.5
IMAGE_EXTENSIONS = ("20*.jpg","20*.png","20*.jpeg") #add here if more types are added later


try:
    model = YOLO(model_path)
except Exception as e:
    print(f"Error loading model: {e}")
    exit()

folder_path = "./val/images/"

print(f"Folder selected: {folder_path}")

image_paths = []
for ext in IMAGE_EXTENSIONS:
    image_paths.extend(glob.glob(os.path.join(folder_path, ext)))

if not image_paths:
    print(f"No images found in {folder_path}")
    exit()

print(f"Found {len(image_paths)} images. Starting prediction...")
print("Press 'q' to quit, or any other key to see the next image.")

for img_path in image_paths:
    image = cv2.imread(img_path)
    if image is None:
        print(f"Could not read image: {img_path}")
        continue

    results = model(image, conf=CONFIDENCE_THRESHOLD) #calls model.forward()

    annotated_image = results[0].plot()

    (h, w) = annotated_image.shape[:2]
    

    if w > MAX_DISPLAY_WIDTH:

        r = MAX_DISPLAY_WIDTH / float(w)
        new_height = int(h * r)
        

        display_image = cv2.resize(annotated_image,  #intial size was huge cause sexy phone photos
                                   (MAX_DISPLAY_WIDTH, new_height), 
                                   interpolation=cv2.INTER_AREA)
    else:
    
        display_image = annotated_image

    filename = os.path.basename(img_path)


    WINDOW_NAME = "Fire Extinguisher Detection"

    cv2.imshow(WINDOW_NAME, display_image)

    cv2.setWindowTitle(WINDOW_NAME, f"Prediction: {filename}")

    key = cv2.waitKey(0)
    
    if key == ord('q'):
        print("'q' pressed. Exiting loop.")
        break

cv2.destroyAllWindows()
print("Prediction complete.")