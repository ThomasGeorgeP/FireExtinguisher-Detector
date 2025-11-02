import os
import random
import shutil
import glob

SOURCE_DIR = "unsplash-images-collection"

TRAIN_DIR = "train"

VAL_DIR = "val"


TRAIN_SPLIT = 0.7


def split_dataset():
    print("Starting dataset split...")

    source_img_dir = os.path.join(SOURCE_DIR, 'images')
    source_lbl_dir = os.path.join(SOURCE_DIR, 'labels')
    
    train_img_dest = os.path.join(TRAIN_DIR, 'images')
    train_lbl_dest = os.path.join(TRAIN_DIR, 'labels')
    val_img_dest = os.path.join(VAL_DIR, 'images')
    val_lbl_dest = os.path.join(VAL_DIR, 'labels')

    os.makedirs(train_img_dest, exist_ok=True)
    os.makedirs(train_lbl_dest, exist_ok=True)
    os.makedirs(val_img_dest, exist_ok=True)
    os.makedirs(val_lbl_dest, exist_ok=True)

    image_files = []
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        image_files.extend(glob.glob(os.path.join(source_img_dir, ext)))
    
    if not image_files:
        print(f"Error: No images found in {source_img_dir}")
        return

    random.shuffle(image_files)  # Shuffle the list randomly

    split_index = int(len(image_files) * TRAIN_SPLIT)
    train_images = image_files[:split_index]
    val_images = image_files[split_index:]

    print(f"Total images: {len(image_files)}")
    print(f"Moving {len(train_images)} images to {TRAIN_DIR}")
    print(f"Moving {len(val_images)} images to {VAL_DIR}")

    def move_file_pair(image_path, img_dest, lbl_dest):
        try:
            # Get the base filename without extension
            base_name = os.path.basename(image_path)
            file_name_no_ext = os.path.splitext(base_name)[0]
            label_name = f"{file_name_no_ext}.txt"
            
            # This is the full path to the source label file
            src_lbl_path = os.path.join(source_lbl_dir, label_name)

            # Move the image
            shutil.move(image_path, os.path.join(img_dest, base_name))

            if os.path.exists(src_lbl_path):
                shutil.move(src_lbl_path, os.path.join(lbl_dest, label_name))
            
        except Exception as e:
            print(f"Error moving {base_name}: {e}")

    print("\nMoving training files...")
    for img_path in train_images:
        move_file_pair(img_path, train_img_dest, train_lbl_dest)
        
    print("Moving validation files...")
    for img_path in val_images:
        move_file_pair(img_path, val_img_dest, val_lbl_dest)

    print("\nSplit complete.")
    print(f"All files moved from {SOURCE_DIR} to {TRAIN_DIR} and {VAL_DIR}.")

if __name__ == "__main__":
    split_dataset()