from ultralytics import YOLO

def main():
    # 1. Load the model.
    #    This will download 'yolov11s.pt' if it's not already there.
    old_weights_path = 'runs/detect/yolov11s_fire_extinguisher3/weights/best.pt'
    model = YOLO(old_weights_path)

    # 2. Start the training.
    #    This is the "fire and forget" part.
    print("Starting training")
    
    results = model.train(
        # --- Data Config ---
        data='data.yaml',   # <--- POINT THIS to your new .yaml file
        
        # --- Training Config ---
        epochs=300,                     # More epochs needed for small datasets
        imgsz=640,
        batch=12,                        # Keep batch size small for 4GB VRAM
        name='yolov11s_final', # New run name
        
 
        degrees=15,         # rotate image by +/- 15 degrees (was 45)
        translate=0.1,      # translate image by +/- 10% (was 20%)
        scale=0.1,          # scale image by +/- 10% (was 50%)
        shear=2.0,          # shear image by +/- 2 degrees (was 15)
        perspective=0.0,    # disable perspective (was 0.001)
        flipud=0.2,         # disable vertical flip (was 0.5)
        fliplr=0.5,         # keep horizontal flip (standard)
        mosaic=1.0,         # keep mosaic (very effective)
        mixup=0.0,          # disable mixup (was 0.3)
        copy_paste=0.0      # disable copy_paste (was 0.3)
    )
    
    print("Training complete! Your 'best.pt' model is ready.")

if __name__ == "__main__":
    main()