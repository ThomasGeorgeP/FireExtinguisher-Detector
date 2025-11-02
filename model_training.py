from ultralytics import YOLO

def main():
    old_weights_path = 'runs/detect/yolov11s_fire_extinguisher3/weights/best.pt'
    model = YOLO(old_weights_path)

    print("Starting training")
    
    results = model.train(
        
        data='data.yaml',   
        
        epochs=300,                     
        imgsz=640,
        batch=12,                      
        name='yolov11s_final', 
        
        #AUGMENTATION
        degrees=15,        
        translate=0.1,     
        scale=0.1,         
        shear=2.0,         
        perspective=0.0,   
        flipud=0.2,        
        fliplr=0.5,         
        mosaic=1.0,         
        mixup=0.0,          
        copy_paste=0.0      
    )
    
    print("Training complete! Your 'best.pt' model is ready.")

if __name__ == "__main__":
    main()