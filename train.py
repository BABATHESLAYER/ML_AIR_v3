import os
import sys
from dotenv import load_dotenv
from ultralytics import YOLO
import yaml

def create_data_yaml(dataset_path):
    """
    Creates a data.yaml file if it doesn't exist, assuming standard YOLO folder structure.
    dataset_path: path to the dataset directory or the data.yaml file.
    """
    # If dataset_path is a file and ends with .yaml or .yml, assume it's the data config.
    if os.path.isfile(dataset_path) and dataset_path.lower().endswith(('.yaml', '.yml')):
        print(f"Using provided data config: {dataset_path}")
        return dataset_path

    # If it's a directory, look for data.yaml inside
    if os.path.isdir(dataset_path):
        data_yaml_path = os.path.join(dataset_path, 'data.yaml')
        if os.path.exists(data_yaml_path):
            print(f"Found existing data.yaml at {data_yaml_path}")
            return data_yaml_path
        
        # If not found, try to generate it
        print(f"data.yaml not found in {dataset_path}. Attempting to generate one...")
        
        # Check for train/val structure
        # Standard YOLO: dataset/train/images, dataset/val/images
        train_path = os.path.join(dataset_path, 'train', 'images')
        val_path = os.path.join(dataset_path, 'val', 'images')
        
        # Fallback: maybe just 'train' and 'val' folders with images directly?
        if not os.path.exists(train_path):
            train_path_fallback = os.path.join(dataset_path, 'train')
            if os.path.exists(train_path_fallback):
                # Check if it contains images? Or just assume.
                train_path = train_path_fallback
                val_path = os.path.join(dataset_path, 'val')
        
        if not os.path.exists(train_path):
            print(f"Error: Could not find 'train' directory in {dataset_path}")
            print("Please ensure your dataset follows the YOLO structure:")
            print("  dataset/")
            print("    train/images/")
            print("    val/images/")
            sys.exit(1)

        if not os.path.exists(val_path):
            print(f"Warning: Could not find 'val' directory in {dataset_path}. Using 'train' for validation.")
            val_path = train_path

        # Basic data.yaml content
        print("WARNING: Generating a default data.yaml. You may need to edit 'names' to match your classes.")
        
        # Calculate relative paths for cleaner yaml
        train_rel = os.path.relpath(train_path, dataset_path)
        val_rel = os.path.relpath(val_path, dataset_path)
        
        data = {
            'path': os.path.abspath(dataset_path),
            'train': train_rel,
            'val': val_rel,
            'names': {0: 'aircraft'}  # Default assumption
        }
        
        with open(data_yaml_path, 'w') as f:
            yaml.dump(data, f, default_flow_style=False)
            
        print(f"Created {data_yaml_path}. Please verify class names!")
        return data_yaml_path

    print(f"Error: Invalid DATASET_DIR: {dataset_path}")
    sys.exit(1)

def main():
    # Load environment variables
    load_dotenv()
    
    dataset_dir = os.getenv('DATASET_DIR')
    if not dataset_dir:
        print("Error: DATASET_DIR not found in .env file.")
        print("Please copy .env.example to .env and set the DATASET_DIR variable.")
        sys.exit(1)

    dataset_dir = os.path.abspath(dataset_dir)
    if not os.path.exists(dataset_dir):
        print(f"Error: Dataset path '{dataset_dir}' does not exist.")
        sys.exit(1)

    # Prepare data.yaml
    data_yaml = create_data_yaml(dataset_dir)

    print(f"Starting training with dataset: {data_yaml}")
    
    # Initialize YOLO model
    # Using yolov8n.pt (nano) for faster training
    model = YOLO('yolov8n.pt') 

    # Train the model
    try:
        # project='runs/detect', name='train' ensures results go to runs/detect/train
        # exist_ok=True means it overwrites, which is good for repeated runs or restarts.
        # But if user wants history, maybe exist_ok=False (default makes train2, train3...)
        # User said "let it show all the graphs and everything", implying a single definitive run usually.
        # I'll stick to exist_ok=True to keep paths simple for the dashboard.
        
        model.train(
            data=data_yaml,
            epochs=50,
            imgsz=416,       # reduced from 640 to save GPU/host RAM
            batch=8,         # reduced from default 16 to avoid OOM
            workers=0,       # avoids Windows multiprocessing memory issues
            plots=True,
            save=True,
            project='runs/detect',
            name='train',
            exist_ok=True
        )
        print("Training completed successfully!")
        print(f"Results saved to runs/detect/train")
    except Exception as e:
        print(f"An error occurred during training: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
