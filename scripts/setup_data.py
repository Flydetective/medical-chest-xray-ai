import os
import shutil
import glob
from tqdm import tqdm

def setup_data():
    source_root = "archive (6)"
    target_data_dir = "data"
    target_images_dir = os.path.join(target_data_dir, "images")
    
    os.makedirs(target_images_dir, exist_ok=True)
    
    # 1. Move Metadata CSV
    csv_source = os.path.join(source_root, "Data_Entry_2017.csv")
    csv_target = os.path.join(target_data_dir, "Data_Entry_2017.csv")
    
    if os.path.exists(csv_source):
        print(f"Moving {csv_source} to {csv_target}...")
        shutil.move(csv_source, csv_target)
    elif os.path.exists(csv_target):
        print(f"{csv_target} already exists.")
    else:
        print(f"Warning: Data_Entry_2017.csv not found in {source_root}")

    # 2. Move Images
    # Look for folders like images_001, images_002, etc.
    image_source_dirs = glob.glob(os.path.join(source_root, "images_*"))
    
    print(f"Found {len(image_source_dirs)} image source directories.")
    
    for src_dir in image_source_dirs:
        # The structure is often images_001/images/*.png
        # Check if there is an 'images' subdir
        sub_images_dir = os.path.join(src_dir, "images")
        if os.path.exists(sub_images_dir):
            src_dir_to_use = sub_images_dir
        else:
            src_dir_to_use = src_dir # Maybe images are directly in images_001?
            
        print(f"Processing {src_dir_to_use}...")
        
        files = glob.glob(os.path.join(src_dir_to_use, "*.png"))
        
        for f in tqdm(files, desc=f"Moving from {os.path.basename(src_dir)}"):
            base_name = os.path.basename(f)
            target_path = os.path.join(target_images_dir, base_name)
            if not os.path.exists(target_path):
                shutil.move(f, target_path)
    
    print("Data setup complete.")
    count = len(glob.glob(os.path.join(target_images_dir, "*.png")))
    print(f"Total images in {target_images_dir}: {count}")

if __name__ == "__main__":
    setup_data()
