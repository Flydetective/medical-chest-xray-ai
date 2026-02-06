import os
import pandas as pd
from PIL import Image
from tqdm import tqdm
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

def resize_image(args):
    img_name, src_dir, dest_dir, size = args
    src_path = os.path.join(src_dir, img_name)
    dest_path = os.path.join(dest_dir, img_name)
    
    if os.path.exists(dest_path):
        return True
        
    try:
        with Image.open(src_path) as img:
            img = img.convert('RGB')
            img = img.resize(size, Image.Resampling.LANCZOS)
            img.save(dest_path, 'JPEG', quality=95)
        return True
    except Exception as e:
        print(f"Error processing {img_name}: {e}")
        return False

def main():
    src_dir = 'data/images'
    dest_dir = 'data/images_224'
    csv_file = 'data/Data_Entry_2017.csv'
    size = (224, 224)
    
    if not os.path.exists(dest_dir):
        os.makedirs(dest_dir)
        
    df = pd.read_csv(csv_file)
    image_names = df['Image Index'].tolist()
    
    print(f"Preparing to resize {len(image_names)} images to {size}...")
    
    tasks = [(img_name, src_dir, dest_dir, size) for img_name in image_names]
    
    # Use multi-processing to speed up resizing
    # Restricted to 4 workers to avoid paging file memory issues
    num_workers = 4
    print(f"Using {num_workers} CPU workers...")
    
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        list(tqdm(executor.map(resize_image, tasks), total=len(tasks), desc="Resizing"))

if __name__ == '__main__':
    main()
