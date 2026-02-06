import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
import pandas as pd
import mlflow
import sys

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data.dataset import ChestXrayDataset
from src.models.cnn_models import get_model
from src.training.trainer import Trainer

def calculate_pos_weights(dataset):
    # Calculate positive weights for BCEWithLogitsLoss
    # pos_weight = (num_neg / num_pos)
    labels = np.array([item[1].numpy() for item in dataset])
    num_pos = np.sum(labels, axis=0)
    num_neg = len(dataset) - num_pos
    pos_weights = num_neg / (num_pos + 1e-6) # prevent divide by zero
    return torch.tensor(pos_weights, dtype=torch.float32)

def main(args):
    # Set device
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Determine if we have pre-resized images
    data_root = args.data_dir
    images_subdir = args.images_subdir
    
    # If the user passed 'data/images' or similar as data_dir, 
    # we should set root to the parent to make subdirectory logic work
    if os.path.basename(data_root.rstrip('/\\')) == 'images':
        data_root = os.path.dirname(data_root.rstrip('/\\'))
        if not data_root: data_root = '.'

    if not images_subdir and os.path.exists(os.path.join(data_root, 'images_224')):
        print(f"Pre-resized images found at {os.path.join(data_root, 'images_224')}. Using them to speed up training.")
        images_subdir = 'images_224'
    elif not images_subdir:
        images_subdir = 'images'
        
    # Standardize data_dir for dataset class
    args.data_dir = data_root
        
    # Transforms
    # Only resize if we are NOT using the pre-resized subdirectory
    transform_list = []
    if images_subdir != 'images_224':
        transform_list.append(transforms.Resize((224, 224)))
        
    train_transform = transforms.Compose(transform_list + [
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose(transform_list + [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Load splits
    split_dir = "data/splits"
    if not os.path.exists(split_dir):
        # Fallback or error
        print("Splits not found. Please run src/data/make_splits.py first.")
        # Attempt to make splits if csv exists?
        # For now, just rely on user or make_splits.py being run.
    
    # Assuming CSV file structure. If splits don't exist, this might fail unless managed.
    # We will assume splits are created.
    try:
        train_df = pd.read_csv(os.path.join(split_dir, 'train_split.csv'))
        val_df = pd.read_csv(os.path.join(split_dir, 'val_split.csv'))
        
        if args.max_samples:
            print(f"Limiting training to {args.max_samples} samples for quick demo.")
            train_df = train_df.iloc[:args.max_samples]
            val_df = val_df.iloc[:min(len(val_df), args.max_samples // 5)]
    except FileNotFoundError:
        print("Split files not found. Ensure data/splits/ contains train_split.csv and val_split.csv")
        return

    # Datasets
    data_dir = args.data_dir
    csv_file = args.csv_file
    
    train_dataset = ChestXrayDataset(data_dir, csv_file, split_df=train_df, transform=train_transform, images_subdir=images_subdir)
    val_dataset = ChestXrayDataset(data_dir, csv_file, split_df=val_df, transform=val_transform, images_subdir=images_subdir)
    
    num_workers = args.num_workers
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    
    # Model
    model = get_model(args.model_name, num_classes=14)
    model = model.to(device)
    
    # Loss with weighted BCE
    # We can pre-calculate weights from train_df
    # For simplicity here, let's just use standard BCE or calculate roughly.
    # To do it properly:
    import numpy as np
    
    # Extract labels from dataframe directly to be faster than iterating dataset
    label_cols = [
            'Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration', 'Mass', 'Nodule', 
            'Pneumonia', 'Pneumothorax', 'Consolidation', 'Edema', 'Emphysema', 
            'Fibrosis', 'Pleural_Thickening', 'Hernia'
        ]
    
    # Manual encoding check
    # This part depends on how exactly the df looks, assuming 'targets' column isn't there yet in the csv on disk.
    # We'll re-implement simple counting
    all_labels = []
    
    # Helper to parse from DF directly without creating dataset
    # This duplicates logic but is faster for weight calc
    def get_targets(df):
        targets = []
        for x in df['Finding Labels']:
             target = np.zeros(14)
             for i, lbl in enumerate(label_cols):
                 if lbl in x:
                     target[i] = 1
             targets.append(target)
        return np.array(targets)

    train_targets = get_targets(train_df)
    pos_counts = np.sum(train_targets, axis=0)
    neg_counts = len(train_df) - pos_counts
    pos_weights = torch.tensor(neg_counts / (pos_counts + 1e-6), dtype=torch.float32).to(device)
    
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights)
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)
    
    # MLflow
    mlflow.set_experiment("NIH_ChestXray_Classification")
    
    with mlflow.start_run(run_name=args.model_name):
        mlflow.log_params(vars(args))
        
        trainer = Trainer(model, device, criterion, optimizer, scheduler, save_dir=f"checkpoints/{args.model_name}")
        trainer.train(train_loader, val_loader, num_epochs=args.epochs)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='data', help='Root data directory')
    parser.add_argument('--csv_file', type=str, default='data/Data_Entry_2017.csv', help='Path to metadata CSV')
    parser.add_argument('--model_name', type=str, default='resnet18', choices=['resnet18', 'vgg19', 'custom_cnn'])
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--max_samples', type=int, default=None, help='Limit number of samples for quick training')
    parser.add_argument('--device', type=str, default=None, help='Force device (cpu or cuda)')
    parser.add_argument('--num_workers', type=int, default=2, help='Number of data loading workers')
    parser.add_argument('--images_subdir', type=str, default=None, help='Subdirectory for images (e.g., images_224)')
    
    args = parser.parse_args()
    main(args)
