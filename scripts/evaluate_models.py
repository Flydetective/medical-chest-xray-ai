import argparse
import os
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
import pandas as pd
import numpy as np
import json
import sys

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data.dataset import ChestXrayDataset, get_labels_list
from src.models.cnn_models import get_model
from src.evaluation.metrics import calculate_metrics

def evaluate(args):
    # Device
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Transforms (Val/Test only - no augmentation)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Load Split
    split_path = f"data/splits/{args.split}_split.csv"
    if not os.path.exists(split_path):
        print(f"Split file {split_path} not found.")
        return
        
    df = pd.read_csv(split_path)
    
    # If testing without full dataset, we can sample
    if args.sample:
        df = df.sample(n=min(len(df), args.sample), random_state=42)
    
    # Dataset logic optimization
    data_root = args.data_dir
    if os.path.basename(data_root.rstrip('/\\')) == 'images':
        data_root = os.path.dirname(data_root.rstrip('/\\'))
        if not data_root: data_root = '.'
        
    images_subdir = 'images'
    if os.path.exists(os.path.join(data_root, 'images_224')):
         print(f"Using pre-resized images from {os.path.join(data_root, 'images_224')}")
         images_subdir = 'images_224'
    
    # Dataset
    csv_file = args.csv_file
    dataset = ChestXrayDataset(data_root, csv_file, split_df=df, transform=transform, images_subdir=images_subdir)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)
    
    # Models to Evaluate
    models_to_eval = args.models.split(',')
    
    results_summary = {}
    
    for model_name in models_to_eval:
        print(f"\nEvaluating Model: {model_name}")
        
        # Load Model
        model = get_model(model_name, num_classes=14)
        
        # Check for checkpoint
        ckpt_path = f"checkpoints/{model_name}/best_model.pth"
        if os.path.exists(ckpt_path):
            print(f"Loading checkpoint from {ckpt_path}")
            model.load_state_dict(torch.load(ckpt_path, map_location=device))
        else:
            print(f"Warning: Checkpoint not found at {ckpt_path}. Using random/pretrained weights (Untrained?).")
            # If explicit "untrained" flag or similar isn't set, this might be misleading metrics.
            # But the user might want baseline.
        
        model = model.to(device)
        model.eval()
        
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for i, (inputs, labels) in enumerate(loader):
                inputs = inputs.to(device)
                
                outputs = model(inputs)
                preds = torch.sigmoid(outputs).cpu().numpy()
                
                all_preds.append(preds)
                all_labels.append(labels.numpy())
                
                if (i+1) % 10 == 0:
                    print(f"Batch {i+1}/{len(loader)}")
        
        all_preds = np.concatenate(all_preds)
        all_labels = np.concatenate(all_labels)
        
        # Calculate Metrics
        metrics = calculate_metrics(all_labels, all_preds)
        
        print(f"Mean AUROC: {metrics['mean_auroc']:.4f}")
        print(f"Micro F1: {metrics['micro_f1']:.4f}")
        
        results_summary[model_name] = metrics
        
    # Save Results
    os.makedirs("results", exist_ok=True)
    with open("results/evaluation_metrics.json", "w") as f:
        json.dump(results_summary, f, indent=2)
        
    # Generate Text Report (Console)
    labels_list = get_labels_list()
    print("\n" + "="*50)
    print("FINAL COMPARISON REPORT")
    print("="*50)
    
    # Header
    print(f"{'Metric':<20} | " + " | ".join([f"{m:<12}" for m in models_to_eval]))
    print("-" * (20 + 15 * len(models_to_eval)))
    
    # Global Metrics
    for key in ['mean_auroc', 'mean_prauc', 'micro_f1', 'macro_f1', 'precision', 'recall']:
        row = f"{key:<20} | "
        for m in models_to_eval:
            val = results_summary[m].get(key, 0)
            row += f"{val:<12.4f} | "
        print(row)
        
    print("-" * (20 + 15 * len(models_to_eval)))
    print("Per-Label AUROC Comparison:")
    
    # Per Label
    for i, label in enumerate(labels_list):
        row = f"{label:<20} | "
        for m in models_to_eval:
            val = results_summary[m]['auroc_per_label'][i]
            row += f"{val:<12.4f} | "
        print(row)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='data', help='Root data directory')
    parser.add_argument('--csv_file', type=str, default='data/Data_Entry_2017.csv', help='Path to metadata CSV')
    parser.add_argument('--split', type=str, default='test', choices=['train', 'val', 'test'])
    parser.add_argument('--models', type=str, default='resnet18,vgg19,custom_cnn', help='Comma-separated model names')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--sample', type=int, default=None, help='Number of samples to run for quick test')
    parser.add_argument('--device', type=str, default=None, help='Force device (cpu or cuda)')
    
    args = parser.parse_args()
    evaluate(args)
