import json
import matplotlib.pyplot as plt
import numpy as np
import os

def create_comparison_charts():
    metrics_path = "results/evaluation_metrics.json"
    if not os.path.exists(metrics_path):
        print("Metrics file not found. Run evaluation first.")
        return

    with open(metrics_path, "r") as f:
        metrics = json.load(f)

    models = list(metrics.keys())
    mean_aurocs = [metrics[m]['mean_auroc'] for m in models]
    
    # Global Mean AUROC Comparison
    plt.figure(figsize=(10, 6))
    bars = plt.bar(models, mean_aurocs, color=['#3498db', '#e74c3c', '#2ecc71'])
    plt.ylim(0, 1.0)
    plt.ylabel('Mean AUROC')
    plt.title('Global Model Performance Comparison')
    
    # Add values on top of bars
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 0.02, f'{yval:.4f}', ha='center', va='bottom', fontsize=12)
    
    os.makedirs("results/plots", exist_ok=True)
    plt.savefig("results/plots/model_comparison.png")
    print("Saved comparison chart to results/plots/model_comparison.png")

    # Per-Label AUROC Comparison
    labels = [
        'Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration', 'Mass', 'Nodule', 
        'Pneumonia', 'Pneumothorax', 'Consolidation', 'Edema', 'Emphysema', 
        'Fibrosis', 'Pleural_Thickening', 'Hernia'
    ]
    
    x = np.arange(len(labels))
    width = 0.25
    
    plt.figure(figsize=(15, 8))
    
    for i, model in enumerate(models):
        aurocs = metrics[model]['auroc_per_label']
        if len(aurocs) < len(labels):
            # Pad with 0 if missing (e.g. VGG failed classes)
            aurocs = list(aurocs) + [0] * (len(labels) - len(aurocs))
        plt.bar(x + i*width, aurocs[:14], width, label=model)

    plt.ylabel('AUROC')
    plt.title('Per-Label AUROC Comparison Across Models')
    plt.xticks(x + width, labels, rotation=45, ha='right')
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/plots/per_label_comparison.png")
    print("Saved per-label comparison chart to results/plots/per_label_comparison.png")

if __name__ == "__main__":
    create_comparison_charts()
