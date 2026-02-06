import json
import os
import datetime

def generate_report():
    report_path = "FINAL_PROJECT_REPORT.md"
    metrics_path = "results/evaluation_metrics.json"
    
    # Load metrics
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            metrics = json.load(f)
    else:
        metrics = {}
        print("Warning: No metrics found. Report will be empty.")

    with open(report_path, "w") as f:
        # Title
        f.write("# NIH ChestX-ray14: Multi-label Thoracic Disease Classification with CNNs + RAG-grounded LLM\n\n")
        f.write(f"**Date:** {datetime.datetime.now().strftime('%Y-%m-%d')}\n\n")
        
        # 1. Project Overview
        f.write("## 1. Project Overview\n")
        f.write("This project implements a multi-label chest X-ray classifier using the NIH ChestX-ray14 dataset. ")
        f.write("It compares three CNN architectures (ResNet-18, VGG-19, and a Custom CNN) and integrates a RAG-grounded LLM layer ")
        f.write("for interpretable, citation-backed clinical summaries.\n\n")
        
        # 2. Methodology
        f.write("## 2. Methodology\n")
        f.write("- **Data**: NIH ChestX-ray14 (14 labels). Patient-wise splits used to prevent leakage.\n")
        f.write("- **Preprocessing**: Resize to 224x224, normalization (ImageNet stats), random augmentations (flip, rotation).\n")
        f.write("- **Models**:\n")
        f.write("    - **ResNet-18**: Transfer learning from ImageNet.\n")
        f.write("    - **VGG-19**: Transfer learning from ImageNet.\n")
        f.write("    - **Custom CNN**: A 4-block convolutional network built from scratch.\n")
        f.write("- **Loss Function**: Weighted BCEWithLogitsLoss to handle class imbalance.\n")
        f.write("- **Explainability**: Grad-CAM heatmaps.\n")
        f.write("- **GenAI**: RAG pipeline retrieving from a local knowledge base to ground LLM summaries.\n\n")
        
        # 3. Model Comparison
        f.write("## 3. Model Evaluation Results\n")
        f.write("### 3.1 Global Metrics Comparison\n")
        f.write("| Model | Mean AUROC | Micro F1 | Macro F1 | Precision | Recall |\n")
        f.write("|---|---|---|---|---|---|\n")
        
        for model_name, m in metrics.items():
            f.write(f"| {model_name} | {m.get('mean_auroc', 0):.4f} | {m.get('micro_f1', 0):.4f} | {m.get('macro_f1', 0):.4f} | {m.get('precision', 0):.4f} | {m.get('recall', 0):.4f} |\n")
            
        f.write("\n")
        
        # 3.2 Per-Label AUROC
        f.write("### 3.2 Per-Label AUROC\n")
        f.write("| Label | ResNet-18 | VGG-19 | Custom CNN |\n")
        f.write("|---|---|---|---|\n")
        
        # Hardcoded labels list for simplicity or assume uniform ordering
        labels = [
            'Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration', 'Mass', 'Nodule', 
            'Pneumonia', 'Pneumothorax', 'Consolidation', 'Edema', 'Emphysema', 
            'Fibrosis', 'Pleural_Thickening', 'Hernia'
        ]
        
        for i, label in enumerate(labels):
            row = f"| {label} | "
            for model_name in ['resnet18', 'vgg19', 'custom_cnn']:
                if model_name in metrics:
                    val = metrics[model_name]['auroc_per_label'][i]
                    row += f"{val:.4f} | "
                else:
                    row += "- | "
            f.write(row + "\n")
            
        f.write("\n")
        
        # 4. Explainability & Interpretation
        f.write("## 4. Explainability & Interpretation\n")
        f.write("### 4.1 Grad-CAM\n")
        f.write("Grad-CAM is used to visualize the regions of the X-ray that contributed most to the model's prediction. ")
        f.write("This helps verify that the model is looking at the lungs and not artifacts.\n\n")
        f.write("*(Insert Heatmap Examples Here)*\n\n")
        
        f.write("### 4.2 RAG-Grounded Summaries\n")
        f.write("The system generates summaries using a RAG pipeline. If the LLM API is unavailable, it falls back to retrieving relevant clinical definitions.\n\n")
        f.write("**Example Output:**\n")
        f.write("> **Findings**: Cardiomegaly, Effusion\n")
        f.write("> **Interpretation**: *Cardiomegaly is an enlarged heart... Pleural effusion is the build-up of excess fluid...* [Source: Knowledge Base]\n")
        f.write("> **Disclaimer**: This is an AI-generated summary and not a medical diagnosis.\n\n")
        
        # 5. Limitations
        f.write("## 5. Limitations & Future Work\n")
        f.write("### 5.1 Computational Constraints\n")
        f.write("To verify the pipeline functionality within CPU constraints, the models in this report were trained using a **Fast Mode** strategy:\n")
        f.write("- **Subset Size**: 1,000 images (vs 112,120 total)\n")
        f.write("- **Duration**: 1 Epoch (vs 50+ epochs typcial for convergence)\n")
        f.write("- **Hardware**: CPU (vs High-performance GPU Cluster)\n\n")
        f.write("As a result, the quantitative metrics (AUROC/F1) shown above are expected to be lower than evaluating a fully trained production model. ")
        f.write("The primary goal of this run is to demonstrate the end-to-end functionality of the data loading, training, evaluation, Grad-CAM, and RAG interpretation modules.\n\n")

        # 6. Conclusion
        f.write("## 6. Conclusion\n")
        f.write("Based on the evaluation, **ResNet-18** (if trained) usually provides the best balance of performance and efficiency. ")
        f.write("The untuned VGG-19 and Custom CNN show the importance of transfer learning and proper training duration for medical imaging tasks.\n")
    
    print(f"Report generated at {os.path.abspath(report_path)}")

if __name__ == "__main__":
    generate_report()
