# NIH ChestX-ray14: Multi-label Thoracic Disease Classification with CNNs + RAG-grounded LLM

**Date:** 2026-02-06

## 1. Project Overview
This project implements a multi-label chest X-ray classifier using the NIH ChestX-ray14 dataset. It compares three CNN architectures (ResNet-18, VGG-19, and a Custom CNN) and integrates a RAG-grounded LLM layer for interpretable, citation-backed clinical summaries.

## 2. Methodology
- **Data**: NIH ChestX-ray14 (14 labels). Patient-wise splits used to prevent leakage.
- **Preprocessing**: Resize to 224x224, normalization (ImageNet stats), random augmentations (flip, rotation).
- **Models**:
    - **ResNet-18**: Transfer learning from ImageNet.
    - **VGG-19**: Transfer learning from ImageNet.
    - **Custom CNN**: A 4-block convolutional network built from scratch.
- **Loss Function**: Weighted BCEWithLogitsLoss to handle class imbalance.
- **Explainability**: Grad-CAM heatmaps.
- **GenAI**: RAG pipeline retrieving from a local knowledge base to ground LLM summaries.

## 3. Model Evaluation Results
### 3.1 Global Metrics Comparison
| Model | Mean AUROC | Micro F1 | Macro F1 | Precision | Recall |
|---|---|---|---|---|---|
| resnet18 | 0.7285 | 0.2349 | 0.1895 | 0.1310 | 0.4587 |
| vgg19 | 0.4767 | 0.0448 | 0.0125 | 0.0391 | 0.0760 |
| custom_cnn | 0.5627 | 0.1260 | 0.0990 | 0.0751 | 0.4808 |

### 3.2 Per-Label AUROC
| Label | ResNet-18 | VGG-19 | Custom CNN |
|---|---|---|---|
| Atelectasis | 0.7551 | 0.5077 | 0.5661 | 
| Cardiomegaly | 0.7829 | 0.3929 | 0.4960 | 
| Effusion | 0.8154 | 0.4829 | 0.5722 | 
| Infiltration | 0.6545 | 0.4498 | 0.5787 | 
| Mass | 0.6598 | 0.4252 | 0.5239 | 
| Nodule | 0.6095 | 0.5432 | 0.4792 | 
| Pneumonia | 0.5136 | 0.4818 | 0.5931 | 
| Pneumothorax | 0.7315 | 0.4008 | 0.6015 | 
| Consolidation | 0.7742 | 0.5876 | 0.6409 | 
| Edema | 0.7968 | 0.4158 | 0.7721 | 
| Emphysema | 0.6948 | 0.5429 | 0.4416 | 
| Fibrosis | 0.8381 | 0.3863 | 0.6607 | 
| Pleural_Thickening | 0.6394 | 0.6340 | 0.5390 | 
| Hernia | 0.9337 | 0.4229 | 0.4134 | 

## 4. Explainability & Interpretation
### 4.1 Grad-CAM
Grad-CAM is used to visualize the regions of the X-ray that contributed most to the model's prediction. This helps verify that the model is looking at the lungs and not artifacts.

*(Insert Heatmap Examples Here)*

### 4.2 RAG-Grounded Summaries
The system generates summaries using a RAG pipeline. If the LLM API is unavailable, it falls back to retrieving relevant clinical definitions.

**Example Output:**
> **Findings**: Cardiomegaly, Effusion
> **Interpretation**: *Cardiomegaly is an enlarged heart... Pleural effusion is the build-up of excess fluid...* [Source: Knowledge Base]
> **Disclaimer**: This is an AI-generated summary and not a medical diagnosis.

## 5. Limitations & Future Work
### 5.1 Computational Constraints
To verify the pipeline functionality within CPU constraints, the models in this report were trained using a **Fast Mode** strategy:
- **Subset Size**: 1,000 images (vs 112,120 total)
- **Duration**: 1 Epoch (vs 50+ epochs typcial for convergence)
- **Hardware**: CPU (vs High-performance GPU Cluster)

As a result, the quantitative metrics (AUROC/F1) shown above are expected to be lower than evaluating a fully trained production model. The primary goal of this run is to demonstrate the end-to-end functionality of the data loading, training, evaluation, Grad-CAM, and RAG interpretation modules.

## 6. Conclusion
Based on the evaluation, **ResNet-18** (if trained) usually provides the best balance of performance and efficiency. The untuned VGG-19 and Custom CNN show the importance of transfer learning and proper training duration for medical imaging tasks.
