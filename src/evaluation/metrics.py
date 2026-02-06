import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score, recall_score, roc_curve, precision_recall_curve
import warnings

def calculate_metrics(y_true, y_pred_probs, threshold=0.5):
    """
    Calculate multi-label classification metrics.
    
    Args:
        y_true (np.array): Binary labels (N, Num_Classes)
        y_pred_probs (np.array): Predicted probabilities (N, Num_Classes)
        threshold (float): Threshold for binary classification
        
    Returns:
        dict: Dictionary containing calculated metrics
    """
    
    metrics = {}
    num_classes = y_true.shape[1]
    
    # 1. AUROC (Per-label and Mean)
    auroc_per_label = []
    for i in range(num_classes):
        try:
            # Handle edge case where class only has one unique value (all 0s or all 1s)
            if len(np.unique(y_true[:, i])) > 1:
                score = roc_auc_score(y_true[:, i], y_pred_probs[:, i])
            else:
                score = 0.5 # Neutral
            auroc_per_label.append(score)
        except ValueError:
             auroc_per_label.append(0.5)
             
    metrics['auroc_per_label'] = auroc_per_label
    metrics['mean_auroc'] = np.mean(auroc_per_label)
    
    # 2. PR-AUC (Per-label and Mean)
    pr_auc_per_label = []
    for i in range(num_classes):
        try:
            if len(np.unique(y_true[:, i])) > 1:
                score = average_precision_score(y_true[:, i], y_pred_probs[:, i])
            else:
                score = 0.0
            pr_auc_per_label.append(score)
        except ValueError:
            pr_auc_per_label.append(0.0)
            
    metrics['prauc_per_label'] = pr_auc_per_label
    metrics['mean_prauc'] = np.mean(pr_auc_per_label)
    
    # 3. Thresholded Metrics (F1, Precision, Recall)
    # Apply threshold
    y_pred_binary = (y_pred_probs > threshold).astype(int)
    
    # Micro/Macro F1
    metrics['micro_f1'] = f1_score(y_true, y_pred_binary, average='micro', zero_division=0)
    metrics['macro_f1'] = f1_score(y_true, y_pred_binary, average='macro', zero_division=0)
    
    # Precision/Recall (Macro)
    metrics['precision'] = precision_score(y_true, y_pred_binary, average='macro', zero_division=0)
    metrics['recall'] = recall_score(y_true, y_pred_binary, average='macro', zero_division=0)
    
    # Per-label F1
    metrics['f1_per_label'] = f1_score(y_true, y_pred_binary, average=None, zero_division=0).tolist()
    
    return metrics
