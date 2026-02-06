import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import copy
import mlflow
from tqdm import tqdm
from sklearn.metrics import roc_auc_score
import numpy as np

class Trainer:
    def __init__(self, model, device, criterion, optimizer, scheduler=None, save_dir='checkpoints'):
        self.model = model
        self.device = device
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        
    def train(self, train_loader, val_loader, num_epochs=10):
        best_model_wts = copy.deepcopy(self.model.state_dict())
        best_auc = 0.0
        
        for epoch in range(num_epochs):
            print(f'Epoch {epoch}/{num_epochs - 1}')
            print('-' * 10)
            
            # Each epoch has a training and validation phase
            for phase in ['train', 'val']:
                if phase == 'train':
                    self.model.train()
                    dataloader = train_loader
                else:
                    self.model.eval()
                    dataloader = val_loader
                
                running_loss = 0.0
                all_preds = []
                all_labels = []
                
                # Iterate over data
                for inputs, labels in tqdm(dataloader, desc=phase):
                    inputs = inputs.to(self.device)
                    labels = labels.to(self.device)
                    
                    self.optimizer.zero_grad()
                    
                    # Forward
                    with torch.set_grad_enabled(phase == 'train'):
                        outputs = self.model(inputs)
                        loss = self.criterion(outputs, labels)
                        
                        # Backward + optimize only if in training phase
                        if phase == 'train':
                            loss.backward()
                            self.optimizer.step()
                    
                    running_loss += loss.item() * inputs.size(0)
                    
                    # Store predictions for AUC
                    all_preds.append(torch.sigmoid(outputs).detach().cpu().numpy())
                    all_labels.append(labels.detach().cpu().numpy())
                
                if phase == 'train' and self.scheduler:
                    self.scheduler.step()
                
                epoch_loss = running_loss / len(dataloader.dataset)
                
                all_preds = np.concatenate(all_preds)
                all_labels = np.concatenate(all_labels)
                
                # Calculate mean AUROC - ignoring classes with only one label in batch if any (though unlikely for large epochs)
                try:
                    aucs = []
                    for i in range(all_labels.shape[1]):
                        if len(np.unique(all_labels[:, i])) > 1:
                            aucs.append(roc_auc_score(all_labels[:, i], all_preds[:, i]))
                    epoch_auc = np.mean(aucs) if aucs else 0.0
                except:
                    epoch_auc = 0.0
                
                print(f'{phase} Loss: {epoch_loss:.4f} Mean AUC: {epoch_auc:.4f}')
                
                # Log metrics
                mlflow.log_metric(f"{phase}_loss", epoch_loss, step=epoch)
                mlflow.log_metric(f"{phase}_auc", epoch_auc, step=epoch)
                
                # Deep copy the model
                if phase == 'val' and epoch_auc > best_auc:
                    best_auc = epoch_auc
                    best_model_wts = copy.deepcopy(self.model.state_dict())
                    torch.save(self.model.state_dict(), os.path.join(self.save_dir, 'best_model.pth'))
        
        print(f'Best val AUC: {best_auc:4f}')
        self.model.load_state_dict(best_model_wts)
        return self.model    
