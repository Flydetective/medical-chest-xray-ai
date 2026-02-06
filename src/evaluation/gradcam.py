import torch
import torch.nn.functional as F
import cv2
import numpy as np

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Hooks
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        # grad_output is a tuple
        self.gradients = grad_output[0]

    def generate_heatmap(self, input_tensor, class_idx=None):
        # Zero grads
        self.model.zero_grad()
        
        # Forward
        output = self.model(input_tensor)
        
        if class_idx is None:
            # Default to the class with highest probability
            class_idx = torch.argmax(output, dim=1).item()
            
        # Target for backward
        # For multi-label, we focus on the specific class logit
        target = output[0][class_idx]
        
        # Backward
        target.backward()
        
        # Pool the gradients across the channels
        pooled_gradients = torch.mean(self.gradients, dim=[0, 2, 3])
        
        # Weight the activations
        activations = self.activations.detach()
        for i in range(activations.shape[1]):
            activations[:, i, :, :] *= pooled_gradients[i]
            
        # Average the channels of the activations
        heatmap = torch.mean(activations, dim=1).squeeze()
        
        # ReLU
        heatmap = F.relu(heatmap)
        
        # Normalize
        heatmap /= torch.max(heatmap)
        
        return heatmap.cpu().numpy()

    @staticmethod
    def overlay_heatmap(image, heatmap, alpha=0.4, colormap=cv2.COLORMAP_JET):
        """
        image: numpy array (H, W, 3) in range [0, 255] RGB
        heatmap: numpy array (h, w) in range [0, 1]
        """
        # Resize heatmap to match image dimensions
        heatmap_resized = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
        
        # Convert to RGB compatible format (0-255)
        heatmap_uint8 = np.uint8(255 * heatmap_resized)
        
        # Apply colormap
        heatmap_colored = cv2.applyColorMap(heatmap_uint8, colormap)
        
        # Convert to RGB (OpenCV uses BGR)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        
        # Overlay
        overlayed_image = heatmap_colored * alpha + image * (1 - alpha)
        overlayed_image = np.clip(overlayed_image, 0, 255).astype(np.uint8)
        
        return overlayed_image
