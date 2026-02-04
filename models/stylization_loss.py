"""
Custom Stylization Loss for training encoder-decoder.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications.vgg16 import preprocess_input


class StylizationLoss(keras.losses.Loss):
    """
    Custom Stylization Loss (Ls) combining L2 loss and feature reconstruction loss.
    
    Ls = α1 * Lf + α2 * L2
    
    where:
    - Lf is feature reconstruction loss using VGG-16
    - L2 is pixel-wise L2 loss
    - α1, α2 are weights (default: 0.7, 0.3)
    
    Reference:
        Hassan et al., Section 3.2
    """
    
    def __init__(self, backbone_model: keras.Model, alpha1: float = 0.7, alpha2: float = 0.3):
        """
        Initialize stylization loss.
        
        Args:
            backbone_model: Frozen VGG-16 model for feature extraction
            alpha1: Weight for feature reconstruction loss (default: 0.7)
            alpha2: Weight for L2 loss (default: 0.3)
        """
        super(StylizationLoss, self).__init__()
        self.backbone = backbone_model
        self.alpha1 = alpha1
        self.alpha2 = alpha2
    
    def call(self, y_true, y_pred):
        """
        Compute stylization loss.
        
        Args:
            y_true: Ground truth images [0, 1]
            y_pred: Predicted images [0, 1]
            
        Returns:
            Combined loss value
        """
        # Denormalize from [0,1] to [0,255] for VGG-16
        y_true_vgg = y_true * 255.0
        y_pred_vgg = y_pred * 255.0
        
        # Apply VGG-16 preprocessing (mean subtraction, etc.)
        y_true_vgg = preprocess_input(y_true_vgg)
        y_pred_vgg = preprocess_input(y_pred_vgg)

        # Feature reconstruction loss (Lf)
        # Extract features from VGG-16 block3_conv3 layer
        features_true = self.backbone(y_true_vgg, training=False)
        features_pred = self.backbone(y_pred_vgg, training=False)
        lf = tf.reduce_mean(tf.abs(features_true - features_pred))
        
        # L2 pixel-wise loss
        l2 = tf.reduce_mean(tf.square(y_true - y_pred))
        
        # Combined loss: Ls = α1 * Lf + α2 * L2
        loss = self.alpha1 * lf + self.alpha2 * l2
        
        return loss
