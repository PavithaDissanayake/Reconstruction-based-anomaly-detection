"""
Encoder-Decoder network for normal baggage reconstruction.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from typing import Tuple


class EncoderDecoder(keras.Model):
    """
    Lightweight Encoder-Decoder network for reconstructing normal baggage scans.
    
    Architecture from paper:
    - 7 convolutional layers
    - 3 max-pooling layers
    - 3 upsampling layers
    - ~4,923 parameters (paper specification)
    
    Reference:
        Hassan et al., "Unsupervised Anomaly Instance Segmentation for Baggage Threat Recognition"
    """

    def __init__(self, input_shape: Tuple[int, int, int] = (128, 128, 3)):
        """
        Initialize encoder-decoder network.
        
        Args:
            input_shape: (height, width, channels)
        """
        super(EncoderDecoder, self).__init__()
        
        # Encoder path
        self.conv1 = layers.Conv2D(6, (3, 3), activation='relu', padding='same', name='enc_conv1')
        self.pool1 = layers.MaxPooling2D((2, 2), name='enc_pool1')
        
        self.conv2 = layers.Conv2D(12, (3, 3), activation='relu', padding='same', name='enc_conv2')
        self.pool2 = layers.MaxPooling2D((2, 2), name='enc_pool2')
        
        self.conv3 = layers.Conv2D(12, (3, 3), activation='relu', padding='same', name='enc_conv3')
        self.pool3 = layers.MaxPooling2D((2, 2), name='enc_pool3')
        
        # Decoder path
        self.conv4 = layers.Conv2D(12, (3, 3), activation='relu', padding='same', name='dec_conv4')
        self.upsample1 = layers.UpSampling2D((2, 2), name='dec_upsample1')
        
        self.conv5 = layers.Conv2D(12, (3, 3), activation='relu', padding='same', name='dec_conv5')
        self.upsample2 = layers.UpSampling2D((2, 2), name='dec_upsample2')
        
        self.conv6 = layers.Conv2D(6, (3, 3), activation='relu', padding='same', name='dec_conv6')
        self.upsample3 = layers.UpSampling2D((2, 2), name='dec_upsample3')
        
        # Output layer
        self.output_layer = layers.Conv2D(
            input_shape[-1], 
            (3, 3), 
            activation='sigmoid', 
            padding='same',
            name='output'
        )

    def call(self, x, training=False):
        """
        Forward pass through network.
        
        Args:
            x: Input tensor of shape (batch, height, width, channels)
            training: Whether in training mode
            
        Returns:
            Reconstructed output of same shape as input
        """
        # Encoder: downsample and extract features
        x = self.conv1(x)
        x = self.pool1(x)
        
        x = self.conv2(x)
        x = self.pool2(x)
        
        x = self.conv3(x)
        x = self.pool3(x)
        
        # Decoder: upsample and reconstruct
        x = self.conv4(x)
        x = self.upsample1(x)
        
        x = self.conv5(x)
        x = self.upsample2(x)
        
        x = self.conv6(x)
        x = self.upsample3(x)
        
        # Output
        x = self.output_layer(x)
        
        return x

    def get_config(self):
        """Get model configuration for serialization."""
        return {
            "input_shape": self.input_shape
        }
