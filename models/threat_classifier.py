"""
Optional threat classifier for categorizing detected anomalies.
"""

from tensorflow import keras
from tensorflow.keras import layers


class ThreatClassifier(keras.Model):
    """
    Optional lightweight classifier for recognizing threat categories.
    
    Architecture:
    - 3 convolutional layers
    - 3 ReLU activations
    - 3 max-pooling layers
    - 1 fully connected layer
    - 1 softmax output
    - ~3.2M parameters
    
    Note: This is optional and not required for core anomaly detection.
    
    Reference:
        Hassan et al., Section 3.3
    """
    
    def __init__(self, num_classes: int = 9):
        """
        Initialize threat classifier.
        
        Args:
            num_classes: Number of threat categories
                        (e.g., gun, knife, razor, scissors, etc.)
        """
        super(ThreatClassifier, self).__init__()
        
        # Convolutional layers with ReLU
        self.conv1 = layers.Conv2D(32, (3, 3), activation='relu', padding='same')
        self.pool1 = layers.MaxPooling2D((2, 2))
        
        self.conv2 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')
        self.pool2 = layers.MaxPooling2D((2, 2))
        
        self.conv3 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')
        self.pool3 = layers.MaxPooling2D((2, 2))
        
        # Fully connected layers
        self.flatten = layers.Flatten()
        self.fc = layers.Dense(256, activation='relu')
        self.dropout = layers.Dropout(0.5)
        
        # Output layer with softmax
        self.output_layer = layers.Dense(num_classes, activation='softmax')
    
    def call(self, x, training=False):
        """
        Forward pass through classifier.
        
        Args:
            x: Input tensor
            training: Whether in training mode
            
        Returns:
            Class probabilities
        """
        x = self.conv1(x)
        x = self.pool1(x)
        
        x = self.conv2(x)
        x = self.pool2(x)
        
        x = self.conv3(x)
        x = self.pool3(x)
        
        x = self.flatten(x)
        x = self.fc(x)
        x = self.dropout(x, training=training)
        x = self.output_layer(x)
        
        return x
