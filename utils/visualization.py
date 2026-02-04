"""
Visualization utilities for anomaly detection results.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple
import os


def visualize_results(
    original_image: np.ndarray,
    stylized_image: np.ndarray,
    reconstructed_image: np.ndarray,
    disparity_map: np.ndarray,
    mask: np.ndarray,
    bboxes: List[Tuple[int, int, int, int]],
    save_path: str = './detection_results.png',
    dpi: int = 150
):
    """
    Visualize detection results in a 2x3 grid.
    
    Args:
        original_image: Original test image
        stylized_image: Stylized image
        reconstructed_image: Reconstructed image
        disparity_map: Disparity map
        mask: Anomaly mask
        bboxes: List of bounding boxes (x, y, w, h)
        save_path: Path to save visualization
        dpi: DPI for saving
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Original
    axes[0, 0].imshow(original_image, cmap='gray' if len(original_image.shape) == 2 else None)
    axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')
    
    # Stylized
    axes[0, 1].imshow(stylized_image, cmap='gray' if len(stylized_image.shape) == 2 else None)
    axes[0, 1].set_title('Stylized Image (GW-FS)')
    axes[0, 1].axis('off')
    
    # Reconstructed
    axes[0, 2].imshow(reconstructed_image, cmap='gray' if len(reconstructed_image.shape) == 2 else None)
    axes[0, 2].set_title('Reconstructed Image')
    axes[0, 2].axis('off')
    
    # Disparity map
    axes[1, 0].imshow(disparity_map)
    axes[1, 0].set_title('Disparity Map')
    axes[1, 0].axis('off')
    
    # Mask
    axes[1, 1].imshow(mask, cmap='gray')
    axes[1, 1].set_title('Anomaly Mask')
    axes[1, 1].axis('off')
    
    # Detection result with bounding boxes
    result_img = original_image.copy()
    if len(result_img.shape) == 2:
        result_img = cv2.cvtColor(result_img, cv2.COLOR_GRAY2RGB)
    
    for (x, y, w, h) in bboxes:
        cv2.rectangle(result_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
    
    axes[1, 2].imshow(result_img)
    axes[1, 2].set_title(f'Detection Result ({len(bboxes)} threats)')
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    
    # Create directory if needed
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
    
    plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Results saved to {save_path}")


def plot_training_history(history, save_path: str = './training_history.png'):
    """
    Plot training loss over epochs.
    
    Args:
        history: Keras training history object
        save_path: Path to save plot
    """
    plt.figure(figsize=(10, 6))
    plt.plot(history.history['loss'])
    plt.title('Model Training Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.grid(True)
    
    # Create directory if needed
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
    
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Training history saved to {save_path}")
