"""
Image preprocessing and handling utilities.
"""

import cv2
import numpy as np
from typing import List, Tuple
import glob
import os


def load_and_preprocess_image(image_path: str) -> np.ndarray:
    """
    Load and preprocess a single image.
    
    Args:
        image_path: Path to image file
        
    Returns:
        Preprocessed image in RGB format
        
    Raises:
        ValueError: If image cannot be loaded
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image: {image_path}")
    
    # Convert BGR to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Handle different color formats
    if len(img.shape) == 2:
        # Grayscale → 3-channel
        img = np.stack([img, img, img], axis=-1)
    elif img.shape[2] == 1:
        # Single channel → 3-channel
        img = np.repeat(img, 3, axis=2)
    elif img.shape[2] == 4:
        # RGBA → RGB (remove alpha channel)
        img = img[:, :, :3]
    
    return img


def find_images(folder: str, extensions: List[str] = None) -> List[str]:
    """
    Find all images in a folder (including subdirectories).
    
    Args:
        folder: Path to folder
        extensions: List of file extensions to search for
        
    Returns:
        List of image file paths
    """
    if extensions is None:
        extensions = ['*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tiff',
                     '*.PNG', '*.JPG', '*.JPEG', '*.BMP', '*.TIFF']
    
    files = []
    for ext in extensions:
        files.extend(glob.glob(os.path.join(folder, ext)))
        files.extend(glob.glob(os.path.join(folder, '**', ext), recursive=True))
    
    return sorted(list(set(files)))


def extract_patches(image: np.ndarray, patch_size: int) -> List[np.ndarray]:
    """
    Extract non-overlapping patches from an image.
    
    Args:
        image: Input image
        patch_size: Size of square patches
        
    Returns:
        List of patches
    """
    patches = []
    h, w = image.shape[:2]
    
    for i in range(0, h - patch_size + 1, patch_size):
        for j in range(0, w - patch_size + 1, patch_size):
            patch = image[i:i+patch_size, j:j+patch_size]
            patches.append(patch)
    
    return patches


def normalize_image(image: np.ndarray) -> np.ndarray:
    """
    Normalize image to [0, 1] range.
    
    Args:
        image: Input image
        
    Returns:
        Normalized image as float32
    """
    return image.astype(np.float32) / 255.0


def resize_image(image: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """
    Resize image to specified size.
    
    Args:
        image: Input image
        size: (width, height)
        
    Returns:
        Resized image
    """
    return cv2.resize(image, size)
