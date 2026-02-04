#!/usr/bin/env python3
"""
Training script for Baggage Threat Detection.

This script trains the encoder-decoder network on normal baggage scans.
"""

import sys
sys.path.append('.')

from baggage_threat_detection import AnomalyInstanceSegmentation
from baggage_threat_detection.data import get_image_paths
from baggage_threat_detection.config import config
from baggage_threat_detection.utils import plot_training_history


def main():
    print("=" * 70)
    print("Baggage Threat Detection - Training")
    print("=" * 70)
    print()
    
    # Load image paths
    normal_paths, test_path, ref_path = get_image_paths(
        normal_folder=config.NORMAL_FOLDER,
        abnormal_folder=config.ABNORMAL_FOLDER,
        max_images=config.MAX_IMAGES
    )
    
    # Initialize framework
    print("Initializing framework...")
    detector = AnomalyInstanceSegmentation()
    print()
    
    # Train
    print("Training encoder-decoder...")
    print()
    print("IMPORTANT: Current settings from config.py:")
    print(f"  - EPOCHS: {config.EPOCHS}")
    print(f"  - CACHE_SIZE: {config.CACHE_SIZE}")
    print(f"  - BATCH_SIZE: {config.BATCH_SIZE}")
    print()
    print("To change these, edit config/config.py")
    print()
    
    history = detector.train(
        image_paths=normal_paths,
        reference_image_path=ref_path
    )
    
    # Plot training history
    plot_training_history(history, save_path=f"{config.OUTPUT_PATH}/training_history.png")
    
    # Save model
    detector.save_model(f"{config.OUTPUT_PATH}/trained_model.keras")
    
    print()
    print("=" * 70)
    print("TRAINING COMPLETE!")
    print("=" * 70)
    print(f"Model saved to: {config.OUTPUT_PATH}/trained_model.keras")
    print(f"Next step: Run 'python detect.py' to test on anomaly images")
    print("=" * 70)


if __name__ == "__main__":
    main()
