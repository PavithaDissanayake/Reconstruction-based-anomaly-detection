#!/usr/bin/env python3
"""
Detection script for Baggage Threat Detection.

This script loads a trained model and detects threats in test images.
"""

import sys
sys.path.append('.')

import cv2
from baggage_threat_detection import AnomalyInstanceSegmentation
from baggage_threat_detection.data import get_image_paths
from baggage_threat_detection.utils import load_and_preprocess_image, visualize_results
from baggage_threat_detection.config import config


def main():
    print("=" * 70)
    print("Baggage Threat Detection - Testing")
    print("=" * 70)
    print()
    
    # Load image paths
    normal_paths, test_path, ref_path = get_image_paths(
        normal_folder=config.NORMAL_FOLDER,
        abnormal_folder=config.ABNORMAL_FOLDER
    )
    
    # Initialize framework
    print("Initializing framework...")
    detector = AnomalyInstanceSegmentation()
    print()
    
    # Try to load trained model
    try:
        detector.load_model(f"{config.OUTPUT_PATH}/trained_model.keras")
        print()
    except:
        print("⚠️  No trained model found. Please run 'python train.py' first!")
        print()
        return
    
    # Load test image
    print("Loading test image...")
    test_img = load_and_preprocess_image(test_path)
    ref_img = load_and_preprocess_image(ref_path)
    print()
    
    # Detect anomalies
    print("Detecting anomalies...")
    disparity_map, bboxes, mask = detector.detect_anomalies(
        test_image=test_img,
        reference_image=ref_img
    )
    
    print(f"✓ Detected {len(bboxes)} anomalous regions")
    for i, (x, y, w, h) in enumerate(bboxes):
        print(f"  Region {i+1}: x={x}, y={y}, w={w}, h={h}")
    print()
    
    # Visualize results
    print("Visualizing results...")
    stylized = detector.preprocess_image(test_img, ref_img)
    import numpy as np
    reconstructed = detector.encoder_decoder.predict(
        np.expand_dims(stylized, axis=0), 
        verbose=0
    )[0]
    
    visualize_results(
        original_image=test_img,
        stylized_image=stylized,
        reconstructed_image=reconstructed,
        disparity_map=disparity_map,
        mask=mask,
        bboxes=bboxes,
        save_path=f"{config.OUTPUT_PATH}/detection_results.png",
        dpi=config.VISUALIZATION_DPI
    )
    
    print()
    print("=" * 70)
    print("DETECTION COMPLETE!")
    print("=" * 70)
    print(f"Results saved to: {config.OUTPUT_PATH}/detection_results.png")
    print("=" * 70)


if __name__ == "__main__":
    main()
