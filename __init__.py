"""
Baggage Threat Detection Framework

Unsupervised Anomaly Instance Segmentation for Baggage Threat Recognition
Based on the paper by Hassan et al. (2021)

Usage:
    from baggage_threat_detection import AnomalyInstanceSegmentation
    from baggage_threat_detection.data import get_image_paths
    
    # Initialize
    detector = AnomalyInstanceSegmentation()
    
    # Load data
    normal_paths, test_path, ref_path = get_image_paths()
    
    # Train
    detector.train(normal_paths, ref_path)
    
    # Detect
    results = detector.detect_anomalies(test_img, ref_img)
"""

__version__ = '1.0.0'
__author__ = 'Based on Hassan et al. (2021)'

from .core import AnomalyInstanceSegmentation
from .models import EncoderDecoder, StylizationLoss, ThreatClassifier
from .utils import GaussianWeightedFourierStylization, visualize_results
from .data import get_image_paths, image_patch_generator
from . import config

__all__ = [
    'AnomalyInstanceSegmentation',
    'EncoderDecoder',
    'StylizationLoss',
    'ThreatClassifier',
    'GaussianWeightedFourierStylization',
    'visualize_results',
    'get_image_paths',
    'image_patch_generator',
    'config'
]
