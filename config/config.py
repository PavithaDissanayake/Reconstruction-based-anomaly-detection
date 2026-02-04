"""
Configuration file for Baggage Threat Detection Framework.
All hyperparameters and settings in one place.
"""

# ============================================================================
# MODEL ARCHITECTURE
# ============================================================================
INPUT_SHAPE = (128, 128, 3)
PATCH_SIZE = 128
SIGMA = 5.0  # For Gaussian-Weighted Fourier Stylization
NUM_CLUSTERS = 4  # For K-means anomaly detection

# ============================================================================
# TRAINING CONFIGURATION
# ============================================================================
EPOCHS = 200  # Paper uses 200 (start with 10-50 for testing)
BATCH_SIZE = 32
LEARNING_RATE = 0.001

# Cache size is CRITICAL for performance!
# Paper trained on 840K+ images = millions of patches
# Recommendations:
#   - 100,000 patches = ~20GB RAM (best results)
#   - 50,000 patches = ~10GB RAM (good results)  
#   - 20,000 patches = ~4GB RAM (moderate results)
#   - 5,000 patches = ~1GB RAM (poor results)
CACHE_SIZE = 50000  

USE_CACHE = True  # Set False for minimal RAM usage (but VERY slow)

# ============================================================================
# LOSS FUNCTION WEIGHTS
# ============================================================================
ALPHA1 = 0.7  # Weight for feature reconstruction loss
ALPHA2 = 0.3  # Weight for L2 loss

# ============================================================================
# GAUSSIAN NOISE AUGMENTATION
# ============================================================================
NOISE_MEAN = 0.0
NOISE_STD = 0.01

# ============================================================================
# POST-PROCESSING
# ============================================================================
MIN_ANOMALY_AREA = 100  # Minimum area for valid anomalies (pixels)
MORPHOLOGY_KERNEL_SIZE = (5, 5)

# ============================================================================
# VGG-16 FEATURE EXTRACTION
# ============================================================================
VGG_LAYER = 'block3_conv3'  # Layer for feature extraction

# ============================================================================
# DATA PATHS (MODIFY THESE FOR YOUR SETUP)
# ============================================================================
NORMAL_FOLDER = "./data/normal"
ABNORMAL_FOLDER = "./data/abnormal"
REFERENCE_IMAGE_PATH = None  # Set to specific path or None for first normal image

# ============================================================================
# TRAINING DATA LIMITS
# ============================================================================
MAX_IMAGES = None  # Set to limit number of images, None for all

# ============================================================================
# VISUALIZATION
# ============================================================================
VISUALIZATION_DPI = 150
OUTPUT_PATH = "./outputs"

# ============================================================================
# PERFORMANCE THRESHOLDS
# ============================================================================
GOOD_LOSS_THRESHOLD = 0.01
MODERATE_LOSS_THRESHOLD = 0.1
