# Baggage Threat Detection Framework

Unsupervised Anomaly Instance Segmentation for Baggage Threat Recognition

## 📚 Reference

Based on the paper:
> Hassan et al., "Unsupervised Anomaly Instance Segmentation for Baggage Threat Recognition"  
> Journal of Ambient Intelligence and Humanized Computing, 2021

## 🎯 Overview

This framework implements a complete pipeline for detecting threats in X-ray baggage scans without requiring labeled anomaly data. It uses:

1. **Gaussian-Weighted Fourier Stylization (GW-FS)** - Removes scanner variations
2. **Encoder-Decoder Network** - Learns to reconstruct normal baggage
3. **Disparity Maps** - Identifies reconstruction errors (anomalies)
4. **K-means Clustering** - Segments anomalous regions
5. **Post-processing** - Cleans masks and extracts bounding boxes

## 📁 Project Structure

```
baggage_threat_detection/
├── config/              # Configuration files
│   ├── config.py       # All hyperparameters
│   └── __init__.py
├── models/             # Neural network models
│   ├── encoder_decoder.py      # Main reconstruction network
│   ├── stylization_loss.py     # Custom loss function
│   ├── threat_classifier.py    # Optional classifier
│   └── __init__.py
├── utils/              # Utility functions
│   ├── stylization.py          # GW-FS implementation
│   ├── image_utils.py          # Image preprocessing
│   ├── visualization.py        # Result plotting
│   └── __init__.py
├── data/               # Data loading
│   ├── data_loader.py          # Efficient data loading
│   └── __init__.py
├── core/               # Main framework
│   ├── anomaly_detector.py     # Main detection class
│   └── __init__.py
├── train.py            # Training script
├── detect.py           # Detection script
└── README.md           # This file
```

## 🚀 Quick Start

### 1. Setup

```bash
# Install dependencies
pip install tensorflow numpy opencv-python scikit-learn matplotlib scipy
```

### 2. Prepare Data

Organize your data like this:

```
data/
├── normal/             # Normal baggage scans (for training)
│   ├── img001.png
│   ├── img002.png
│   └── ...
└── abnormal/           # Scans with threats (for testing)
    ├── threat001.png
    ├── threat002.png
    └── ...
```

### 3. Configure Settings

Edit `config/config.py`:

```python
# Data paths
NORMAL_FOLDER = "./data/normal"
ABNORMAL_FOLDER = "./data/abnormal"

# Training settings
EPOCHS = 50              # Start with 50, paper uses 200
CACHE_SIZE = 50000       # Increase for better results (uses ~10GB RAM)
BATCH_SIZE = 32

# For testing, use smaller values:
# EPOCHS = 10
# CACHE_SIZE = 5000
```

### 4. Train

```bash
python train.py
```

This will:
- Load normal baggage images
- Train the encoder-decoder network
- Save the trained model to `./outputs/trained_model.keras`

### 5. Detect Threats

```bash
python detect.py
```

This will:
- Load the trained model
- Process test images
- Generate visualizations with bounding boxes

## 📊 Performance Tuning

### Training Data Scale (CRITICAL!)

The paper used **840,241 images** with **millions of patches**. Your performance depends heavily on training data:

| Cache Size | RAM Usage | Expected Performance | Recommendation |
|------------|-----------|---------------------|----------------|
| 100,000 | ~20GB | Excellent | 16GB+ RAM |
| 50,000 | ~10GB | Good | 8-16GB RAM |
| 20,000 | ~4GB | Moderate | 4-8GB RAM |
| 5,000 | ~1GB | Poor | Testing only |

**To improve results:**
1. Increase `CACHE_SIZE` in `config/config.py`
2. Increase `EPOCHS` (paper uses 200)
3. Use more training images

### Memory vs Speed Modes

**Fast Mode (default):**
```python
USE_CACHE = True
CACHE_SIZE = 50000
```
- Caches patches in RAM
- Training: ~2-3 min/epoch
- Requires: ~10GB RAM

**Slow Mode:**
```python
USE_CACHE = False
```
- Loads from disk every time
- Training: ~50 min/epoch
- Requires: ~0.2MB RAM

### Checking Training Quality

After training, check the final loss:

```
Final loss: 0.XXXXXX
```

- **< 0.01**: Good! Model should work well
- **0.01 - 0.1**: Moderate. Consider more training data/epochs
- **> 0.1**: Poor. Increase `CACHE_SIZE` and `EPOCHS`

## 🔧 Advanced Usage

### Using as a Library

```python
from baggage_threat_detection import AnomalyInstanceSegmentation
from baggage_threat_detection.data import get_image_paths
from baggage_threat_detection.utils import visualize_results

# Initialize
detector = AnomalyInstanceSegmentation()

# Load data
normal_paths, test_path, ref_path = get_image_paths(
    normal_folder="./data/normal",
    abnormal_folder="./data/abnormal"
)

# Train
detector.train(
    image_paths=normal_paths,
    reference_image_path=ref_path,
    epochs=50,
    cache_size=50000
)

# Detect
import cv2
test_img = cv2.imread(test_path)
ref_img = cv2.imread(ref_path)

disparity_map, bboxes, mask = detector.detect_anomalies(test_img, ref_img)

# Results
print(f"Detected {len(bboxes)} threats")
for x, y, w, h in bboxes:
    print(f"  Threat at: ({x}, {y}), size: {w}x{h}")
```

### Custom Configuration

```python
from baggage_threat_detection import AnomalyInstanceSegmentation

# Custom settings (overrides config.py)
detector = AnomalyInstanceSegmentation(
    input_shape=(256, 256, 3),  # Larger patches
    patch_size=256,
    sigma=3.0,                   # Different GW-FS parameter
    num_clusters=6               # More clusters
)
```

### Save/Load Models

```python
# After training
detector.save_model("./my_model.keras")

# Later...
detector.load_model("./my_model.keras")
```

## 📈 Expected Results

From the paper (mAP scores on real datasets):
- **SIXray**: 0.7941
- **GDXray**: 0.8591
- **OPIXray**: 0.7483
- **COMPASS-XP**: 0.5439

Your results will depend on:
1. Training data quantity (more is better!)
2. Training epochs
3. Cache size (affects diversity of learned patterns)
4. Dataset similarity to paper's datasets

## ⚠️ Troubleshooting

### Memory Errors

```
Unable to allocate X MB...
```

**Solution**: Reduce `CACHE_SIZE` in `config/config.py`

### Poor Detection Performance

```
Detected 0 threats (or too many false positives)
```

**Solutions**:
1. Check final training loss (should be < 0.01)
2. Increase `CACHE_SIZE` (more training data)
3. Increase `EPOCHS` (more training time)
4. Verify your data is organized correctly

### Slow Training

```
50+ minutes per epoch
```

**Solutions**:
1. Set `USE_CACHE = True` in config
2. Increase `CACHE_SIZE` to cache more patches
3. Use a machine with more RAM

## 📝 Citation

If you use this code, please cite the original paper:

```bibtex
@article{hassan2021unsupervised,
  title={Unsupervised Anomaly Instance Segmentation for Baggage Threat Recognition},
  author={Hassan, Taimur and Akcay, Samet and Bennamoun, Mohammed and Khan, Salman and Werghi, Naoufel},
  journal={Journal of Ambient Intelligence and Humanized Computing},
  year={2021}
}
```

## 📄 License

This implementation is for research and educational purposes.

## 🤝 Contributing

To modify the code:
1. Edit configuration: `config/config.py`
2. Modify models: `models/`
3. Add utilities: `utils/`
4. Update core logic: `core/anomaly_detector.py`

Each module is self-contained and documented.
