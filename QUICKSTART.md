# Quick Start Guide

## 5-Minute Setup

### Step 1: Install
```bash
cd baggage_threat_detection
pip install -r requirements.txt
```

### Step 2: Prepare Your Data

```
data/
├── normal/          # Put normal X-ray scans here
└── abnormal/        # Put scans with threats here
```

### Step 3: Configure

Edit `config/config.py`:

```python
# Set your data paths
NORMAL_FOLDER = "./data/normal"      # or "E:/your/path/normal"
ABNORMAL_FOLDER = "./data/abnormal"  # or "E:/your/path/abnormal"

# For quick testing (uses ~1GB RAM):
EPOCHS = 10
CACHE_SIZE = 5000

# For good results (uses ~10GB RAM):
EPOCHS = 50
CACHE_SIZE = 50000

# For best results (uses ~20GB RAM):
EPOCHS = 200
CACHE_SIZE = 100000
```

### Step 4: Train

```bash
python train.py
```

Wait for training to complete. You'll see:
```
✓ Cached 50000 patches in RAM
  Memory usage: ~10000.0 MB

Starting training...
Epoch 1/50
...
Final loss: 0.008234
✓ Good! Loss is low. Model should perform well.
```

### Step 5: Detect

```bash
python detect.py
```

Results will be saved to `./outputs/detection_results.png`

## Common Issues

### "Memory Error"
- **Solution**: Reduce `CACHE_SIZE` in `config/config.py`
- Try: `CACHE_SIZE = 5000` (uses ~1GB)

### "Poor detection performance"
- **Solution**: Increase training data
- Try: `CACHE_SIZE = 50000` and `EPOCHS = 50`
- Check final loss should be < 0.01

### "Training too slow"
- **Solution**: Make sure `USE_CACHE = True` in config
- Slow mode (USE_CACHE=False) takes 50+ min/epoch
- Fast mode (USE_CACHE=True) takes 2-3 min/epoch

## Using as a Library

```python
from baggage_threat_detection import AnomalyInstanceSegmentation
from baggage_threat_detection.data import get_image_paths

# Load paths
normal_paths, test_path, ref_path = get_image_paths(
    normal_folder="./data/normal",
    abnormal_folder="./data/abnormal"
)

# Train
detector = AnomalyInstanceSegmentation()
detector.train(normal_paths, ref_path, epochs=50, cache_size=50000)

# Detect
import cv2
test_img = cv2.cvtColor(cv2.imread(test_path), cv2.COLOR_BGR2RGB)
ref_img = cv2.cvtColor(cv2.imread(ref_path), cv2.COLOR_BGR2RGB)

disparity, bboxes, mask = detector.detect_anomalies(test_img, ref_img)
print(f"Found {len(bboxes)} threats")
```

## Next Steps

See `README.md` for:
- Detailed documentation
- Performance tuning
- Advanced usage
- Troubleshooting
