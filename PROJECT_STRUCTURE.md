# Project Structure

## Overview

This project is organized following Python best practices with clear separation of concerns:

```
baggage_threat_detection/
├── config/                     # Configuration & hyperparameters
├── models/                     # Neural network models
├── utils/                      # Utility functions
├── data/                       # Data loading & preprocessing
├── core/                       # Main framework logic
├── train.py                    # Training script (executable)
├── detect.py                   # Detection script (executable)
├── README.md                   # Full documentation
├── QUICKSTART.md               # 5-minute guide
├── requirements.txt            # Dependencies
└── setup.py                    # Package installer
```

## Module Breakdown

### 📁 config/
**Purpose**: All hyperparameters in one place

- `config.py` - All settings (epochs, cache size, paths, etc.)
- `__init__.py` - Package exports

**Why separate**: Easy to tune without touching code

**Edit this when**: 
- Changing data paths
- Tuning performance (cache size, epochs)
- Adjusting model parameters

---

### 📁 models/
**Purpose**: Neural network architectures

- `encoder_decoder.py` - Main reconstruction network (~7K params)
- `stylization_loss.py` - Custom loss function (Ls = α1·Lf + α2·L2)
- `threat_classifier.py` - Optional classifier (~3.2M params)
- `__init__.py` - Package exports

**Why separate**: Clean model definitions, easy to modify architecture

**Edit this when**:
- Changing network architecture
- Modifying loss function
- Adding new models

---

### 📁 utils/
**Purpose**: Reusable utility functions

- `stylization.py` - GW-FS implementation (Fourier transform)
- `image_utils.py` - Image loading, preprocessing, patching
- `visualization.py` - Plotting and visualization
- `__init__.py` - Package exports

**Why separate**: Reusable across different parts of code

**Edit this when**:
- Adding new preprocessing steps
- Changing visualization style
- Adding utility functions

---

### 📁 data/
**Purpose**: Data loading and generation

- `data_loader.py` - Efficient data loading with generators
- `__init__.py` - Package exports

**Why separate**: Handles I/O separately from model logic

**Edit this when**:
- Changing data loading strategy
- Adding new data sources
- Modifying augmentation

---

### 📁 core/
**Purpose**: Main framework that ties everything together

- `anomaly_detector.py` - Main `AnomalyInstanceSegmentation` class
  - Training logic
  - Detection pipeline
  - Disparity map creation
  - K-means clustering
  - Post-processing
  - Bounding box extraction
- `__init__.py` - Package exports

**Why separate**: Central logic in one place

**Edit this when**:
- Modifying detection algorithm
- Changing training procedure
- Adding new methods

---

### 📄 train.py
**Purpose**: Training script (executable)

**What it does**:
1. Loads image paths
2. Initializes detector
3. Trains encoder-decoder
4. Saves model

**Run**: `python train.py`

---

### 📄 detect.py
**Purpose**: Detection script (executable)

**What it does**:
1. Loads trained model
2. Processes test images
3. Detects anomalies
4. Visualizes results

**Run**: `python detect.py`

---

## How the Modules Interact

```
train.py
  ↓
├─→ config         (load settings)
├─→ data           (get image paths)
└─→ core           (train detector)
      ↓
      ├─→ models   (encoder-decoder + loss)
      ├─→ utils    (GW-FS + preprocessing)
      └─→ data     (patch generator)

detect.py
  ↓
├─→ config         (load settings)
├─→ data           (get test images)
├─→ core           (run detection)
│     ↓
│     ├─→ models   (load trained model)
│     └─→ utils    (GW-FS + preprocessing)
└─→ utils          (visualize results)
```

## Workflow

### Training Workflow
```
1. train.py starts
   ↓
2. Loads config (epochs, cache size, etc.)
   ↓
3. Gets image paths from data/
   ↓
4. Creates AnomalyInstanceSegmentation (core/)
   ↓
5. Initializes EncoderDecoder (models/)
   ↓
6. Trains with GW-FS (utils/) + data generator (data/)
   ↓
7. Saves model
```

### Detection Workflow
```
1. detect.py starts
   ↓
2. Loads config
   ↓
3. Gets test image paths
   ↓
4. Creates detector & loads trained model
   ↓
5. Runs detection pipeline:
   - GW-FS stylization (utils/)
   - Encoder-decoder reconstruction (models/)
   - Disparity map creation (core/)
   - K-means clustering (core/)
   - Post-processing (core/)
   - Bounding boxes (core/)
   ↓
6. Visualizes results (utils/)
```

## Adding New Features

### To add a new preprocessing step:
1. Add function to `utils/image_utils.py`
2. Use in `core/anomaly_detector.py` → `preprocess_image()`

### To change network architecture:
1. Modify `models/encoder_decoder.py`
2. Rebuild in `core/anomaly_detector.py` → `__init__()`

### To add new visualization:
1. Add function to `utils/visualization.py`
2. Call from `detect.py` or use in your own script

### To change training procedure:
1. Modify `core/anomaly_detector.py` → `train()`
2. Optionally update config

## Key Design Principles

1. **Separation of Concerns**: Each module has one clear purpose
2. **Configuration-Driven**: All settings in `config/`, not hardcoded
3. **Reusability**: Utils can be used independently
4. **Modularity**: Easy to swap components (e.g., different models)
5. **Documentation**: Each file has clear docstrings
6. **Best Practices**: Follow PEP 8, type hints, clear naming

## File Dependencies

```
config/
  └─ (no dependencies)

utils/
  └─ depends on: numpy, cv2, matplotlib

models/
  └─ depends on: tensorflow, utils (for loss)

data/
  └─ depends on: utils, cv2, numpy

core/
  └─ depends on: models, utils, data, config

train.py / detect.py
  └─ depends on: everything
```

## Quick Reference

| Want to... | Edit this file |
|-----------|----------------|
| Change data paths | `config/config.py` |
| Increase training epochs | `config/config.py` |
| Modify network architecture | `models/encoder_decoder.py` |
| Change loss function | `models/stylization_loss.py` |
| Add preprocessing | `utils/image_utils.py` |
| Modify detection logic | `core/anomaly_detector.py` |
| Change visualization | `utils/visualization.py` |
| Update training script | `train.py` |
| Update detection script | `detect.py` |
