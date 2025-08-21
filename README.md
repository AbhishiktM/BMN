# BMN: Boundary-Matching Network for Temporal Action Proposal Generation

This repository contains a complete implementation of BMN (Boundary-Matching Network) for temporal action detection, based on the paper "BMN: Boundary-Matching Network for Temporal Action Proposal Generation" (ICCV 2019).

## 🚀 Features

- **Complete BMN Implementation**: Full implementation of the Boundary-Matching mechanism
- **Flexible Dataset Support**: Easy integration with THUMOS14, ActivityNet, EPIC-Kitchens, and custom datasets
- **Comprehensive Training Pipeline**: End-to-end training with proper logging and checkpointing
- **Advanced Post-processing**: Proposal generation with NMS and confidence fusion
- **Rich Visualization Tools**: Training curves, confidence maps, and result analysis
- **Production Ready**: Modular design with proper error handling and documentation

## 📋 Table of Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [Dataset Preparation](#dataset-preparation)
- [Training](#training)
- [Evaluation](#evaluation)
- [Inference](#inference)
- [Visualization](#visualization)
- [Project Structure](#project-structure)

## 🛠️ Installation

### Prerequisites
- Python 3.7+
- PyTorch 1.8+
- CUDA (recommended for GPU acceleration)

### Install Dependencies
```bash
git clone https://github.com/your-username/bmn_project.git
cd bmn_project
pip install -r requirements.txt
```

## 🚀 Quick Start

### 1. Demo Mode
Get familiar with BMN architecture and capabilities:
```bash
python main.py demo --dataset thumos14
```

### 2. Training
Train BMN on THUMOS14 dataset:
```bash
python main.py train --dataset thumos14 --epochs 50 --batch_size 16
```

### 3. Evaluation
Evaluate trained model:
```bash
python main.py eval --dataset thumos14 --model_path experiments/bmn_thumos14_20231201_120000/best_model.pth
```

### 4. Inference
Run inference on a single video:
```bash
python main.py inference --model_path path/to/model.pth --video_path path/to/video.mp4
```

## 📊 Dataset Preparation

### THUMOS14
```bash
# Download THUMOS14 dataset
# Extract I3D features (or use pre-extracted features)
# Organize as:
data/thumos14/
├── features/
│   ├── video_001.npy
│   └── ...
├── annotations/
│   ├── train.json
│   ├── val.json
│   └── test.json
└── video_info.json
```

### Custom Dataset
Create your dataset following this structure:
```python
# annotations/train.json
{
  "video_001": {
    "duration": 120.5,
    "annotations": [
      {
        "segment": [10.2, 25.8],
        "label": "action_class_1"
      }
    ]
  }
}
```

## 🎯 Training

### Basic Training
```bash
python scripts/train_bmn.py --config configs/thumos14.py
```

### Advanced Training Options
```bash
python main.py train \
    --dataset thumos14 \
    --epochs 50 \
    --batch_size 16 \
    --lr 1e-4 \
    --resume experiments/checkpoint.pth \
    --gpu 0
```

### Monitor Training
```bash
tensorboard --logdir experiments/logs
```

## 📈 Evaluation

### Standard Evaluation
```bash
python scripts/evaluate_bmn.py --model_path path/to/model.pth --split val
```

### Comprehensive Analysis
```bash
python main.py eval \
    --model_path path/to/model.pth \
    --dataset thumos14 \
    --split test \
    --verbose
```

## 🔍 Inference

### Single Video Inference
```python
from models.bmn.bmn_model import BMN
from scripts.inference_bmn import BMNInference

# Load model
config = get_config('thumos14')
inference_engine = BMNInference('path/to/model.pth', config)

# Run inference
results = inference_engine.predict_video('path/to/video.mp4')
print(f"Detected {len(results['proposals'])} action proposals")
```

## 📊 Visualization

### Training Progress
```python
from utils.visualization import BMNVisualizer

visualizer = BMNVisualizer(config)
visualizer.plot_training_curves(train_losses, val_mAPs)
```

### Confidence Maps
```python
visualizer.plot_confidence_map(bm_confidence_map, video_name="sample")
```

### Results Analysis
```python
visualizer.create_evaluation_report(results, predictions, save_dir="analysis/")
```

## 📁 Project Structure

```
bmn_project/
├── configs/                 # Configuration files
│   ├── bmn_config.py       # Base configuration
│   ├── thumos14.py         # THUMOS14 specific config
│   └── activitynet.py      # ActivityNet specific config
├── data/                   # Dataset handling
│   └── dataset.py          # Generic dataset loader
├── models/                 # Model implementations
│   └── bmn/
│       ├── bmn_model.py    # Main BMN model
│       ├── boundary_matching.py  # BM layer
│       └── bmn_loss.py     # Loss functions
├── scripts/                # Training and evaluation scripts
│   ├── train_bmn.py        # Training script
│   ├── evaluate_bmn.py     # Evaluation script
│   └── inference_bmn.py    # Inference script
├── utils/                  # Utilities
│   ├── post_processing.py  # Proposal generation and NMS
│   ├── evaluation.py       # Evaluation metrics
│   └── visualization.py    # Visualization tools
├── main.py                 # Main entry point
└── requirements.txt        # Dependencies
```