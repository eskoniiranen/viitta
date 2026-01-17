# Viitta

A Python project for sign language recognition using computer vision and machine learning.

## Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         VIITTA PIPELINE                         │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  1. Camera Module (camera.py)                                   │
│     └─> capture_frame() → np.ndarray (BGR image)                │
│                              ↓                                  │
│  2. Hand Detection (hand_detection.py)                          │
│     └─> detect(frame) → List[HandLandmarks]                     │
│                              ↓                                  │
│  3. Sign Recognition (sign_recognition.py)                      │
│     └─> recognize(hands) → RecognitionResult                    │
│                              ↓                                  │
│  4. Training & Evaluation (training.py)                         │
│     └─> train/evaluate models with collected data               │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

**Data Flow Verification:** ✅ All modules verified compatible

## Installation

```bash
# Create a virtual environment
python -m venv .venv

# Activate the virtual environment
# On macOS/Linux:
source .venv/bin/activate
# On Windows:
# .venv\Scripts\activate

# Install the package in editable mode with dev dependencies
pip install -e ".[dev]"
```

## Development

### Running Tests

```bash
pytest
```

### Code Quality

```bash
# Linting
ruff check .

# Type checking
mypy src/
```

## Features

### Camera Module

- Capture video from camera devices
- Live display and frame capture
- Context manager support

### Hand Detection

- Real-time hand tracking using MediaPipe
- 21 landmarks per hand (wrist, fingers, joints)
- Multi-hand detection (left/right labeling)
- Hand position and distance calculations
- Pinch detection

### Sign Language Recognition

- Rule-based recognition for basic ASL letters
- ML-based recognition (k-NN classifier)
- Hybrid approach combining both methods
- Feature extraction from hand landmarks
- Training data collection tools

### Training & Model Management

- Complete training pipeline with train/validation splits
- Performance metrics (accuracy, precision, recall, F1-score)
- Cross-validation support
- Data augmentation
- Model persistence (save/load)
- Dataset management and visualization
- Interactive training tool

## Example Usage

### Basic Recognition

```python
from viitta.camera import Camera
from viitta.hand_detection import HandDetector
from viitta.sign_recognition import HybridRecognizer

# Real-time sign language recognition
with Camera() as cam, HandDetector() as detector:
    cam.open()
    recognizer = HybridRecognizer()

    frame = cam.capture_frame()
    hands = detector.detect(frame)
    result = recognizer.recognize(hands)

    if result.letter:
        print(f"Detected: {result.letter} (confidence: {result.confidence})")
```

### Training a Model

```python
from pathlib import Path
from viitta.training import TrainingDataset, ModelTrainer, print_dataset_info
from viitta.sign_recognition import MLSignRecognizer

# Load training data
dataset = TrainingDataset()
dataset.load_from_json(Path("training_data/data.json"))
print_dataset_info(dataset)

# Split into train and validation
train_set, val_set = dataset.split(train_ratio=0.8, shuffle=True)

# Train model
model = MLSignRecognizer(k=5)
trainer = ModelTrainer(model)
metrics = trainer.train(train_set, val_set)

# Save trained model
trainer.save_model(Path("models/my_model.pkl"))

# Load and use
trainer.load_model(Path("models/my_model.pkl"))
result = trainer.model.recognize(hands)
```

### Command-Line Training

```bash
# Interactive training (collect data + train + test)
python examples/interactive_training.py

# Train from existing data
python examples/train_model.py training_data/data.json \
    --output models/model.pkl \
    --k-neighbors 5 \
    --train-split 0.8 \
    --augment

# Cross-validation
python examples/train_model.py training_data/data.json \
    --cross-validate \
    --k-folds 5
```

## Project Structure

```
viitta/
├── src/viitta/
│   ├── __init__.py
│   ├── camera.py              # Camera capture
│   ├── hand_detection.py      # MediaPipe hand tracking
│   ├── sign_recognition.py    # Sign language recognition
│   └── training.py            # Training pipeline & model management
├── examples/
│   ├── hand_detection_demo.py
│   ├── sign_recognition_demo.py
│   ├── collect_training_data.py
│   ├── train_model.py         # CLI training script
│   └── interactive_training.py # Interactive training tool
├── tests/
├── models/                     # Trained models (created on first use)
├── training_data/              # Training datasets (created on first use)
├── pyproject.toml
├── README.md
└── .gitignore
```
