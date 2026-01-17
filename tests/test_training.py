"""Tests for training module."""

import pytest
import numpy as np
from pathlib import Path
import tempfile
import json

from viitta.hand_detection import HandLandmarks, HandLabel
from viitta.sign_recognition import MLSignRecognizer
from viitta.training import (
    TrainingDataset,
    ModelTrainer,
    TrainingMetrics,
    augment_data,
    print_dataset_info
)


@pytest.fixture
def sample_hand():
    """Create a sample hand."""
    landmarks = [(i * 0.05, i * 0.05, 0.0) for i in range(21)]
    return HandLandmarks(
        label=HandLabel.RIGHT,
        landmarks=landmarks,
        bbox=(50, 50, 200, 200),
        center=(125.0, 125.0)
    )


@pytest.fixture
def sample_dataset(sample_hand):
    """Create a sample dataset."""
    dataset = TrainingDataset()
    
    # Add samples for different letters
    for letter in ['A', 'B', 'C']:
        for _ in range(10):
            dataset.add_sample([sample_hand], letter)
    
    return dataset


def test_training_dataset_initialization():
    """Test dataset initialization."""
    dataset = TrainingDataset()
    assert len(dataset) == 0
    assert len(dataset.labels) == 0


def test_add_sample(sample_hand):
    """Test adding samples to dataset."""
    dataset = TrainingDataset()
    dataset.add_sample([sample_hand], 'A')
    
    assert len(dataset) == 1
    assert 'A' in dataset.labels


def test_dataset_split(sample_dataset):
    """Test dataset splitting."""
    train_set, val_set = sample_dataset.split(train_ratio=0.8, random_seed=42)
    
    total = len(sample_dataset)
    assert len(train_set) + len(val_set) == total
    assert len(train_set) > len(val_set)


def test_get_class_distribution(sample_dataset):
    """Test class distribution calculation."""
    distribution = sample_dataset.get_class_distribution()
    
    assert isinstance(distribution, dict)
    assert 'A' in distribution
    assert 'B' in distribution
    assert 'C' in distribution
    assert distribution['A'] == 10


def test_dataset_save_load(sample_dataset):
    """Test saving and loading dataset."""
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = Path(tmpdir) / "test_dataset.json"
        
        # Save
        sample_dataset.save_to_json(filepath)
        assert filepath.exists()
        
        # Load
        new_dataset = TrainingDataset()
        loaded = new_dataset.load_from_json(filepath)
        
        assert loaded == len(sample_dataset)
        assert len(new_dataset) == len(sample_dataset)


def test_model_trainer_initialization():
    """Test trainer initialization."""
    model = MLSignRecognizer()
    trainer = ModelTrainer(model)
    
    assert trainer.model == model
    assert len(trainer.training_history) == 0


def test_model_trainer_train(sample_dataset):
    """Test model training."""
    model = MLSignRecognizer(k=3)
    trainer = ModelTrainer(model)
    
    train_set, val_set = sample_dataset.split(train_ratio=0.8)
    metrics = trainer.train(train_set, val_set)
    
    assert isinstance(metrics, TrainingMetrics)
    assert 0.0 <= metrics.accuracy <= 1.0
    assert len(trainer.training_history) > 0


def test_model_trainer_evaluate(sample_dataset):
    """Test model evaluation."""
    model = MLSignRecognizer(k=3)
    trainer = ModelTrainer(model)
    
    # Train first
    model.train(sample_dataset.samples)
    
    # Evaluate
    metrics = trainer.evaluate(sample_dataset)
    
    assert isinstance(metrics, TrainingMetrics)
    assert metrics.total_samples == len(sample_dataset)
    assert len(metrics.classes) == 3


def test_model_save_load(sample_dataset):
    """Test model saving and loading."""
    model = MLSignRecognizer(k=3)
    trainer = ModelTrainer(model)
    
    # Train
    model.train(sample_dataset.samples)
    
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = Path(tmpdir) / "model.pkl"
        
        # Save
        trainer.save_model(filepath)
        assert filepath.exists()
        
        # Load
        new_trainer = ModelTrainer(MLSignRecognizer())
        new_trainer.load_model(filepath)
        
        assert new_trainer.model.is_trained


def test_augment_data(sample_hand):
    """Test data augmentation."""
    augmented = augment_data([sample_hand], 'A', num_augmentations=3)
    
    assert len(augmented) == 4  # Original + 3 augmentations
    assert all(label == 'A' for _, label in augmented)


def test_training_metrics_structure():
    """Test TrainingMetrics dataclass."""
    metrics = TrainingMetrics(
        accuracy=0.95,
        precision={'A': 0.9, 'B': 0.8},
        recall={'A': 0.85, 'B': 0.9},
        f1_score={'A': 0.87, 'B': 0.85},
        confusion_matrix={'A': {'A': 9, 'B': 1}, 'B': {'A': 1, 'B': 9}},
        total_samples=20,
        classes=['A', 'B']
    )
    
    assert metrics.accuracy == 0.95
    assert 'A' in metrics.precision
    assert metrics.total_samples == 20


def test_training_metrics_to_dict():
    """Test converting metrics to dictionary."""
    metrics = TrainingMetrics(
        accuracy=0.95,
        precision={'A': 0.9},
        recall={'A': 0.85},
        f1_score={'A': 0.87},
        confusion_matrix={'A': {'A': 9}},
        total_samples=10,
        classes=['A']
    )
    
    metrics_dict = metrics.to_dict()
    assert isinstance(metrics_dict, dict)
    assert metrics_dict['accuracy'] == 0.95
