"""Tests for sign language recognition module."""

import numpy as np
import pytest
from unittest.mock import Mock

from viitta.hand_detection import HandLandmarks, HandLabel
from viitta.sign_recognition import (
    HandFeatureExtractor,
    RuleBasedRecognizer,
    MLSignRecognizer,
    HybridRecognizer,
    RecognitionResult
)


@pytest.fixture
def sample_hand():
    """Create sample hand with extended index finger."""
    landmarks = []
    for i in range(21):
        # Simple pattern - index finger (5-8) extended
        if 5 <= i <= 8:
            landmarks.append((0.5, 0.3 + i * 0.05, 0.0))
        else:
            landmarks.append((0.5, 0.5 + i * 0.01, 0.0))
    
    return HandLandmarks(
        label=HandLabel.RIGHT,
        landmarks=landmarks,
        bbox=(100, 100, 300, 300),
        center=(200.0, 200.0)
    )


@pytest.fixture
def closed_fist_hand():
    """Create sample hand in closed fist position."""
    landmarks = []
    for i in range(21):
        # All fingers close to palm
        landmarks.append((0.5 + i * 0.01, 0.5 + i * 0.01, 0.0))
    
    return HandLandmarks(
        label=HandLabel.RIGHT,
        landmarks=landmarks,
        bbox=(100, 100, 300, 300),
        center=(200.0, 200.0)
    )


def test_feature_extraction(sample_hand):
    """Test feature extraction from hand landmarks."""
    extractor = HandFeatureExtractor()
    features = extractor.extract_features(sample_hand)
    
    assert isinstance(features, np.ndarray)
    assert len(features) > 0
    assert features.dtype == np.float32


def test_is_finger_extended(sample_hand):
    """Test finger extension detection."""
    extractor = HandFeatureExtractor()
    
    # This should work with our sample hand structure
    result = extractor.is_finger_extended(sample_hand, 'index')
    assert isinstance(result, bool)


def test_is_finger_extended_invalid_finger(sample_hand):
    """Test invalid finger name raises error."""
    extractor = HandFeatureExtractor()
    
    with pytest.raises(ValueError):
        extractor.is_finger_extended(sample_hand, 'invalid')


def test_rule_based_recognizer_single_hand(sample_hand):
    """Test rule-based recognition with single hand."""
    recognizer = RuleBasedRecognizer()
    result = recognizer.recognize([sample_hand])
    
    assert isinstance(result, RecognitionResult)
    assert isinstance(result.confidence, float)
    assert 0.0 <= result.confidence <= 1.0


def test_rule_based_recognizer_no_hands():
    """Test rule-based recognition with no hands."""
    recognizer = RuleBasedRecognizer()
    result = recognizer.recognize([])
    
    assert result.letter is None
    assert result.confidence == 0.0


def test_rule_based_recognizer_multiple_hands(sample_hand):
    """Test rule-based recognition with multiple hands."""
    recognizer = RuleBasedRecognizer()
    result = recognizer.recognize([sample_hand, sample_hand])
    
    # Should return None for multiple hands
    assert result.letter is None


def test_ml_recognizer_initialization():
    """Test ML recognizer initialization."""
    recognizer = MLSignRecognizer(k=5)
    
    assert recognizer.k == 5
    assert not recognizer.is_trained
    assert len(recognizer.training_features) == 0


def test_ml_recognizer_training(sample_hand):
    """Test ML recognizer training."""
    recognizer = MLSignRecognizer()
    
    samples = [
        ([sample_hand], 'A'),
        ([sample_hand], 'A'),
        ([sample_hand], 'B'),
    ]
    
    recognizer.train(samples)
    
    assert recognizer.is_trained
    assert len(recognizer.training_features) == 3
    assert len(recognizer.training_labels) == 3


def test_ml_recognizer_recognition_untrained(sample_hand):
    """Test ML recognition without training."""
    recognizer = MLSignRecognizer()
    result = recognizer.recognize([sample_hand])
    
    assert result.letter is None


def test_ml_recognizer_recognition_trained(sample_hand):
    """Test ML recognition after training."""
    recognizer = MLSignRecognizer(k=3)
    
    # Train with some samples
    samples = [
        ([sample_hand], 'A'),
        ([sample_hand], 'A'),
        ([sample_hand], 'B'),
    ]
    recognizer.train(samples)
    
    # Test recognition
    result = recognizer.recognize([sample_hand])
    
    assert result.letter is not None
    assert isinstance(result.confidence, float)
    assert len(result.alternatives) > 0


def test_hybrid_recognizer_initialization():
    """Test hybrid recognizer initialization."""
    recognizer = HybridRecognizer()
    
    assert recognizer.rule_based is not None
    assert recognizer.ml_recognizer is not None
    assert recognizer.confidence_threshold == 0.7


def test_hybrid_recognizer_with_high_confidence(closed_fist_hand):
    """Test hybrid recognizer with high-confidence rule match."""
    recognizer = HybridRecognizer()
    result = recognizer.recognize([closed_fist_hand])
    
    # Should use rule-based result
    assert isinstance(result, RecognitionResult)


def test_recognition_result_structure():
    """Test RecognitionResult dataclass."""
    result = RecognitionResult(
        letter='A',
        confidence=0.95,
        alternatives=[('A', 0.95), ('B', 0.05)]
    )
    
    assert result.letter == 'A'
    assert result.confidence == 0.95
    assert len(result.alternatives) == 2
