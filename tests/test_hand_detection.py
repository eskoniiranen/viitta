"""Tests for the hand detection module."""

from unittest.mock import Mock, patch, MagicMock
import numpy as np
import pytest

from viitta.hand_detection import HandDetector, HandLabel, HandLandmarks


@pytest.fixture
def mock_hands():
    """Create mock MediaPipe hands."""
    with patch("mediapipe.solutions.hands") as mock:
        mock_instance = MagicMock()
        mock.Hands.return_value = mock_instance
        yield mock_instance


@pytest.fixture
def sample_frame():
    """Create a sample frame."""
    return np.zeros((480, 640, 3), dtype=np.uint8)


@pytest.fixture
def sample_hand_landmarks():
    """Create sample hand landmarks."""
    landmarks = [(i * 0.05, i * 0.05, 0.0) for i in range(21)]
    return HandLandmarks(
        label=HandLabel.RIGHT,
        landmarks=landmarks,
        bbox=(50, 50, 200, 200),
        center=(125.0, 125.0)
    )


def test_hand_detector_initialization(mock_hands):
    """Test hand detector initialization."""
    detector = HandDetector(max_num_hands=2)
    assert detector.max_num_hands == 2


def test_hand_detector_context_manager(mock_hands):
    """Test hand detector as context manager."""
    with HandDetector() as detector:
        assert detector is not None
    mock_hands.close.assert_called_once()


def test_calculate_distance_between_hands():
    """Test distance calculation between two hands."""
    hand1 = HandLandmarks(
        label=HandLabel.LEFT,
        landmarks=[],
        bbox=(0, 0, 100, 100),
        center=(50.0, 50.0)
    )
    hand2 = HandLandmarks(
        label=HandLabel.RIGHT,
        landmarks=[],
        bbox=(100, 100, 200, 200),
        center=(150.0, 150.0)
    )
    
    detector = HandDetector()
    distance = detector.calculate_distance_between_hands(hand1, hand2)
    
    expected = np.sqrt((150 - 50)**2 + (150 - 50)**2)
    assert abs(distance - expected) < 0.01


def test_get_relative_position():
    """Test relative position calculation."""
    hand1 = HandLandmarks(
        label=HandLabel.LEFT,
        landmarks=[],
        bbox=(0, 0, 100, 100),
        center=(50.0, 50.0)
    )
    hand2 = HandLandmarks(
        label=HandLabel.RIGHT,
        landmarks=[],
        bbox=(100, 0, 200, 100),
        center=(150.0, 50.0)
    )
    
    detector = HandDetector()
    rel_pos = detector.get_relative_position(hand1, hand2)
    
    assert rel_pos['dx'] == 100.0
    assert rel_pos['dy'] == 0.0
    assert rel_pos['angle'] == 0.0


def test_get_finger_distance(sample_hand_landmarks):
    """Test finger distance calculation."""
    detector = HandDetector()
    distance = detector.get_finger_distance(sample_hand_landmarks, 4, 8)
    
    assert isinstance(distance, float)
    assert distance >= 0


def test_is_pinching():
    """Test pinch detection."""
    # Create hand with close thumb and index finger
    landmarks = [(i * 0.05, i * 0.05, 0.0) for i in range(21)]
    landmarks[4] = (0.5, 0.5, 0.0)  # Thumb tip
    landmarks[8] = (0.51, 0.51, 0.0)  # Index tip (very close)
    
    hand = HandLandmarks(
        label=HandLabel.RIGHT,
        landmarks=landmarks,
        bbox=(50, 50, 200, 200),
        center=(125.0, 125.0)
    )
    
    detector = HandDetector()
    assert detector.is_pinching(hand, threshold=0.05)


def test_hand_label_enum():
    """Test HandLabel enum."""
    assert HandLabel.LEFT.value == "Left"
    assert HandLabel.RIGHT.value == "Right"
