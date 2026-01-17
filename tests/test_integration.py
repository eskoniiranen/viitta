"""Integration tests to verify all modules work together."""

import pytest
import numpy as np
from unittest.mock import Mock, patch, MagicMock

from viitta.camera import Camera
from viitta.hand_detection import HandDetector, HandLandmarks, HandLabel
from viitta.sign_recognition import RuleBasedRecognizer, MLSignRecognizer, HybridRecognizer
from viitta.training import TrainingDataset, ModelTrainer


@pytest.fixture
def mock_camera_frame():
    """Create a mock camera frame."""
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


class TestCameraToHandDetection:
    """Test integration between Camera and HandDetector."""
    
    @patch('cv2.VideoCapture')
    def test_camera_frame_to_hand_detector(self, mock_video_capture, mock_camera_frame):
        """Test that camera frames can be processed by hand detector."""
        # Setup mock camera
        mock_cap = Mock()
        mock_cap.isOpened.return_value = True
        mock_cap.read.return_value = (True, mock_camera_frame)
        mock_video_capture.return_value = mock_cap
        
        # Create camera and detector
        camera = Camera(device_id=0)
        detector = HandDetector(max_num_hands=2)
        
        # Open camera
        assert camera.open()
        
        # Capture frame
        frame = camera.capture_frame()
        assert frame is not None
        assert isinstance(frame, np.ndarray)
        
        # Verify frame can be processed by detector
        # The detect method expects BGR format numpy array
        hands = detector.detect(frame)
        assert isinstance(hands, list)
        
        # Clean up
        camera.close()
        detector.close()
    
    @patch('cv2.VideoCapture')
    def test_camera_frame_shape_compatibility(self, mock_video_capture):
        """Test that camera frame dimensions are compatible with hand detector."""
        # Create a realistic frame
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        mock_cap = Mock()
        mock_cap.isOpened.return_value = True
        mock_cap.read.return_value = (True, frame)
        mock_video_capture.return_value = mock_cap
        
        camera = Camera()
        camera.open()
        
        captured_frame = camera.capture_frame()
        
        # Verify frame properties expected by HandDetector
        assert captured_frame.ndim == 3  # Height x Width x Channels
        assert captured_frame.shape[2] == 3  # BGR format
        assert captured_frame.dtype == np.uint8
        
        camera.close()


class TestHandDetectionToRecognition:
    """Test integration between HandDetector and SignRecognizer."""
    
    def test_hand_landmarks_to_rule_based_recognizer(self, sample_hand_landmarks):
        """Test that hand landmarks can be used by rule-based recognizer."""
        recognizer = RuleBasedRecognizer()
        
        # Test with single hand
        hands = [sample_hand_landmarks]
        result = recognizer.recognize(hands)
        
        assert result is not None
        assert hasattr(result, 'letter')
        assert hasattr(result, 'confidence')
        assert hasattr(result, 'alternatives')
        assert isinstance(result.confidence, float)
        assert 0.0 <= result.confidence <= 1.0
    
    def test_hand_landmarks_to_ml_recognizer(self, sample_hand_landmarks):
        """Test that hand landmarks can be used by ML recognizer."""
        recognizer = MLSignRecognizer(k=3)
        
        # Train with sample data
        training_samples = [
            ([sample_hand_landmarks], 'A'),
            ([sample_hand_landmarks], 'B'),
            ([sample_hand_landmarks], 'A'),
        ]
        recognizer.train(training_samples)
        
        # Test recognition
        hands = [sample_hand_landmarks]
        result = recognizer.recognize(hands)
        
        assert result is not None
        assert result.letter is not None
        assert isinstance(result.confidence, float)
        assert len(result.alternatives) > 0
    
    def test_hand_landmarks_to_hybrid_recognizer(self, sample_hand_landmarks):
        """Test that hand landmarks can be used by hybrid recognizer."""
        recognizer = HybridRecognizer()
        
        hands = [sample_hand_landmarks]
        result = recognizer.recognize(hands)
        
        assert result is not None
        assert isinstance(result.confidence, float)
    
    def test_multiple_hands_recognition(self, sample_hand_landmarks):
        """Test recognition with multiple hands."""
        recognizer = RuleBasedRecognizer()
        
        # Create two hands
        hand1 = sample_hand_landmarks
        hand2 = HandLandmarks(
            label=HandLabel.LEFT,
            landmarks=[(i * 0.04, i * 0.04, 0.0) for i in range(21)],
            bbox=(300, 50, 450, 200),
            center=(375.0, 125.0)
        )
        
        hands = [hand1, hand2]
        result = recognizer.recognize(hands)
        
        # Should handle multiple hands gracefully
        assert result is not None
    
    def test_empty_hands_recognition(self):
        """Test recognition with no hands detected."""
        recognizer = RuleBasedRecognizer()
        
        result = recognizer.recognize([])
        
        assert result is not None
        assert result.letter is None
        assert result.confidence == 0.0


class TestEndToEndPipeline:
    """Test complete pipeline from camera to recognition."""
    
    @patch('cv2.VideoCapture')
    def test_full_pipeline_mock(self, mock_video_capture, mock_camera_frame):
        """Test complete pipeline with mocked camera."""
        # Setup mock camera
        mock_cap = Mock()
        mock_cap.isOpened.return_value = True
        mock_cap.read.return_value = (True, mock_camera_frame)
        mock_video_capture.return_value = mock_cap
        
        # Create full pipeline
        camera = Camera()
        detector = HandDetector(max_num_hands=1)
        recognizer = RuleBasedRecognizer()
        
        # Execute pipeline
        camera.open()
        frame = camera.capture_frame()
        hands = detector.detect(frame)
        result = recognizer.recognize(hands)
        
        # Verify each stage
        assert frame is not None
        assert isinstance(hands, list)
        assert result is not None
        
        # Clean up
        camera.close()
        detector.close()
    
    def test_pipeline_with_context_managers(self, sample_hand_landmarks):
        """Test pipeline using context managers."""
        # This tests that context managers work correctly
        with HandDetector() as detector:
            hands = [sample_hand_landmarks]
            recognizer = RuleBasedRecognizer()
            result = recognizer.recognize(hands)
            
            assert result is not None


class TestTrainingIntegration:
    """Test integration with training module."""
    
    def test_training_dataset_with_hand_landmarks(self, sample_hand_landmarks):
        """Test that training dataset works with hand landmarks."""
        dataset = TrainingDataset()
        
        # Add samples
        dataset.add_sample([sample_hand_landmarks], 'A')
        dataset.add_sample([sample_hand_landmarks], 'B')
        
        assert len(dataset) == 2
        assert 'A' in dataset.labels
        assert 'B' in dataset.labels
        
        # Verify data can be retrieved
        hands, label = dataset[0]
        assert isinstance(hands, list)
        assert len(hands) > 0
        assert isinstance(hands[0], HandLandmarks)
    
    def test_training_with_detected_hands(self, sample_hand_landmarks):
        """Test training a model with hand landmarks."""
        # Create training data
        dataset = TrainingDataset()
        for _ in range(5):
            dataset.add_sample([sample_hand_landmarks], 'A')
            dataset.add_sample([sample_hand_landmarks], 'B')
        
        # Train model
        model = MLSignRecognizer(k=3)
        trainer = ModelTrainer(model)
        
        train_set, val_set = dataset.split(train_ratio=0.8)
        metrics = trainer.train(train_set, val_set)
        
        assert metrics is not None
        assert metrics.total_samples == len(val_set)
        
        # Verify trained model can recognize
        result = model.recognize([sample_hand_landmarks])
        assert result.letter is not None


class TestDataFlow:
    """Test data type consistency across modules."""
    
    def test_frame_type_consistency(self, mock_camera_frame):
        """Test that frame type is consistent across modules."""
        # Camera produces np.ndarray
        assert isinstance(mock_camera_frame, np.ndarray)
        assert mock_camera_frame.dtype == np.uint8
        
        # HandDetector expects np.ndarray
        detector = HandDetector()
        hands = detector.detect(mock_camera_frame)
        assert isinstance(hands, list)
        detector.close()
    
    def test_hand_landmarks_type_consistency(self, sample_hand_landmarks):
        """Test that hand landmarks type is consistent."""
        # HandDetector produces List[HandLandmarks]
        assert isinstance(sample_hand_landmarks, HandLandmarks)
        assert isinstance(sample_hand_landmarks.landmarks, list)
        assert all(isinstance(lm, tuple) and len(lm) == 3 
                  for lm in sample_hand_landmarks.landmarks)
        
        # Recognizer expects List[HandLandmarks]
        recognizer = RuleBasedRecognizer()
        result = recognizer.recognize([sample_hand_landmarks])
        assert result is not None
    
    def test_recognition_result_type_consistency(self, sample_hand_landmarks):
        """Test that recognition result type is consistent."""
        recognizer = RuleBasedRecognizer()
        result = recognizer.recognize([sample_hand_landmarks])
        
        assert hasattr(result, 'letter')
        assert hasattr(result, 'confidence')
        assert hasattr(result, 'alternatives')
        assert result.letter is None or isinstance(result.letter, str)
        assert isinstance(result.confidence, float)
        assert isinstance(result.alternatives, list)


def test_module_imports():
    """Test that all modules can be imported together."""
    try:
        from viitta.camera import Camera
        from viitta.hand_detection import HandDetector, HandLandmarks
        from viitta.sign_recognition import HybridRecognizer
        from viitta.training import TrainingDataset, ModelTrainer
        
        # Verify classes are accessible
        assert Camera is not None
        assert HandDetector is not None
        assert HandLandmarks is not None
        assert HybridRecognizer is not None
        assert TrainingDataset is not None
        assert ModelTrainer is not None
    except ImportError as e:
        pytest.fail(f"Module import failed: {e}")
