"""Sign language recognition module for mapping hand shapes to letters."""

import numpy as np
from typing import List, Optional, Dict, Tuple
from abc import ABC, abstractmethod
from dataclasses import dataclass
import pickle
from pathlib import Path

from viitta.hand_detection import HandLandmarks


@dataclass
class RecognitionResult:
    """
    Result of sign language recognition.
    
    Attributes:
        letter: Recognized letter or None
        confidence: Confidence score (0-1)
        alternatives: List of (letter, confidence) tuples for top alternatives
    """
    letter: Optional[str]
    confidence: float
    alternatives: List[Tuple[str, float]]


class HandFeatureExtractor:
    """Extract features from hand landmarks for recognition."""
    
    @staticmethod
    def extract_features(hand: HandLandmarks) -> np.ndarray:
        """
        Extract feature vector from hand landmarks.
        
        Features include:
        - Normalized landmark positions (21 points × 3 coordinates = 63)
        - Finger angles (5)
        - Palm orientation (3)
        - Finger distances from palm center (5)
        
        Args:
            hand: Hand landmarks
            
        Returns:
            Feature vector as numpy array
        """
        features = []
        landmarks = np.array(hand.landmarks)
        
        # Normalize landmarks relative to wrist (landmark 0)
        wrist = landmarks[0]
        normalized = landmarks - wrist
        
        # Flatten normalized positions
        features.extend(normalized.flatten())
        
        # Calculate finger tip distances from wrist
        finger_tips = [4, 8, 12, 16, 20]  # Thumb, Index, Middle, Ring, Pinky
        for tip_idx in finger_tips:
            tip = landmarks[tip_idx]
            distance = np.linalg.norm(tip - wrist)
            features.append(distance)
        
        # Calculate finger extension (tip vs base distance from wrist)
        finger_bases = [2, 5, 9, 13, 17]
        for tip_idx, base_idx in zip(finger_tips, finger_bases):
            tip_dist = np.linalg.norm(landmarks[tip_idx] - wrist)
            base_dist = np.linalg.norm(landmarks[base_idx] - wrist)
            extension = tip_dist / (base_dist + 1e-6)
            features.append(extension)
        
        # Calculate angles between fingers
        palm_center = landmarks[[0, 5, 17]].mean(axis=0)
        for i in range(len(finger_tips) - 1):
            v1 = landmarks[finger_tips[i]] - palm_center
            v2 = landmarks[finger_tips[i + 1]] - palm_center
            angle = np.arccos(
                np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
            )
            features.append(angle)
        
        return np.array(features, dtype=np.float32)
    
    @staticmethod
    def is_finger_extended(hand: HandLandmarks, finger_name: str) -> bool:
        """
        Check if a finger is extended.
        
        Args:
            hand: Hand landmarks
            finger_name: One of 'thumb', 'index', 'middle', 'ring', 'pinky'
            
        Returns:
            True if finger is extended, False otherwise
        """
        finger_map = {
            'thumb': (1, 2, 3, 4),
            'index': (5, 6, 7, 8),
            'middle': (9, 10, 11, 12),
            'ring': (13, 14, 15, 16),
            'pinky': (17, 18, 19, 20)
        }
        
        if finger_name not in finger_map:
            raise ValueError(f"Unknown finger: {finger_name}")
        
        indices = finger_map[finger_name]
        landmarks = np.array(hand.landmarks)
        
        # Check if tip is farther from wrist than MCP joint
        wrist = landmarks[0]
        tip = landmarks[indices[-1]]
        mcp = landmarks[indices[0]]
        
        tip_dist = np.linalg.norm(tip - wrist)
        mcp_dist = np.linalg.norm(mcp - wrist)
        
        # Finger is extended if tip is significantly farther than base
        return tip_dist > mcp_dist * 1.2


class SignLanguageRecognizer(ABC):
    """Abstract base class for sign language recognizers."""
    
    @abstractmethod
    def recognize(self, hands: List[HandLandmarks]) -> RecognitionResult:
        """
        Recognize sign language gesture from hand landmarks.
        
        Args:
            hands: List of detected hands (1 or 2 hands)
            
        Returns:
            Recognition result with letter and confidence
        """
        pass
    
    @abstractmethod
    def train(self, samples: List[Tuple[List[HandLandmarks], str]]) -> None:
        """
        Train the recognizer on labeled samples.
        
        Args:
            samples: List of (hands, letter) tuples
        """
        pass
    
    def save(self, filepath: Path) -> None:
        """Save recognizer to file."""
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)
    
    @staticmethod
    def load(filepath: Path) -> 'SignLanguageRecognizer':
        """Load recognizer from file."""
        with open(filepath, 'rb') as f:
            return pickle.load(f)


class RuleBasedRecognizer(SignLanguageRecognizer):
    """
    Simple rule-based recognizer for common ASL letters.
    
    Recognizes basic one-handed letters like A, B, C, O, etc.
    """
    
    def __init__(self) -> None:
        """Initialize rule-based recognizer."""
        self.extractor = HandFeatureExtractor()
    
    def recognize(self, hands: List[HandLandmarks]) -> RecognitionResult:
        """Recognize sign using rules."""
        if len(hands) != 1:
            # Rule-based only works with single hand for now
            return RecognitionResult(None, 0.0, [])
        
        hand = hands[0]
        
        # Check finger states
        fingers_extended = {
            'thumb': self.extractor.is_finger_extended(hand, 'thumb'),
            'index': self.extractor.is_finger_extended(hand, 'index'),
            'middle': self.extractor.is_finger_extended(hand, 'middle'),
            'ring': self.extractor.is_finger_extended(hand, 'ring'),
            'pinky': self.extractor.is_finger_extended(hand, 'pinky')
        }
        
        # Simple rules for specific letters
        letter = None
        confidence = 0.0
        
        # A: Fist with thumb on side
        if not any([fingers_extended['index'], fingers_extended['middle'],
                   fingers_extended['ring'], fingers_extended['pinky']]):
            letter = 'A'
            confidence = 0.7
        
        # B: All fingers extended except thumb
        elif (fingers_extended['index'] and fingers_extended['middle'] and
              fingers_extended['ring'] and fingers_extended['pinky'] and
              not fingers_extended['thumb']):
            letter = 'B'
            confidence = 0.7
        
        # O/C: Thumb and index touching or close
        elif self._is_pinching(hand, 4, 8):
            letter = 'O'
            confidence = 0.6
        
        # Index finger pointing (could be D, G, or pointing)
        elif (fingers_extended['index'] and 
              not fingers_extended['middle'] and
              not fingers_extended['ring'] and
              not fingers_extended['pinky']):
            letter = 'D'
            confidence = 0.5
        
        # Peace sign / V
        elif (fingers_extended['index'] and fingers_extended['middle'] and
              not fingers_extended['ring'] and not fingers_extended['pinky']):
            letter = 'V'
            confidence = 0.7
        
        # Three fingers (W)
        elif (fingers_extended['index'] and fingers_extended['middle'] and
              fingers_extended['ring'] and not fingers_extended['pinky']):
            letter = 'W'
            confidence = 0.6
        
        # All five fingers (likely 5 or B variant)
        elif all(fingers_extended.values()):
            letter = '5'
            confidence = 0.6
        
        alternatives = [(letter, confidence)] if letter else []
        return RecognitionResult(letter, confidence, alternatives)
    
    def _is_pinching(self, hand: HandLandmarks, idx1: int, idx2: int) -> bool:
        """Check if two landmarks are close together."""
        landmarks = np.array(hand.landmarks)
        p1 = landmarks[idx1]
        p2 = landmarks[idx2]
        distance = np.linalg.norm(p1 - p2)
        return distance < 0.05
    
    def train(self, samples: List[Tuple[List[HandLandmarks], str]]) -> None:
        """Rule-based recognizer doesn't require training."""
        pass


class MLSignRecognizer(SignLanguageRecognizer):
    """
    Machine learning based sign language recognizer.
    
    Uses a simple k-NN classifier for demonstration.
    For production, consider using more sophisticated models.
    """
    
    def __init__(self, k: int = 5) -> None:
        """
        Initialize ML recognizer.
        
        Args:
            k: Number of neighbors for k-NN
        """
        self.k = k
        self.extractor = HandFeatureExtractor()
        self.training_features: List[np.ndarray] = []
        self.training_labels: List[str] = []
        self.is_trained = False
    
    def train(self, samples: List[Tuple[List[HandLandmarks], str]]) -> None:
        """
        Train the recognizer on labeled samples.
        
        Args:
            samples: List of (hands, letter) tuples
        """
        self.training_features = []
        self.training_labels = []
        
        for hands, letter in samples:
            if len(hands) == 0:
                continue
            
            # For now, use only first hand
            features = self.extractor.extract_features(hands[0])
            self.training_features.append(features)
            self.training_labels.append(letter)
        
        self.is_trained = len(self.training_features) > 0
    
    def recognize(self, hands: List[HandLandmarks]) -> RecognitionResult:
        """Recognize sign using k-NN."""
        if not self.is_trained or len(hands) == 0:
            return RecognitionResult(None, 0.0, [])
        
        # Extract features from input
        query_features = self.extractor.extract_features(hands[0])
        
        # Calculate distances to all training samples
        distances = []
        for train_features in self.training_features:
            dist = np.linalg.norm(query_features - train_features)
            distances.append(dist)
        
        # Get k nearest neighbors
        k = min(self.k, len(distances))
        nearest_indices = np.argsort(distances)[:k]
        
        # Vote among neighbors
        votes: Dict[str, float] = {}
        for idx in nearest_indices:
            label = self.training_labels[idx]
            # Weight by inverse distance
            weight = 1.0 / (distances[idx] + 1e-6)
            votes[label] = votes.get(label, 0) + weight
        
        # Sort by votes
        sorted_votes = sorted(votes.items(), key=lambda x: x[1], reverse=True)
        
        if not sorted_votes:
            return RecognitionResult(None, 0.0, [])
        
        # Normalize confidence
        total_weight = sum(v for _, v in sorted_votes)
        letter = sorted_votes[0][0]
        confidence = sorted_votes[0][1] / total_weight
        
        # Get top 3 alternatives
        alternatives = [
            (l, v / total_weight) for l, v in sorted_votes[:3]
        ]
        
        return RecognitionResult(letter, confidence, alternatives)


class HybridRecognizer(SignLanguageRecognizer):
    """
    Hybrid recognizer that combines rule-based and ML approaches.
    
    Uses rule-based for high-confidence detections, falls back to ML.
    """
    
    def __init__(self, ml_recognizer: Optional[MLSignRecognizer] = None) -> None:
        """
        Initialize hybrid recognizer.
        
        Args:
            ml_recognizer: Optional ML recognizer instance
        """
        self.rule_based = RuleBasedRecognizer()
        self.ml_recognizer = ml_recognizer or MLSignRecognizer()
        self.confidence_threshold = 0.7
    
    def recognize(self, hands: List[HandLandmarks]) -> RecognitionResult:
        """Recognize using hybrid approach."""
        # Try rule-based first
        rule_result = self.rule_based.recognize(hands)
        
        if rule_result.letter and rule_result.confidence >= self.confidence_threshold:
            return rule_result
        
        # Fall back to ML
        if self.ml_recognizer.is_trained:
            return self.ml_recognizer.recognize(hands)
        
        return rule_result
    
    def train(self, samples: List[Tuple[List[HandLandmarks], str]]) -> None:
        """Train the ML component."""
        self.ml_recognizer.train(samples)
