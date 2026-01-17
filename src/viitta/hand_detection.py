"""Hand detection module using MediaPipe for tracking hand shapes and positions."""

import cv2
import numpy as np
from typing import Optional, List, Tuple, Dict
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
import urllib.request

# Import MediaPipe
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import mediapipe as mp


def _download_hand_landmarker_model() -> Path:
    """Download the hand landmarker model if not already present."""
    model_dir = Path.home() / ".viitta" / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    
    model_path = model_dir / "hand_landmarker.task"
    
    if not model_path.exists():
        print("Downloading hand landmarker model (first time only)...")
        url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
        urllib.request.urlretrieve(url, model_path)
        print(f"Model downloaded to {model_path}")
    
    return model_path


class HandLabel(Enum):
    """Hand label enumeration."""
    LEFT = "Left"
    RIGHT = "Right"


@dataclass
class HandLandmarks:
    """
    Container for hand landmark data.
    
    Attributes:
        label: Left or Right hand
        landmarks: List of 21 (x, y, z) coordinates for hand keypoints
        bbox: Bounding box as (x_min, y_min, x_max, y_max)
        center: Center point of the hand (x, y)
    """
    label: HandLabel
    landmarks: List[Tuple[float, float, float]]
    bbox: Tuple[int, int, int, int]
    center: Tuple[float, float]


class HandDetector:
    """
    Hand detector using MediaPipe for real-time hand tracking.
    
    MediaPipe detects 21 landmarks per hand:
    0: Wrist
    1-4: Thumb (CMC, MCP, IP, Tip)
    5-8: Index finger (MCP, PIP, DIP, Tip)
    9-12: Middle finger (MCP, PIP, DIP, Tip)
    13-16: Ring finger (MCP, PIP, DIP, Tip)
    17-20: Pinky (MCP, PIP, DIP, Tip)
    """
    
    def __init__(
        self,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5
    ) -> None:
        """
        Initialize the hand detector.
        
        Args:
            max_num_hands: Maximum number of hands to detect
            min_detection_confidence: Minimum confidence for hand detection
            min_tracking_confidence: Minimum confidence for hand tracking
        """
        self.max_num_hands = max_num_hands
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        
        # Download model if needed
        model_path = _download_hand_landmarker_model()
        
        # Use MediaPipe tasks API (0.10+)
        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(model_path)),
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            running_mode=vision.RunningMode.IMAGE
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        
    def detect(self, frame: np.ndarray) -> List[HandLandmarks]:
        """
        Detect hands in a frame.
        
        Args:
            frame: Input frame (BGR format)
            
        Returns:
            List of HandLandmarks for each detected hand
        """
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Convert to MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Detect hands
        detection_result = self.detector.detect(mp_image)
        
        detected_hands = []
        
        if detection_result.hand_landmarks and detection_result.handedness:
            h, w, _ = frame.shape
            
            for hand_landmarks, handedness in zip(
                detection_result.hand_landmarks,
                detection_result.handedness
            ):
                # Extract label (Left/Right)
                label = HandLabel(handedness[0].category_name)
                
                # Extract landmarks as (x, y, z) tuples
                landmarks = []
                x_coords = []
                y_coords = []
                
                for lm in hand_landmarks:
                    x, y, z = lm.x, lm.y, lm.z
                    landmarks.append((x, y, z))
                    x_coords.append(int(x * w))
                    y_coords.append(int(y * h))
                
                # Calculate bounding box
                x_min, x_max = min(x_coords), max(x_coords)
                y_min, y_max = min(y_coords), max(y_coords)
                bbox = (x_min, y_min, x_max, y_max)
                
                # Calculate center
                center = (sum(x_coords) / len(x_coords), sum(y_coords) / len(y_coords))
                
                detected_hands.append(HandLandmarks(
                    label=label,
                    landmarks=landmarks,
                    bbox=bbox,
                    center=center
                ))
        
        return detected_hands
    
    def draw_landmarks(
        self, 
        frame: np.ndarray, 
        hands: List[HandLandmarks],
        draw_bbox: bool = True,
        draw_center: bool = True
    ) -> np.ndarray:
        """
        Draw hand landmarks on the frame.
        
        Args:
            frame: Input frame
            hands: List of detected hands
            draw_bbox: Whether to draw bounding boxes
            draw_center: Whether to draw hand centers
            
        Returns:
            Frame with drawn landmarks
        """
        annotated_frame = frame.copy()
        
        # Define hand connections (21 landmarks)
        HAND_CONNECTIONS = [
            (0, 1), (1, 2), (2, 3), (3, 4),  # Thumb
            (0, 5), (5, 6), (6, 7), (7, 8),  # Index
            (5, 9), (9, 10), (10, 11), (11, 12),  # Middle
            (9, 13), (13, 14), (14, 15), (15, 16),  # Ring
            (13, 17), (17, 18), (18, 19), (19, 20),  # Pinky
            (0, 17)  # Palm
        ]
        
        h, w, _ = frame.shape
        for hand in hands:
            # Draw connections
            for connection in HAND_CONNECTIONS:
                start_idx, end_idx = connection
                start_lm = hand.landmarks[start_idx]
                end_lm = hand.landmarks[end_idx]
                
                start_point = (int(start_lm[0] * w), int(start_lm[1] * h))
                end_point = (int(end_lm[0] * w), int(end_lm[1] * h))
                
                cv2.line(annotated_frame, start_point, end_point, (0, 255, 0), 2)
            
            # Draw landmarks
            for lm in hand.landmarks:
                point = (int(lm[0] * w), int(lm[1] * h))
                cv2.circle(annotated_frame, point, 5, (0, 0, 255), -1)
        
        # Draw additional annotations
        for hand in hands:
            if draw_bbox:
                x_min, y_min, x_max, y_max = hand.bbox
                cv2.rectangle(
                    annotated_frame,
                    (x_min, y_min),
                    (x_max, y_max),
                    (0, 255, 0),
                    2
                )
                # Draw label
                label_text = hand.label.value
                cv2.putText(
                    annotated_frame,
                    label_text,
                    (x_min, y_min - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2
                )
            
            if draw_center:
                cx, cy = int(hand.center[0]), int(hand.center[1])
                cv2.circle(annotated_frame, (cx, cy), 5, (255, 0, 0), -1)
        
        return annotated_frame
    
    def get_hand_contour(self, frame: np.ndarray, hand: HandLandmarks) -> np.ndarray:
        """
        Get the contour of a hand by connecting outer landmarks.
        
        Args:
            frame: Input frame
            hand: Hand landmarks
            
        Returns:
            Contour points as numpy array
        """
        h, w, _ = frame.shape
        
        # Outer landmarks that form the hand contour
        outer_indices = [0, 1, 2, 3, 4, 5, 9, 13, 17, 20, 19, 18, 17, 0]
        
        contour_points = []
        for idx in outer_indices:
            x, y, _ = hand.landmarks[idx]
            contour_points.append([int(x * w), int(y * h)])
        
        return np.array(contour_points, dtype=np.int32)
    
    def calculate_distance_between_hands(
        self, 
        hand1: HandLandmarks, 
        hand2: HandLandmarks
    ) -> float:
        """
        Calculate Euclidean distance between two hand centers.
        
        Args:
            hand1: First hand
            hand2: Second hand
            
        Returns:
            Distance between hand centers
        """
        x1, y1 = hand1.center
        x2, y2 = hand2.center
        return float(np.sqrt((x2 - x1)**2 + (y2 - y1)**2))
    
    def get_relative_position(
        self, 
        hand1: HandLandmarks, 
        hand2: HandLandmarks
    ) -> Dict[str, float]:
        """
        Get relative position of hand2 with respect to hand1.
        
        Args:
            hand1: Reference hand
            hand2: Target hand
            
        Returns:
            Dictionary with 'dx', 'dy', 'distance', and 'angle' (in degrees)
        """
        x1, y1 = hand1.center
        x2, y2 = hand2.center
        
        dx = x2 - x1
        dy = y2 - y1
        distance = float(np.sqrt(dx**2 + dy**2))
        angle = float(np.degrees(np.arctan2(dy, dx)))
        
        return {
            'dx': dx,
            'dy': dy,
            'distance': distance,
            'angle': angle
        }
    
    def get_finger_distance(
        self, 
        hand: HandLandmarks, 
        finger1_tip_idx: int, 
        finger2_tip_idx: int
    ) -> float:
        """
        Calculate distance between two finger tips.
        
        Common tip indices:
        4: Thumb, 8: Index, 12: Middle, 16: Ring, 20: Pinky
        
        Args:
            hand: Hand landmarks
            finger1_tip_idx: Index of first finger tip
            finger2_tip_idx: Index of second finger tip
            
        Returns:
            Distance between finger tips (normalized 0-1)
        """
        x1, y1, _ = hand.landmarks[finger1_tip_idx]
        x2, y2, _ = hand.landmarks[finger2_tip_idx]
        return float(np.sqrt((x2 - x1)**2 + (y2 - y1)**2))
    
    def is_pinching(self, hand: HandLandmarks, threshold: float = 0.05) -> bool:
        """
        Detect if thumb and index finger are pinching.
        
        Args:
            hand: Hand landmarks
            threshold: Distance threshold for pinch detection
            
        Returns:
            True if pinching, False otherwise
        """
        thumb_tip = hand.landmarks[4]
        index_tip = hand.landmarks[8]
        distance = np.sqrt(
            (thumb_tip[0] - index_tip[0])**2 + 
            (thumb_tip[1] - index_tip[1])**2
        )
        return distance < threshold
    
    def close(self) -> None:
        """Release MediaPipe resources."""
        if hasattr(self, 'detector'):
            self.detector.close()
    
    def __enter__(self) -> "HandDetector":
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb) -> None:  # type: ignore
        """Context manager exit."""
        self.close()


def list_available_cameras(max_cameras: int = 10) -> list[int]:
    """
    List available camera devices.
    
    Args:
        max_cameras: Maximum number of cameras to check
        
    Returns:
        List of available camera device IDs
    """
    available = []
    for i in range(max_cameras):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            available.append(i)
            cap.release()
    return available
