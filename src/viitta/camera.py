"""Camera module for capturing video from camera devices."""

import cv2
import numpy as np
from typing import Optional, Tuple


class Camera:
    """
    A class to handle camera operations including capturing frames and video.
    
    Attributes:
        device_id: The camera device ID (default: 0 for primary camera)
        cap: VideoCapture object from OpenCV
    """
    
    def __init__(self, device_id: int = 0) -> None:
        """
        Initialize the camera.
        
        Args:
            device_id: Camera device ID (0 for default camera)
        """
        self.device_id = device_id
        self.cap: Optional[cv2.VideoCapture] = None
        
    def open(self) -> bool:
        """
        Open the camera device.
        
        Returns:
            True if camera opened successfully, False otherwise
        """
        self.cap = cv2.VideoCapture(self.device_id)
        if not self.cap.isOpened():
            return False
        return True
    
    def close(self) -> None:
        """Release the camera device."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
    
    def capture_frame(self) -> Optional[np.ndarray]:
        """
        Capture a single frame from the camera.
        
        Returns:
            The captured frame as a numpy array, or None if capture failed
        """
        if self.cap is None or not self.cap.isOpened():
            return None
            
        ret, frame = self.cap.read()
        if not ret:
            return None
        return frame
    
    def get_frame_size(self) -> Optional[Tuple[int, int]]:
        """
        Get the current frame dimensions.
        
        Returns:
            Tuple of (width, height) or None if camera not opened
        """
        if self.cap is None or not self.cap.isOpened():
            return None
            
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return (width, height)
    
    def set_frame_size(self, width: int, height: int) -> bool:
        """
        Set the frame dimensions.
        
        Args:
            width: Desired frame width
            height: Desired frame height
            
        Returns:
            True if successful, False otherwise
        """
        if self.cap is None or not self.cap.isOpened():
            return False
            
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        return True
    
    def display_live(self, window_name: str = "Camera Feed") -> None:
        """
        Display live camera feed. Press 'q' to quit.
        
        Args:
            window_name: Name of the display window
        """
        if self.cap is None or not self.cap.isOpened():
            print("Camera is not opened")
            return
            
        print("Press 'q' to quit the camera feed")
        
        while True:
            frame = self.capture_frame()
            if frame is None:
                break
                
            cv2.imshow(window_name, frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cv2.destroyAllWindows()
    
    def save_frame(self, filename: str) -> bool:
        """
        Capture and save a single frame to a file.
        
        Args:
            filename: Path to save the image
            
        Returns:
            True if saved successfully, False otherwise
        """
        frame = self.capture_frame()
        if frame is None:
            return False
            
        return cv2.imwrite(filename, frame)
    
    def __enter__(self) -> "Camera":
        """Context manager entry."""
        self.open()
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
