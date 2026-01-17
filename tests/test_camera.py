"""Tests for the camera module."""

from unittest.mock import Mock, patch

import numpy as np

from viitta.camera import Camera, list_available_cameras


def test_camera_initialization() -> None:
    """Test camera can be initialized."""
    camera = Camera(device_id=0)
    assert camera.device_id == 0
    assert camera.cap is None


@patch("cv2.VideoCapture")
def test_camera_open(mock_video_capture: Mock) -> None:
    """Test opening camera."""
    mock_cap = Mock()
    mock_cap.isOpened.return_value = True
    mock_video_capture.return_value = mock_cap
    
    camera = Camera()
    result = camera.open()
    
    assert result is True
    mock_video_capture.assert_called_once_with(0)


@patch("cv2.VideoCapture")
def test_camera_context_manager(mock_video_capture: Mock) -> None:
    """Test camera as context manager."""
    mock_cap = Mock()
    mock_cap.isOpened.return_value = True
    mock_video_capture.return_value = mock_cap
    
    with Camera() as camera:
        assert camera.cap is not None
    
    mock_cap.release.assert_called_once()


@patch("cv2.VideoCapture")
def test_capture_frame(mock_video_capture: Mock) -> None:
    """Test capturing a frame."""
    mock_cap = Mock()
    mock_cap.isOpened.return_value = True
    test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    mock_cap.read.return_value = (True, test_frame)
    mock_video_capture.return_value = mock_cap
    
    camera = Camera()
    camera.open()
    frame = camera.capture_frame()
    
    assert frame is not None
    assert isinstance(frame, np.ndarray)
    camera.close()


@patch("cv2.VideoCapture")
def test_list_available_cameras(mock_video_capture: Mock) -> None:
    """Test listing available cameras."""
    mock_cap = Mock()
    mock_cap.isOpened.side_effect = [True, False, True, False, False]
    mock_video_capture.return_value = mock_cap
    
    cameras = list_available_cameras(max_cameras=5)
    
    assert cameras == [0, 2]
