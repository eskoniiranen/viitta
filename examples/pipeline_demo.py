"""End-to-end demonstration script showing full pipeline integration."""

import cv2
import argparse
from pathlib import Path

from viitta.camera import Camera
from viitta.hand_detection import HandDetector
from viitta.sign_recognition import HybridRecognizer, MLSignRecognizer
from viitta.training import ModelTrainer


def demonstrate_pipeline(use_trained_model: bool = False, model_path: str = None) -> None:
    """
    Demonstrate the complete pipeline from camera to recognition.
    
    Args:
        use_trained_model: Whether to use a trained model
        model_path: Path to trained model file
    """
    print("=" * 70)
    print("END-TO-END PIPELINE DEMONSTRATION")
    print("=" * 70)
    print("\nThis demo shows the complete integration:")
    print("  1. Camera captures video frames")
    print("  2. HandDetector finds hands in frames")
    print("  3. SignRecognizer identifies letters")
    print("\nPress 'q' to quit")
    print("=" * 70)
    
    # Initialize recognizer
    if use_trained_model and model_path:
        print(f"\nLoading trained model from: {model_path}")
        trainer = ModelTrainer(MLSignRecognizer())
        try:
            trainer.load_model(Path(model_path))
            recognizer = trainer.model
            print("Model loaded successfully!")
        except Exception as e:
            print(f"Failed to load model: {e}")
            print("Falling back to hybrid recognizer")
            recognizer = HybridRecognizer()
    else:
        print("\nUsing default hybrid recognizer (rule-based + ML)")
        recognizer = HybridRecognizer()
    
    # Pipeline components with context managers
    try:
        with Camera() as camera, HandDetector(max_num_hands=2) as detector:
            # Step 1: Initialize camera
            print("\n[Step 1] Opening camera...")
            if not camera.open():
                print("ERROR: Failed to open camera")
                return
            print("✓ Camera opened successfully")
            
            # Display camera info
            frame_size = camera.get_frame_size()
            if frame_size:
                print(f"  Frame size: {frame_size[0]}x{frame_size[1]}")
            
            print("\n[Pipeline Running] Processing video stream...")
            print("-" * 70)
            
            frame_count = 0
            detection_count = 0
            recognition_count = 0
            
            while True:
                # Step 2: Capture frame from camera
                frame = camera.capture_frame()
                if frame is None:
                    print("ERROR: Failed to capture frame")
                    break
                
                frame_count += 1
                
                # Step 3: Detect hands in frame
                hands = detector.detect(frame)
                
                if hands:
                    detection_count += 1
                
                # Step 4: Draw hand landmarks on frame
                annotated_frame = detector.draw_landmarks(
                    frame, 
                    hands,
                    draw_bbox=True,
                    draw_center=True
                )
                
                # Step 5: Recognize sign language letter
                if hands:
                    result = recognizer.recognize(hands)
                    
                    if result.letter:
                        recognition_count += 1
                        
                        # Display recognition result
                        text = f"Letter: {result.letter}"
                        confidence_text = f"Confidence: {result.confidence:.2f}"
                        
                        # Color based on confidence
                        if result.confidence > 0.7:
                            color = (0, 255, 0)  # Green - high confidence
                        elif result.confidence > 0.4:
                            color = (0, 255, 255)  # Yellow - medium confidence
                        else:
                            color = (0, 165, 255)  # Orange - low confidence
                        
                        cv2.putText(
                            annotated_frame,
                            text,
                            (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.2,
                            color,
                            3
                        )
                        cv2.putText(
                            annotated_frame,
                            confidence_text,
                            (10, 80),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            color,
                            2
                        )
                        
                        # Display alternatives
                        if len(result.alternatives) > 1:
                            alt_text = "Alternatives: " + ", ".join(
                                f"{letter}({conf:.2f})"
                                for letter, conf in result.alternatives[1:3]
                            )
                            cv2.putText(
                                annotated_frame,
                                alt_text,
                                (10, 110),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.5,
                                (200, 200, 200),
                                1
                            )
                
                # Display pipeline status
                status_text = f"Hands: {len(hands)}"
                cv2.putText(
                    annotated_frame,
                    status_text,
                    (10, annotated_frame.shape[0] - 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )
                
                # Display statistics
                stats_text = f"Frames: {frame_count} | Detections: {detection_count} | Recognized: {recognition_count}"
                cv2.putText(
                    annotated_frame,
                    stats_text,
                    (10, annotated_frame.shape[0] - 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1
                )
                
                # Instructions
                cv2.putText(
                    annotated_frame,
                    "Press 'q' to quit",
                    (10, annotated_frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1
                )
                
                # Display frame
                cv2.imshow("Complete Pipeline Demo", annotated_frame)
                
                # Check for quit
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            cv2.destroyAllWindows()
            
            # Print summary
            print("\n" + "=" * 70)
            print("PIPELINE SUMMARY")
            print("=" * 70)
            print(f"Total frames processed: {frame_count}")
            print(f"Frames with hands detected: {detection_count} ({detection_count/frame_count*100:.1f}%)")
            print(f"Successful recognitions: {recognition_count}")
            if detection_count > 0:
                print(f"Recognition rate: {recognition_count/detection_count*100:.1f}%")
            print("=" * 70)
            
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
    finally:
        cv2.destroyAllWindows()
        print("\nPipeline terminated cleanly")


def verify_module_integration() -> bool:
    """
    Verify that all modules can work together without running camera.
    
    Returns:
        True if all integration checks pass
    """
    print("=" * 70)
    print("MODULE INTEGRATION VERIFICATION")
    print("=" * 70)
    
    try:
        # Test 1: Import all modules
        print("\n[Test 1] Importing all modules...")
        from viitta.camera import Camera
        from viitta.hand_detection import HandDetector, HandLandmarks, HandLabel
        from viitta.sign_recognition import HybridRecognizer
        from viitta.training import TrainingDataset, ModelTrainer
        print("✓ All modules imported successfully")
        
        # Test 2: Create instances
        print("\n[Test 2] Creating component instances...")
        camera = Camera()
        detector = HandDetector(max_num_hands=2)
        recognizer = HybridRecognizer()
        dataset = TrainingDataset()
        print("✓ All components instantiated successfully")
        
        # Test 3: Test data types
        print("\n[Test 3] Verifying data type compatibility...")
        import numpy as np
        
        # Create mock frame (camera output)
        mock_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        print("  ✓ Camera frame type: np.ndarray with shape (H, W, 3)")
        
        # Create mock hand landmarks (detector output)
        mock_landmarks = [(i * 0.05, i * 0.05, 0.0) for i in range(21)]
        mock_hand = HandLandmarks(
            label=HandLabel.RIGHT,
            landmarks=mock_landmarks,
            bbox=(50, 50, 200, 200),
            center=(125.0, 125.0)
        )
        print("  ✓ Hand landmarks type: HandLandmarks dataclass")
        
        # Test recognizer can accept hand landmarks
        result = recognizer.recognize([mock_hand])
        print("  ✓ Recognizer accepts hand landmarks")
        print(f"    Result type: {type(result).__name__}")
        
        # Test 4: Test dataset compatibility
        print("\n[Test 4] Testing training integration...")
        dataset.add_sample([mock_hand], 'A')
        print(f"  ✓ Dataset can store hand landmarks")
        print(f"    Dataset size: {len(dataset)}")
        
        # Clean up
        detector.close()
        
        print("\n" + "=" * 70)
        print("✓ ALL INTEGRATION TESTS PASSED")
        print("=" * 70)
        return True
        
    except Exception as e:
        print(f"\n✗ INTEGRATION TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def main() -> None:
    """Run the demonstration."""
    parser = argparse.ArgumentParser(
        description="End-to-end pipeline demonstration"
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify module integration without running camera"
    )
    parser.add_argument(
        "--model",
        type=str,
        help="Path to trained model file"
    )
    
    args = parser.parse_args()
    
    if args.verify_only:
        success = verify_module_integration()
        exit(0 if success else 1)
    else:
        demonstrate_pipeline(
            use_trained_model=args.model is not None,
            model_path=args.model
        )


if __name__ == "__main__":
    main()
