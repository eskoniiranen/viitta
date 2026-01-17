"""Example script demonstrating sign language recognition."""

import cv2
from viitta.camera import Camera
from viitta.hand_detection import HandDetector
from viitta.sign_recognition import HybridRecognizer


def main() -> None:
    """Run sign language recognition demo."""
    print("Sign Language Recognition Demo")
    print("=" * 50)
    print("This demo recognizes basic ASL letters:")
    print("- A: Closed fist")
    print("- B: Open hand, fingers together")
    print("- D: Index finger pointing")
    print("- V: Peace sign (index + middle)")
    print("- W: Three fingers (index + middle + ring)")
    print("- O: Thumb and index touching")
    print("=" * 50)
    print("Press 'q' to quit")
    print()
    
    with Camera() as cam, HandDetector(max_num_hands=1) as detector:
        if not cam.open():
            print("Failed to open camera")
            return
        
        recognizer = HybridRecognizer()
        
        # Variables for stabilizing recognition
        last_letter = None
        letter_count = 0
        stability_threshold = 5  # Frames needed for stable recognition
        
        while True:
            frame = cam.capture_frame()
            if frame is None:
                break
            
            # Detect hands
            hands = detector.detect(frame)
            
            # Draw landmarks
            annotated_frame = detector.draw_landmarks(frame, hands)
            
            # Recognize sign
            if hands:
                result = recognizer.recognize(hands)
                
                # Stabilize recognition (require multiple consecutive frames)
                if result.letter:
                    if result.letter == last_letter:
                        letter_count += 1
                    else:
                        last_letter = result.letter
                        letter_count = 1
                    
                    # Display current detection
                    text = f"Detecting: {result.letter} ({result.confidence:.2f})"
                    cv2.putText(
                        annotated_frame,
                        text,
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 0),
                        2
                    )
                    
                    # Display stable recognition
                    if letter_count >= stability_threshold:
                        cv2.putText(
                            annotated_frame,
                            f"RECOGNIZED: {result.letter}",
                            (10, 70),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.2,
                            (0, 255, 0),
                            3
                        )
                    
                    # Display alternatives
                    if result.alternatives:
                        alt_text = "Alternatives: " + ", ".join(
                            f"{letter}({conf:.2f})" 
                            for letter, conf in result.alternatives[:3]
                        )
                        cv2.putText(
                            annotated_frame,
                            alt_text,
                            (10, annotated_frame.shape[0] - 20),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (200, 200, 200),
                            1
                        )
                else:
                    last_letter = None
                    letter_count = 0
            else:
                last_letter = None
                letter_count = 0
                cv2.putText(
                    annotated_frame,
                    "No hand detected",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )
            
            # Display instructions
            cv2.putText(
                annotated_frame,
                "Press 'q' to quit",
                (10, annotated_frame.shape[0] - 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )
            
            # Show frame
            cv2.imshow("Sign Language Recognition", annotated_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
