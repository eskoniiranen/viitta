"""Example script demonstrating hand detection with camera."""

from viitta.camera import Camera
from viitta.hand_detection import HandDetector


def main() -> None:
    """Run hand detection demo."""
    print("Starting hand detection demo...")
    print("Press 'q' to quit")
    
    with Camera() as cam, HandDetector(max_num_hands=2) as detector:
        if not cam.open():
            print("Failed to open camera")
            return
        
        while True:
            frame = cam.capture_frame()
            if frame is None:
                break
            
            # Detect hands
            hands = detector.detect(frame)
            
            # Draw landmarks and annotations
            annotated_frame = detector.draw_landmarks(frame, hands)
            
            # Display information about detected hands
            if len(hands) == 2:
                distance = detector.calculate_distance_between_hands(hands[0], hands[1])
                rel_pos = detector.get_relative_position(hands[0], hands[1])
                
                info_text = f"Distance: {distance:.1f}px | Angle: {rel_pos['angle']:.1f}°"
                import cv2
                cv2.putText(
                    annotated_frame,
                    info_text,
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )
            
            # Check for pinching
            for i, hand in enumerate(hands):
                if detector.is_pinching(hand):
                    import cv2
                    cv2.putText(
                        annotated_frame,
                        f"{hand.label.value} Pinching!",
                        (10, 60 + i * 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2
                    )
            
            # Display
            import cv2
            cv2.imshow("Hand Detection", annotated_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        import cv2
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
