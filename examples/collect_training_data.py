"""Utility script for collecting training data for sign language recognition."""

import cv2
import json
from pathlib import Path
from typing import List, Dict
from viitta.camera import Camera
from viitta.hand_detection import HandDetector, HandLandmarks
from viitta.sign_recognition import MLSignRecognizer


class DataCollector:
    """Collect training data for sign language recognition."""
    
    def __init__(self, output_dir: str = "training_data") -> None:
        """
        Initialize data collector.
        
        Args:
            output_dir: Directory to save collected data
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.samples: List[Dict] = []
    
    def collect(self, letter: str, num_samples: int = 20) -> None:
        """
        Collect samples for a specific letter.
        
        Args:
            letter: The letter to collect samples for
            num_samples: Number of samples to collect
        """
        print(f"\nCollecting {num_samples} samples for letter '{letter}'")
        print("Position your hand in the sign for this letter")
        print("Press SPACE to capture a sample")
        print("Press 'q' to finish early")
        print()
        
        collected = 0
        
        with Camera() as cam, HandDetector(max_num_hands=1) as detector:
            if not cam.open():
                print("Failed to open camera")
                return
            
            while collected < num_samples:
                frame = cam.capture_frame()
                if frame is None:
                    break
                
                hands = detector.detect(frame)
                annotated_frame = detector.draw_landmarks(frame, hands)
                
                # Display progress
                cv2.putText(
                    annotated_frame,
                    f"Letter: {letter} | Collected: {collected}/{num_samples}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )
                cv2.putText(
                    annotated_frame,
                    "SPACE: Capture | Q: Done",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )
                
                cv2.imshow("Data Collection", annotated_frame)
                
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord(' ') and hands:
                    # Capture sample
                    sample = {
                        'letter': letter,
                        'landmarks': [
                            {'x': lm[0], 'y': lm[1], 'z': lm[2]}
                            for lm in hands[0].landmarks
                        ],
                        'label': hands[0].label.value
                    }
                    self.samples.append(sample)
                    collected += 1
                    print(f"Captured sample {collected}/{num_samples}")
                
                elif key == ord('q'):
                    break
            
            cv2.destroyAllWindows()
    
    def save(self, filename: str = "training_data.json") -> None:
        """Save collected samples to file."""
        filepath = self.output_dir / filename
        with open(filepath, 'w') as f:
            json.dump(self.samples, f, indent=2)
        print(f"\nSaved {len(self.samples)} samples to {filepath}")
    
    def load(self, filename: str = "training_data.json") -> List[Dict]:
        """Load samples from file."""
        filepath = self.output_dir / filename
        with open(filepath, 'r') as f:
            self.samples = json.load(f)
        return self.samples


def main() -> None:
    """Run the data collection tool."""
    print("Sign Language Training Data Collector")
    print("=" * 50)
    
    collector = DataCollector()
    
    # Example: collect data for a few letters
    letters_to_collect = input("Enter letters to collect (e.g., 'ABC'): ").upper()
    samples_per_letter = int(input("Samples per letter (default 20): ") or "20")
    
    for letter in letters_to_collect:
        collector.collect(letter, samples_per_letter)
    
    collector.save()
    print("\nData collection complete!")
    print(f"Total samples collected: {len(collector.samples)}")


if __name__ == "__main__":
    main()
