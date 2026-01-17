"""Interactive training and testing tool for sign language recognition."""

import cv2
from pathlib import Path
from viitta.camera import Camera
from viitta.hand_detection import HandDetector
from viitta.training import TrainingDataset, ModelTrainer, print_dataset_info
from viitta.sign_recognition import MLSignRecognizer


def collect_samples(letter: str, num_samples: int = 20) -> TrainingDataset:
    """
    Collect training samples for a letter.
    
    Args:
        letter: Letter to collect samples for
        num_samples: Number of samples to collect
        
    Returns:
        Dataset with collected samples
    """
    dataset = TrainingDataset()
    collected = 0
    
    print(f"\nCollecting samples for letter '{letter}'")
    print("Position your hand in the sign, press SPACE to capture")
    print("Press 'q' to finish early")
    
    with Camera() as cam, HandDetector(max_num_hands=1) as detector:
        if not cam.open():
            print("Failed to open camera")
            return dataset
        
        while collected < num_samples:
            frame = cam.capture_frame()
            if frame is None:
                break
            
            hands = detector.detect(frame)
            annotated = detector.draw_landmarks(frame, hands)
            
            # Display info
            cv2.putText(
                annotated,
                f"Letter: {letter} | Collected: {collected}/{num_samples}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )
            cv2.putText(
                annotated,
                "SPACE: Capture | Q: Done",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )
            
            cv2.imshow("Collect Training Data", annotated)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord(' ') and hands:
                dataset.add_sample(hands, letter)
                collected += 1
                print(f"Captured {collected}/{num_samples}")
            elif key == ord('q'):
                break
        
        cv2.destroyAllWindows()
    
    return dataset


def test_model(model: MLSignRecognizer) -> None:
    """
    Test the trained model in real-time.
    
    Args:
        model: Trained recognizer
    """
    print("\nTesting model - Press 'q' to quit")
    
    with Camera() as cam, HandDetector(max_num_hands=1) as detector:
        if not cam.open():
            print("Failed to open camera")
            return
        
        while True:
            frame = cam.capture_frame()
            if frame is None:
                break
            
            hands = detector.detect(frame)
            annotated = detector.draw_landmarks(frame, hands)
            
            if hands:
                result = model.recognize(hands)
                
                if result.letter:
                    # Display recognition
                    text = f"Recognized: {result.letter} ({result.confidence:.2f})"
                    color = (0, 255, 0) if result.confidence > 0.7 else (0, 255, 255)
                    cv2.putText(
                        annotated,
                        text,
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        color,
                        2
                    )
                    
                    # Display alternatives
                    y_pos = 60
                    for alt_letter, alt_conf in result.alternatives[:3]:
                        alt_text = f"{alt_letter}: {alt_conf:.2f}"
                        cv2.putText(
                            annotated,
                            alt_text,
                            (10, y_pos),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (200, 200, 200),
                            1
                        )
                        y_pos += 25
            
            cv2.imshow("Test Model", annotated)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cv2.destroyAllWindows()


def main() -> None:
    """Run the interactive training tool."""
    print("=" * 60)
    print("INTERACTIVE SIGN LANGUAGE TRAINING TOOL")
    print("=" * 60)
    print("\nThis tool helps you:")
    print("1. Collect training data for multiple letters")
    print("2. Train a model on the collected data")
    print("3. Test the trained model in real-time")
    print()
    
    # Get letters to train
    letters_input = input("Enter letters to train (e.g., 'ABC'): ").upper()
    if not letters_input:
        print("No letters provided. Exiting.")
        return
    
    samples_per_letter = int(
        input(f"Samples per letter (default 20): ") or "20"
    )
    
    # Collect data for each letter
    full_dataset = TrainingDataset()
    
    for letter in letters_input:
        letter_dataset = collect_samples(letter, samples_per_letter)
        for hands, label in letter_dataset.samples:
            full_dataset.add_sample(hands, label)
    
    # Show dataset info
    print_dataset_info(full_dataset)
    
    # Save dataset
    save_data = input("\nSave training data? (y/n): ").lower()
    if save_data == 'y':
        data_dir = Path("training_data")
        data_dir.mkdir(exist_ok=True)
        filepath = data_dir / "collected_data.json"
        full_dataset.save_to_json(filepath)
        print(f"Data saved to {filepath}")
    
    # Train model
    print("\n" + "=" * 60)
    print("TRAINING MODEL")
    print("=" * 60)
    
    k_neighbors = int(input("Number of neighbors for k-NN (default 5): ") or "5")
    
    model = MLSignRecognizer(k=k_neighbors)
    trainer = ModelTrainer(model)
    
    # Split and train
    train_set, val_set = full_dataset.split(train_ratio=0.8, shuffle=True)
    print(f"\nTraining on {len(train_set)} samples, validating on {len(val_set)} samples...")
    
    trainer.train(train_set, val_set)
    
    # Save model
    save_model = input("\nSave trained model? (y/n): ").lower()
    if save_model == 'y':
        model_dir = Path("models")
        model_dir.mkdir(exist_ok=True)
        filepath = model_dir / "trained_model.pkl"
        trainer.save_model(filepath)
    
    # Test model
    test = input("\nTest model in real-time? (y/n): ").lower()
    if test == 'y':
        test_model(model)
    
    print("\n" + "=" * 60)
    print("TRAINING SESSION COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
