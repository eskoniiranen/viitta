"""Complete training pipeline script for sign language recognition."""

import argparse
from pathlib import Path
from viitta.training import TrainingDataset, ModelTrainer, print_dataset_info, augment_data
from viitta.sign_recognition import MLSignRecognizer, HybridRecognizer


def main() -> None:
    """Run the training pipeline."""
    parser = argparse.ArgumentParser(
        description="Train sign language recognition model"
    )
    parser.add_argument(
        "data_file",
        type=str,
        help="Path to training data JSON file"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="models/trained_model.pkl",
        help="Output path for trained model"
    )
    parser.add_argument(
        "--k-neighbors",
        type=int,
        default=5,
        help="Number of neighbors for k-NN classifier"
    )
    parser.add_argument(
        "--train-split",
        type=float,
        default=0.8,
        help="Training set ratio (0-1)"
    )
    parser.add_argument(
        "--augment",
        action="store_true",
        help="Use data augmentation"
    )
    parser.add_argument(
        "--augment-factor",
        type=int,
        default=3,
        help="Number of augmentations per sample"
    )
    parser.add_argument(
        "--cross-validate",
        action="store_true",
        help="Perform cross-validation"
    )
    parser.add_argument(
        "--k-folds",
        type=int,
        default=5,
        help="Number of folds for cross-validation"
    )
    parser.add_argument(
        "--model-type",
        type=str,
        choices=["ml", "hybrid"],
        default="ml",
        help="Type of model to train"
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("SIGN LANGUAGE RECOGNITION - TRAINING PIPELINE")
    print("=" * 60)
    
    # Load dataset
    print(f"\nLoading dataset from: {args.data_file}")
    dataset = TrainingDataset()
    num_loaded = dataset.load_from_json(Path(args.data_file))
    print(f"Loaded {num_loaded} samples")
    
    # Print dataset info
    print_dataset_info(dataset)
    
    # Data augmentation
    if args.augment:
        print(f"\nApplying data augmentation (factor: {args.augment_factor})...")
        augmented_dataset = TrainingDataset()
        for hands, label in dataset.samples:
            augmented_samples = augment_data(
                hands, 
                label, 
                num_augmentations=args.augment_factor
            )
            for aug_hands, aug_label in augmented_samples:
                augmented_dataset.add_sample(aug_hands, aug_label)
        
        dataset = augmented_dataset
        print(f"Dataset size after augmentation: {len(dataset)}")
        print_dataset_info(dataset)
    
    # Initialize model
    if args.model_type == "ml":
        print(f"\nInitializing ML model (k={args.k_neighbors})...")
        model = MLSignRecognizer(k=args.k_neighbors)
    else:
        print("\nInitializing Hybrid model...")
        ml_model = MLSignRecognizer(k=args.k_neighbors)
        model = HybridRecognizer(ml_recognizer=ml_model)
    
    trainer = ModelTrainer(model)
    
    # Cross-validation or train-test split
    if args.cross_validate:
        print("\nStarting cross-validation...")
        metrics_list = trainer.cross_validate(dataset, k_folds=args.k_folds)
        
        # Train final model on full dataset
        print("\nTraining final model on full dataset...")
        trainer.train(dataset)
    else:
        # Split dataset
        print(f"\nSplitting dataset (train: {args.train_split:.0%}, val: {1-args.train_split:.0%})...")
        train_set, val_set = dataset.split(
            train_ratio=args.train_split,
            shuffle=True,
            random_seed=42
        )
        print(f"Training set: {len(train_set)} samples")
        print(f"Validation set: {len(val_set)} samples")
        
        # Train
        print("\nStarting training...")
        trainer.train(train_set, val_set)
    
    # Save model
    output_path = Path(args.output)
    print(f"\nSaving model to: {output_path}")
    trainer.save_model(output_path)
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print("=" * 60)
    print(f"\nTrained model saved to: {output_path}")
    print("You can now use this model for recognition.")
    print("\nExample usage:")
    print("  from viitta.training import ModelTrainer")
    print("  from viitta.sign_recognition import MLSignRecognizer")
    print(f"  trainer = ModelTrainer(MLSignRecognizer())")
    print(f"  trainer.load_model(Path('{args.output}'))")
    print("  result = trainer.model.recognize(hands)")
    print()


if __name__ == "__main__":
    main()
