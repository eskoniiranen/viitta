"""Training module for sign language recognition models."""

import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, asdict
import pickle
from collections import defaultdict

from viitta.hand_detection import HandLandmarks, HandLabel
from viitta.sign_recognition import (
    MLSignRecognizer,
    HybridRecognizer,
    SignLanguageRecognizer,
    HandFeatureExtractor
)


@dataclass
class TrainingMetrics:
    """
    Training metrics and performance statistics.
    
    Attributes:
        accuracy: Overall accuracy (0-1)
        precision: Per-class precision
        recall: Per-class recall
        f1_score: Per-class F1 scores
        confusion_matrix: Confusion matrix
        total_samples: Total number of samples
        classes: List of class labels
    """
    accuracy: float
    precision: Dict[str, float]
    recall: Dict[str, float]
    f1_score: Dict[str, float]
    confusion_matrix: Dict[str, Dict[str, int]]
    total_samples: int
    classes: List[str]
    
    def to_dict(self) -> Dict:
        """Convert metrics to dictionary."""
        return asdict(self)
    
    def print_summary(self) -> None:
        """Print a formatted summary of metrics."""
        print("\n" + "=" * 60)
        print("TRAINING METRICS SUMMARY")
        print("=" * 60)
        print(f"Overall Accuracy: {self.accuracy:.2%}")
        print(f"Total Samples: {self.total_samples}")
        print(f"Classes: {', '.join(self.classes)}")
        print("\nPer-Class Metrics:")
        print("-" * 60)
        print(f"{'Class':<10} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
        print("-" * 60)
        for cls in self.classes:
            prec = self.precision.get(cls, 0.0)
            rec = self.recall.get(cls, 0.0)
            f1 = self.f1_score.get(cls, 0.0)
            print(f"{cls:<10} {prec:<12.2%} {rec:<12.2%} {f1:<12.2%}")
        print("=" * 60 + "\n")


class TrainingDataset:
    """Manage training and validation datasets."""
    
    def __init__(self) -> None:
        """Initialize empty dataset."""
        self.samples: List[Tuple[List[HandLandmarks], str]] = []
        self.labels: List[str] = []
    
    def add_sample(self, hands: List[HandLandmarks], label: str) -> None:
        """
        Add a sample to the dataset.
        
        Args:
            hands: List of hand landmarks
            label: The letter label
        """
        self.samples.append((hands, label))
        if label not in self.labels:
            self.labels.append(label)
    
    def load_from_json(self, filepath: Path) -> int:
        """
        Load dataset from JSON file.
        
        Args:
            filepath: Path to JSON file
            
        Returns:
            Number of samples loaded
        """
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        loaded = 0
        for sample in data:
            try:
                # Reconstruct HandLandmarks from JSON
                landmarks = [
                    (lm['x'], lm['y'], lm['z'])
                    for lm in sample['landmarks']
                ]
                
                hand = HandLandmarks(
                    label=HandLabel(sample.get('label', 'Right')),
                    landmarks=landmarks,
                    bbox=(0, 0, 0, 0),  # Not used for training
                    center=(0.0, 0.0)    # Not used for training
                )
                
                self.add_sample([hand], sample['letter'])
                loaded += 1
            except (KeyError, ValueError) as e:
                print(f"Warning: Skipped invalid sample: {e}")
        
        return loaded
    
    def save_to_json(self, filepath: Path) -> None:
        """
        Save dataset to JSON file.
        
        Args:
            filepath: Path to save JSON file
        """
        data = []
        for hands, letter in self.samples:
            if hands:
                hand = hands[0]
                sample = {
                    'letter': letter,
                    'landmarks': [
                        {'x': lm[0], 'y': lm[1], 'z': lm[2]}
                        for lm in hand.landmarks
                    ],
                    'label': hand.label.value
                }
                data.append(sample)
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
    
    def split(
        self, 
        train_ratio: float = 0.8, 
        shuffle: bool = True, 
        random_seed: Optional[int] = 42
    ) -> Tuple['TrainingDataset', 'TrainingDataset']:
        """
        Split dataset into training and validation sets.
        
        Args:
            train_ratio: Ratio of samples for training (0-1)
            shuffle: Whether to shuffle before splitting
            random_seed: Random seed for reproducibility
            
        Returns:
            Tuple of (train_dataset, val_dataset)
        """
        if random_seed is not None:
            np.random.seed(random_seed)
        
        indices = np.arange(len(self.samples))
        if shuffle:
            np.random.shuffle(indices)
        
        split_idx = int(len(self.samples) * train_ratio)
        train_indices = indices[:split_idx]
        val_indices = indices[split_idx:]
        
        train_dataset = TrainingDataset()
        val_dataset = TrainingDataset()
        
        for idx in train_indices:
            hands, label = self.samples[idx]
            train_dataset.add_sample(hands, label)
        
        for idx in val_indices:
            hands, label = self.samples[idx]
            val_dataset.add_sample(hands, label)
        
        return train_dataset, val_dataset
    
    def get_class_distribution(self) -> Dict[str, int]:
        """Get the distribution of classes in the dataset."""
        distribution: Dict[str, int] = defaultdict(int)
        for _, label in self.samples:
            distribution[label] += 1
        return dict(distribution)
    
    def __len__(self) -> int:
        """Get number of samples."""
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[List[HandLandmarks], str]:
        """Get sample by index."""
        return self.samples[idx]


class ModelTrainer:
    """Train and evaluate sign language recognition models."""
    
    def __init__(self, model: SignLanguageRecognizer) -> None:
        """
        Initialize trainer.
        
        Args:
            model: The recognizer to train
        """
        self.model = model
        self.training_history: List[TrainingMetrics] = []
    
    def train(
        self, 
        train_dataset: TrainingDataset,
        val_dataset: Optional[TrainingDataset] = None
    ) -> TrainingMetrics:
        """
        Train the model on the dataset.
        
        Args:
            train_dataset: Training dataset
            val_dataset: Optional validation dataset
            
        Returns:
            Training metrics
        """
        print(f"Training on {len(train_dataset)} samples...")
        
        # Train the model
        self.model.train(train_dataset.samples)
        
        # Evaluate on training set
        train_metrics = self.evaluate(train_dataset)
        print("\nTraining Set Performance:")
        train_metrics.print_summary()
        
        # Evaluate on validation set if provided
        if val_dataset:
            val_metrics = self.evaluate(val_dataset)
            print("\nValidation Set Performance:")
            val_metrics.print_summary()
            self.training_history.append(val_metrics)
            return val_metrics
        
        self.training_history.append(train_metrics)
        return train_metrics
    
    def evaluate(self, dataset: TrainingDataset) -> TrainingMetrics:
        """
        Evaluate model performance on a dataset.
        
        Args:
            dataset: Dataset to evaluate on
            
        Returns:
            Training metrics
        """
        true_labels = []
        pred_labels = []
        
        for hands, true_label in dataset.samples:
            result = self.model.recognize(hands)
            pred_label = result.letter if result.letter else "UNKNOWN"
            
            true_labels.append(true_label)
            pred_labels.append(pred_label)
        
        # Calculate metrics
        classes = sorted(list(set(true_labels)))
        
        # Confusion matrix
        confusion_matrix: Dict[str, Dict[str, int]] = {
            cls: {cls2: 0 for cls2 in classes + ["UNKNOWN"]}
            for cls in classes
        }
        
        for true, pred in zip(true_labels, pred_labels):
            confusion_matrix[true][pred] += 1
        
        # Per-class metrics
        precision: Dict[str, float] = {}
        recall: Dict[str, float] = {}
        f1_score: Dict[str, float] = {}
        
        for cls in classes:
            # True positives
            tp = confusion_matrix[cls][cls]
            
            # False positives (predicted as cls but wasn't)
            fp = sum(confusion_matrix[other][cls] for other in classes if other != cls)
            
            # False negatives (was cls but predicted as something else)
            fn = sum(confusion_matrix[cls][other] for other in classes + ["UNKNOWN"] if other != cls)
            
            # Calculate metrics
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
            
            precision[cls] = prec
            recall[cls] = rec
            f1_score[cls] = f1
        
        # Overall accuracy
        correct = sum(1 for true, pred in zip(true_labels, pred_labels) if true == pred)
        accuracy = correct / len(true_labels) if true_labels else 0.0
        
        return TrainingMetrics(
            accuracy=accuracy,
            precision=precision,
            recall=recall,
            f1_score=f1_score,
            confusion_matrix=confusion_matrix,
            total_samples=len(dataset),
            classes=classes
        )
    
    def save_model(self, filepath: Path) -> None:
        """
        Save trained model to file.
        
        Args:
            filepath: Path to save model
        """
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(self.model, f)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: Path) -> None:
        """
        Load trained model from file.
        
        Args:
            filepath: Path to model file
        """
        with open(filepath, 'rb') as f:
            self.model = pickle.load(f)
        print(f"Model loaded from {filepath}")
    
    def cross_validate(
        self, 
        dataset: TrainingDataset, 
        k_folds: int = 5
    ) -> List[TrainingMetrics]:
        """
        Perform k-fold cross-validation.
        
        Args:
            dataset: Full dataset
            k_folds: Number of folds
            
        Returns:
            List of metrics for each fold
        """
        print(f"\nPerforming {k_folds}-fold cross-validation...")
        
        fold_size = len(dataset) // k_folds
        metrics_list = []
        
        for fold in range(k_folds):
            print(f"\nFold {fold + 1}/{k_folds}")
            
            # Split data
            val_start = fold * fold_size
            val_end = val_start + fold_size if fold < k_folds - 1 else len(dataset)
            
            train_dataset = TrainingDataset()
            val_dataset = TrainingDataset()
            
            for i in range(len(dataset)):
                if val_start <= i < val_end:
                    hands, label = dataset[i]
                    val_dataset.add_sample(hands, label)
                else:
                    hands, label = dataset[i]
                    train_dataset.add_sample(hands, label)
            
            # Train and evaluate
            self.model.train(train_dataset.samples)
            metrics = self.evaluate(val_dataset)
            metrics_list.append(metrics)
            
            print(f"Fold {fold + 1} Accuracy: {metrics.accuracy:.2%}")
        
        # Print average metrics
        avg_accuracy = np.mean([m.accuracy for m in metrics_list])
        print(f"\n{'='*60}")
        print(f"Average Cross-Validation Accuracy: {avg_accuracy:.2%}")
        print(f"{'='*60}\n")
        
        return metrics_list


def augment_data(
    hands: List[HandLandmarks], 
    label: str,
    num_augmentations: int = 3,
    noise_level: float = 0.02
) -> List[Tuple[List[HandLandmarks], str]]:
    """
    Augment training data with slight variations.
    
    Args:
        hands: Original hand landmarks
        label: The label
        num_augmentations: Number of augmented samples to generate
        noise_level: Standard deviation of Gaussian noise to add
        
    Returns:
        List of augmented samples including original
    """
    augmented = [(hands, label)]
    
    if not hands:
        return augmented
    
    for _ in range(num_augmentations):
        augmented_hands = []
        for hand in hands:
            # Add noise to landmarks
            landmarks = np.array(hand.landmarks)
            noise = np.random.normal(0, noise_level, landmarks.shape)
            noisy_landmarks = landmarks + noise
            
            augmented_hand = HandLandmarks(
                label=hand.label,
                landmarks=[(x, y, z) for x, y, z in noisy_landmarks],
                bbox=hand.bbox,
                center=hand.center
            )
            augmented_hands.append(augmented_hand)
        
        augmented.append((augmented_hands, label))
    
    return augmented


def print_dataset_info(dataset: TrainingDataset) -> None:
    """Print information about a dataset."""
    print(f"\nDataset Information:")
    print(f"Total Samples: {len(dataset)}")
    print(f"Number of Classes: {len(dataset.labels)}")
    print(f"Classes: {', '.join(sorted(dataset.labels))}")
    
    distribution = dataset.get_class_distribution()
    print("\nClass Distribution:")
    for label, count in sorted(distribution.items()):
        print(f"  {label}: {count} samples ({count/len(dataset)*100:.1f}%)")
    print()
