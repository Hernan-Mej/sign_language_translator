"""
Training Pipeline for dual-hand sign language recognition model.
Supports GPU acceleration, mixed precision, and comprehensive metrics.
"""

import numpy as np
import json
import os
from pathlib import Path
from typing import Tuple, Dict, List, Optional, Callable
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow import keras

try:
    from ..config import (
        DATA_DIR, MODELS_DIR, LOGS_DIR,
        TRAINING_CONFIG, SEQUENCE_CONFIG, FEATURE_CONFIG_DUAL_HAND,
        MODEL_PATHS
    )
    from .data_augmentation import DualHandAugmenter
    from ..models.advanced_model import AdvancedSignLanguageModel, GPUManager
except ImportError:
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from config import (
        DATA_DIR, MODELS_DIR, LOGS_DIR,
        TRAINING_CONFIG, SEQUENCE_CONFIG, FEATURE_CONFIG_DUAL_HAND,
        MODEL_PATHS
    )
    from core.data_augmentation import DualHandAugmenter
    from models.advanced_model import AdvancedSignLanguageModel, GPUManager


class TrainingCallback:
    """Callback interface for training progress updates."""
    
    def on_epoch_end(self, epoch: int, logs: Dict):
        pass
    
    def on_training_start(self, total_epochs: int):
        pass
    
    def on_training_end(self, history: Dict):
        pass
    
    def on_batch_end(self, batch: int, logs: Dict):
        pass


class ConsoleCallback(TrainingCallback):
    """Console output callback."""
    
    def on_epoch_end(self, epoch: int, logs: Dict):
        acc = logs.get('accuracy', 0)
        val_acc = logs.get('val_accuracy', 0)
        loss = logs.get('loss', 0)
        val_loss = logs.get('val_loss', 0)
        print(f"Epoch {epoch}: acc={acc:.4f}, val_acc={val_acc:.4f}, loss={loss:.4f}, val_loss={val_loss:.4f}")


class Trainer:
    """
    Complete training pipeline for dual-hand sign language model.
    """
    
    def __init__(self,
                 data_dir: Path = None,
                 models_dir: Path = None,
                 logs_dir: Path = None,
                 use_augmentation: bool = True,
                 use_gpu: bool = True,
                 callback: TrainingCallback = None):
        """Initialize trainer."""
        self.data_dir = Path(data_dir) if data_dir else DATA_DIR
        self.models_dir = Path(models_dir) if models_dir else MODELS_DIR
        self.logs_dir = Path(logs_dir) if logs_dir else LOGS_DIR
        self.use_augmentation = use_augmentation
        self.use_gpu = use_gpu
        self.callback = callback or ConsoleCallback()
        
        for dir_path in [self.models_dir, self.logs_dir]:
            os.makedirs(dir_path, exist_ok=True)
        
        self.gpu_config = GPUManager.configure_gpu(
            use_gpu=use_gpu,
            memory_growth=TRAINING_CONFIG.get('gpu_memory_growth', True),
            mixed_precision=TRAINING_CONFIG.get('mixed_precision', True) and use_gpu
        )
        
        self.augmenter = DualHandAugmenter() if use_augmentation else None
        self.feature_dim = FEATURE_CONFIG_DUAL_HAND['total_features']
        self.model = None
        self.sign_map = {}
        self.training_history = {}
        
    def get_gpu_info(self) -> Dict:
        """Get GPU configuration info."""
        return self.gpu_config

    def model_exists(self, model_name: str) -> bool:
        """Check if a model with the given name already exists."""
        model_dir = self.models_dir / model_name
        return model_dir.exists()

    def get_model_dir(self, model_name: str) -> Path:
        """Get the directory path for a model."""
        return self.models_dir / model_name

    @staticmethod
    def get_available_models(models_dir: Path = None) -> list:
        """Get list of available trained models."""
        if models_dir is None:
            models_dir = MODELS_DIR

        models = []
        if not models_dir.exists():
            return models

        # Look for model folders (new structure)
        for item in models_dir.iterdir():
            if item.is_dir():
                # Check if it contains a .h5 model file
                model_file = item / f"{item.name}.h5"
                if model_file.exists():
                    models.append(item.name)

        # Also check for legacy .h5 files in root (old structure)
        for item in models_dir.glob("*.h5"):
            model_name = item.stem
            if model_name not in models and not model_name.endswith("_best"):
                models.append(model_name)

        return sorted(models)

    def load_and_prepare_data(self, progress_callback: Callable = None) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """Load and prepare data from raw directory."""
        print("📂 Loading data from:", self.data_dir / "raw")

        X, y = [], []
        sign_map = {}
        class_id = 0

        raw_dir = self.data_dir / "raw"
        if not raw_dir.exists():
            raise ValueError(f"Data directory not found: {raw_dir}")

        sign_dirs = sorted([d for d in raw_dir.iterdir() if d.is_dir()])
        total_dirs = len(sign_dirs)

        # First pass: detect maximum feature dimension from all samples
        feature_dims = []
        for sign_dir in sign_dirs:
            for sample_file in sign_dir.glob("*.npy"):
                try:
                    sequence = np.load(sample_file, allow_pickle=True)
                    if len(sequence.shape) == 2:
                        feature_dims.append(sequence.shape[1])
                except:
                    pass

        if feature_dims:
            # Use the maximum feature dimension (pad smaller ones)
            max_feature_dim = max(feature_dims)
            min_feature_dim = min(feature_dims)
            if max_feature_dim != self.feature_dim:
                print(f"  [!] Detected feature dimensions: {min_feature_dim} - {max_feature_dim}")
                print(f"  [!] Using max dimension ({max_feature_dim}) for training")
                self.feature_dim = max_feature_dim

        for idx, sign_dir in enumerate(sign_dirs):
            sign_name = sign_dir.name
            sign_map[class_id] = sign_name

            sample_files = list(sign_dir.glob("*.npy"))
            print(f"  {sign_name}: {len(sample_files)} samples")

            valid_samples = 0
            for sample_file in sample_files:
                try:
                    sequence = np.load(sample_file, allow_pickle=True)

                    if len(sequence.shape) == 2:
                        current_features = sequence.shape[1]

                        # Pad if needed to match target dimension
                        if current_features < self.feature_dim:
                            padded = np.zeros((sequence.shape[0], self.feature_dim))
                            padded[:, :current_features] = sequence
                            sequence = padded
                        elif current_features > self.feature_dim:
                            # Truncate if larger (shouldn't happen with max detection)
                            sequence = sequence[:, :self.feature_dim]

                        X.append(sequence)
                        y.append(class_id)
                        valid_samples += 1

                except Exception as e:
                    print(f"    Error loading {sample_file}: {e}")

            print(f"    -> {valid_samples} valid samples loaded")
            class_id += 1

            if progress_callback:
                progress_callback((idx + 1) / total_dirs, f"Loading {sign_name}")

        print(f"\n✓ Loaded {len(X)} samples from {len(sign_map)} classes")
        
        sign_map_path = self.data_dir / "sign_map.json"
        with open(sign_map_path, 'w') as f:
            json.dump(sign_map, f, indent=2)
        
        self.sign_map = sign_map
        
        return np.array(X, dtype=object), np.array(y), sign_map
    
    def normalize_sequence_lengths(self, X: np.ndarray, target_length: int = None) -> np.ndarray:
        """Normalize all sequences to same length."""
        if target_length is None:
            lengths = [len(seq) for seq in X]
            target_length = int(np.median(lengths))
        
        target_length = np.clip(target_length, 
                               SEQUENCE_CONFIG['min_sequence_length'],
                               SEQUENCE_CONFIG['max_sequence_length'])
        
        print(f"🔧 Normalizing sequences to length: {target_length}")
        
        X_normalized = []
        
        for sequence in X:
            current_length = len(sequence)
            
            if current_length < target_length:
                padding = np.zeros((target_length - current_length, self.feature_dim))
                normalized = np.vstack([sequence, padding])
            elif current_length > target_length:
                indices = np.linspace(0, current_length - 1, target_length).astype(int)
                normalized = sequence[indices]
            else:
                normalized = sequence
            
            X_normalized.append(normalized)
        
        return np.array(X_normalized, dtype=np.float32)
    
    def split_data(self, X: np.ndarray, y: np.ndarray, stratify: bool = True) -> Tuple:
        """Split data into train/val/test sets."""
        train_split = TRAINING_CONFIG['train_split']
        val_split = TRAINING_CONFIG['val_split']
        test_split = TRAINING_CONFIG['test_split']
        
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y,
            train_size=train_split,
            random_state=TRAINING_CONFIG['random_seed'],
            stratify=y if stratify else None,
            shuffle=TRAINING_CONFIG['shuffle']
        )
        
        val_ratio = val_split / (val_split + test_split)
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp,
            train_size=val_ratio,
            random_state=TRAINING_CONFIG['random_seed'],
            stratify=y_temp if stratify else None,
            shuffle=TRAINING_CONFIG['shuffle']
        )
        
        print(f"\n📊 Data split:")
        print(f"  Train: {len(X_train)} samples ({train_split:.0%})")
        print(f"  Val:   {len(X_val)} samples ({val_split:.0%})")
        print(f"  Test:  {len(X_test)} samples ({test_split:.0%})")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def augment_data(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Apply data augmentation to training set."""
        if not self.use_augmentation or self.augmenter is None:
            return X, y
        
        print("\n🔄 Applying data augmentation...")
        X_aug, y_aug = self.augmenter.augment_dataset(X, y, show_progress=True)
        
        print(f"  Original: {len(X)} samples")
        print(f"  Augmented: {len(X_aug)} samples")
        print(f"  Increase: {len(X_aug) / len(X):.1f}x")
        
        return X_aug, y_aug
    
    def compute_class_weights(self, y: np.ndarray) -> Optional[Dict]:
        """Compute class weights for imbalanced datasets."""
        if not TRAINING_CONFIG['use_class_weights']:
            return None
        
        classes = np.unique(y)
        weights = compute_class_weight('balanced', classes=classes, y=y)
        return dict(zip(classes, weights))
    
    def train_model(self,
                   X_train: np.ndarray,
                   y_train: np.ndarray,
                   X_val: np.ndarray,
                   y_val: np.ndarray,
                   num_classes: int,
                   model_name: str = "sign_language_model",
                   epochs: int = None) -> Tuple[keras.Model, Dict]:
        """Train the model."""
        # Create model directory
        model_dir = self.get_model_dir(model_name)
        model_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n📁 Model directory: {model_dir}")

        print("\n🏗️ Building model...")
        print(f"   Feature dimension: {self.feature_dim}")

        model_builder = AdvancedSignLanguageModel(use_gpu=self.use_gpu)
        self.model = model_builder.build_model(
            num_classes=num_classes,
            sequence_length=X_train.shape[1],
            feature_dim=self.feature_dim
        )

        print(model_builder.get_model_summary(self.model))
        print(f"\n📊 Total parameters: {self.model.count_params():,}")
        print(f"🎮 GPU: {self.gpu_config.get('gpu_name', 'Not available')}")
        print(f"⚡ Mixed Precision: {self.gpu_config.get('mixed_precision', False)}")

        callbacks = model_builder.get_callbacks(model_name, model_dir)
        
        class UICallback(keras.callbacks.Callback):
            def __init__(self, trainer_callback):
                super().__init__()
                self.trainer_callback = trainer_callback
                
            def on_epoch_end(self, epoch, logs=None):
                self.trainer_callback.on_epoch_end(epoch + 1, logs or {})
        
        callbacks.append(UICallback(self.callback))
        
        class_weights = self.compute_class_weights(y_train)
        
        epochs = epochs or TRAINING_CONFIG.get('epochs', 150)
        batch_size = TRAINING_CONFIG.get('batch_size', 32)
        
        print(f"\n🚀 Starting training...")
        print(f"   Epochs: {epochs}")
        print(f"   Batch size: {batch_size}")
        
        self.callback.on_training_start(epochs)
        
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            class_weight=class_weights,
            callbacks=callbacks,
            verbose=1
        )
        
        model_path = model_dir / f"{model_name}.h5"
        self.model.save(str(model_path), save_format='h5')
        print(f"\n💾 Model saved: {model_path}")

        history_path = model_dir / f"{model_name}_history.json"
        history_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
        with open(history_path, 'w') as f:
            json.dump(history_dict, f, indent=2)

        model_builder.save_model_config(
            self.model,
            model_dir / f"{model_name}_config.json"
        )
        
        self.training_history = history_dict
        self.callback.on_training_end(history_dict)
        
        return self.model, history_dict
    
    def evaluate_model(self, X_test: np.ndarray, y_test: np.ndarray, sign_map: Dict = None) -> Dict:
        """Evaluate trained model."""
        if self.model is None:
            raise ValueError("Model not trained. Call train_model first.")
        
        sign_map = sign_map or self.sign_map
        
        print("\n📈 Evaluating model...")
        
        y_pred = self.model.predict(X_test, verbose=0)
        y_pred_classes = np.argmax(y_pred, axis=1)
        
        accuracy = np.mean(y_pred_classes == y_test)
        top_3_accuracy = self._top_k_accuracy(y_test, y_pred, k=3)
        top_5_accuracy = self._top_k_accuracy(y_test, y_pred, k=5)
        
        print(f"\n✅ Test Results:")
        print(f"   Accuracy: {accuracy:.2%}")
        print(f"   Top-3 Accuracy: {top_3_accuracy:.2%}")
        print(f"   Top-5 Accuracy: {top_5_accuracy:.2%}")
        
        target_names = [sign_map[i] for i in range(len(sign_map))]
        report = classification_report(y_test, y_pred_classes, target_names=target_names, output_dict=True)
        
        print("\n📊 Classification Report:")
        print(classification_report(y_test, y_pred_classes, target_names=target_names))
        
        conf_matrix = confusion_matrix(y_test, y_pred_classes)
        
        return {
            'metrics': {
                'accuracy': float(accuracy),
                'top_3_accuracy': float(top_3_accuracy),
                'top_5_accuracy': float(top_5_accuracy)
            },
            'predictions': y_pred_classes.tolist(),
            'probabilities': y_pred.tolist(),
            'classification_report': report,
            'confusion_matrix': conf_matrix.tolist()
        }
    
    @staticmethod
    def _top_k_accuracy(y_true, y_pred, k=3):
        """Calculate top-k accuracy."""
        top_k_preds = np.argsort(y_pred, axis=1)[:, -k:]
        return np.mean([y_true[i] in top_k_preds[i] for i in range(len(y_true))])
    
    def full_training_pipeline(self,
                              model_name: str = "sign_language_model",
                              target_sequence_length: int = None,
                              epochs: int = None) -> Dict:
        """Run the complete training pipeline."""
        print("=" * 70)
        print("🤟 Sign Language Model Training Pipeline")
        print("=" * 70)
        
        start_time = datetime.now()
        
        X, y, sign_map = self.load_and_prepare_data()
        X = self.normalize_sequence_lengths(X, target_sequence_length)
        X_train, X_val, X_test, y_train, y_val, y_test = self.split_data(X, y)
        X_train_aug, y_train_aug = self.augment_data(X_train, y_train)
        X_train_aug = self.normalize_sequence_lengths(X_train_aug, X_train.shape[1])
        
        model, history = self.train_model(
            X_train_aug, y_train_aug,
            X_val, y_val,
            num_classes=len(sign_map),
            model_name=model_name,
            epochs=epochs
        )
        
        evaluation = self.evaluate_model(X_test, y_test, sign_map)
        duration = datetime.now() - start_time
        
        model_dir = self.get_model_dir(model_name)

        results = {
            'model_name': model_name,
            'sign_map': sign_map,
            'num_classes': len(sign_map),
            'training_samples': len(X_train_aug),
            'validation_samples': len(X_val),
            'test_samples': len(X_test),
            'sequence_length': X_train.shape[1],
            'feature_dim': self.feature_dim,
            'gpu_config': self.gpu_config,
            'training_history': history,
            'evaluation': evaluation,
            'duration_seconds': duration.total_seconds()
        }

        results_path = model_dir / f"{model_name}_results.json"
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)

        print("\n" + "=" * 70)
        print(f"✅ Training complete!")
        print(f"   Duration: {duration}")
        print(f"   Model saved to: {model_dir / f'{model_name}.h5'}")
        print("=" * 70)
        
        return results


if __name__ == "__main__":
    trainer = Trainer(use_gpu=True, use_augmentation=True)
    print("GPU Configuration:", trainer.get_gpu_info())
