"""
Configuration for Sign Language Translator Framework.
Supports dual-hand detection, sentence translation, and GPU acceleration.
"""

import os
from pathlib import Path
from typing import Dict, Any
import json

# ============================================================================
# ENVIRONMENT DETECTION
# ============================================================================

def detect_environment():
    """Detect if running in Colab or local environment."""
    try:
        import google.colab
        return "colab"
    except ImportError:
        return "local"

def detect_gpu():
    """Detect if GPU is available."""
    try:
        import tensorflow as tf
        gpus = tf.config.list_physical_devices('GPU')
        return len(gpus) > 0
    except:
        return False

ENVIRONMENT = detect_environment()
IN_COLAB = (ENVIRONMENT == "colab")
GPU_AVAILABLE = detect_gpu()


# ============================================================================
# PROJECT PATHS
# ============================================================================

if IN_COLAB:
    DRIVE_ROOT = Path('/content/drive/MyDrive')
    PROJECT_NAME = 'SignLanguageTranslator'
    ROOT_DIR = DRIVE_ROOT / PROJECT_NAME
    CODE_DIR = Path('/content/sign-language-translator')
else:
    CODE_DIR = Path(__file__).parent.parent
    ROOT_DIR = CODE_DIR

DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
LOGS_DIR = ROOT_DIR / "logs"

# Ensure directories exist
for dir_path in [DATA_DIR, MODELS_DIR, LOGS_DIR, DATA_DIR / "raw", DATA_DIR / "processed"]:
    os.makedirs(dir_path, exist_ok=True)

# ============================================================================
# DUAL-HAND FEATURE CONFIGURATION
# ============================================================================

# Each hand: 21 landmarks × 3 coords = 63 features
# Two hands: 63 × 2 = 126 spatial features
# Geometric features per hand: 35
# Shape features per hand: 15
# Temporal features (velocity + acceleration): 252 (126 × 2)
# Inter-hand features: 20 (distances, angles between hands)
# Handedness encoding: 2

FEATURE_CONFIG_DUAL_HAND = {
    "use_3d_keypoints": True,
    "history_size": 5,
    "max_hands": 2,
    
    # Feature dimensions for dual-hand
    "spatial_features_per_hand": 63,      # 21 landmarks × 3 coords
    "spatial_features_total": 126,        # 63 × 2 hands
    "geometric_features_per_hand": 35,
    "geometric_features_total": 70,       # 35 × 2 hands
    "shape_features_per_hand": 15,
    "shape_features_total": 30,           # 15 × 2 hands
    "temporal_features_total": 252,       # velocity + acceleration for both hands
    "inter_hand_features": 20,            # distances and angles between hands
    "handedness_encoding": 2,             # one-hot for each hand presence
    
    "total_features": 500,                # Total feature dimension
    
    # Normalization
    "normalize_translation": True,
    "normalize_rotation": True,
    "normalize_scale": True,
}

# ============================================================================
# MODEL CONFIGURATION
# ============================================================================

MODEL_CONFIG = {
    # Architecture
    "lstm_units": 512,
    "dense_units": 256,
    "dropout_rate": 0.4,
    "use_attention": True,
    "num_attention_heads": 8,
    "use_bidirectional": True,
    "conv_filters": 256,
    "conv_kernel": 3,
    "num_lstm_layers": 2,
    
    # Training
    "learning_rate": 0.0003,
    "batch_size": 32,
    "epochs": 200,
    "early_stopping_patience": 25,
    
    # Regularization
    "l2_regularization": 0.0001,
    "gradient_clip_norm": 1.0,
    
    # GPU Optimization
    "use_mixed_precision": True,
    "use_xla": True,
}

# ============================================================================
# CAPTURE CONFIGURATION
# ============================================================================

CAPTURE_CONFIG = {
    "default_samples_per_sign": 10,
    "default_frames_per_sample": 30,
    "min_frames_per_sample": 15,
    "max_frames_per_sample": 90,
    "auto_capture_enabled": True,
    "hand_absence_threshold": 0.8,        # seconds without hands to trigger next sample
    "hand_presence_threshold": 0.3,       # seconds with hands to start capture
    "countdown_seconds": 3,
    "preview_scale": 1.0,
    "show_keypoints_overlay": False,      # Clean view without keypoints
    "show_detection_box": True,           # Show bounding box around detected hands
}

# ============================================================================
# VIDEO PROCESSING CONFIGURATION
# ============================================================================

VIDEO_CONFIG = {
    "frame_width": 640,
    "frame_height": 480,
    "fps": 30,
    "keypoint_confidence_threshold": 0.5,
    "detection_confidence": 0.7,
    "tracking_confidence": 0.5,
}

# ============================================================================
# MEDIAPIPE CONFIGURATION
# ============================================================================

MEDIAPIPE_CONFIG = {
    "min_detection_confidence": 0.7,
    "min_tracking_confidence": 0.5,
    "model_complexity": 1,
    "max_num_hands": 2,
}

# ============================================================================
# SEQUENCE PROCESSING CONFIGURATION
# ============================================================================

SEQUENCE_CONFIG = {
    "min_sequence_length": 10,
    "max_sequence_length": 90,
    "default_sequence_length": 30,
    "sequence_stride": 5,
    "padding_value": 0.0,
}

# ============================================================================
# SENTENCE TRANSLATION CONFIGURATION
# ============================================================================

SENTENCE_CONFIG = {
    "min_confidence_threshold": 0.6,
    "sign_cooldown_frames": 10,           # Frames to wait before detecting same sign again
    "sentence_timeout_seconds": 1.5,      # Time without signs to consider sentence complete
    "max_sentence_length": 20,            # Maximum signs in a sentence
    "use_language_model": False,          # Future: use NLP for sentence correction
}

# ============================================================================
# DATA AUGMENTATION CONFIGURATION
# ============================================================================

AUGMENTATION_CONFIG = {
    "enabled": True,
    "augmentation_probability": 0.6,
    "augmentation_factor": 3,
    
    # Temporal augmentation
    "temporal_enabled": True,
    "speed_range": (0.75, 1.25),
    "crop_ratio_range": (0.8, 1.0),
    
    # Spatial augmentation
    "spatial_enabled": True,
    "scale_range": (0.85, 1.15),
    "translation_range": 0.08,
    "rotation_range": 20.0,
    
    # Noise augmentation
    "noise_enabled": True,
    "gaussian_noise_std": 0.015,
    "feature_dropout_prob": 0.1,
    
    # Mirror augmentation
    "mirror_enabled": True,
    "mirror_probability": 0.4,
}

# ============================================================================
# TRAINING CONFIGURATION
# ============================================================================

TRAINING_CONFIG = {
    "train_split": 0.7,
    "val_split": 0.15,
    "test_split": 0.15,
    "random_seed": 42,
    "shuffle": True,
    "use_class_weights": True,
    "oversample_minority": False,
    "undersample_majority": False,
    
    # GPU Settings
    "use_gpu": True,
    "gpu_memory_growth": True,
    "mixed_precision": True,
}

# ============================================================================
# UI CONFIGURATION
# ============================================================================

UI_CONFIG = {
    "theme": "dark",
    "accent_color": "#6366f1",
    "window_width": 1400,
    "window_height": 900,
    "show_fps": True,
    "show_confidence": True,
    "animation_enabled": True,
}

# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================

LOGGING_CONFIG = {
    "log_level": "INFO",
    "log_to_file": True,
    "log_file": LOGS_DIR / "training.log",
    "tensorboard_enabled": True,
    "tensorboard_dir": LOGS_DIR / "tensorboard",
}

# ============================================================================
# DATASET PATHS
# ============================================================================

DATASET_PATHS = {
    "raw_data": DATA_DIR / "raw",
    "processed_data": DATA_DIR / "processed",
    "sign_map": DATA_DIR / "sign_map.json",
    "dataset_info": DATA_DIR / "dataset_info.json",
}

# ============================================================================
# MODEL PATHS
# ============================================================================

MODEL_PATHS = {
    "model": MODELS_DIR / "sign_language_model.keras",
    "best_model": MODELS_DIR / "sign_language_model_best.keras",
    "training_history": MODELS_DIR / "training_history.json",
    "model_config": MODELS_DIR / "model_config.json",
    "architecture_plot": MODELS_DIR / "model_architecture.png",
}

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def save_config(config_dict: Dict[str, Any], filepath: Path):
    """Save configuration to JSON file."""
    with open(filepath, 'w') as f:
        json.dump(config_dict, f, indent=2, default=str)

def load_config(filepath: Path) -> Dict[str, Any]:
    """Load configuration from JSON file."""
    with open(filepath, 'r') as f:
        return json.load(f)

def get_full_config() -> Dict[str, Any]:
    """Get all configuration as a dictionary."""
    return {
        "environment": ENVIRONMENT,
        "gpu_available": GPU_AVAILABLE,
        "feature_config": FEATURE_CONFIG_DUAL_HAND,
        "model_config": MODEL_CONFIG,
        "capture_config": CAPTURE_CONFIG,
        "video_config": VIDEO_CONFIG,
        "mediapipe_config": MEDIAPIPE_CONFIG,
        "sequence_config": SEQUENCE_CONFIG,
        "sentence_config": SENTENCE_CONFIG,
        "augmentation_config": AUGMENTATION_CONFIG,
        "training_config": TRAINING_CONFIG,
        "ui_config": UI_CONFIG,
    }

# ============================================================================
# PRINT CONFIGURATION INFO
# ============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("Sign Language Translator Framework - Configuration")
    print("=" * 70)
    print(f"\n🖥️  Environment: {ENVIRONMENT.upper()}")
    print(f"🎮 GPU Available: {GPU_AVAILABLE}")
    print(f"\n📁 Paths:")
    print(f"   ROOT_DIR:   {ROOT_DIR}")
    print(f"   DATA_DIR:   {DATA_DIR}")
    print(f"   MODELS_DIR: {MODELS_DIR}")
    print(f"\n🧠 Model Config:")
    print(f"   LSTM Units: {MODEL_CONFIG['lstm_units']}")
    print(f"   Features:   {FEATURE_CONFIG_DUAL_HAND['total_features']}")
    print(f"   Max Hands:  {FEATURE_CONFIG_DUAL_HAND['max_hands']}")
    print(f"   Attention:  {MODEL_CONFIG['use_attention']}")
    print(f"\n📸 Capture Config:")
    print(f"   Auto Capture: {CAPTURE_CONFIG['auto_capture_enabled']}")
    print(f"   Default Samples: {CAPTURE_CONFIG['default_samples_per_sign']}")
    print("=" * 70)
