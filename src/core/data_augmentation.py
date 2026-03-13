"""
Advanced Data Augmentation for dual-hand sign language sequences.
Includes temporal, spatial, noise-based, and hand-specific augmentation techniques.
"""

import numpy as np
from typing import List, Tuple, Optional
from scipy import interpolate
from dataclasses import dataclass

try:
    from ..config import AUGMENTATION_CONFIG, FEATURE_CONFIG_DUAL_HAND
except ImportError:
    from config import AUGMENTATION_CONFIG, FEATURE_CONFIG_DUAL_HAND


@dataclass
class AugmentationResult:
    """Result of augmentation operation."""
    sequence: np.ndarray
    label: int
    augmentation_type: str


class DualHandAugmenter:
    """
    Comprehensive data augmentation for dual-hand sign language sequences.
    
    Techniques:
    - Temporal: speed variation, random cropping, time warping
    - Spatial: scale, translation, rotation (per hand and global)
    - Noise: gaussian noise, feature dropout
    - Mirror: horizontal flip with hand swap
    - Hand-specific: independent augmentations for each hand
    """
    
    def __init__(self, config: dict = None):
        """
        Initialize augmenter with configuration.
        
        Args:
            config: Augmentation configuration
        """
        self.config = config or AUGMENTATION_CONFIG
        self.feature_config = FEATURE_CONFIG_DUAL_HAND
        
        # Feature indices for dual-hand
        self.left_spatial_start = 0
        self.left_spatial_end = 63
        self.right_spatial_start = 63
        self.right_spatial_end = 126
        
    def augment(self, sequence: np.ndarray, label: int, 
                return_details: bool = False) -> List[Tuple[np.ndarray, int]]:
        """
        Apply augmentation to a sequence.
        
        Args:
            sequence: Input sequence (frames, features)
            label: Class label
            return_details: Whether to return augmentation details
            
        Returns:
            List of (augmented_sequence, label) tuples
        """
        if not self.config['enabled']:
            return [(sequence, label)]
        
        augmented = [(sequence.copy(), label)]  # Original
        
        factor = self.config['augmentation_factor']
        
        for _ in range(factor - 1):
            aug_seq = sequence.copy()
            augmentations_applied = []
            
            if np.random.rand() < self.config['augmentation_probability']:
                
                # Temporal augmentation
                if self.config['temporal_enabled'] and np.random.rand() < 0.5:
                    aug_method = np.random.choice(['speed', 'crop', 'warp'])
                    if aug_method == 'speed':
                        aug_seq = self.time_scale(aug_seq)
                    elif aug_method == 'crop':
                        aug_seq = self.random_crop(aug_seq)
                    else:
                        aug_seq = self.time_warp(aug_seq)
                    augmentations_applied.append(aug_method)
                
                # Spatial augmentation
                if self.config['spatial_enabled'] and np.random.rand() < 0.5:
                    if np.random.rand() < 0.5:
                        aug_seq = self.spatial_transform_global(aug_seq)
                        augmentations_applied.append('spatial_global')
                    else:
                        aug_seq = self.spatial_transform_per_hand(aug_seq)
                        augmentations_applied.append('spatial_per_hand')
                
                # Noise augmentation
                if self.config['noise_enabled'] and np.random.rand() < 0.3:
                    aug_method = np.random.choice(['gaussian', 'dropout', 'jitter'])
                    if aug_method == 'gaussian':
                        aug_seq = self.add_gaussian_noise(aug_seq)
                    elif aug_method == 'dropout':
                        aug_seq = self.feature_dropout(aug_seq)
                    else:
                        aug_seq = self.temporal_jitter(aug_seq)
                    augmentations_applied.append(aug_method)
                
                # Mirror augmentation
                if self.config['mirror_enabled'] and np.random.rand() < self.config['mirror_probability']:
                    aug_seq = self.mirror_augment(aug_seq)
                    augmentations_applied.append('mirror')
            
            augmented.append((aug_seq, label))
        
        return augmented
    
    def time_scale(self, sequence: np.ndarray) -> np.ndarray:
        """
        Apply uniform time scaling (speed variation).
        
        Args:
            sequence: Input sequence (frames, features)
            
        Returns:
            Time-scaled sequence
        """
        speed_min, speed_max = self.config['speed_range']
        speed_factor = np.random.uniform(speed_min, speed_max)
        
        original_length = len(sequence)
        new_length = max(5, int(original_length / speed_factor))
        
        x_old = np.linspace(0, 1, original_length)
        x_new = np.linspace(0, 1, new_length)
        
        scaled = np.zeros((new_length, sequence.shape[1]))
        
        for i in range(sequence.shape[1]):
            f = interpolate.interp1d(x_old, sequence[:, i], kind='linear', fill_value='extrapolate')
            scaled[:, i] = f(x_new)
        
        return scaled
    
    def time_warp(self, sequence: np.ndarray) -> np.ndarray:
        """
        Apply non-linear time warping.
        
        Args:
            sequence: Input sequence
            
        Returns:
            Time-warped sequence
        """
        original_length = len(sequence)
        
        # Create non-linear time mapping
        num_knots = 4
        knot_positions = np.linspace(0, 1, num_knots)
        knot_values = knot_positions + np.random.uniform(-0.1, 0.1, num_knots)
        knot_values = np.clip(knot_values, 0, 1)
        knot_values[0], knot_values[-1] = 0, 1  # Fix endpoints
        knot_values = np.sort(knot_values)  # Ensure monotonic
        
        # Interpolate
        f_warp = interpolate.interp1d(knot_positions, knot_values, kind='cubic')
        
        x_old = np.linspace(0, 1, original_length)
        x_warped = f_warp(x_old)
        x_warped = np.clip(x_warped, 0, 1)
        
        warped = np.zeros_like(sequence)
        for i in range(sequence.shape[1]):
            f = interpolate.interp1d(x_old, sequence[:, i], kind='linear', fill_value='extrapolate')
            warped[:, i] = f(x_warped)
        
        return warped
    
    def random_crop(self, sequence: np.ndarray) -> np.ndarray:
        """
        Randomly crop the sequence temporally.
        
        Args:
            sequence: Input sequence
            
        Returns:
            Cropped sequence
        """
        crop_min, crop_max = self.config['crop_ratio_range']
        crop_ratio = np.random.uniform(crop_min, crop_max)
        
        original_length = len(sequence)
        new_length = max(5, int(original_length * crop_ratio))
        
        if new_length >= original_length:
            return sequence
        
        start_idx = np.random.randint(0, original_length - new_length + 1)
        return sequence[start_idx:start_idx + new_length].copy()
    
    def spatial_transform_global(self, sequence: np.ndarray) -> np.ndarray:
        """
        Apply global spatial transformations (same for both hands).
        
        Args:
            sequence: Input sequence
            
        Returns:
            Transformed sequence
        """
        transformed = sequence.copy()
        
        # Scale
        scale_min, scale_max = self.config['scale_range']
        scale = np.random.uniform(scale_min, scale_max)
        
        # Translation
        trans_range = self.config['translation_range']
        translation = np.random.uniform(-trans_range, trans_range, size=3)
        
        # Rotation
        rot_range = self.config['rotation_range']
        angle = np.radians(np.random.uniform(-rot_range, rot_range))
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        
        rotation_matrix = np.array([
            [cos_a, -sin_a, 0],
            [sin_a, cos_a, 0],
            [0, 0, 1]
        ])
        
        # Apply to left hand
        for frame_idx in range(len(transformed)):
            left_spatial = transformed[frame_idx, self.left_spatial_start:self.left_spatial_end]
            if not np.all(left_spatial == 0):
                left_points = left_spatial.reshape(21, 3)
                left_points = left_points * scale + translation
                left_points = left_points @ rotation_matrix.T
                transformed[frame_idx, self.left_spatial_start:self.left_spatial_end] = left_points.reshape(63)
            
            right_spatial = transformed[frame_idx, self.right_spatial_start:self.right_spatial_end]
            if not np.all(right_spatial == 0):
                right_points = right_spatial.reshape(21, 3)
                right_points = right_points * scale + translation
                right_points = right_points @ rotation_matrix.T
                transformed[frame_idx, self.right_spatial_start:self.right_spatial_end] = right_points.reshape(63)
        
        return transformed
    
    def spatial_transform_per_hand(self, sequence: np.ndarray) -> np.ndarray:
        """
        Apply independent spatial transformations to each hand.
        
        Args:
            sequence: Input sequence
            
        Returns:
            Transformed sequence
        """
        transformed = sequence.copy()
        
        for hand_start, hand_end in [(self.left_spatial_start, self.left_spatial_end),
                                      (self.right_spatial_start, self.right_spatial_end)]:
            
            scale_min, scale_max = self.config['scale_range']
            scale = np.random.uniform(scale_min, scale_max)
            
            trans_range = self.config['translation_range'] * 0.5
            translation = np.random.uniform(-trans_range, trans_range, size=3)
            
            rot_range = self.config['rotation_range'] * 0.5
            angle = np.radians(np.random.uniform(-rot_range, rot_range))
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            
            rotation_matrix = np.array([
                [cos_a, -sin_a, 0],
                [sin_a, cos_a, 0],
                [0, 0, 1]
            ])
            
            for frame_idx in range(len(transformed)):
                spatial = transformed[frame_idx, hand_start:hand_end]
                if not np.all(spatial == 0):
                    points = spatial.reshape(21, 3)
                    points = points * scale + translation
                    points = points @ rotation_matrix.T
                    transformed[frame_idx, hand_start:hand_end] = points.reshape(63)
        
        return transformed
    
    def add_gaussian_noise(self, sequence: np.ndarray) -> np.ndarray:
        """
        Add Gaussian noise to features.
        
        Args:
            sequence: Input sequence
            
        Returns:
            Noisy sequence
        """
        noise_std = self.config['gaussian_noise_std']
        noise = np.random.normal(0, noise_std, sequence.shape)
        return sequence + noise
    
    def feature_dropout(self, sequence: np.ndarray) -> np.ndarray:
        """
        Randomly drop out features.
        
        Args:
            sequence: Input sequence
            
        Returns:
            Sequence with dropped features
        """
        dropout_prob = self.config['feature_dropout_prob']
        mask = np.random.binomial(1, 1 - dropout_prob, sequence.shape)
        return sequence * mask
    
    def temporal_jitter(self, sequence: np.ndarray) -> np.ndarray:
        """
        Add temporal jitter (small random delays between frames).
        
        Args:
            sequence: Input sequence
            
        Returns:
            Jittered sequence
        """
        jittered = sequence.copy()
        num_frames = len(sequence)
        
        for i in range(num_frames):
            jitter = np.random.randint(-1, 2)
            src_idx = np.clip(i + jitter, 0, num_frames - 1)
            jittered[i] = sequence[src_idx]
        
        return jittered
    
    def mirror_augment(self, sequence: np.ndarray) -> np.ndarray:
        """
        Mirror the hands horizontally and swap left/right.
        
        Args:
            sequence: Input sequence
            
        Returns:
            Mirrored sequence
        """
        mirrored = sequence.copy()
        
        for frame_idx in range(len(mirrored)):
            # Get spatial features
            left_spatial = mirrored[frame_idx, self.left_spatial_start:self.left_spatial_end].copy()
            right_spatial = mirrored[frame_idx, self.right_spatial_start:self.right_spatial_end].copy()
            
            # Mirror x-coordinates
            if not np.all(left_spatial == 0):
                left_points = left_spatial.reshape(21, 3)
                left_points[:, 0] *= -1
                left_spatial = left_points.reshape(63)
            
            if not np.all(right_spatial == 0):
                right_points = right_spatial.reshape(21, 3)
                right_points[:, 0] *= -1
                right_spatial = right_points.reshape(63)
            
            # Swap left and right
            mirrored[frame_idx, self.left_spatial_start:self.left_spatial_end] = right_spatial
            mirrored[frame_idx, self.right_spatial_start:self.right_spatial_end] = left_spatial
        
        # Swap handedness encoding (last 2 features)
        mirrored[:, -2], mirrored[:, -1] = mirrored[:, -1].copy(), mirrored[:, -2].copy()
        
        return mirrored
    
    def augment_dataset(self, X: np.ndarray, y: np.ndarray, 
                       show_progress: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """
        Augment entire dataset.
        
        Args:
            X: Input sequences
            y: Labels
            show_progress: Whether to show progress
            
        Returns:
            Augmented (X, y)
        """
        if not self.config['enabled']:
            return X, y
        
        X_aug, y_aug = [], []
        total = len(X)
        
        for i in range(total):
            if show_progress and i % max(1, total // 10) == 0:
                print(f"  Augmenting: {i}/{total} ({100*i/total:.1f}%)")
            
            augmented_samples = self.augment(X[i], y[i])
            for aug_seq, aug_label in augmented_samples:
                X_aug.append(aug_seq)
                y_aug.append(aug_label)
        
        if show_progress:
            print(f"  Augmentation complete: {len(X)} → {len(X_aug)} samples")
        
        return np.array(X_aug, dtype=object), np.array(y_aug)


# Example usage
if __name__ == "__main__":
    augmenter = DualHandAugmenter()
    
    # Example sequence (30 frames, 500 features for dual-hand)
    sequence = np.random.randn(30, 500)
    label = 0
    
    augmented_samples = augmenter.augment(sequence, label)
    
    print(f"Original: {sequence.shape}")
    print(f"Augmented: {len(augmented_samples)} samples")
    for i, (aug_seq, aug_label) in enumerate(augmented_samples):
        print(f"  Sample {i}: {aug_seq.shape}, label={aug_label}")
