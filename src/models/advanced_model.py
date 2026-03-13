import tensorflow as tf
def weighted_sum_fn(t):
    import tensorflow as tf
    return tf.reduce_sum(t, axis=1)
"""
Advanced LSTM Model with Attention for dual-hand sign language recognition.
Supports GPU acceleration and mixed precision training.
"""

import os
import json
import numpy as np
from typing import Tuple, Optional, Dict, Any
from pathlib import Path

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model, callbacks

try:
    from ..config import MODEL_CONFIG, FEATURE_CONFIG_DUAL_HAND, TRAINING_CONFIG, MODEL_PATHS, MODELS_DIR
except ImportError:
    from config import MODEL_CONFIG, FEATURE_CONFIG_DUAL_HAND, TRAINING_CONFIG, MODEL_PATHS, MODELS_DIR


class GPUManager:
    """Manage GPU configuration and memory."""
    
    @staticmethod
    def configure_gpu(use_gpu: bool = True, memory_growth: bool = True, 
                     mixed_precision: bool = True) -> Dict[str, Any]:
        """
        Configure GPU settings for training.
        
        Args:
            use_gpu: Whether to use GPU if available
            memory_growth: Enable memory growth to avoid allocating all GPU memory
            mixed_precision: Enable mixed precision training for faster computation
            
        Returns:
            Dictionary with GPU configuration status
        """
        config_info = {
            'gpu_available': False,
            'gpu_name': None,
            'memory_growth': False,
            'mixed_precision': False,
            'devices': []
        }
        
        gpus = tf.config.list_physical_devices('GPU')
        config_info['devices'] = [gpu.name for gpu in gpus]
        
        if gpus and use_gpu:
            config_info['gpu_available'] = True
            
            try:
                for gpu in gpus:
                    if memory_growth:
                        tf.config.experimental.set_memory_growth(gpu, True)
                        config_info['memory_growth'] = True
                    
                    # Get GPU name
                    details = tf.config.experimental.get_device_details(gpu)
                    config_info['gpu_name'] = details.get('device_name', 'Unknown GPU')
                
                if mixed_precision:
                    tf.keras.mixed_precision.set_global_policy('mixed_float16')
                    config_info['mixed_precision'] = True
                    
            except RuntimeError as e:
                print(f"GPU configuration error: {e}")
        else:
            if not use_gpu:
                os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
        
        return config_info
    
    @staticmethod
    def get_strategy():
        """Get appropriate distribution strategy."""
        gpus = tf.config.list_physical_devices('GPU')
        
        if len(gpus) > 1:
            return tf.distribute.MirroredStrategy()
        elif len(gpus) == 1:
            return tf.distribute.OneDeviceStrategy("/gpu:0")
        else:
            return tf.distribute.OneDeviceStrategy("/cpu:0")


class MultiHeadSelfAttention(layers.Layer):
    """Multi-head self-attention layer with residual connection."""
    
    def __init__(self, num_heads: int = 8, key_dim: int = None, **kwargs):
        super().__init__(**kwargs)
        self.num_heads = num_heads
        self.key_dim = key_dim
        
    def build(self, input_shape):
        embed_dim = input_shape[-1]
        key_dim = self.key_dim or embed_dim // self.num_heads
        
        self.attention = layers.MultiHeadAttention(
            num_heads=self.num_heads,
            key_dim=key_dim,
            dropout=0.1
        )
        self.layernorm = layers.LayerNormalization()
        self.dropout = layers.Dropout(0.1)
        super().build(input_shape)
        
    def call(self, inputs, training=None):
        attention_output = self.attention(inputs, inputs, training=training)
        attention_output = self.dropout(attention_output, training=training)
        return self.layernorm(inputs + attention_output)
    
    def get_config(self):
        config = super().get_config()
        config.update({
            "num_heads": self.num_heads,
            "key_dim": self.key_dim
        })
        return config


class PositionalEncoding(layers.Layer):
    """Positional encoding for sequence data."""
    
    def __init__(self, max_length: int = 100, **kwargs):
        super().__init__(**kwargs)
        self.max_length = max_length
        
    def build(self, input_shape):
        _, seq_length, d_model = input_shape
        
        position = np.arange(self.max_length)[:, np.newaxis]
        div_term = np.exp(np.arange(0, d_model, 2) * -(np.log(10000.0) / d_model))
        
        pe = np.zeros((self.max_length, d_model))
        pe[:, 0::2] = np.sin(position * div_term)
        pe[:, 1::2] = np.cos(position * div_term)
        
        self.positional_encoding = tf.constant(pe, dtype=tf.float32)
        super().build(input_shape)
        
    def call(self, inputs):
        seq_length = tf.shape(inputs)[1]
        return inputs + self.positional_encoding[:seq_length, :]
    
    def get_config(self):
        config = super().get_config()
        config.update({"max_length": self.max_length})
        return config


class AdvancedSignLanguageModel:
    """
    Advanced model architecture with Bi-LSTM, Multi-head Attention, and GPU support.
    
    Architecture:
    1. Input projection
    2. Positional encoding
    3. Conv1D for local feature extraction
    4. Stacked Bi-LSTM layers
    5. Multi-head Self-Attention
    6. Global pooling with attention weights
    7. Dense layers with residual connections
    8. Softmax classification
    """
    
    def __init__(self, config: dict = None, use_gpu: bool = True):
        """
        Initialize model builder.
        
        Args:
            config: Model configuration
            use_gpu: Whether to use GPU acceleration
        """
        self.config = config or MODEL_CONFIG
        self.feature_dim = FEATURE_CONFIG_DUAL_HAND['total_features']
        
        # Configure GPU
        self.gpu_config = GPUManager.configure_gpu(
            use_gpu=use_gpu,
            memory_growth=TRAINING_CONFIG.get('gpu_memory_growth', True),
            mixed_precision=TRAINING_CONFIG.get('mixed_precision', True) and use_gpu
        )
        
    def build_model(self, num_classes: int, sequence_length: int, feature_dim: int = None) -> Model:
        """
        Build the complete model.

        Args:
            num_classes: Number of sign classes
            sequence_length: Length of input sequences
            feature_dim: Feature dimension (optional, uses config default if not provided)

        Returns:
            Compiled Keras model
        """
        # Use provided feature_dim or default from config
        if feature_dim is not None:
            self.feature_dim = feature_dim

        # Input
        inputs = keras.Input(
            shape=(sequence_length, self.feature_dim),
            name='sequence_input'
        )
        
        # 1. Input projection
        x = layers.Dense(
            self.config['conv_filters'],
            activation='relu',
            name='input_projection'
        )(inputs)
        x = layers.BatchNormalization(name='bn_input')(x)
        
        # 2. Positional encoding
        x = PositionalEncoding(max_length=sequence_length, name='positional_encoding')(x)
        
        # 3. Convolutional layers for local feature extraction
        x = layers.Conv1D(
            filters=self.config['conv_filters'],
            kernel_size=self.config['conv_kernel'],
            activation='relu',
            padding='same',
            name='conv1d_1'
        )(x)
        x = layers.BatchNormalization(name='bn_conv1')(x)
        x = layers.Dropout(self.config['dropout_rate'] * 0.5, name='dropout_conv1')(x)
        
        x = layers.Conv1D(
            filters=self.config['conv_filters'] * 2,
            kernel_size=self.config['conv_kernel'],
            activation='relu',
            padding='same',
            name='conv1d_2'
        )(x)
        x = layers.BatchNormalization(name='bn_conv2')(x)
        x = layers.Dropout(self.config['dropout_rate'] * 0.5, name='dropout_conv2')(x)
        
        # 4. Stacked Bi-LSTM layers
        for i in range(self.config.get('num_lstm_layers', 2)):
            lstm_layer = layers.LSTM(
                self.config['lstm_units'],
                return_sequences=True,
                kernel_regularizer=keras.regularizers.l2(self.config['l2_regularization']),
                recurrent_regularizer=keras.regularizers.l2(self.config['l2_regularization'] * 0.1),
                name=f'lstm_{i+1}'
            )
            
            if self.config['use_bidirectional']:
                x = layers.Bidirectional(lstm_layer, name=f'bidirectional_lstm_{i+1}')(x)
            else:
                x = lstm_layer(x)
            
            x = layers.BatchNormalization(name=f'bn_lstm_{i+1}')(x)
            x = layers.Dropout(self.config['dropout_rate'], name=f'dropout_lstm_{i+1}')(x)
        
        # 5. Multi-head Self-Attention
        if self.config['use_attention']:
            x = MultiHeadSelfAttention(
                num_heads=self.config['num_attention_heads'],
                name='self_attention'
            )(x)
        
        # 6. Global pooling with attention-weighted averaging
        # Compute attention weights
        attention_weights = layers.Dense(1, activation='tanh', name='attention_weights')(x)
        attention_weights = layers.Softmax(axis=1, name='attention_softmax')(attention_weights)

        # Weighted sum (using Lambda layer for Keras 2 compatibility)
        x_weighted = layers.Multiply(name='weighted_features')([x, attention_weights])
        x_attn = layers.Lambda(
            weighted_sum_fn,
            output_shape=lambda input_shape: (input_shape[0], input_shape[2]),
            name='weighted_sum'
        )(x_weighted)

        # Also add max and average pooling from inputs
        x_max = layers.GlobalMaxPooling1D(name='global_max_pool')(inputs)
        x_avg = layers.GlobalAveragePooling1D(name='global_avg_pool')(inputs)

        x = x_attn  # Continue with attention-weighted features
        
        x = layers.Concatenate(name='pooling_concat')([x, x_max, x_avg])
        
        # 7. Dense layers with residual-like connections
        x = layers.Dense(
            self.config['dense_units'],
            activation='relu',
            kernel_regularizer=keras.regularizers.l2(self.config['l2_regularization']),
            name='dense1'
        )(x)
        x = layers.BatchNormalization(name='bn_dense1')(x)
        x = layers.Dropout(self.config['dropout_rate'], name='dropout_dense1')(x)
        
        x = layers.Dense(
            self.config['dense_units'] // 2,
            activation='relu',
            kernel_regularizer=keras.regularizers.l2(self.config['l2_regularization']),
            name='dense2'
        )(x)
        x = layers.BatchNormalization(name='bn_dense2')(x)
        x = layers.Dropout(self.config['dropout_rate'] * 0.5, name='dropout_dense2')(x)
        
        x = layers.Dense(
            self.config['dense_units'] // 4,
            activation='relu',
            kernel_regularizer=keras.regularizers.l2(self.config['l2_regularization']),
            name='dense3'
        )(x)
        x = layers.BatchNormalization(name='bn_dense3')(x)
        
        # 8. Output layer
        # Use float32 for output layer when using mixed precision
        if self.gpu_config.get('mixed_precision', False):
            x = layers.Activation('linear', dtype='float32')(x)
        
        outputs = layers.Dense(
            num_classes,
            activation='softmax',
            dtype='float32',
            name='output'
        )(x)
        
        # Create model
        model = Model(inputs=inputs, outputs=outputs, name='DualHandSignLanguageModel')
        
        # Compile
        optimizer = keras.optimizers.Adam(
            learning_rate=self.config['learning_rate'],
            clipnorm=self.config['gradient_clip_norm']
        )
        
        model.compile(
            optimizer=optimizer,
            loss='sparse_categorical_crossentropy',
            metrics=[
                'accuracy',
                keras.metrics.SparseTopKCategoricalAccuracy(k=3, name='top_3_accuracy'),
                keras.metrics.SparseTopKCategoricalAccuracy(k=5, name='top_5_accuracy')
            ]
        )
        
        return model
    
    def get_callbacks(self, model_name: str = "sign_language_model", model_dir: Path = None) -> list:
        """Get training callbacks."""
        # Use model_dir if provided, otherwise use MODELS_DIR
        save_dir = model_dir if model_dir is not None else MODELS_DIR

        return [
            callbacks.ModelCheckpoint(
                str(save_dir / f"{model_name}_best.h5"),
                monitor='val_accuracy',
                save_best_only=True,
                mode='max',
                verbose=1
            ),
            callbacks.EarlyStopping(
                monitor='val_loss',
                patience=self.config['early_stopping_patience'],
                restore_best_weights=True,
                verbose=1
            ),
            callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=10,
                min_lr=1e-7,
                verbose=1
            ),
            callbacks.TensorBoard(
                log_dir=str(save_dir / "tensorboard"),
                histogram_freq=1,
                update_freq='epoch'
            ),
            callbacks.CSVLogger(
                str(save_dir / f"{model_name}_training_log.csv"),
                append=True
            )
        ]
    
    def get_model_summary(self, model: Model) -> str:
        """Get model architecture summary."""
        summary_lines = []
        model.summary(print_fn=lambda x: summary_lines.append(x))
        return '\n'.join(summary_lines)
    
    def save_model_config(self, model: Model, filepath: Path):
        """Save model configuration to JSON."""
        config = {
            'model_config': self.config,
            'feature_config': FEATURE_CONFIG_DUAL_HAND,
            'gpu_config': self.gpu_config,
            'model_params': model.count_params()
        }
        with open(filepath, 'w') as f:
            json.dump(config, f, indent=2, default=str)


def create_model(num_classes: int, sequence_length: int = 30, use_gpu: bool = True) -> Model:
    """
    Convenience function to create model.
    
    Args:
        num_classes: Number of sign classes
        sequence_length: Sequence length
        use_gpu: Whether to use GPU
        
    Returns:
        Compiled model
    """
    builder = AdvancedSignLanguageModel(use_gpu=use_gpu)
    return builder.build_model(num_classes, sequence_length)


# Example usage
if __name__ == "__main__":
    # Configure GPU
    gpu_config = GPUManager.configure_gpu()
    print("GPU Configuration:", gpu_config)
    
    # Create model
    builder = AdvancedSignLanguageModel(use_gpu=True)
    model = builder.build_model(num_classes=26, sequence_length=30)
    
    print("\n" + "=" * 60)
    print("Model Summary")
    print("=" * 60)
    print(builder.get_model_summary(model))
    print(f"\nTotal parameters: {model.count_params():,}")
