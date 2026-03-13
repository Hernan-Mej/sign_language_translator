"""
Real-time Sign Language Translator with Sentence Support.
Handles continuous translation and sentence building.
"""

import cv2
import numpy as np
import time
import json
from pathlib import Path
from typing import Optional, Dict, List, Callable, Tuple
from collections import deque
from dataclasses import dataclass, field
import threading
import queue

try:
    from ..config import (
        SENTENCE_CONFIG, VIDEO_CONFIG, MODELS_DIR, DATA_DIR,
        FEATURE_CONFIG_DUAL_HAND, SEQUENCE_CONFIG
    )
    from .keypoints_extractor import DualHandKeypointsExtractor
    from .neural_grammar_layer import NeuralGrammarLayer
    from .tts_engine import TTSEngine
except ImportError:
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from config import (
        SENTENCE_CONFIG, VIDEO_CONFIG, MODELS_DIR, DATA_DIR,
        FEATURE_CONFIG_DUAL_HAND, SEQUENCE_CONFIG
    )
    from core.keypoints_extractor import DualHandKeypointsExtractor
    from core.neural_grammar_layer import NeuralGrammarLayer
    from core.tts_engine import TTSEngine


@dataclass
class TranslationResult:
    """Result of a single sign translation."""
    sign: str
    confidence: float
    timestamp: float
    is_new: bool = True


@dataclass
class SentenceState:
    """State for sentence building."""
    words: List[str] = field(default_factory=list)
    last_sign_time: float = 0.0
    last_sign: str = ""
    cooldown_frames: int = 0
    is_complete: bool = False
    # Async correction state
    is_correcting: bool = False
    corrected_text: str = ""
    correction_error: bool = False


class SignLanguageTranslator:
    """
    Real-time sign language translator with sentence support.
    
    Features:
    - Continuous sign recognition
    - Sentence building with cooldown
    - Confidence thresholding
    - Smooth predictions using temporal averaging
    """
    
    def __init__(self,
                 model_path: Path = None,
                 sign_map_path: Path = None,
                 sequence_length: int = None,
                 use_grammar_correction: bool = True,
                 use_tts: bool = True):
        """
        Initialize translator.

        Args:
            model_path: Path to trained model
            sign_map_path: Path to sign map JSON
            sequence_length: Expected sequence length
            use_grammar_correction: Whether to apply Spanish grammar correction
            use_tts: Whether to enable text-to-speech
        """
        self.model = None
        self.sign_map = {}
        self.reverse_sign_map = {}
        self.model_feature_dim = None  # Expected feature dimension from trained model

        # Load model and sign map
        if model_path:
            self.load_model(model_path)
        if sign_map_path:
            self.load_sign_map(sign_map_path)

        # Initialize extractor
        self.extractor = DualHandKeypointsExtractor()

        # Sequence buffer
        self.sequence_length = sequence_length or SEQUENCE_CONFIG['default_sequence_length']
        self.feature_buffer = deque(maxlen=self.sequence_length)

        # Prediction smoothing
        self.prediction_history = deque(maxlen=5)

        # Sentence state
        self.sentence = SentenceState()
        self.config = SENTENCE_CONFIG

        # Grammar correction (Neural Flan-T5 Layer)
        self.use_grammar_correction = use_grammar_correction
        self.grammar_layer = NeuralGrammarLayer(auto_load=False)

        # Text-to-Speech (offline)
        self.use_tts = use_tts
        self.tts = TTSEngine(auto_start=use_tts)
        self._last_spoken_sentence = ""

        # Async grammar correction
        self._correction_thread = None
        self._correction_lock = threading.Lock()
        self._pending_correction = None
        self._auto_reset_delay = 2.0  # Segundos despues de leer para resetear

        # Threading
        self.is_running = False
        self.prediction_queue = queue.Queue()
        
    def load_model(self, model_path: Path):
        """Load trained model on GPU if available."""
        import tensorflow as tf
        import keras
        keras.config.enable_unsafe_deserialization()

        # Configurar TensorFlow para usar GPU
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            try:
                # Permitir crecimiento de memoria (no reservar toda la VRAM)
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
                print(f"[OK] TensorFlow GPU detectada: {gpus[0].name}")
            except RuntimeError as e:
                print(f"[WARN] Error configurando GPU: {e}")
        else:
            print("[INFO] TensorFlow usando CPU")

        # Import custom layers for model loading
        try:
            from ..models.advanced_model import PositionalEncoding, MultiHeadSelfAttention, weighted_sum_fn
        except ImportError:
            from models.advanced_model import PositionalEncoding, MultiHeadSelfAttention, weighted_sum_fn

        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")

        # Custom objects for loading - register custom layers
        custom_objects = {
            'PositionalEncoding': PositionalEncoding,
            'MultiHeadSelfAttention': MultiHeadSelfAttention,
            'weighted_sum_fn': weighted_sum_fn
        }

        try:
            # Cargar modelo usando keras (no tf.keras) para permitir deserialización insegura
            import keras
            keras.config.enable_unsafe_deserialization()
            self.model = keras.models.load_model(
                str(model_path),
                custom_objects=custom_objects,
                compile=False,
                safe_mode=False
            )
            print(f"[OK] Sign model loaded: {model_path}")

            # Patch Lambda layers: cloudpickle restores the saved function in a
            # scope where 'tf' may not be defined.  Replace the function in-place.
            for layer in self.model.layers:
                if hasattr(layer, 'function') and getattr(layer, 'name', '') == 'weighted_sum':
                    layer.function = lambda t: tf.reduce_sum(t, axis=1)

            # Try to load feature dimension from results file
            results_path = model_path.parent / f"{model_path.stem}_results.json"
            if results_path.exists():
                try:
                    with open(results_path, 'r') as f:
                        results = json.load(f)
                    self.model_feature_dim = results.get('feature_dim')
                    if self.model_feature_dim:
                        print(f"[OK] Model feature dimension: {self.model_feature_dim}")
                except Exception as e:
                    print(f"[!] Could not load model results: {e}")

            # If no results file, try to infer from model input shape
            if self.model_feature_dim is None and self.model.input_shape:
                self.model_feature_dim = self.model.input_shape[-1]
                print(f"[OK] Inferred feature dimension from model: {self.model_feature_dim}")

        except Exception as e:
            print(f"Error loading model: {e}")
            raise
    
    def load_sign_map(self, sign_map_path: Path):
        """Load sign map from JSON."""
        sign_map_path = Path(sign_map_path)
        if not sign_map_path.exists():
            raise FileNotFoundError(f"Sign map not found: {sign_map_path}")

        with open(sign_map_path, 'r') as f:
            data = json.load(f)

        # Check if this is a results file (contains 'sign_map' key) or direct sign_map
        if 'sign_map' in data:
            sign_map_data = data['sign_map']
        else:
            sign_map_data = data

        # Convert string keys to int (only numeric keys)
        self.sign_map = {}
        for k, v in sign_map_data.items():
            try:
                self.sign_map[int(k)] = v
            except ValueError:
                # Skip non-numeric keys
                continue

        self.reverse_sign_map = {v: k for k, v in self.sign_map.items()}

        print(f"[OK] Sign map loaded: {len(self.sign_map)} signs")
    
    def process_frame(self, frame: np.ndarray,
                     draw_overlay: bool = True) -> Tuple[np.ndarray, Optional[TranslationResult], Dict]:
        """
        Process a single frame and return translation.

        Args:
            frame: Video frame (BGR)
            draw_overlay: Whether to draw UI overlay

        Returns:
            (processed_frame, translation_result, detection_info)
        """
        # Extract features
        processed_frame, features, detection_info = self.extractor.extract_keypoints(
            frame,
            draw_keypoints=False,
            draw_bounding_box=True
        )

        # Adjust feature dimensions to match model if needed
        if self.model_feature_dim is not None and isinstance(features, np.ndarray):
            current_dim = features.shape[-1] if features.ndim > 0 else 0
            if current_dim != self.model_feature_dim:
                if current_dim < self.model_feature_dim:
                    # Pad with zeros
                    padded = np.zeros(self.model_feature_dim)
                    padded[:current_dim] = features
                    features = padded
                else:
                    # Truncate
                    features = features[:self.model_feature_dim]

        # Check if hands are detected
        hands_detected = detection_info.get('hands_detected', 0) > 0

        # Only add to buffer and predict if hands are detected
        translation = None
        if hands_detected:
            # Add to buffer only if features contain actual data
            if isinstance(features, np.ndarray) and np.any(features != 0):
                self.feature_buffer.append(features)

            # Predict if buffer is full
            if len(self.feature_buffer) >= self.sequence_length and self.model is not None:
                translation = self._predict()

            # Update sentence
            if translation and translation.is_new:
                self._update_sentence(translation)
        else:
            # No hands detected - clear prediction history to avoid false positives
            self.prediction_history.clear()

            # Check for sentence timeout when no hands detected
            self._check_sentence_timeout()

        # Draw overlay
        if draw_overlay:
            processed_frame = self._draw_overlay(processed_frame, translation, detection_info)

        return processed_frame, translation, detection_info
    
    def _predict(self) -> Optional[TranslationResult]:
        """Make prediction from current buffer."""
        if self.model is None or len(self.sign_map) == 0:
            return None
        
        # Prepare sequence
        sequence = np.array(list(self.feature_buffer))
        sequence = sequence.reshape(1, self.sequence_length, -1)
        
        # Predict
        predictions = self.model.predict(sequence, verbose=0)[0]
        
        # Get top prediction
        class_id = int(np.argmax(predictions))
        confidence = float(predictions[class_id])
        
        # Apply threshold
        if confidence < self.config['min_confidence_threshold']:
            return None
        
        sign = self.sign_map.get(class_id, "Unknown")
        
        # Add to prediction history for smoothing
        self.prediction_history.append((sign, confidence))
        
        # Get smoothed prediction
        smoothed_sign, smoothed_conf = self._smooth_prediction()
        
        # Check cooldown
        is_new = self._check_cooldown(smoothed_sign)
        
        return TranslationResult(
            sign=smoothed_sign,
            confidence=smoothed_conf,
            timestamp=time.time(),
            is_new=is_new
        )
    
    def _smooth_prediction(self) -> Tuple[str, float]:
        """Smooth predictions using voting."""
        if not self.prediction_history:
            return "", 0.0
        
        # Count votes
        votes = {}
        total_conf = {}
        
        for sign, conf in self.prediction_history:
            votes[sign] = votes.get(sign, 0) + 1
            total_conf[sign] = total_conf.get(sign, 0) + conf
        
        # Get most common
        best_sign = max(votes, key=votes.get)
        avg_conf = total_conf[best_sign] / votes[best_sign]
        
        return best_sign, avg_conf
    
    def _check_cooldown(self, sign: str) -> bool:
        """Check if sign is in cooldown period."""
        if sign == self.sentence.last_sign:
            if self.sentence.cooldown_frames > 0:
                self.sentence.cooldown_frames -= 1
                return False
        else:
            self.sentence.cooldown_frames = self.config['sign_cooldown_frames']
            return True
        
        return True
    
    def _update_sentence(self, translation: TranslationResult):
        """Update sentence with new sign."""
        current_time = time.time()
        
        # Check for sentence timeout
        if self.sentence.last_sign_time > 0:
            time_since_last = current_time - self.sentence.last_sign_time
            if time_since_last > self.config['sentence_timeout_seconds']:
                self._complete_sentence()
        
        # Add sign to sentence
        if translation.sign != self.sentence.last_sign:
            self.sentence.words.append(translation.sign)
            self.sentence.last_sign = translation.sign
            self.sentence.last_sign_time = current_time
            
            # Check max length
            if len(self.sentence.words) >= self.config['max_sentence_length']:
                self._complete_sentence()
    
    def _check_sentence_timeout(self):
        """Check if sentence should be completed due to timeout."""
        if not self.sentence.words:
            return

        if self.sentence.is_complete:
            return

        current_time = time.time()
        if self.sentence.last_sign_time > 0:
            time_since_last = current_time - self.sentence.last_sign_time
            if time_since_last > self.config['sentence_timeout_seconds']:
                print(f"[DEBUG] Timeout alcanzado! Palabras: {self.sentence.words}")
                self._complete_sentence()

    def _complete_sentence(self):
        """Mark sentence as complete and start async correction + TTS."""
        if self.sentence.is_complete:
            return  # Already completed

        self.sentence.is_complete = True
        raw_sentence = " ".join(self.sentence.words)

        print(f"[DEBUG] Completando oracion: '{raw_sentence}'")

        if not raw_sentence:
            return

        # Start async correction in background thread
        if self.use_grammar_correction:
            print(f"[DEBUG] Iniciando correccion gramatical...")
            self.sentence.is_correcting = True
            self._correction_thread = threading.Thread(
                target=self._async_correct_and_speak,
                args=(raw_sentence,),
                daemon=True
            )
            self._correction_thread.start()
        else:
            # No correction, just speak raw
            print(f"[DEBUG] Sin correccion, hablando directo...")
            self._speak_and_reset(raw_sentence)

    def _async_correct_and_speak(self, raw_sentence: str):
        """Background thread: correct grammar, speak, then reset."""
        try:
            # Correct grammar
            print(f"[DEBUG] Corrigiendo: '{raw_sentence}'")
            corrected = self.grammar_layer.correct(raw_sentence)
            print(f"[DEBUG] Resultado: '{corrected}'")

            with self._correction_lock:
                self.sentence.corrected_text = corrected
                self.sentence.is_correcting = False

            # Speak the corrected sentence
            self._speak_and_reset(corrected)

        except Exception as e:
            print(f"[WARN] Error en correccion: {e}")
            with self._correction_lock:
                self.sentence.is_correcting = False
                self.sentence.correction_error = True
            # Fallback: speak raw sentence
            self._speak_and_reset(raw_sentence)

    def _speak_and_reset(self, text: str):
        """Speak text and schedule sentence reset."""
        if self.use_tts and text and text != self._last_spoken_sentence:
            print(f"[TTS] Hablando: {text}")
            self._last_spoken_sentence = text

            # Usar archivo temporal para evitar problemas con caracteres especiales
            try:
                import subprocess
                import sys
                import tempfile
                import os

                # Crear script temporal
                script_content = '''# -*- coding: utf-8 -*-
import pyttsx3
import sys

text = sys.argv[1] if len(sys.argv) > 1 else ""
if not text:
    sys.exit(0)

try:
    engine = pyttsx3.init()
    voices = engine.getProperty('voices')
    for voice in voices:
        if 'spanish' in voice.name.lower() or 'helena' in voice.name.lower():
            engine.setProperty('voice', voice.id)
            break
    engine.setProperty('rate', 150)
    engine.say(text)
    engine.runAndWait()
except Exception as e:
    print(f"TTS Error: {e}", file=sys.stderr)
'''
                # Crear archivo temporal
                fd, script_path = tempfile.mkstemp(suffix='.py', prefix='tts_')
                try:
                    with os.fdopen(fd, 'w', encoding='utf-8') as f:
                        f.write(script_content)

                    # Ejecutar subprocess con el texto como argumento
                    process = subprocess.Popen(
                        [sys.executable, script_path, text],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0
                    )

                    # Esperar resultado y capturar errores en background
                    def wait_and_cleanup(proc, path):
                        import time
                        try:
                            stdout, stderr = proc.communicate(timeout=15)
                            if proc.returncode != 0:
                                print(f"[WARN] TTS retorno codigo {proc.returncode}")
                            if stderr:
                                err_msg = stderr.decode('utf-8', errors='ignore').strip()
                                if err_msg:
                                    print(f"[WARN] TTS stderr: {err_msg}")
                        except subprocess.TimeoutExpired:
                            print("[WARN] TTS timeout, matando proceso")
                            proc.kill()
                        except Exception as e:
                            print(f"[WARN] TTS wait error: {e}")
                        finally:
                            time.sleep(1)
                            try:
                                os.unlink(path)
                            except:
                                pass

                    cleanup_thread = threading.Thread(
                        target=wait_and_cleanup,
                        args=(process, script_path),
                        daemon=True
                    )
                    cleanup_thread.start()

                except Exception as e:
                    print(f"[WARN] Error creando script TTS: {e}")
                    try:
                        os.unlink(script_path)
                    except:
                        pass

            except Exception as e:
                print(f"[WARN] Error TTS subprocess: {e}")

        # Schedule auto-reset after delay
        threading.Timer(self._auto_reset_delay, self._auto_reset_sentence).start()

    def _auto_reset_sentence(self):
        """Auto-reset sentence after being spoken."""
        # Only reset if sentence is still complete (not new signs added)
        if self.sentence.is_complete and not self.sentence.is_correcting:
            self.clear_sentence()
    
    def get_current_sentence(self, apply_correction: bool = None) -> str:
        """
        Get current sentence as string (non-blocking).

        Args:
            apply_correction: Override grammar correction setting (None uses default)

        Returns:
            Sentence string - "Procesando..." if correction in progress
        """
        raw_sentence = " ".join(self.sentence.words)

        if not raw_sentence:
            return ""

        # Check if async correction is in progress
        with self._correction_lock:
            if self.sentence.is_correcting:
                return "Procesando..."

            # If correction is complete, return cached result
            if self.sentence.corrected_text:
                return self.sentence.corrected_text

        # For incomplete sentences, return raw (don't block with correction)
        return raw_sentence

    def get_raw_sentence(self) -> str:
        """Get current sentence without grammar correction."""
        return " ".join(self.sentence.words)

    def get_corrected_sentence(self) -> str:
        """Get cached corrected sentence (non-blocking)."""
        with self._correction_lock:
            if self.sentence.corrected_text:
                return self.sentence.corrected_text
        return " ".join(self.sentence.words)

    def is_processing(self) -> bool:
        """Check if grammar correction is in progress."""
        with self._correction_lock:
            return self.sentence.is_correcting

    def set_grammar_correction(self, enabled: bool):
        """Enable or disable grammar correction."""
        self.use_grammar_correction = enabled

    def toggle_grammar_correction(self) -> bool:
        """Toggle grammar correction and return new state."""
        self.use_grammar_correction = not self.use_grammar_correction
        return self.use_grammar_correction

    # ==================== TTS Methods ====================

    def set_tts(self, enabled: bool):
        """Enable or disable text-to-speech."""
        self.use_tts = enabled
        self.tts.set_enabled(enabled)

    def toggle_tts(self) -> bool:
        """Toggle TTS and return new state."""
        self.use_tts = not self.use_tts
        self.tts.set_enabled(self.use_tts)
        return self.use_tts

    def speak_current_sentence(self):
        """Speak the current sentence using TTS."""
        if not self.use_tts:
            return

        sentence = self.get_current_sentence()
        if sentence and sentence != self._last_spoken_sentence:
            self.tts.speak(sentence)
            self._last_spoken_sentence = sentence

    def speak_text(self, text: str):
        """Speak arbitrary text using TTS."""
        if self.use_tts and text:
            self.tts.speak(text)

    def stop_speaking(self):
        """Stop current TTS output."""
        self.tts.stop_speaking()

    def set_tts_rate(self, rate: int):
        """Set TTS speech rate (words per minute)."""
        self.tts.set_rate(rate)

    def set_tts_volume(self, volume: float):
        """Set TTS volume (0.0 to 1.0)."""
        self.tts.set_volume(volume)

    def clear_sentence(self):
        """Clear current sentence and reset state."""
        with self._correction_lock:
            self.sentence = SentenceState()
        self.prediction_history.clear()
        self._last_spoken_sentence = ""  # Allow same sentence to be spoken again
    
    def _draw_overlay(self, frame: np.ndarray, 
                     translation: Optional[TranslationResult],
                     detection_info: Dict) -> np.ndarray:
        """Draw UI overlay on frame."""
        h, w = frame.shape[:2]
        
        # Semi-transparent overlay for text background
        overlay = frame.copy()
        
        # Current sign display
        if translation:
            # Sign name
            cv2.rectangle(overlay, (10, 10), (w - 10, 80), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
            
            sign_text = f"{translation.sign}"
            conf_text = f"{translation.confidence:.1%}"
            
            cv2.putText(frame, sign_text, (20, 55), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
            cv2.putText(frame, conf_text, (w - 100, 55), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        
        # Sentence display at bottom
        sentence = self.get_current_sentence()
        if sentence:
            cv2.rectangle(overlay, (10, h - 60), (w - 10, h - 10), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
            
            # Truncate if too long
            max_chars = w // 15
            if len(sentence) > max_chars:
                sentence = "..." + sentence[-(max_chars - 3):]
            
            cv2.putText(frame, sentence, (20, h - 25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Hands detected indicator
        hands = detection_info.get('hands_detected', 0)
        color = (0, 255, 0) if hands > 0 else (0, 0, 255)
        cv2.circle(frame, (w - 30, 30), 10, color, -1)
        
        return frame
    
    def reset(self):
        """Reset translator state."""
        self.feature_buffer.clear()
        self.prediction_history.clear()
        self.clear_sentence()
        self.extractor.reset_history()
    
    def release(self):
        """Release resources."""
        self.extractor.release()


class TranslatorThread(threading.Thread):
    """Thread for running translator in background."""
    
    def __init__(self, translator: SignLanguageTranslator,
                 camera_id: int = 0,
                 frame_callback: Callable = None,
                 translation_callback: Callable = None):
        super().__init__(daemon=True)
        self.translator = translator
        self.camera_id = camera_id
        self.frame_callback = frame_callback
        self.translation_callback = translation_callback
        self.is_running = False
        self.cap = None
        
    def run(self):
        """Main thread loop."""
        self.cap = cv2.VideoCapture(self.camera_id)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, VIDEO_CONFIG['frame_width'])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, VIDEO_CONFIG['frame_height'])
        
        self.is_running = True
        
        while self.is_running:
            ret, frame = self.cap.read()
            if not ret:
                continue
            
            frame = cv2.flip(frame, 1)
            
            processed_frame, translation, info = self.translator.process_frame(frame)
            
            if self.frame_callback:
                self.frame_callback(processed_frame)
            
            if translation and self.translation_callback:
                self.translation_callback(translation)
        
        self.cap.release()
    
    def stop(self):
        """Stop the thread."""
        self.is_running = False


# Example usage
if __name__ == "__main__":
    # Find model and sign map
    model_path = MODELS_DIR / "sign_language_model.keras"
    sign_map_path = DATA_DIR / "sign_map.json"
    
    if not model_path.exists():
        print(f"Model not found: {model_path}")
        print("Please train a model first.")
        exit(1)
    
    translator = SignLanguageTranslator(
        model_path=model_path,
        sign_map_path=sign_map_path
    )
    
    cap = cv2.VideoCapture(0)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        processed_frame, translation, info = translator.process_frame(frame)
        
        cv2.imshow('Sign Language Translator', processed_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        
        if cv2.waitKey(1) & 0xFF == ord('c'):
            translator.clear_sentence()
    
    cap.release()
    cv2.destroyAllWindows()
    translator.release()
