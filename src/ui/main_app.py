"""
Traductor Profesional de Lenguaje de Señas - UI
Interfaz moderna y limpia para captura de datos, entrenamiento y traducción en tiempo real.
"""

import customtkinter as ctk
from customtkinter import CTk, CTkFrame, CTkLabel, CTkButton, CTkEntry, CTkProgressBar
from customtkinter import CTkOptionMenu, CTkSwitch, CTkTextbox, CTkTabview, CTkSlider
import cv2
import numpy as np
from PIL import Image, ImageTk
import threading
import time
import json
import os
from pathlib import Path
from typing import Optional, Dict, Callable
from datetime import datetime
import queue
from tkinter import messagebox

# Set appearance
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

try:
    from ..config import (
        DATA_DIR, MODELS_DIR, LOGS_DIR, UI_CONFIG,
        CAPTURE_CONFIG, VIDEO_CONFIG, FEATURE_CONFIG_DUAL_HAND,
        TRAINING_CONFIG
    )
    from ..core.keypoints_extractor import DualHandKeypointsExtractor
    from ..core.trainer import Trainer, TrainingCallback
    from ..core.translator import SignLanguageTranslator
except ImportError:
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from config import (
        DATA_DIR, MODELS_DIR, LOGS_DIR, UI_CONFIG,
        CAPTURE_CONFIG, VIDEO_CONFIG, FEATURE_CONFIG_DUAL_HAND,
        TRAINING_CONFIG
    )
    from core.keypoints_extractor import DualHandKeypointsExtractor
    from core.trainer import Trainer, TrainingCallback
    from core.translator import SignLanguageTranslator


class VideoPanel(CTkFrame):
    """Panel de video con soporte de superposición."""

    def __init__(self, parent, width=640, height=480, **kwargs):
        super().__init__(parent, **kwargs)

        self.width = width
        self.height = height

        # Etiqueta de video
        self.video_label = CTkLabel(self, text="", width=width, height=height)
        self.video_label.pack(padx=5, pady=5)

        # Barra de estado
        self.status_frame = CTkFrame(self, height=30)
        self.status_frame.pack(fill="x", padx=5, pady=2)

        self.fps_label = CTkLabel(self.status_frame, text="FPS: --", width=80)
        self.fps_label.pack(side="left", padx=5)

        self.hands_label = CTkLabel(self.status_frame, text="Manos: 0", width=80)
        self.hands_label.pack(side="left", padx=5)

        self.status_label = CTkLabel(self.status_frame, text="Listo", width=200)
        self.status_label.pack(side="right", padx=5)
        
        # FPS tracking
        self.last_time = time.time()
        self.frame_count = 0
        self.fps = 0
        
    def update_frame(self, frame: np.ndarray):
        """Update displayed frame."""
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Resize if needed
        h, w = frame_rgb.shape[:2]
        if w != self.width or h != self.height:
            frame_rgb = cv2.resize(frame_rgb, (self.width, self.height))
        
        # Convert to PIL
        image = Image.fromarray(frame_rgb)
        photo = ctk.CTkImage(light_image=image, dark_image=image, size=(self.width, self.height))
        
        self.video_label.configure(image=photo)
        self.video_label.image = photo
        
        # Update FPS
        self.frame_count += 1
        current_time = time.time()
        if current_time - self.last_time >= 1.0:
            self.fps = self.frame_count
            self.frame_count = 0
            self.last_time = current_time
            self.fps_label.configure(text=f"FPS: {self.fps}")
    
    def update_status(self, hands: int = 0, status: str = None):
        """Actualizar indicadores de estado."""
        self.hands_label.configure(text=f"Manos: {hands}")
        if status:
            self.status_label.configure(text=status)


class CaptureModule(CTkFrame):
    """Módulo de captura de datos para grabar muestras de señas."""

    def __init__(self, parent, **kwargs):
        super().__init__(parent, **kwargs)

        self.extractor = None
        self.cap = None
        self.is_capturing = False
        self.is_recording = False
        self.is_previewing = False
        self.current_sign = ""
        self.sample_count = 0
        self.target_samples = 50
        self.frames_per_sample = 30
        self.current_frames = []
        self.auto_capture = True
        self.hand_present_time = 0
        self.hand_absent_time = 0
        self.preview_thread = None
        # Frame validation
        self.last_valid_frame = None
        self.consecutive_empty_frames = 0
        self.max_consecutive_empty = 10  # Max empty frames before resetting sample

        self._create_ui()

    def _create_ui(self):
        """Crear la interfaz de captura."""
        # Panel izquierdo - Controles
        control_panel = CTkFrame(self)
        control_panel.pack(side="left", fill="y", padx=10, pady=10)

        # Título con botón de ayuda
        title_frame = CTkFrame(control_panel, fg_color="transparent")
        title_frame.pack(pady=10, fill="x", padx=10)

        CTkLabel(title_frame, text="📸 Captura de Datos",
                font=ctk.CTkFont(size=20, weight="bold")).pack(side="left")

        # Botón de ayuda (signo de interrogación)
        self.help_btn = CTkButton(title_frame, text="❓", width=35, height=35,
                                  command=self._show_instructions,
                                  fg_color="#6366f1", hover_color="#4f46e5")
        self.help_btn.pack(side="right", padx=5)

        # Entrada del nombre de la seña
        CTkLabel(control_panel, text="Nombre de la Seña:").pack(anchor="w", padx=10, pady=(10, 0))
        self.sign_entry = CTkEntry(control_panel, width=200, placeholder_text="Ingrese el nombre...")
        self.sign_entry.pack(padx=10, pady=5)

        # Muestras por seña
        CTkLabel(control_panel, text="Muestras por Seña:").pack(anchor="w", padx=10, pady=(10, 0))
        samples_frame = CTkFrame(control_panel, fg_color="transparent")
        samples_frame.pack(fill="x", padx=10, pady=5)
        self.samples_entry = CTkEntry(samples_frame, width=80, justify="center")
        self.samples_entry.insert(0, "50")
        self.samples_entry.pack(side="left")
        CTkLabel(samples_frame, text="(mínimo recomendado: 50)").pack(side="left", padx=10)

        # Frames por muestra
        CTkLabel(control_panel, text="Frames por Muestra:").pack(anchor="w", padx=10, pady=(10, 0))
        frames_frame = CTkFrame(control_panel, fg_color="transparent")
        frames_frame.pack(fill="x", padx=10, pady=5)
        self.frames_entry = CTkEntry(frames_frame, width=80, justify="center")
        self.frames_entry.insert(0, "30")
        self.frames_entry.pack(side="left")
        CTkLabel(frames_frame, text="(15-60 recomendado)").pack(side="left", padx=10)

        # Toggle de captura automática
        self.auto_switch = CTkSwitch(control_panel, text="Captura automática",
                                     command=self._toggle_auto_capture)
        self.auto_switch.select()
        self.auto_switch.pack(pady=15)

        # Progreso
        CTkLabel(control_panel, text="Progreso:").pack(anchor="w", padx=10, pady=(10, 0))
        self.progress_bar = CTkProgressBar(control_panel, width=200)
        self.progress_bar.set(0)
        self.progress_bar.pack(padx=10, pady=5)
        self.progress_label = CTkLabel(control_panel, text="0 / 0 muestras")
        self.progress_label.pack()

        # Progreso de frames actual
        self.frame_progress = CTkProgressBar(control_panel, width=200, height=10)
        self.frame_progress.set(0)
        self.frame_progress.pack(padx=10, pady=5)
        self.frame_label = CTkLabel(control_panel, text="0 / 0 frames")
        self.frame_label.pack()

        # Botones
        self.preview_btn = CTkButton(control_panel, text="📷 Vista Previa",
                                     command=self._toggle_preview, width=200,
                                     fg_color="#17a2b8", hover_color="#138496")
        self.preview_btn.pack(pady=10)

        self.start_btn = CTkButton(control_panel, text="▶ Iniciar Captura",
                                   command=self._start_capture, width=200)
        self.start_btn.pack(pady=5)

        self.stop_btn = CTkButton(control_panel, text="⏹ Detener",
                                  command=self._stop_capture, width=200, state="disabled",
                                  fg_color="#dc3545", hover_color="#c82333")
        self.stop_btn.pack(pady=5)

        # Panel derecho - Video
        video_panel = CTkFrame(self)
        video_panel.pack(side="right", fill="both", expand=True, padx=10, pady=10)

        self.video_display = VideoPanel(video_panel, width=640, height=480)
        self.video_display.pack()

    def _show_instructions(self):
        """Mostrar popup con instrucciones de captura."""
        instructions = """Instrucciones de Captura de Datos

1. Ingrese el nombre de la seña que desea capturar

2. Configure la cantidad de muestras y frames deseados

3. Haga clic en 'Iniciar Captura'

4. Realice la seña frente a la cámara

5. Si la captura automática está ACTIVADA:
   • Saque las manos del cuadro para finalizar una muestra
   • Espere el indicador visual
   • Repita el proceso para cada muestra

6. Si la captura automática está DESACTIVADA:
   • Mantenga las manos en el cuadro durante la grabación
   • La muestra se guardará automáticamente al completar los frames

Consejos:
• Asegúrese de tener buena iluminación
• Mantenga las manos dentro del área visible
• Realice movimientos claros y definidos"""

        messagebox.showinfo("❓ Ayuda - Captura de Datos", instructions)
        
    def _toggle_auto_capture(self):
        self.auto_capture = self.auto_switch.get()

    def _toggle_preview(self):
        """Toggle camera preview on/off."""
        if self.is_previewing:
            self._stop_preview()
        else:
            self._start_preview()

    def _start_preview(self):
        """Start camera preview without capturing."""
        # Initialize extractor if needed
        if self.extractor is None:
            try:
                self.extractor = DualHandKeypointsExtractor()
            except Exception as e:
                messagebox.showerror(
                    "Error de inicialización",
                    f"No se pudo inicializar el detector de manos:\n\n{str(e)}"
                )
                return

        # Initialize camera
        if self.cap is None or not self.cap.isOpened():
            self.cap = cv2.VideoCapture(0)

        if not self.cap.isOpened():
            messagebox.showerror(
                "Error de cámara",
                "No se pudo acceder a la cámara.\n\n"
                "Posibles causas:\n"
                "• La cámara está siendo usada por otra aplicación\n"
                "• No hay cámara conectada\n"
                "• Los drivers de la cámara no están instalados"
            )
            return

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, VIDEO_CONFIG['frame_width'])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, VIDEO_CONFIG['frame_height'])

        self.is_previewing = True
        self.preview_btn.configure(text="⏹ Detener Previa", fg_color="#dc3545", hover_color="#c82333")
        self.video_display.update_status(status="Vista previa activa")

        # Start preview thread
        self.preview_thread = threading.Thread(target=self._preview_loop, daemon=True)
        self.preview_thread.start()

    def _stop_preview(self):
        """Stop camera preview."""
        self.is_previewing = False
        self.preview_btn.configure(text="📷 Vista Previa", fg_color="#17a2b8", hover_color="#138496")
        self.video_display.update_status(status="Listo")

    def _preview_loop(self):
        """Preview loop - shows camera with hand detection."""
        consecutive_failures = 0
        max_failures = 30

        while self.is_previewing and not self.is_capturing:
            ret, frame = self.cap.read()
            if not ret:
                consecutive_failures += 1
                if consecutive_failures >= max_failures:
                    self.after(0, self._handle_preview_camera_error)
                    return
                time.sleep(0.03)
                continue

            consecutive_failures = 0
            frame = cv2.flip(frame, 1)

            # Extract features and draw keypoints
            processed_frame, features, info = self.extractor.extract_keypoints(
                frame, draw_keypoints=True, draw_bounding_box=True
            )

            # Draw preview overlay
            h, w = processed_frame.shape[:2]
            cv2.putText(processed_frame, "VISTA PREVIA", (20, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

            # Update video display
            self.video_display.update_frame(processed_frame)
            self.video_display.update_status(
                hands=info['hands_detected'],
                status="Vista previa"
            )

            time.sleep(0.03)

    def _handle_preview_camera_error(self):
        """Handle camera error during preview."""
        self._stop_preview()
        messagebox.showerror(
            "Error de cámara",
            "Se perdió la conexión con la cámara."
        )

    def _start_capture(self):
        """Iniciar la sesión de captura."""
        sign_name = self.sign_entry.get().strip()
        if not sign_name:
            self._show_error("Por favor ingrese un nombre de seña")
            return

        # Validate samples count
        try:
            self.target_samples = int(self.samples_entry.get().strip())
            if self.target_samples < 1:
                raise ValueError("Debe ser mayor a 0")
        except ValueError:
            self._show_error("El número de muestras debe ser un número entero válido (ej: 50)")
            return

        # Validate frames count
        try:
            self.frames_per_sample = int(self.frames_entry.get().strip())
            if self.frames_per_sample < 10:
                raise ValueError("Debe ser al menos 10")
        except ValueError:
            self._show_error("El número de frames debe ser un número entero válido (ej: 30)")
            return

        # Stop preview if running (but keep camera/extractor)
        if self.is_previewing:
            self.is_previewing = False
            time.sleep(0.1)  # Wait for preview thread to stop

        self.current_sign = sign_name
        self.sample_count = 0
        self.current_frames = []
        self.is_capturing = True
        self.is_recording = False

        # Create directory
        sign_dir = DATA_DIR / "raw" / sign_name
        os.makedirs(sign_dir, exist_ok=True)

        # Initialize extractor
        if self.extractor is None:
            try:
                self.extractor = DualHandKeypointsExtractor()
            except Exception as e:
                self.is_capturing = False
                messagebox.showerror(
                    "Error de inicialización",
                    f"No se pudo inicializar el detector de manos:\n\n{str(e)}"
                )
                return

        # Initialize camera
        if self.cap is None or not self.cap.isOpened():
            self.cap = cv2.VideoCapture(0)

        if not self.cap.isOpened():
            self.is_capturing = False
            messagebox.showerror(
                "Error de cámara",
                "No se pudo acceder a la cámara.\n\n"
                "Posibles causas:\n"
                "• La cámara está siendo usada por otra aplicación\n"
                "• No hay cámara conectada\n"
                "• Los drivers de la cámara no están instalados"
            )
            return

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, VIDEO_CONFIG['frame_width'])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, VIDEO_CONFIG['frame_height'])

        # Update UI
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.preview_btn.configure(state="disabled")
        self.progress_bar.set(0)
        self.progress_label.configure(text=f"0 / {self.target_samples} muestras")
        
        # Start capture thread
        self.capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.capture_thread.start()
        
    def _capture_loop(self):
        """Main capture loop."""
        consecutive_failures = 0
        max_failures = 30  # ~1 segundo de fallos consecutivos

        while self.is_capturing and self.sample_count < self.target_samples:
            ret, frame = self.cap.read()
            if not ret:
                consecutive_failures += 1
                if consecutive_failures >= max_failures:
                    self.after(0, self._handle_capture_camera_error)
                    return
                time.sleep(0.03)
                continue

            consecutive_failures = 0
            frame = cv2.flip(frame, 1)
            
            # Extract features
            processed_frame, features, info = self.extractor.extract_keypoints(
                frame, draw_keypoints=False, draw_bounding_box=True
            )
            
            hands_detected = info['hands_detected'] > 0
            
            # Auto-capture logic
            if self.auto_capture:
                self._handle_auto_capture(hands_detected, features)
            
            # Manual recording (if not auto)
            if self.is_recording and not self.auto_capture:
                if isinstance(features, np.ndarray) and features.ndim == 1:
                    # Only add frame if hands detected (features not all zeros)
                    if hands_detected and np.any(features != 0):
                        self.last_valid_frame = features.copy()
                        self.current_frames.append(features.copy())
                        self.consecutive_empty_frames = 0
                        self._update_frame_progress()
                    elif self.last_valid_frame is not None:
                        # Duplicate last valid frame if no hands
                        self.consecutive_empty_frames += 1
                        if self.consecutive_empty_frames < self.max_consecutive_empty:
                            self.current_frames.append(self.last_valid_frame.copy())
                            self._update_frame_progress()
                        else:
                            # Too many empty frames, reset
                            print(f"[!] Demasiados frames sin manos, reiniciando muestra...")
                            self.current_frames = []
                            self.consecutive_empty_frames = 0
                            self.last_valid_frame = None

                    if len(self.current_frames) >= self.frames_per_sample:
                        self._save_sample()
            
            # Draw status overlay
            processed_frame = self._draw_capture_overlay(processed_frame, hands_detected)
            
            # Actualizar visualización de video
            self.video_display.update_frame(processed_frame)
            self.video_display.update_status(
                hands=info['hands_detected'],
                status="Grabando..." if self.is_recording else "Esperando..."
            )
            
            time.sleep(0.03)
        
        self._stop_capture()
        
    def _handle_auto_capture(self, hands_present: bool, features: np.ndarray):
        """Handle auto-capture logic with empty frame validation."""
        current_time = time.time()

        if hands_present:
            self.hand_present_time = current_time
            self.consecutive_empty_frames = 0  # Reset empty counter

            # Start recording if hands present long enough
            if not self.is_recording:
                if current_time - self.hand_absent_time > CAPTURE_CONFIG['hand_presence_threshold']:
                    self.is_recording = True
                    self.current_frames = []
                    self.last_valid_frame = None

            # Record frame - validate features shape
            if self.is_recording:
                if isinstance(features, np.ndarray) and features.ndim == 1:
                    # Check if features contain actual hand data (not all zeros)
                    if np.any(features != 0):
                        self.last_valid_frame = features.copy()
                        self.current_frames.append(features.copy())
                        self._update_frame_progress()

                if len(self.current_frames) >= self.frames_per_sample:
                    self._save_sample()
        else:
            self.hand_absent_time = current_time

            # If recording and hands disappeared briefly, handle empty frames
            if self.is_recording:
                self.consecutive_empty_frames += 1

                # If too many consecutive empty frames, reset the sample
                if self.consecutive_empty_frames >= self.max_consecutive_empty:
                    print(f"[!] Demasiados frames sin manos ({self.consecutive_empty_frames}), reiniciando muestra...")
                    self.current_frames = []
                    self.is_recording = False
                    self.consecutive_empty_frames = 0
                    self.last_valid_frame = None
                # If we have a last valid frame, duplicate it (to maintain continuity)
                elif self.last_valid_frame is not None and len(self.current_frames) < self.frames_per_sample:
                    # Only duplicate if we haven't reached the limit
                    self.current_frames.append(self.last_valid_frame.copy())
                    self._update_frame_progress()

                    if len(self.current_frames) >= self.frames_per_sample:
                        self._save_sample()

                # Stop recording if hands absent long enough
                if current_time - self.hand_present_time > CAPTURE_CONFIG['hand_absence_threshold']:
                    if len(self.current_frames) >= self.frames_per_sample // 2:
                        self._save_sample()
                    else:
                        self.current_frames = []
                    self.is_recording = False
                    self.last_valid_frame = None
                    
    def _save_sample(self):
        """Save current sample with quality validation."""
        if len(self.current_frames) < 5:
            print("[!] Muestra muy corta, descartando...")
            self.current_frames = []
            self.last_valid_frame = None
            return

        # Validate all frames have consistent shape
        try:
            frames_array = np.stack(self.current_frames, axis=0)
        except ValueError as e:
            print(f"[!] Frames con formas inconsistentes, descartando: {e}")
            self.current_frames = []
            self.last_valid_frame = None
            return

        # Validate that frames contain actual hand data
        # Check that at least 50% of frames have non-zero data
        non_empty_frames = np.sum(np.any(frames_array != 0, axis=1))
        empty_ratio = 1 - (non_empty_frames / len(frames_array))

        if empty_ratio > 0.5:
            print(f"[!] Demasiados frames vacíos ({empty_ratio:.0%}), descartando muestra...")
            self.current_frames = []
            self.last_valid_frame = None
            return

        # Check for too many duplicate frames (more than 30% identical)
        unique_frames = len(np.unique(frames_array, axis=0))
        duplicate_ratio = 1 - (unique_frames / len(frames_array))

        if duplicate_ratio > 0.5:
            print(f"[!] Demasiados frames duplicados ({duplicate_ratio:.0%}), descartando muestra...")
            self.current_frames = []
            self.last_valid_frame = None
            return

        # Save to file
        sign_dir = DATA_DIR / "raw" / self.current_sign
        sample_path = sign_dir / f"sample_{self.sample_count:04d}_{datetime.now().strftime('%H%M%S')}.npy"

        np.save(sample_path, frames_array)
        print(f"[OK] Muestra {self.sample_count + 1} guardada ({len(frames_array)} frames, {unique_frames} únicos)")

        self.sample_count += 1
        self.current_frames = []
        self.last_valid_frame = None
        self.is_recording = False
        
        # Update progress
        progress = self.sample_count / self.target_samples
        self.progress_bar.set(progress)
        self.progress_label.configure(text=f"{self.sample_count} / {self.target_samples} muestras")
        self.frame_progress.set(0)
        self.frame_label.configure(text=f"0 / {self.frames_per_sample} frames")
        
    def _update_frame_progress(self):
        """Update frame progress indicator."""
        progress = len(self.current_frames) / self.frames_per_sample
        self.frame_progress.set(progress)
        self.frame_label.configure(text=f"{len(self.current_frames)} / {self.frames_per_sample} frames")
        
    def _draw_capture_overlay(self, frame: np.ndarray, hands_present: bool) -> np.ndarray:
        """Dibujar superposición de estado de captura."""
        h, w = frame.shape[:2]

        # Indicador de grabación
        if self.is_recording:
            cv2.circle(frame, (30, 30), 15, (0, 0, 255), -1)
            cv2.putText(frame, "GRAB", (50, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        # Contador de muestras
        text = f"Muestra {self.sample_count + 1}/{self.target_samples}"
        cv2.putText(frame, text, (w - 250, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # Contador de frames durante grabación
        if self.is_recording:
            frame_text = f"Frame {len(self.current_frames)}/{self.frames_per_sample}"
            cv2.putText(frame, frame_text, (w - 250, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        # Estado de manos
        color = (0, 255, 0) if hands_present else (0, 0, 255)
        status = "Manos Detectadas" if hands_present else "Sin Manos"
        cv2.putText(frame, status, (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        return frame
        
    def _stop_capture(self):
        """Stop the capture session and return to preview."""
        self.is_capturing = False
        self.is_recording = False

        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self.preview_btn.configure(state="normal")

        if self.sample_count > 0:
            self.video_display.update_status(status=f"Guardadas {self.sample_count} muestras")

        # Return to preview mode automatically
        self.after(100, self._start_preview)

    def _handle_capture_camera_error(self):
        """Manejar error de cámara durante la captura."""
        # Stop capture without going back to preview (camera is broken)
        self.is_capturing = False
        self.is_recording = False

        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self.preview_btn.configure(state="normal")
        self.preview_btn.configure(text="📷 Vista Previa", fg_color="#17a2b8", hover_color="#138496")

        messagebox.showerror(
            "Error de cámara",
            "Se perdió la conexión con la cámara.\n\n"
            "La cámara puede haberse desconectado o estar siendo usada por otra aplicación."
        )

    def _show_error(self, message: str):
        """Mostrar mensaje de error."""
        messagebox.showerror("Error", message)
        
    def cleanup(self):
        """Clean up resources."""
        self.is_capturing = False
        self.is_previewing = False
        if self.cap:
            self.cap.release()
        if self.extractor:
            self.extractor.release()


class TrainingModule(CTkFrame):
    """Módulo de entrenamiento con soporte GPU y seguimiento de progreso."""

    def __init__(self, parent, **kwargs):
        super().__init__(parent, **kwargs)

        self.trainer = None
        self.training_thread = None
        self.is_training = False

        self._create_ui()

    def _create_ui(self):
        """Crear la interfaz de entrenamiento."""
        # Panel izquierdo - Configuración
        config_panel = CTkFrame(self)
        config_panel.pack(side="left", fill="y", padx=10, pady=10)

        CTkLabel(config_panel, text="🧠 Entrenamiento",
                font=ctk.CTkFont(size=20, weight="bold")).pack(pady=10)

        # Información del dataset
        info_frame = CTkFrame(config_panel)
        info_frame.pack(fill="x", padx=10, pady=10)

        CTkLabel(info_frame, text="Info del Dataset",
                font=ctk.CTkFont(weight="bold")).pack(anchor="w", padx=5, pady=5)

        self.dataset_label = CTkLabel(info_frame, text="Sin datos cargados")
        self.dataset_label.pack(anchor="w", padx=5, pady=2)

        CTkButton(info_frame, text="🔄 Actualizar", command=self._load_dataset_info,
                 width=100).pack(pady=5)

        # Configuración de entrenamiento
        settings_frame = CTkFrame(config_panel)
        settings_frame.pack(fill="x", padx=10, pady=10)

        CTkLabel(settings_frame, text="Configuración",
                font=ctk.CTkFont(weight="bold")).pack(anchor="w", padx=5, pady=5)

        # Toggle GPU
        self.gpu_switch = CTkSwitch(settings_frame, text="Usar GPU (si disponible)")
        self.gpu_switch.select()
        self.gpu_switch.pack(anchor="w", padx=10, pady=5)

        # Toggle de aumentación
        self.aug_switch = CTkSwitch(settings_frame, text="Aumentación de datos")
        self.aug_switch.select()
        self.aug_switch.pack(anchor="w", padx=10, pady=5)

        # Épocas
        CTkLabel(settings_frame, text="Épocas:").pack(anchor="w", padx=10, pady=(10, 0))
        self.epochs_slider = CTkSlider(settings_frame, from_=50, to=300, number_of_steps=50,
                                       command=self._on_epochs_change)
        self.epochs_slider.set(150)
        self.epochs_slider.pack(padx=10, pady=5)
        self.epochs_label = CTkLabel(settings_frame, text="150 épocas")
        self.epochs_label.pack()

        # Nombre del modelo
        CTkLabel(settings_frame, text="Nombre del Modelo:").pack(anchor="w", padx=10, pady=(10, 0))
        self.model_entry = CTkEntry(settings_frame, width=200)
        self.model_entry.insert(0, "modelo_lenguaje_senas")
        self.model_entry.pack(padx=10, pady=5)

        # Botón de entrenar
        self.train_btn = CTkButton(config_panel, text="🚀 Iniciar Entrenamiento",
                                   command=self._start_training, width=200,
                                   fg_color="#28a745", hover_color="#218838")
        self.train_btn.pack(pady=20)

        self.stop_btn = CTkButton(config_panel, text="⏹ Detener Entrenamiento",
                                  command=self._stop_training, width=200,
                                  state="disabled", fg_color="#dc3545", hover_color="#c82333")
        self.stop_btn.pack(pady=5)

        # Panel derecho - Progreso y logs
        progress_panel = CTkFrame(self)
        progress_panel.pack(side="right", fill="both", expand=True, padx=10, pady=10)

        # Sección de progreso
        CTkLabel(progress_panel, text="Progreso del Entrenamiento",
                font=ctk.CTkFont(weight="bold")).pack(anchor="w", padx=10, pady=10)

        # Progreso general
        self.overall_progress = CTkProgressBar(progress_panel, width=400)
        self.overall_progress.set(0)
        self.overall_progress.pack(padx=10, pady=5)
        self.overall_label = CTkLabel(progress_panel, text="Época 0 / 0")
        self.overall_label.pack()

        # Display de métricas
        metrics_frame = CTkFrame(progress_panel)
        metrics_frame.pack(fill="x", padx=10, pady=10)

        self.acc_label = CTkLabel(metrics_frame, text="Precisión: --", width=150)
        self.acc_label.pack(side="left", padx=10)

        self.val_acc_label = CTkLabel(metrics_frame, text="Prec. Val: --", width=150)
        self.val_acc_label.pack(side="left", padx=10)

        self.loss_label = CTkLabel(metrics_frame, text="Pérdida: --", width=150)
        self.loss_label.pack(side="left", padx=10)

        # Salida de log
        CTkLabel(progress_panel, text="Registro de Entrenamiento",
                font=ctk.CTkFont(weight="bold")).pack(anchor="w", padx=10, pady=10)

        self.log_text = CTkTextbox(progress_panel, width=500, height=300)
        self.log_text.pack(fill="both", expand=True, padx=10, pady=5)

        # Cargar información inicial del dataset
        self._load_dataset_info()
        
    def _on_epochs_change(self, value):
        self.epochs_label.configure(text=f"{int(value)} épocas")
        
    def _load_dataset_info(self):
        """Cargar y mostrar información del dataset."""
        raw_dir = DATA_DIR / "raw"
        if not raw_dir.exists():
            self.dataset_label.configure(text="Directorio de datos no encontrado")
            return

        sign_dirs = [d for d in raw_dir.iterdir() if d.is_dir()]
        total_samples = 0

        info_lines = []
        for sign_dir in sorted(sign_dirs):
            samples = list(sign_dir.glob("*.npy"))
            total_samples += len(samples)
            info_lines.append(f"  {sign_dir.name}: {len(samples)} muestras")

        text = f"Señas: {len(sign_dirs)} | Muestras: {total_samples}\n"
        text += "\n".join(info_lines[:5])
        if len(info_lines) > 5:
            text += f"\n  ... y {len(info_lines) - 5} más"

        self.dataset_label.configure(text=text)
        
    def _start_training(self):
        """Iniciar el proceso de entrenamiento."""
        # Verificar datos
        raw_dir = DATA_DIR / "raw"
        if not raw_dir.exists() or not any(raw_dir.iterdir()):
            self._log("Error: No se encontraron datos de entrenamiento. Capture datos primero.")
            return

        # Verificar nombre del modelo
        model_name = self.model_entry.get().strip()
        if not model_name:
            messagebox.showerror(
                "Nombre inválido",
                "Por favor ingrese un nombre para el modelo."
            )
            return

        # Verificar caracteres válidos
        import re
        if not re.match(r'^[a-zA-Z0-9_-]+$', model_name):
            messagebox.showerror(
                "Nombre inválido",
                "El nombre del modelo solo puede contener letras, números, guiones y guiones bajos."
            )
            return

        # Verificar si el modelo ya existe
        model_dir = MODELS_DIR / model_name
        if model_dir.exists():
            response = messagebox.askyesno(
                "Modelo existente",
                f"Ya existe un modelo con el nombre '{model_name}'.\n\n"
                "¿Desea sobrescribirlo?\n\n"
                "Nota: Esto eliminará el modelo anterior."
            )
            if not response:
                return
            # Eliminar modelo existente
            import shutil
            try:
                shutil.rmtree(model_dir)
                self._log(f"Modelo anterior '{model_name}' eliminado.")
            except Exception as e:
                messagebox.showerror("Error", f"No se pudo eliminar el modelo anterior:\n{e}")
                return

        self.is_training = True
        self.train_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")

        # Start training thread
        self.training_thread = threading.Thread(target=self._training_loop, daemon=True)
        self.training_thread.start()
        
    def _training_loop(self):
        """Training loop in separate thread."""
        try:
            # Create callback for UI updates
            class UICallback(TrainingCallback):
                def __init__(self, module):
                    self.module = module
                    self.total_epochs = 0
                    
                def on_training_start(self, total_epochs):
                    self.total_epochs = total_epochs
                    self.module._log(f"Iniciando entrenamiento por {total_epochs} épocas...")

                def on_epoch_end(self, epoch, logs):
                    self.module.after(0, self.module._update_progress, epoch, self.total_epochs, logs)

                def on_training_end(self, history):
                    self.module._log("¡Entrenamiento completado!")
            
            # Initialize trainer
            self.trainer = Trainer(
                use_gpu=self.gpu_switch.get(),
                use_augmentation=self.aug_switch.get(),
                callback=UICallback(self)
            )
            
            self._log(f"GPU Configuration: {self.trainer.get_gpu_info()}")
            
            # Run training
            model_name = self.model_entry.get() or "sign_language_model"
            epochs = int(self.epochs_slider.get())
            
            results = self.trainer.full_training_pipeline(
                model_name=model_name,
                epochs=epochs
            )
            
            # Mostrar resultados
            self._log("\n" + "=" * 50)
            self._log("RESULTADOS DEL ENTRENAMIENTO")
            self._log("=" * 50)
            self._log(f"Precisión Final: {results['evaluation']['metrics']['accuracy']:.2%}")
            self._log(f"Precisión Top-3: {results['evaluation']['metrics']['top_3_accuracy']:.2%}")
            self._log(f"Modelo guardado en: {MODELS_DIR / f'{model_name}.keras'}")

        except Exception as e:
            self._log(f"Error de entrenamiento: {str(e)}")
        finally:
            self.is_training = False
            self.after(0, self._training_finished)
            
    def _update_progress(self, epoch: int, total_epochs: int, logs: Dict):
        """Actualizar indicadores de progreso."""
        progress = epoch / total_epochs
        self.overall_progress.set(progress)
        self.overall_label.configure(text=f"Época {epoch} / {total_epochs}")

        acc = logs.get('accuracy', 0)
        val_acc = logs.get('val_accuracy', 0)
        loss = logs.get('loss', 0)

        self.acc_label.configure(text=f"Precisión: {acc:.2%}")
        self.val_acc_label.configure(text=f"Prec. Val: {val_acc:.2%}")
        self.loss_label.configure(text=f"Pérdida: {loss:.4f}")

        self._log(f"Época {epoch}: prec={acc:.4f}, prec_val={val_acc:.4f}, pérdida={loss:.4f}")
        
    def _training_finished(self):
        """Called when training finishes."""
        self.train_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        
    def _stop_training(self):
        """Detener entrenamiento."""
        self.is_training = False
        self._log("Deteniendo entrenamiento...")
        
    def _log(self, message: str):
        """Add message to log."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.log_text.insert("end", f"[{timestamp}] {message}\n")
        self.log_text.see("end")


class TranslationModule(CTkFrame):
    """Módulo de traducción en tiempo real."""

    def __init__(self, parent, **kwargs):
        super().__init__(parent, **kwargs)

        self.translator = None
        self.cap = None
        self.extractor = None
        self.is_running = False
        self.is_previewing = False
        self.preview_thread = None

        self._create_ui()

    def _create_ui(self):
        """Crear la interfaz de traducción."""
        # Panel izquierdo - Controles
        control_panel = CTkFrame(self, width=250)
        control_panel.pack(side="left", fill="y", padx=10, pady=10)
        control_panel.pack_propagate(False)

        CTkLabel(control_panel, text="🤟 Traducción",
                font=ctk.CTkFont(size=20, weight="bold")).pack(pady=10)

        # Selección de modelo
        CTkLabel(control_panel, text="Modelo:").pack(anchor="w", padx=10, pady=(10, 0))

        self.model_var = ctk.StringVar(value="Seleccionar modelo...")
        self.model_menu = CTkOptionMenu(control_panel, variable=self.model_var,
                                        values=self._get_available_models(),
                                        width=200)
        self.model_menu.pack(padx=10, pady=5)

        CTkButton(control_panel, text="🔄 Actualizar Modelos",
                 command=self._refresh_models, width=150).pack(pady=5)

        # Botón ver métricas del modelo
        CTkButton(control_panel, text="📊 Ver Métricas",
                 command=self._show_model_metrics, width=150,
                 fg_color="#6f42c1", hover_color="#5a32a3").pack(pady=5)

        # Botón de vista previa
        self.preview_btn = CTkButton(control_panel, text="📷 Vista Previa",
                                     command=self._toggle_preview, width=200,
                                     fg_color="#17a2b8", hover_color="#138496")
        self.preview_btn.pack(pady=10)

        # Botones Iniciar/Detener
        self.start_btn = CTkButton(control_panel, text="▶ Iniciar Traducción",
                                   command=self._start_translation, width=200,
                                   fg_color="#28a745", hover_color="#218838")
        self.start_btn.pack(pady=10)

        self.stop_btn = CTkButton(control_panel, text="⏹ Detener",
                                  command=self._stop_translation, width=200,
                                  state="disabled", fg_color="#dc3545", hover_color="#c82333")
        self.stop_btn.pack(pady=5)

        # Botón limpiar oración
        CTkButton(control_panel, text="🗑 Limpiar Oración",
                 command=self._clear_sentence, width=150).pack(pady=10)

        # Toggle de corrección gramatical
        grammar_frame = CTkFrame(control_panel, fg_color="transparent")
        grammar_frame.pack(pady=10, fill="x", padx=10)

        CTkLabel(grammar_frame, text="Corrección Gramatical:",
                font=ctk.CTkFont(size=12)).pack(anchor="w")

        self.grammar_correction_var = ctk.BooleanVar(value=True)
        self.grammar_switch = ctk.CTkSwitch(
            grammar_frame,
            text="Activada",
            variable=self.grammar_correction_var,
            command=self._toggle_grammar_correction,
            onvalue=True,
            offvalue=False
        )
        self.grammar_switch.pack(anchor="w", pady=5)

        # Toggle de TTS (Texto a Voz)
        tts_frame = CTkFrame(control_panel, fg_color="transparent")
        tts_frame.pack(pady=10, fill="x", padx=10)

        CTkLabel(tts_frame, text="Texto a Voz (TTS):",
                font=ctk.CTkFont(size=12)).pack(anchor="w")

        self.tts_var = ctk.BooleanVar(value=True)
        self.tts_switch = ctk.CTkSwitch(
            tts_frame,
            text="Activado",
            variable=self.tts_var,
            command=self._toggle_tts,
            onvalue=True,
            offvalue=False
        )
        self.tts_switch.pack(anchor="w", pady=5)

        # Botón para hablar oración actual
        self.speak_btn = CTkButton(control_panel, text="🔊 Hablar Oración",
                                   command=self._speak_sentence, width=150,
                                   fg_color="#17a2b8", hover_color="#138496")
        self.speak_btn.pack(pady=5)

        # Display de traducción actual
        CTkLabel(control_panel, text="Seña Actual:",
                font=ctk.CTkFont(weight="bold")).pack(anchor="w", padx=10, pady=(20, 5))

        self.current_sign_label = CTkLabel(control_panel, text="--",
                                           font=ctk.CTkFont(size=24, weight="bold"),
                                           text_color="#28a745")
        self.current_sign_label.pack(pady=5)

        self.confidence_label = CTkLabel(control_panel, text="Confianza: --")
        self.confidence_label.pack()

        # Panel derecho - Video y oración
        video_panel = CTkFrame(self)
        video_panel.pack(side="right", fill="both", expand=True, padx=10, pady=10)

        # Display de video
        self.video_display = VideoPanel(video_panel, width=640, height=400)
        self.video_display.pack()

        # Display de oración
        sentence_frame = CTkFrame(video_panel)
        sentence_frame.pack(fill="x", padx=10, pady=10)

        # Oración original (LSC)
        CTkLabel(sentence_frame, text="Señas detectadas (LSC):",
                font=ctk.CTkFont(weight="bold")).pack(anchor="w", padx=10, pady=(5, 2))

        self.raw_sentence_text = CTkTextbox(sentence_frame, height=40, width=600,
                                            text_color="gray")
        self.raw_sentence_text.pack(fill="x", padx=10, pady=(0, 5))

        # Oración corregida (Español)
        CTkLabel(sentence_frame, text="Traducción (Español):",
                font=ctk.CTkFont(weight="bold")).pack(anchor="w", padx=10, pady=(5, 2))

        self.sentence_text = CTkTextbox(sentence_frame, height=50, width=600,
                                        font=ctk.CTkFont(size=14))
        self.sentence_text.pack(fill="x", padx=10, pady=(0, 5))
        
    def _get_available_models(self) -> list:
        """Obtener lista de modelos disponibles."""
        models = []
        if MODELS_DIR.exists():
            # New structure: look for model folders
            for folder in MODELS_DIR.iterdir():
                if folder.is_dir():
                    model_file = folder / f"{folder.name}.h5"
                    if model_file.exists():
                        models.append(folder.name)

            # Legacy: also check for .h5 files in root (old structure)
            for f in MODELS_DIR.glob("*.h5"):
                model_name = f.stem
                # Exclude _best files and already found models
                if not model_name.endswith("_best") and model_name not in models:
                    models.append(model_name)

        return sorted(models) if models else ["Sin modelos disponibles"]
        
    def _refresh_models(self):
        """Refresh model list."""
        models = self._get_available_models()
        self.model_menu.configure(values=models)

    def _show_model_metrics(self):
        """Mostrar ventana con métricas del modelo seleccionado."""
        model_name = self.model_var.get()
        if model_name in ["Seleccionar modelo...", "Sin modelos disponibles"]:
            messagebox.showwarning("Advertencia", "Por favor seleccione un modelo primero.")
            return

        # Buscar archivo de resultados (new folder structure first, then legacy)
        model_dir = MODELS_DIR / model_name
        results_path = model_dir / f"{model_name}_results.json"

        if not results_path.exists():
            # Try legacy structure
            results_path = MODELS_DIR / f"{model_name}_results.json"

        if not results_path.exists():
            messagebox.showwarning("Advertencia",
                f"No se encontraron métricas para el modelo '{model_name}'.\n\n"
                f"El archivo '{model_name}_results.json' no existe.\n"
                "Las métricas se generan automáticamente al entrenar un modelo.")
            return

        # Cargar resultados
        try:
            with open(results_path, 'r') as f:
                results = json.load(f)
        except Exception as e:
            messagebox.showerror("Error", f"Error al cargar métricas: {str(e)}")
            return

        # Crear ventana de métricas
        metrics_window = ctk.CTkToplevel(self)
        metrics_window.title(f"📊 Métricas del Modelo: {model_name}")
        metrics_window.geometry("600x700")
        metrics_window.transient(self.winfo_toplevel())
        metrics_window.grab_set()

        # Contenedor principal con scroll
        main_frame = CTkFrame(metrics_window)
        main_frame.pack(fill="both", expand=True, padx=15, pady=15)

        # Título
        CTkLabel(main_frame, text=f"📊 Métricas del Modelo",
                font=ctk.CTkFont(size=20, weight="bold")).pack(pady=(0, 5))
        CTkLabel(main_frame, text=model_name,
                font=ctk.CTkFont(size=14), text_color="gray").pack(pady=(0, 15))

        # Sección de métricas principales
        metrics_frame = CTkFrame(main_frame)
        metrics_frame.pack(fill="x", padx=10, pady=5)

        CTkLabel(metrics_frame, text="Métricas de Evaluación",
                font=ctk.CTkFont(size=14, weight="bold")).pack(anchor="w", padx=10, pady=5)

        evaluation = results.get('evaluation', {})
        metrics = evaluation.get('metrics', {})

        # Mostrar métricas principales con colores
        metrics_grid = CTkFrame(metrics_frame, fg_color="transparent")
        metrics_grid.pack(fill="x", padx=10, pady=5)

        accuracy = metrics.get('accuracy', 0)
        top3 = metrics.get('top_3_accuracy', 0)
        top5 = metrics.get('top_5_accuracy', 0)

        # Accuracy con color según valor
        acc_color = "#28a745" if accuracy >= 0.8 else "#ffc107" if accuracy >= 0.6 else "#dc3545"

        acc_frame = CTkFrame(metrics_grid, fg_color=acc_color, corner_radius=10)
        acc_frame.pack(side="left", padx=5, pady=5, expand=True, fill="x")
        CTkLabel(acc_frame, text="Precisión", font=ctk.CTkFont(size=12),
                text_color="white").pack(pady=(8, 0))
        CTkLabel(acc_frame, text=f"{accuracy:.1%}", font=ctk.CTkFont(size=24, weight="bold"),
                text_color="white").pack(pady=(0, 8))

        top3_frame = CTkFrame(metrics_grid, fg_color="#17a2b8", corner_radius=10)
        top3_frame.pack(side="left", padx=5, pady=5, expand=True, fill="x")
        CTkLabel(top3_frame, text="Top-3", font=ctk.CTkFont(size=12),
                text_color="white").pack(pady=(8, 0))
        CTkLabel(top3_frame, text=f"{top3:.1%}", font=ctk.CTkFont(size=24, weight="bold"),
                text_color="white").pack(pady=(0, 8))

        top5_frame = CTkFrame(metrics_grid, fg_color="#6c757d", corner_radius=10)
        top5_frame.pack(side="left", padx=5, pady=5, expand=True, fill="x")
        CTkLabel(top5_frame, text="Top-5", font=ctk.CTkFont(size=12),
                text_color="white").pack(pady=(8, 0))
        CTkLabel(top5_frame, text=f"{top5:.1%}", font=ctk.CTkFont(size=24, weight="bold"),
                text_color="white").pack(pady=(0, 8))

        # Información del entrenamiento
        info_frame = CTkFrame(main_frame)
        info_frame.pack(fill="x", padx=10, pady=10)

        CTkLabel(info_frame, text="Información del Entrenamiento",
                font=ctk.CTkFont(size=14, weight="bold")).pack(anchor="w", padx=10, pady=5)

        info_text = f"""  • Clases (señas): {results.get('num_classes', 'N/A')}
  • Muestras de entrenamiento: {results.get('training_samples', 'N/A')}
  • Muestras de validación: {results.get('validation_samples', 'N/A')}
  • Muestras de prueba: {results.get('test_samples', 'N/A')}
  • Longitud de secuencia: {results.get('sequence_length', 'N/A')} frames
  • Dimensión de características: {results.get('feature_dim', 'N/A')}
  • Duración: {results.get('duration_seconds', 0):.1f} segundos"""

        CTkLabel(info_frame, text=info_text, justify="left",
                font=ctk.CTkFont(size=12)).pack(anchor="w", padx=10, pady=5)

        # Reporte de clasificación por seña
        report_frame = CTkFrame(main_frame)
        report_frame.pack(fill="both", expand=True, padx=10, pady=10)

        CTkLabel(report_frame, text="Rendimiento por Seña",
                font=ctk.CTkFont(size=14, weight="bold")).pack(anchor="w", padx=10, pady=5)

        # Crear área de texto con scroll para el reporte
        report_text = CTkTextbox(report_frame, height=200, font=ctk.CTkFont(family="Courier", size=11))
        report_text.pack(fill="both", expand=True, padx=10, pady=5)

        # Formatear reporte de clasificación
        classification_report = evaluation.get('classification_report', {})
        report_lines = ["Seña                  Precisión  Recall  F1-Score  Muestras",
                       "-" * 60]

        for sign_name, metrics_data in classification_report.items():
            if sign_name not in ['accuracy', 'macro avg', 'weighted avg']:
                if isinstance(metrics_data, dict):
                    precision = metrics_data.get('precision', 0)
                    recall = metrics_data.get('recall', 0)
                    f1 = metrics_data.get('f1-score', 0)
                    support = metrics_data.get('support', 0)
                    report_lines.append(
                        f"{sign_name:<20}  {precision:>8.2%}  {recall:>6.2%}  {f1:>8.2%}  {support:>8}"
                    )

        # Agregar promedios
        report_lines.append("-" * 60)
        if 'macro avg' in classification_report:
            avg = classification_report['macro avg']
            report_lines.append(
                f"{'Promedio Macro':<20}  {avg.get('precision', 0):>8.2%}  "
                f"{avg.get('recall', 0):>6.2%}  {avg.get('f1-score', 0):>8.2%}"
            )
        if 'weighted avg' in classification_report:
            avg = classification_report['weighted avg']
            report_lines.append(
                f"{'Promedio Ponderado':<20}  {avg.get('precision', 0):>8.2%}  "
                f"{avg.get('recall', 0):>6.2%}  {avg.get('f1-score', 0):>8.2%}"
            )

        report_text.insert("1.0", "\n".join(report_lines))
        report_text.configure(state="disabled")

        # Botón cerrar
        CTkButton(main_frame, text="Cerrar", command=metrics_window.destroy,
                 width=120).pack(pady=15)

    def _toggle_preview(self):
        """Toggle camera preview on/off."""
        if self.is_previewing:
            self._stop_preview()
        else:
            self._start_preview()

    def _start_preview(self):
        """Start camera preview without translation."""
        # Initialize extractor if needed
        if self.extractor is None:
            try:
                self.extractor = DualHandKeypointsExtractor()
            except Exception as e:
                messagebox.showerror(
                    "Error de inicialización",
                    f"No se pudo inicializar el detector de manos:\n\n{str(e)}"
                )
                return

        # Initialize camera
        if self.cap is None or not self.cap.isOpened():
            self.cap = cv2.VideoCapture(0)

        if not self.cap.isOpened():
            messagebox.showerror(
                "Error de cámara",
                "No se pudo acceder a la cámara.\n\n"
                "Posibles causas:\n"
                "• La cámara está siendo usada por otra aplicación\n"
                "• No hay cámara conectada\n"
                "• Los drivers de la cámara no están instalados"
            )
            return

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, VIDEO_CONFIG['frame_width'])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, VIDEO_CONFIG['frame_height'])

        self.is_previewing = True
        self.preview_btn.configure(text="⏹ Detener Previa", fg_color="#dc3545", hover_color="#c82333")
        self.video_display.update_status(status="Vista previa activa")

        # Start preview thread
        self.preview_thread = threading.Thread(target=self._preview_loop, daemon=True)
        self.preview_thread.start()

    def _stop_preview(self):
        """Stop camera preview."""
        self.is_previewing = False
        self.preview_btn.configure(text="📷 Vista Previa", fg_color="#17a2b8", hover_color="#138496")
        self.video_display.update_status(status="Listo")

    def _preview_loop(self):
        """Preview loop - shows camera with hand detection."""
        consecutive_failures = 0
        max_failures = 30

        while self.is_previewing and not self.is_running:
            ret, frame = self.cap.read()
            if not ret:
                consecutive_failures += 1
                if consecutive_failures >= max_failures:
                    self.after(0, self._handle_preview_camera_error)
                    return
                time.sleep(0.03)
                continue

            consecutive_failures = 0
            frame = cv2.flip(frame, 1)

            # Extract features and draw keypoints
            processed_frame, features, info = self.extractor.extract_keypoints(
                frame, draw_keypoints=True, draw_bounding_box=True
            )

            # Draw preview overlay
            h, w = processed_frame.shape[:2]
            cv2.putText(processed_frame, "VISTA PREVIA", (20, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

            # Update video display
            self.video_display.update_frame(processed_frame)
            self.video_display.update_status(
                hands=info['hands_detected'],
                status="Vista previa"
            )

            time.sleep(0.03)

    def _handle_preview_camera_error(self):
        """Handle camera error during preview."""
        self._stop_preview()
        messagebox.showerror(
            "Error de cámara",
            "Se perdió la conexión con la cámara."
        )

    def _start_translation(self):
        """Iniciar traducción en tiempo real."""
        model_name = self.model_var.get()
        if model_name in ["Seleccionar modelo...", "Sin modelos disponibles"]:
            messagebox.showwarning(
                "Modelo no seleccionado",
                "Por favor seleccione un modelo entrenado antes de iniciar la traducción.\n\n"
                "Si no hay modelos disponibles, primero debe:\n"
                "1. Capturar datos de señas\n"
                "2. Entrenar un modelo"
            )
            return

        # Stop preview if running (but keep camera/extractor)
        if self.is_previewing:
            self.is_previewing = False
            time.sleep(0.1)  # Wait for preview thread to stop

        # Find model file (new folder structure first, then legacy)
        model_dir = MODELS_DIR / model_name
        model_path = model_dir / f"{model_name}.h5"

        if not model_path.exists():
            # Try legacy structure
            model_path = MODELS_DIR / f"{model_name}.h5"
            if not model_path.exists():
                model_path = MODELS_DIR / f"{model_name}.keras"

        # Sign map - check in model folder first, then data folder
        sign_map_path = model_dir / f"{model_name}_results.json" if model_dir.exists() else None
        if sign_map_path and sign_map_path.exists():
            # Load sign map from results file
            pass  # Will be handled by translator
        else:
            sign_map_path = DATA_DIR / "sign_map.json"

        if not model_path.exists():
            messagebox.showerror(
                "Modelo no encontrado",
                f"No se encontró el archivo del modelo:\n{model_path}\n\n"
                "El modelo puede haber sido eliminado o movido."
            )
            return

        if not sign_map_path.exists():
            messagebox.showerror(
                "Mapa de señas no encontrado",
                f"No se encontró el archivo de mapeo de señas:\n{sign_map_path}\n\n"
                "Este archivo se genera automáticamente al entrenar un modelo.\n"
                "Por favor, vuelva a entrenar el modelo."
            )
            return

        # Initialize translator with grammar correction and TTS settings
        try:
            self.translator = SignLanguageTranslator(
                model_path=model_path,
                sign_map_path=sign_map_path,
                use_grammar_correction=self.grammar_correction_var.get(),
                use_tts=self.tts_var.get()
            )
        except Exception as e:
            messagebox.showerror(
                "Error al cargar modelo",
                f"No se pudo cargar el modelo de traducción:\n{str(e)}"
            )
            return

        # Initialize camera (reuse if already open from preview)
        if self.cap is None or not self.cap.isOpened():
            self.cap = cv2.VideoCapture(0)

        if not self.cap.isOpened():
            messagebox.showerror(
                "Error de cámara",
                "No se pudo acceder a la cámara.\n\n"
                "Posibles causas:\n"
                "• La cámara está siendo usada por otra aplicación\n"
                "• No hay cámara conectada\n"
                "• Los drivers de la cámara no están instalados"
            )
            if self.translator:
                self.translator.release()
                self.translator = None
            return

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, VIDEO_CONFIG['frame_width'])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, VIDEO_CONFIG['frame_height'])

        self.is_running = True
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.preview_btn.configure(state="disabled")

        # Start translation thread
        self.translation_thread = threading.Thread(target=self._translation_loop, daemon=True)
        self.translation_thread.start()
        
    def _translation_loop(self):
        """Translation loop."""
        consecutive_failures = 0
        max_failures = 30  # ~1 segundo de fallos consecutivos

        while self.is_running:
            ret, frame = self.cap.read()
            if not ret:
                consecutive_failures += 1
                if consecutive_failures >= max_failures:
                    self.after(0, self._handle_camera_error)
                    break
                time.sleep(0.03)
                continue

            consecutive_failures = 0  # Reset en lectura exitosa
            frame = cv2.flip(frame, 1)

            try:
                processed_frame, translation, info = self.translator.process_frame(frame)

                # Update video
                self.video_display.update_frame(processed_frame)
                self.video_display.update_status(hands=info['hands_detected'])

                # Update translation display
                if translation:
                    self.after(0, self._update_translation, translation)

                # Update sentence
                sentence = self.translator.get_current_sentence()
                self.after(0, self._update_sentence, sentence)

            except Exception as e:
                print(f"Error en procesamiento: {e}")

            time.sleep(0.03)

    def _handle_camera_error(self):
        """Manejar error de cámara durante la traducción."""
        self._stop_translation()
        messagebox.showerror(
            "Error de cámara",
            "Se perdió la conexión con la cámara.\n\n"
            "La cámara puede haberse desconectado o estar siendo usada por otra aplicación."
        )
            
    def _update_translation(self, translation):
        """Actualizar display de traducción."""
        self.current_sign_label.configure(text=translation.sign)
        self.confidence_label.configure(text=f"Confianza: {translation.confidence:.1%}")
        
    def _update_sentence(self, sentence: str):
        """Update sentence display with both raw and corrected versions."""
        # Get raw sentence (without correction)
        raw_sentence = self.translator.get_raw_sentence() if self.translator else ""

        # Update raw sentence display
        self.raw_sentence_text.delete("1.0", "end")
        self.raw_sentence_text.insert("1.0", raw_sentence)

        # Update corrected sentence display
        self.sentence_text.delete("1.0", "end")
        self.sentence_text.insert("1.0", sentence)
        
    def _clear_sentence(self):
        """Clear the current sentence."""
        if self.translator:
            self.translator.clear_sentence()
        self.sentence_text.delete("1.0", "end")
        self.raw_sentence_text.delete("1.0", "end")

    def _toggle_grammar_correction(self):
        """Toggle grammar correction on/off."""
        enabled = self.grammar_correction_var.get()
        self.grammar_switch.configure(text="Activada" if enabled else "Desactivada")

        if self.translator:
            self.translator.set_grammar_correction(enabled)
            # Update current sentence display
            sentence = self.translator.get_current_sentence()
            self._update_sentence(sentence)

    def _toggle_tts(self):
        """Toggle text-to-speech on/off."""
        enabled = self.tts_var.get()
        self.tts_switch.configure(text="Activado" if enabled else "Desactivado")

        if self.translator:
            self.translator.set_tts(enabled)

    def _speak_sentence(self):
        """Speak the current sentence."""
        if self.translator:
            sentence = self.translator.get_current_sentence()
            if sentence:
                self.translator.speak_text(sentence)
            else:
                messagebox.showinfo("Info", "No hay oración para reproducir.")
        else:
            messagebox.showwarning("Advertencia", "Inicie la traducción primero.")

    def _stop_translation(self):
        """Stop translation."""
        self.is_running = False

        if self.cap:
            self.cap.release()
            self.cap = None
        if self.translator:
            self.translator.stop_speaking()  # Stop TTS
            self.translator.release()
            self.translator = None

        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self.preview_btn.configure(state="normal")
        self.preview_btn.configure(text="📷 Vista Previa", fg_color="#17a2b8", hover_color="#138496")

    def cleanup(self):
        """Clean up resources."""
        self.is_previewing = False
        self._stop_translation()


class MainApp(CTk):
    """Ventana principal de la aplicación."""

    def __init__(self):
        super().__init__()

        self.title("🤟 Traductor de Lenguaje de Señas")
        self.geometry(f"{UI_CONFIG['window_width']}x{UI_CONFIG['window_height']}")

        # Configurar grid
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self._create_ui()

    def _create_ui(self):
        """Crear la interfaz principal."""
        # Encabezado
        header = CTkFrame(self, height=60)
        header.pack(fill="x", padx=10, pady=10)

        CTkLabel(header, text="🤟 Traductor de Lenguaje de Señas",
                font=ctk.CTkFont(size=28, weight="bold")).pack(side="left", padx=20)

        # Indicador GPU
        gpu_status = "🟢 GPU" if self._check_gpu() else "🔴 CPU"
        CTkLabel(header, text=gpu_status,
                font=ctk.CTkFont(size=14)).pack(side="right", padx=20)

        # Vista de pestañas
        self.tabview = CTkTabview(self)
        self.tabview.pack(fill="both", expand=True, padx=10, pady=10)

        # Crear pestañas
        self.capture_tab = self.tabview.add("📸 Captura")
        self.training_tab = self.tabview.add("🧠 Entrenamiento")
        self.translation_tab = self.tabview.add("🤟 Traducción")

        # Agregar módulos a las pestañas
        self.capture_module = CaptureModule(self.capture_tab)
        self.capture_module.pack(fill="both", expand=True)

        self.training_module = TrainingModule(self.training_tab)
        self.training_module.pack(fill="both", expand=True)

        self.translation_module = TranslationModule(self.translation_tab)
        self.translation_module.pack(fill="both", expand=True)

        # Pie de página
        footer = CTkFrame(self, height=30)
        footer.pack(fill="x", padx=10, pady=5)

        CTkLabel(footer, text="Traductor de Lenguaje de Señas v2.0 | Soporte Dual-Hand",
                font=ctk.CTkFont(size=11), text_color="gray").pack(side="left", padx=10)
        
    def _check_gpu(self) -> bool:
        """Check if GPU is available."""
        try:
            import tensorflow as tf
            return len(tf.config.list_physical_devices('GPU')) > 0
        except:
            return False
        
    def on_closing(self):
        """Handle window close."""
        self.capture_module.cleanup()
        self.translation_module.cleanup()
        self.destroy()


def main():
    """Main entry point."""
    app = MainApp()
    app.protocol("WM_DELETE_WINDOW", app.on_closing)
    app.mainloop()


if __name__ == "__main__":
    main()
