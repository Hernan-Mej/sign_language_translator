"""
Dual-Hand KeyPoints Extractor for sign language recognition.
Extracts comprehensive features from both hands including spatial, geometric,
temporal, and inter-hand relationship features.

Updated for MediaPipe Tasks API (0.10.20+)
"""

import cv2
import numpy as np
from typing import Tuple, Optional, List, Dict
from collections import deque
from dataclasses import dataclass
import time
import os
from pathlib import Path
import urllib.request

# MediaPipe Tasks imports
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

try:
    from ..config import MEDIAPIPE_CONFIG, FEATURE_CONFIG_DUAL_HAND, VIDEO_CONFIG
except ImportError:
    try:
        from .config import MEDIAPIPE_CONFIG, FEATURE_CONFIG_DUAL_HAND, VIDEO_CONFIG
    except ImportError:
        from config import MEDIAPIPE_CONFIG, FEATURE_CONFIG_DUAL_HAND, VIDEO_CONFIG


# Model download URL and path
HAND_LANDMARKER_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
MODEL_DIR = Path(__file__).parent.parent.parent / "models" / "mediapipe"


@dataclass
class HandData:
    """Data class for storing hand information."""
    landmarks: np.ndarray
    handedness: str
    confidence: float
    bounding_box: Tuple[int, int, int, int]


def _download_model_if_needed() -> Path:
    """Download hand landmarker model if not present."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / "hand_landmarker.task"

    # Minimum expected file size (~7.5MB)
    MIN_FILE_SIZE = 7 * 1024 * 1024

    # Check if file exists and is valid (not corrupted/incomplete)
    if model_path.exists():
        file_size = model_path.stat().st_size
        if file_size < MIN_FILE_SIZE:
            print(f"[!] Modelo corrupto o incompleto ({file_size} bytes). Re-descargando...")
            model_path.unlink()

    if not model_path.exists():
        print("[*] Descargando modelo de deteccion de manos...")
        print("    (Primera vez, ~8MB, puede tardar unos segundos...)")
        try:
            # Download with progress indicator
            def _progress_hook(count, block_size, total_size):
                percent = int(count * block_size * 100 / total_size)
                print(f"\r    Progreso: {min(percent, 100)}%", end="", flush=True)

            urllib.request.urlretrieve(HAND_LANDMARKER_MODEL_URL, model_path, _progress_hook)
            print(f"\n[OK] Modelo descargado: {model_path}")

            # Verify file size
            if model_path.stat().st_size < MIN_FILE_SIZE:
                model_path.unlink()
                raise RuntimeError("El archivo descargado esta incompleto")

        except Exception as e:
            if model_path.exists():
                model_path.unlink()
            print(f"\n[ERROR] Error descargando modelo: {e}")
            raise RuntimeError(
                f"No se pudo descargar el modelo de MediaPipe.\n\n"
                f"Por favor, descargue manualmente desde:\n"
                f"{HAND_LANDMARKER_MODEL_URL}\n\n"
                f"Y guardelo en:\n{model_path}"
            )

    return model_path


class DualHandKeypointsExtractor:
    """
    Extract comprehensive features from both hands in video frames.

    Features extracted (500 total):
    - Spatial features: 126 (63 per hand × 2)
    - Geometric features: 70 (35 per hand × 2)
    - Shape features: 30 (15 per hand × 2)
    - Temporal features: 252 (velocity + acceleration for both hands)
    - Inter-hand features: 20
    - Handedness encoding: 2
    """

    FINGER_CONNECTIONS = {
        'thumb': [(0, 1), (1, 2), (2, 3), (3, 4)],
        'index': [(0, 5), (5, 6), (6, 7), (7, 8)],
        'middle': [(0, 9), (9, 10), (10, 11), (11, 12)],
        'ring': [(0, 13), (13, 14), (14, 15), (15, 16)],
        'pinky': [(0, 17), (17, 18), (18, 19), (19, 20)]
    }

    # Hand connections for drawing (21 landmarks)
    HAND_CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 4),  # Thumb
        (0, 5), (5, 6), (6, 7), (7, 8),  # Index
        (0, 9), (9, 10), (10, 11), (11, 12),  # Middle
        (0, 13), (13, 14), (14, 15), (15, 16),  # Ring
        (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky
        (5, 9), (9, 13), (13, 17)  # Palm connections
    ]

    def __init__(self, history_size: int = 5):
        """
        Initialize the dual-hand keypoints extractor.

        Args:
            history_size: Number of frames to keep for temporal features
        """
        # Download model if needed
        model_path = _download_model_if_needed()

        # Create HandLandmarker options
        base_options = python.BaseOptions(model_asset_path=str(model_path))

        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_hands=MEDIAPIPE_CONFIG.get("max_num_hands", 2),
            min_hand_detection_confidence=MEDIAPIPE_CONFIG.get("min_detection_confidence", 0.7),
            min_hand_presence_confidence=MEDIAPIPE_CONFIG.get("min_tracking_confidence", 0.5),
            min_tracking_confidence=MEDIAPIPE_CONFIG.get("min_tracking_confidence", 0.5)
        )

        self.detector = vision.HandLandmarker.create_from_options(options)

        self.history_size = history_size
        self.left_hand_history = deque(maxlen=history_size)
        self.right_hand_history = deque(maxlen=history_size)

        self.feature_dim = FEATURE_CONFIG_DUAL_HAND['total_features']
        self.last_detection_time = 0
        self.hands_detected = False

    def extract_keypoints(self, frame: np.ndarray,
                         draw_keypoints: bool = False,
                         draw_bounding_box: bool = True) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """
        Extract comprehensive dual-hand features from a video frame.

        Args:
            frame: Video frame (BGR format)
            draw_keypoints: Whether to draw keypoint overlay
            draw_bounding_box: Whether to draw bounding boxes

        Returns:
            Tuple of (processed_frame, features, detection_info)
        """
        # Convert to RGB for MediaPipe
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Create MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        # Detect hands
        results = self.detector.detect(mp_image)

        features = np.zeros(self.feature_dim)
        detection_info = {
            'hands_detected': 0,
            'left_hand': False,
            'right_hand': False,
            'bounding_boxes': [],
            'confidences': []
        }

        left_hand_data = None
        right_hand_data = None

        if results.hand_landmarks and results.handedness:
            detection_info['hands_detected'] = len(results.hand_landmarks)
            self.hands_detected = True
            self.last_detection_time = time.time()

            for hand_landmarks, handedness_info in zip(
                results.hand_landmarks, results.handedness
            ):
                handedness = handedness_info[0].category_name
                confidence = handedness_info[0].score

                # Calculate bounding box
                bbox = self._calculate_bounding_box(hand_landmarks, frame.shape)
                detection_info['bounding_boxes'].append(bbox)
                detection_info['confidences'].append(confidence)

                # Draw on frame
                if draw_keypoints:
                    self._draw_landmarks(frame, hand_landmarks)

                if draw_bounding_box:
                    color = (0, 255, 0) if handedness == "Right" else (255, 0, 0)
                    x, y, w, h = bbox
                    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                    label = f"{handedness} ({confidence:.2f})"
                    cv2.putText(frame, label, (x, y - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                # Extract raw keypoints
                raw_keypoints = self._extract_raw_keypoints(hand_landmarks)

                hand_data = HandData(
                    landmarks=raw_keypoints,
                    handedness=handedness,
                    confidence=confidence,
                    bounding_box=bbox
                )

                # Note: MediaPipe returns mirrored handedness for webcam
                if handedness == "Left":
                    right_hand_data = hand_data  # Mirrored
                    detection_info['right_hand'] = True
                else:
                    left_hand_data = hand_data  # Mirrored
                    detection_info['left_hand'] = True
        else:
            self.hands_detected = False

        # Extract all features
        features = self._extract_all_features(left_hand_data, right_hand_data)

        return frame, features, detection_info

    def _draw_landmarks(self, frame: np.ndarray, hand_landmarks) -> None:
        """Draw hand landmarks and connections on frame."""
        h, w = frame.shape[:2]

        # Draw connections
        for connection in self.HAND_CONNECTIONS:
            start_idx, end_idx = connection
            start = hand_landmarks[start_idx]
            end = hand_landmarks[end_idx]

            start_point = (int(start.x * w), int(start.y * h))
            end_point = (int(end.x * w), int(end.y * h))

            cv2.line(frame, start_point, end_point, (0, 255, 0), 2)

        # Draw landmarks
        for landmark in hand_landmarks:
            cx, cy = int(landmark.x * w), int(landmark.y * h)
            cv2.circle(frame, (cx, cy), 4, (255, 0, 0), -1)

    def _calculate_bounding_box(self, hand_landmarks, frame_shape) -> Tuple[int, int, int, int]:
        """Calculate bounding box for hand landmarks."""
        h, w = frame_shape[:2]
        x_coords = [lm.x * w for lm in hand_landmarks]
        y_coords = [lm.y * h for lm in hand_landmarks]

        padding = 20
        x_min = max(0, int(min(x_coords)) - padding)
        y_min = max(0, int(min(y_coords)) - padding)
        x_max = min(w, int(max(x_coords)) + padding)
        y_max = min(h, int(max(y_coords)) + padding)

        return (x_min, y_min, x_max - x_min, y_max - y_min)

    def _extract_raw_keypoints(self, hand_landmarks) -> np.ndarray:
        """Extract raw 3D keypoints (21 landmarks × 3 coords = 63)."""
        keypoints = np.zeros(63)
        for i, landmark in enumerate(hand_landmarks):
            keypoints[i * 3] = landmark.x
            keypoints[i * 3 + 1] = landmark.y
            keypoints[i * 3 + 2] = landmark.z
        return keypoints

    def _extract_all_features(self, left_hand: Optional[HandData],
                             right_hand: Optional[HandData]) -> np.ndarray:
        """Extract all features from both hands."""
        features = []

        # Left hand features
        if left_hand is not None:
            left_spatial = self._normalize_spatial(left_hand.landmarks)
            left_geometric = self._extract_geometric_features(left_hand.landmarks)
            left_shape = self._extract_shape_features(left_hand.landmarks)
            self.left_hand_history.append(left_hand.landmarks)
        else:
            left_spatial = np.zeros(63)
            left_geometric = np.zeros(35)
            left_shape = np.zeros(15)
            self.left_hand_history.append(np.zeros(63))

        # Right hand features
        if right_hand is not None:
            right_spatial = self._normalize_spatial(right_hand.landmarks)
            right_geometric = self._extract_geometric_features(right_hand.landmarks)
            right_shape = self._extract_shape_features(right_hand.landmarks)
            self.right_hand_history.append(right_hand.landmarks)
        else:
            right_spatial = np.zeros(63)
            right_geometric = np.zeros(35)
            right_shape = np.zeros(15)
            self.right_hand_history.append(np.zeros(63))

        # Temporal features
        left_temporal = self._extract_temporal_features(self.left_hand_history)
        right_temporal = self._extract_temporal_features(self.right_hand_history)

        # Inter-hand features
        inter_hand = self._extract_inter_hand_features(
            left_hand.landmarks if left_hand else None,
            right_hand.landmarks if right_hand else None
        )

        # Handedness encoding (one-hot)
        handedness = np.array([
            1.0 if left_hand is not None else 0.0,
            1.0 if right_hand is not None else 0.0
        ])

        # Combine all features
        features = np.concatenate([
            left_spatial,      # 63
            right_spatial,     # 63
            left_geometric,    # 35
            right_geometric,   # 35
            left_shape,        # 15
            right_shape,       # 15
            left_temporal,     # 126
            right_temporal,    # 126
            inter_hand,        # 20
            handedness         # 2
        ])

        return features

    def _normalize_spatial(self, raw_keypoints: np.ndarray) -> np.ndarray:
        """Normalize spatial features."""
        if np.all(raw_keypoints == 0):
            return raw_keypoints

        points = raw_keypoints.reshape(21, 3)

        # Center at wrist
        wrist = points[0].copy()
        centered = points - wrist

        # Normalize by palm size
        middle_mcp = centered[9]
        palm_size = np.linalg.norm(middle_mcp)
        if palm_size > 1e-6:
            scaled = centered / palm_size
        else:
            scaled = centered

        return scaled.reshape(63)

    def _extract_geometric_features(self, raw_keypoints: np.ndarray) -> np.ndarray:
        """Extract geometric features (35)."""
        if np.all(raw_keypoints == 0):
            return np.zeros(35)

        points = raw_keypoints.reshape(21, 3)
        features = []

        # Angles between joints (20 angles)
        for finger, connections in self.FINGER_CONNECTIONS.items():
            for i in range(len(connections) - 1):
                p1 = points[connections[i][0]]
                p2 = points[connections[i][1]]
                p3 = points[connections[i + 1][1]]
                angle = self._calculate_angle(p1, p2, p3)
                features.append(angle)

        # Distances from palm center to fingertips (5)
        palm_center = np.mean(points[[0, 5, 9, 13, 17]], axis=0)
        fingertips = [4, 8, 12, 16, 20]
        for tip in fingertips:
            dist = np.linalg.norm(palm_center - points[tip])
            features.append(dist)

        # Finger lengths (5)
        mcps = [1, 5, 9, 13, 17]
        for mcp, tip in zip(mcps, fingertips):
            length = np.linalg.norm(points[mcp] - points[tip])
            features.append(length)

        # Inter-finger distances (5)
        features.append(np.linalg.norm(points[4] - points[8]))   # Thumb-Index
        features.append(np.linalg.norm(points[8] - points[12]))  # Index-Middle
        features.append(np.linalg.norm(points[12] - points[16])) # Middle-Ring
        features.append(np.linalg.norm(points[16] - points[20])) # Ring-Pinky
        features.append(np.linalg.norm(points[4] - points[20]))  # Thumb-Pinky

        return np.array(features)

    def _calculate_angle(self, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
        """Calculate angle between three points."""
        v1 = p1 - p2
        v2 = p3 - p2

        v1_norm = np.linalg.norm(v1)
        v2_norm = np.linalg.norm(v2)

        if v1_norm < 1e-6 or v2_norm < 1e-6:
            return 0.0

        cos_angle = np.clip(np.dot(v1 / v1_norm, v2 / v2_norm), -1.0, 1.0)
        return np.arccos(cos_angle)

    def _extract_shape_features(self, raw_keypoints: np.ndarray) -> np.ndarray:
        """Extract hand shape features (15)."""
        if np.all(raw_keypoints == 0):
            return np.zeros(15)

        points = raw_keypoints.reshape(21, 3)
        features = []

        # Palm area approximation
        palm_indices = [0, 1, 5, 9, 13, 17]
        palm_2d = points[palm_indices, :2]
        try:
            from scipy.spatial import ConvexHull
            hull = ConvexHull(palm_2d)
            palm_area = hull.volume
        except:
            palm_area = 0.0
        features.append(palm_area)

        # Palm aspect ratio
        palm_width = np.linalg.norm(points[5, :2] - points[17, :2])
        palm_height = np.linalg.norm(points[0, :2] - points[9, :2])
        features.append(palm_width / palm_height if palm_height > 1e-6 else 0.0)

        # Finger spread angles (4)
        fingertips = [4, 8, 12, 16, 20]
        for i in range(len(fingertips) - 1):
            angle = self._calculate_angle(points[fingertips[i]], points[0], points[fingertips[i + 1]])
            features.append(angle)

        # Hand openness
        palm_center = np.mean(points[[0, 5, 9, 13, 17]], axis=0)
        avg_distance = np.mean([np.linalg.norm(palm_center - points[t]) for t in fingertips])
        features.append(avg_distance)

        # Bounding box features (4)
        bbox_w = np.max(points[:, 0]) - np.min(points[:, 0])
        bbox_h = np.max(points[:, 1]) - np.min(points[:, 1])
        bbox_d = np.max(points[:, 2]) - np.min(points[:, 2])
        bbox_aspect = bbox_w / bbox_h if bbox_h > 1e-6 else 0.0
        features.extend([bbox_w, bbox_h, bbox_d, bbox_aspect])

        # Compactness
        perimeter = sum([np.linalg.norm(points[fingertips[i], :2] - points[fingertips[(i + 1) % 5], :2])
                        for i in range(5)])
        compactness = (4 * np.pi * palm_area) / (perimeter ** 2) if perimeter > 1e-6 else 0.0
        features.append(compactness)

        return np.array(features)

    def _extract_temporal_features(self, history: deque) -> np.ndarray:
        """Extract temporal features (126 = 63 velocity + 63 acceleration)."""
        if len(history) < 2:
            return np.zeros(126)

        history_arr = np.array(list(history))

        # Velocity (first derivative)
        velocity = history_arr[-1] - history_arr[-2]

        # Acceleration (second derivative)
        if len(history_arr) >= 3:
            acceleration = history_arr[-1] - 2 * history_arr[-2] + history_arr[-3]
        else:
            acceleration = np.zeros(63)

        return np.concatenate([velocity, acceleration])

    def _extract_inter_hand_features(self, left_kp: Optional[np.ndarray],
                                     right_kp: Optional[np.ndarray]) -> np.ndarray:
        """Extract inter-hand relationship features (20)."""
        features = np.zeros(20)

        if left_kp is None or right_kp is None:
            return features

        if np.all(left_kp == 0) or np.all(right_kp == 0):
            return features

        left_points = left_kp.reshape(21, 3)
        right_points = right_kp.reshape(21, 3)

        # Distance between wrists
        features[0] = np.linalg.norm(left_points[0] - right_points[0])

        # Distance between palm centers
        left_palm = np.mean(left_points[[0, 5, 9, 13, 17]], axis=0)
        right_palm = np.mean(right_points[[0, 5, 9, 13, 17]], axis=0)
        features[1] = np.linalg.norm(left_palm - right_palm)

        # Distances between corresponding fingertips (5)
        fingertips = [4, 8, 12, 16, 20]
        for i, tip in enumerate(fingertips):
            features[2 + i] = np.linalg.norm(left_points[tip] - right_points[tip])

        # Angle between palm normals
        left_normal = self._compute_palm_normal(left_points)
        right_normal = self._compute_palm_normal(right_points)
        features[7] = np.dot(left_normal, right_normal)

        # Relative position (x, y, z differences)
        relative_pos = right_palm - left_palm
        features[8:11] = relative_pos

        # Hand overlap indicator
        left_bbox = (np.min(left_points[:, :2], axis=0), np.max(left_points[:, :2], axis=0))
        right_bbox = (np.min(right_points[:, :2], axis=0), np.max(right_points[:, :2], axis=0))
        features[11] = self._compute_bbox_overlap(left_bbox, right_bbox)

        # Symmetry measure (how symmetric the poses are)
        left_centered = left_points - left_palm
        right_centered = right_points - right_palm
        right_mirrored = right_centered.copy()
        right_mirrored[:, 0] *= -1
        symmetry = 1.0 / (1.0 + np.mean(np.abs(left_centered - right_mirrored)))
        features[12] = symmetry

        # Fill remaining features with derived metrics
        features[13] = np.std(features[:7])  # Variance in distances
        features[14] = np.mean(features[:7])  # Mean distance
        features[15:20] = np.zeros(5)  # Reserved for future

        return features

    def _compute_palm_normal(self, points: np.ndarray) -> np.ndarray:
        """Compute palm normal vector."""
        v1 = points[5] - points[0]
        v2 = points[17] - points[0]
        normal = np.cross(v1, v2)
        norm = np.linalg.norm(normal)
        if norm > 1e-6:
            return normal / norm
        return np.array([0, 0, 1])

    def _compute_bbox_overlap(self, bbox1, bbox2) -> float:
        """Compute overlap ratio between two bounding boxes."""
        x1_min, y1_min = bbox1[0]
        x1_max, y1_max = bbox1[1]
        x2_min, y2_min = bbox2[0]
        x2_max, y2_max = bbox2[1]

        x_overlap = max(0, min(x1_max, x2_max) - max(x1_min, x2_min))
        y_overlap = max(0, min(y1_max, y2_max) - max(y1_min, y2_min))

        overlap_area = x_overlap * y_overlap
        area1 = (x1_max - x1_min) * (y1_max - y1_min)
        area2 = (x2_max - x2_min) * (y2_max - y2_min)

        if area1 + area2 - overlap_area > 0:
            return overlap_area / (area1 + area2 - overlap_area)
        return 0.0

    def is_hand_present(self) -> bool:
        """Check if hands are currently detected."""
        return self.hands_detected

    def time_since_last_detection(self) -> float:
        """Get time since last hand detection."""
        if self.last_detection_time == 0:
            return float('inf')
        return time.time() - self.last_detection_time

    def reset_history(self):
        """Reset the keypoint history."""
        self.left_hand_history.clear()
        self.right_hand_history.clear()

    def release(self):
        """Release resources."""
        self.detector.close()
        self.reset_history()


# Example usage
if __name__ == "__main__":
    extractor = DualHandKeypointsExtractor()

    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        processed_frame, features, info = extractor.extract_keypoints(
            frame, draw_keypoints=True, draw_bounding_box=True
        )

        # Display info
        cv2.putText(processed_frame, f"Hands: {info['hands_detected']}",
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(processed_frame, f"Features: {features.shape[0]}",
                   (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow('Dual Hand Extractor', processed_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    extractor.release()
