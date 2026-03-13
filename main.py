#!/usr/bin/env python3
"""
Sign Language Translator Framework
Main entry point for the application.

Usage:
    python main.py              # Launch GUI
    python main.py --capture    # Launch capture mode only
    python main.py --train      # Run training from command line
    python main.py --translate  # Launch translation mode only
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))


def launch_gui():
    """Launch the main GUI application."""
    from src.ui.main_app import main
    main()


def run_capture_cli(sign_name: str, samples: int, frames: int):
    """Run capture from command line."""
    import cv2
    import numpy as np
    from datetime import datetime
    from src.config import DATA_DIR, VIDEO_CONFIG
    from src.core.keypoints_extractor import DualHandKeypointsExtractor
    import os
    
    print(f"\n🤟 Capturing sign: {sign_name}")
    print(f"   Samples: {samples}")
    print(f"   Frames per sample: {frames}")
    
    # Create directory
    sign_dir = DATA_DIR / "raw" / sign_name
    os.makedirs(sign_dir, exist_ok=True)
    
    extractor = DualHandKeypointsExtractor()
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, VIDEO_CONFIG['frame_width'])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, VIDEO_CONFIG['frame_height'])
    
    sample_count = 0
    
    while sample_count < samples:
        print(f"\n--- Sample {sample_count + 1}/{samples} ---")
        print("Press SPACE to start recording, Q to quit")
        
        # Wait for user
        while True:
            ret, frame = cap.read()
            if not ret:
                continue
            
            frame = cv2.flip(frame, 1)
            cv2.putText(frame, f"Sample {sample_count + 1}/{samples} - Press SPACE", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("Capture", frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord(' '):
                break
            elif key == ord('q'):
                cap.release()
                cv2.destroyAllWindows()
                extractor.release()
                return
        
        # Record frames
        print("Recording...")
        captured_frames = []
        
        for i in range(frames):
            ret, frame = cap.read()
            if not ret:
                continue
            
            frame = cv2.flip(frame, 1)
            processed, features, info = extractor.extract_keypoints(frame)
            
            captured_frames.append(features)
            
            # Show progress
            cv2.putText(processed, f"Recording: {i + 1}/{frames}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.imshow("Capture", processed)
            cv2.waitKey(1)
        
        # Save
        sample_path = sign_dir / f"sample_{sample_count:04d}_{datetime.now().strftime('%H%M%S')}.npy"
        np.save(sample_path, np.array(captured_frames))
        print(f"✓ Saved: {sample_path}")
        
        sample_count += 1
    
    cap.release()
    cv2.destroyAllWindows()
    extractor.release()
    
    print(f"\n✅ Capture complete! {samples} samples saved to {sign_dir}")


def run_training_cli(use_gpu: bool, model_name: str, epochs: int):
    """Run training from command line."""
    from src.core.trainer import Trainer
    
    trainer = Trainer(use_gpu=use_gpu, use_augmentation=True)
    
    print("\n" + "=" * 60)
    print("GPU Configuration:", trainer.get_gpu_info())
    print("=" * 60)
    
    results = trainer.full_training_pipeline(
        model_name=model_name,
        epochs=epochs
    )
    
    return results


def run_translation_cli(model_path: str):
    """Run translation from command line."""
    import cv2
    from src.config import DATA_DIR, MODELS_DIR
    from src.core.translator import SignLanguageTranslator
    
    # Find model
    model_path = Path(model_path) if model_path else MODELS_DIR / "sign_language_model.keras"
    sign_map_path = DATA_DIR / "sign_map.json"
    
    if not model_path.exists():
        print(f"Error: Model not found: {model_path}")
        return
    
    if not sign_map_path.exists():
        print(f"Error: Sign map not found: {sign_map_path}")
        return
    
    translator = SignLanguageTranslator(
        model_path=model_path,
        sign_map_path=sign_map_path
    )
    
    cap = cv2.VideoCapture(0)
    
    print("\n🤟 Translation active. Press Q to quit, C to clear sentence.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        
        frame = cv2.flip(frame, 1)
        processed, translation, info = translator.process_frame(frame)
        
        cv2.imshow("Translation", processed)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            translator.clear_sentence()
    
    cap.release()
    cv2.destroyAllWindows()
    translator.release()


def main():
    parser = argparse.ArgumentParser(
        description="Sign Language Translator Framework",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python main.py                          # Launch GUI
    python main.py --capture --sign hello   # Capture 'hello' sign
    python main.py --train --gpu            # Train with GPU
    python main.py --translate              # Start translation
        """
    )
    
    # Mode selection
    parser.add_argument('--gui', action='store_true', default=True,
                       help='Launch GUI (default)')
    parser.add_argument('--capture', action='store_true',
                       help='Run capture mode')
    parser.add_argument('--train', action='store_true',
                       help='Run training mode')
    parser.add_argument('--translate', action='store_true',
                       help='Run translation mode')
    
    # Capture options
    parser.add_argument('--sign', type=str, default='test_sign',
                       help='Sign name for capture')
    parser.add_argument('--samples', type=int, default=10,
                       help='Number of samples to capture')
    parser.add_argument('--frames', type=int, default=30,
                       help='Frames per sample')
    
    # Training options
    parser.add_argument('--gpu', action='store_true',
                       help='Use GPU for training')
    parser.add_argument('--model-name', type=str, default='sign_language_model',
                       help='Model name for saving')
    parser.add_argument('--epochs', type=int, default=150,
                       help='Number of training epochs')
    
    # Translation options
    parser.add_argument('--model-path', type=str,
                       help='Path to model file')
    
    args = parser.parse_args()
    
    # Determine mode
    if args.capture:
        run_capture_cli(args.sign, args.samples, args.frames)
    elif args.train:
        run_training_cli(args.gpu, args.model_name, args.epochs)
    elif args.translate:
        run_translation_cli(args.model_path)
    else:
        launch_gui()


if __name__ == "__main__":
    main()
