# -*- coding: utf-8 -*-
"""
Test completo del flujo TTS en la aplicación.
Simula el comportamiento real de la GUI.
"""

import sys
import time
sys.path.insert(0, 'src')

from core.neural_grammar_layer import NeuralGrammarLayer
from core.translator import SentenceState
import threading
import subprocess
import tempfile
import os


def test_tts_subprocess(text: str):
    """Test TTS usando subprocess como lo hace el translator."""
    print(f"\n[TEST] Probando TTS para: '{text}'")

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
    print("TTS OK")
except Exception as e:
    print(f"TTS Error: {e}", file=sys.stderr)
'''

    fd, script_path = tempfile.mkstemp(suffix='.py', prefix='tts_')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write(script_content)

        print(f"[TEST] Script temporal: {script_path}")
        print(f"[TEST] Ejecutando: {sys.executable} {script_path} \"{text}\"")

        # Ejecutar y esperar resultado
        process = subprocess.Popen(
            [sys.executable, script_path, text],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0
        )

        stdout, stderr = process.communicate(timeout=10)

        if stdout:
            print(f"[TEST] stdout: {stdout.decode('utf-8', errors='ignore')}")
        if stderr:
            print(f"[TEST] stderr: {stderr.decode('utf-8', errors='ignore')}")

        print(f"[TEST] Return code: {process.returncode}")

    except subprocess.TimeoutExpired:
        print("[TEST] Timeout esperando TTS")
        process.kill()
    except Exception as e:
        print(f"[TEST] Error: {e}")
    finally:
        try:
            os.unlink(script_path)
        except:
            pass


def test_grammar_and_tts():
    """Test corrección gramatical + TTS."""
    print("\n" + "="*60)
    print("TEST: Corrección Gramatical + TTS")
    print("="*60)

    grammar = NeuralGrammarLayer(auto_load=False)

    test_cases = [
        "HOLA",
        "YO QUERER AGUA",
        "GRACIAS",
        "COMO TU",
        "YO GUSTAR COMIDA",
    ]

    for raw in test_cases:
        print(f"\n--- Test: {raw} ---")
        corrected = grammar.correct(raw)
        print(f"Corregido: {corrected}")
        test_tts_subprocess(corrected)
        time.sleep(0.5)  # Pequeña pausa entre tests


def test_sentence_flow():
    """Simula el flujo completo como en la GUI."""
    print("\n" + "="*60)
    print("TEST: Simulación del Flujo de Oraciones")
    print("="*60)

    grammar = NeuralGrammarLayer(auto_load=False)
    sentence = SentenceState()

    # Simular: Usuario hace señas YO, QUERER, AGUA
    words = ["YO", "QUERER", "AGUA"]

    print("\n[SIM] Simulando detección de señas...")
    for word in words:
        sentence.words.append(word)
        sentence.last_sign = word
        sentence.last_sign_time = time.time()
        print(f"[SIM] Seña detectada: {word}")
        time.sleep(0.3)

    # Simular timeout (manos fuera de cámara)
    print("\n[SIM] Simulando timeout (manos fuera)...")
    time.sleep(0.5)

    # Completar oración
    raw_sentence = " ".join(sentence.words)
    print(f"[SIM] Oración cruda: '{raw_sentence}'")

    corrected = grammar.correct(raw_sentence)
    print(f"[SIM] Oración corregida: '{corrected}'")

    # Hablar
    print("[SIM] Iniciando TTS...")
    test_tts_subprocess(corrected)

    print("\n[SIM] Flujo completado!")


if __name__ == "__main__":
    print("="*60)
    print("TEST COMPLETO DE TTS - Sign Language Translator")
    print("="*60)

    # Test 1: TTS básico
    print("\n>>> TEST 1: TTS Básico")
    test_tts_subprocess("Hola, esto es una prueba.")

    # Test 2: TTS con caracteres especiales
    print("\n>>> TEST 2: TTS con caracteres especiales")
    test_tts_subprocess("¡Hola! ¿Cómo estás?")

    # Test 3: Corrección gramatical + TTS
    print("\n>>> TEST 3: Corrección Gramatical + TTS")
    test_grammar_and_tts()

    # Test 4: Flujo completo simulado
    print("\n>>> TEST 4: Flujo Completo Simulado")
    test_sentence_flow()

    print("\n" + "="*60)
    print("TESTS COMPLETADOS")
    print("="*60)
    print("\nSi escuchaste audio en todos los tests, el TTS funciona.")
    print("Ahora ejecuta: python main.py")
