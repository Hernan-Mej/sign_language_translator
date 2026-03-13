"""
Script para descargar el modelo de gramática GPT-2 Spanish.

Ejecutar este script por separado para descargar el modelo antes de usar la app:
    python download_grammar_model.py

Si la descarga se estanca, prueba estas alternativas:
1. Usar una VPN
2. Descargar manualmente desde: https://huggingface.co/datificate/gpt2-small-spanish
3. Cambiar el modelo a una alternativa en src/core/neural_grammar_layer.py
"""

import os
import sys

# Agregar src al path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def download_model():
    """Descarga el modelo de gramática con barra de progreso."""
    print("=" * 60)
    print("Descargador de Modelo de Gramática GPT-2 Spanish")
    print("=" * 60)

    try:
        from transformers import GPT2Tokenizer, GPT2LMHeadModel
        from huggingface_hub import snapshot_download
    except ImportError:
        print("\nError: Necesitas instalar las dependencias primero:")
        print("  pip install transformers torch huggingface_hub")
        return False

    # Configuración
    model_name = "datificate/gpt2-small-spanish"
    cache_dir = os.path.join(os.path.dirname(__file__), "models", "grammar_models")

    os.makedirs(cache_dir, exist_ok=True)

    print(f"\nModelo: {model_name}")
    print(f"Directorio de cache: {cache_dir}")
    print(f"\nDescargando (~500MB)...")
    print("Esto puede tardar varios minutos dependiendo de tu conexión.\n")

    try:
        # Método 1: Usar snapshot_download con progreso
        print("Intentando descarga con huggingface_hub...")
        local_dir = snapshot_download(
            repo_id=model_name,
            cache_dir=cache_dir,
            resume_download=True,
            local_dir_use_symlinks=False,
        )
        print(f"\n✓ Modelo descargado en: {local_dir}")

    except Exception as e:
        print(f"\nError con snapshot_download: {e}")
        print("\nIntentando método alternativo...")

        try:
            # Método 2: Cargar directamente (también descarga)
            print("\nDescargando tokenizer...")
            tokenizer = GPT2Tokenizer.from_pretrained(
                model_name,
                cache_dir=cache_dir,
                resume_download=True,
            )
            print("✓ Tokenizer descargado")

            print("\nDescargando modelo (esto es lo más grande)...")
            model = GPT2LMHeadModel.from_pretrained(
                model_name,
                cache_dir=cache_dir,
                resume_download=True,
            )
            print("✓ Modelo descargado")

        except Exception as e2:
            print(f"\nError: {e2}")
            print("\n" + "=" * 60)
            print("SOLUCIONES ALTERNATIVAS:")
            print("=" * 60)
            print("""
1. USAR VPN: A veces Hugging Face está bloqueado o lento en ciertas regiones.

2. DESCARGA MANUAL:
   - Ve a: https://huggingface.co/datificate/gpt2-small-spanish/tree/main
   - Descarga todos los archivos
   - Ponlos en: models/grammar_models/datificate--gpt2-small-spanish/

3. USAR OTRO MODELO (edita src/core/neural_grammar_layer.py):
   Cambia 'model_name' a:
   - 'flax-community/gpt-2-spanish'
   - 'DeepESP/gpt2-spanish'

4. DESHABILITAR GRAMÁTICA:
   En src/core/neural_grammar_layer.py, cambia:
   'disabled': True

5. USAR PROXY:
   set HTTPS_PROXY=http://tu-proxy:puerto
   python download_grammar_model.py
""")
            return False

    print("\n" + "=" * 60)
    print("✓ DESCARGA COMPLETADA")
    print("=" * 60)
    print("\nAhora puedes usar la corrección gramatical en tu app.")
    return True


def test_model():
    """Prueba que el modelo funcione."""
    print("\n" + "=" * 60)
    print("Probando el modelo...")
    print("=" * 60)

    try:
        from src.core.neural_grammar_layer import NeuralGrammarLayer

        layer = NeuralGrammarLayer(auto_load=True)

        if layer.model_loaded:
            # Probar corrección
            test_input = "YO QUERER AGUA"
            result = layer.correct(test_input)

            print(f"\nPrueba de corrección:")
            print(f"  Entrada: {test_input}")
            print(f"  Salida:  {result}")
            print("\n✓ El modelo funciona correctamente!")
            return True
        else:
            print("\n⚠ El modelo no se pudo cargar")
            return False

    except Exception as e:
        print(f"\n⚠ Error en prueba: {e}")
        return False


if __name__ == "__main__":
    success = download_model()

    if success:
        print("\n¿Deseas probar el modelo? (s/n): ", end="")
        try:
            response = input().strip().lower()
            if response in ['s', 'si', 'yes', 'y']:
                test_model()
        except:
            pass

    print("\nPresiona Enter para salir...")
    try:
        input()
    except:
        pass
