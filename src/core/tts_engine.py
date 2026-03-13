"""
Motor de Text-to-Speech (TTS) offline.
Usa pyttsx3 para síntesis de voz sin conexión a internet.
"""

import threading
import queue
from typing import Optional

# Motor TTS global
_engine = None
_engine_lock = threading.Lock()
_speech_queue = queue.Queue()
_speech_thread = None
_is_running = False


def _init_engine():
    """Inicializa el motor TTS."""
    global _engine

    if _engine is not None:
        return _engine

    try:
        import pyttsx3
        _engine = pyttsx3.init()

        # Configurar voz en español si está disponible
        voices = _engine.getProperty('voices')
        spanish_voice = None

        for voice in voices:
            # Buscar voz en español
            if 'spanish' in voice.name.lower() or 'español' in voice.name.lower() or 'es-' in voice.id.lower() or 'es_' in voice.id.lower():
                spanish_voice = voice.id
                break

        if spanish_voice:
            _engine.setProperty('voice', spanish_voice)
            print("[OK] TTS: Voz en espanol configurada")
        else:
            print("[INFO] TTS: No se encontro voz en espanol, usando voz por defecto")

        # Configurar velocidad (palabras por minuto)
        _engine.setProperty('rate', 150)

        # Configurar volumen (0.0 a 1.0)
        _engine.setProperty('volume', 1.0)

        return _engine

    except ImportError:
        print("[WARN] TTS no disponible. Instala con: pip install pyttsx3")
        return None
    except Exception as e:
        print(f"[WARN] Error inicializando TTS: {e}")
        return None


def _speech_worker():
    """Worker thread para procesar cola de voz."""
    global _is_running

    while _is_running:
        try:
            text = _speech_queue.get(timeout=0.5)
            if text is None:  # Señal de parada
                break

            # Crear nuevo engine para cada llamada (evita problemas de threading)
            import pyttsx3
            try:
                local_engine = pyttsx3.init()
                # Configurar voz espanola
                voices = local_engine.getProperty('voices')
                for voice in voices:
                    if 'spanish' in voice.name.lower() or 'helena' in voice.name.lower():
                        local_engine.setProperty('voice', voice.id)
                        break
                local_engine.setProperty('rate', 150)
                local_engine.setProperty('volume', 1.0)
                local_engine.say(text)
                local_engine.runAndWait()
                local_engine.stop()
            except Exception as e:
                print(f"[WARN] Error TTS worker: {e}")

        except queue.Empty:
            continue
        except Exception as e:
            print(f"[WARN] Error en TTS: {e}")


class TTSEngine:
    """
    Motor de Text-to-Speech offline.

    Usa el motor de voz del sistema operativo:
    - Windows: SAPI5
    - macOS: NSSpeechSynthesizer
    - Linux: espeak

    Ejemplo:
        tts = TTSEngine()
        tts.speak("Hola mundo")
    """

    def __init__(self, auto_start: bool = True):
        """
        Inicializa el motor TTS.

        Args:
            auto_start: Si True, inicia el thread de voz automáticamente
        """
        self._enabled = True
        self._rate = 150
        self._volume = 1.0

        if auto_start:
            self.start()

    def start(self):
        """Inicia el motor TTS."""
        global _speech_thread, _is_running

        # Inicializar motor
        _init_engine()

        if _engine is None:
            return False

        # Iniciar thread si no está corriendo
        if _speech_thread is None or not _speech_thread.is_alive():
            _is_running = True
            _speech_thread = threading.Thread(target=_speech_worker, daemon=True)
            _speech_thread.start()
            return True

        return True

    def stop(self):
        """Detiene el motor TTS."""
        global _is_running
        _is_running = False
        _speech_queue.put(None)  # Señal de parada

    def speak(self, text: str, interrupt: bool = False):
        """
        Habla el texto dado.

        Args:
            text: Texto a hablar
            interrupt: Si True, interrumpe cualquier voz actual
        """
        if not self._enabled or not text or not text.strip():
            return

        if _engine is None:
            _init_engine()
            if _engine is None:
                return

        if interrupt:
            self.stop_speaking()

        _speech_queue.put(text)

    def speak_sync(self, text: str):
        """
        Habla el texto de forma síncrona (bloquea hasta terminar).

        Args:
            text: Texto a hablar
        """
        if not self._enabled or not text or not text.strip():
            return

        engine = _init_engine()
        if engine is None:
            return

        with _engine_lock:
            engine.say(text)
            engine.runAndWait()

    def stop_speaking(self):
        """Detiene la voz actual y limpia la cola."""
        # Limpiar cola
        while not _speech_queue.empty():
            try:
                _speech_queue.get_nowait()
            except queue.Empty:
                break

        # Detener motor actual
        with _engine_lock:
            if _engine:
                try:
                    _engine.stop()
                except:
                    pass

    def set_rate(self, rate: int):
        """
        Configura la velocidad de habla.

        Args:
            rate: Palabras por minuto (100-300 recomendado)
        """
        self._rate = rate
        with _engine_lock:
            if _engine:
                _engine.setProperty('rate', rate)

    def set_volume(self, volume: float):
        """
        Configura el volumen.

        Args:
            volume: Volumen de 0.0 a 1.0
        """
        self._volume = max(0.0, min(1.0, volume))
        with _engine_lock:
            if _engine:
                _engine.setProperty('volume', self._volume)

    def set_enabled(self, enabled: bool):
        """Activa/desactiva el TTS."""
        self._enabled = enabled

    def toggle(self) -> bool:
        """Alterna el estado del TTS y retorna el nuevo estado."""
        self._enabled = not self._enabled
        return self._enabled

    @property
    def enabled(self) -> bool:
        """Retorna si el TTS está habilitado."""
        return self._enabled

    @property
    def is_available(self) -> bool:
        """Retorna si el TTS está disponible en el sistema."""
        return _init_engine() is not None

    def get_available_voices(self) -> list:
        """Retorna lista de voces disponibles."""
        engine = _init_engine()
        if engine is None:
            return []

        voices = engine.getProperty('voices')
        return [{'id': v.id, 'name': v.name} for v in voices]

    def set_voice(self, voice_id: str):
        """
        Configura la voz a usar.

        Args:
            voice_id: ID de la voz (de get_available_voices)
        """
        with _engine_lock:
            if _engine:
                _engine.setProperty('voice', voice_id)


# Instancia global
_tts_instance = None


def get_tts() -> TTSEngine:
    """Obtiene la instancia global del TTS."""
    global _tts_instance
    if _tts_instance is None:
        _tts_instance = TTSEngine(auto_start=True)
    return _tts_instance


def speak(text: str):
    """Función de conveniencia para hablar texto."""
    get_tts().speak(text)


# Test
if __name__ == "__main__":
    print("Probando TTS...")

    tts = TTSEngine()

    print("\nVoces disponibles:")
    for voice in tts.get_available_voices():
        print(f"  - {voice['name']}")

    print("\nHablando...")
    tts.speak_sync("Hola, soy el traductor de lengua de señas.")
    tts.speak_sync("Yo quiero agua.")

    print("\n[OK] Prueba completada")
