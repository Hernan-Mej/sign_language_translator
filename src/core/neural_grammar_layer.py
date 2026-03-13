"""
Capa Neural de Correccion Gramatical usando Flan-T5-small.

Modelo ligero (~300MB) con soporte para instrucciones (system prompt).
Convierte secuencias de senas LSC a espanol gramaticalmente correcto.

Flan-T5 es mejor que GPT-2 porque:
1. Mas ligero (~300MB vs ~500MB)
2. Soporta instrucciones/prompts estructurados
3. Entrenado para tareas de texto-a-texto
4. Menos propenso a "alucinar"
"""

import os
import warnings
from typing import List, Optional, Dict
from pathlib import Path

# Suprimir warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
warnings.filterwarnings('ignore', category=FutureWarning)

# Lazy imports
_tokenizer = None
_model = None
_model_loaded = False
_load_error = None
_device = None  # GPU o CPU


# Configuracion del modelo
GRAMMAR_MODEL_CONFIG = {
    # Flan-T5-small: ligero (~300MB), soporta instrucciones
    'model_name': 'google/flan-t5-small',

    # Instruccion en ingles (Flan-T5 entiende mejor ingles)
    'system_prompt': "Fix Spanish grammar:",

    # Parametros de generacion
    'max_new_tokens': 25,
    'num_beams': 1,            # Greedy = rapido
    'do_sample': False,        # Deterministic
    'early_stopping': True,
    'repetition_penalty': 1.2,

    # Cache local
    'cache_dir': None,

    # IMPORTANTE: Deshabilitado por defecto - Las reglas funcionan mejor
    # para la tarea especifica de LSC -> Espanol
    'disabled': True,

    # Usar reglas inteligentes (recomendado para LSC)
    'use_rules': True,
}

# =============================================================================
# REGLAS DE CORRECCION GRAMATICAL LSC -> ESPAÑOL
# Basado en las señas que el usuario va a entrenar:
# - Pronombres: YO, TU, EL, ELLA
# - Saludos: HOLA, ADIOS, GRACIAS
# - Verbos: QUERER, NECESITAR, GUSTAR, IR, TENER
# - Sustantivos: AGUA, COMIDA, CASA, FAMILIA, AYUDA
# - Estados: BIEN, MAL
# - Preguntas: QUE, COMO
# - Afirmacion/Negacion: SI, NO
# =============================================================================

# Pronombres reconocidos
PRONOUNS = {'yo', 'tu', 'el', 'ella'}

# Conjugaciones de verbos
VERB_CONJUGATIONS = {
    'querer': {
        'yo': 'quiero', 'tu': 'quieres', 'el': 'quiere', 'ella': 'quiere',
        'default': 'quiere'
    },
    'necesitar': {
        'yo': 'necesito', 'tu': 'necesitas', 'el': 'necesita', 'ella': 'necesita',
        'default': 'necesita'
    },
    'ir': {
        'yo': 'voy', 'tu': 'vas', 'el': 'va', 'ella': 'va',
        'default': 'va'
    },
    'tener': {
        'yo': 'tengo', 'tu': 'tienes', 'el': 'tiene', 'ella': 'tiene',
        'default': 'tiene'
    },
    'estar': {
        'yo': 'estoy', 'tu': 'estas', 'el': 'esta', 'ella': 'esta',
        'default': 'esta'
    },
}

# GUSTAR tiene construccion especial: "A mi me gusta", "A ti te gusta"
GUSTAR_FORMS = {
    'yo': 'Me gusta',
    'tu': 'Te gusta',
    'el': 'Le gusta',
    'ella': 'Le gusta',
    'default': 'Gusta'
}

# Saludos y expresiones independientes
GREETINGS = {
    'hola': '¡Hola!',
    'adios': '¡Adiós!',
    'gracias': '¡Gracias!',
    'si': 'Sí.',
    'no': 'No.',
}

# Sustantivos con sus articulos
# Formato: 'palabra': (articulo_gustar, nombre, articulo_otros_verbos)
# articulo_gustar: articulo para "me gusta LA comida"
# articulo_otros_verbos: articulo para "quiero/necesito/tengo" ('' = sin articulo)
NOUNS = {
    'agua': ('el', 'agua', ''),       # "me gusta el agua" / "quiero agua"
    'comida': ('la', 'comida', ''),   # "me gusta la comida" / "quiero comida"
    'casa': ('la', 'casa', ''),       # "me gusta la casa" / "quiero casa"
    'familia': ('la', 'familia', ''), # "me gusta la familia" / "tengo familia"
    'ayuda': ('', 'ayuda', ''),       # sin articulo
}

# Estados que requieren verbo ESTAR
STATES = {'bien', 'mal'}

# Palabras de pregunta (se convierten a forma interrogativa)
QUESTION_WORDS = {'que', 'como'}

# Preposiciones para verbos
VERB_PREPOSITIONS = {
    'ir': 'a',  # "voy A casa"
}

# Verbos que normalmente no usan articulo con sustantivos
# "Yo quiero agua" en lugar de "Yo quiero el agua"
VERBS_NO_ARTICLE = {'tener', 'necesitar', 'querer'}


def _get_cache_dir() -> Path:
    """Obtener directorio de cache para modelos."""
    try:
        from ..config import MODELS_DIR
        cache_dir = MODELS_DIR / "grammar_models"
    except ImportError:
        cache_dir = Path(__file__).parent.parent.parent / "models" / "grammar_models"

    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def _load_model():
    """Carga lazy del modelo Flan-T5."""
    global _tokenizer, _model, _model_loaded, _load_error, _device

    if _model_loaded:
        return _model is not None

    # Verificar si esta deshabilitado
    if GRAMMAR_MODEL_CONFIG.get('disabled', False):
        _load_error = "Capa de gramatica deshabilitada en configuracion"
        _model_loaded = True
        print(f"[INFO] {_load_error}")
        return False

    try:
        import torch
        from transformers import T5Tokenizer, T5ForConditionalGeneration, logging

        # Reducir logging
        logging.set_verbosity_error()

        # Detectar GPU
        if torch.cuda.is_available():
            _device = torch.device("cuda")
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"[OK] GPU detectada: {gpu_name} ({gpu_memory:.1f}GB)")
        else:
            _device = torch.device("cpu")
            print("[INFO] GPU no disponible, usando CPU")

        cache_dir = _get_cache_dir()
        model_name = GRAMMAR_MODEL_CONFIG['model_name']

        print(f"[INFO] Cargando modelo de gramatica: {model_name}")
        print(f"       (Primera carga descarga ~300MB, puede tardar...)")

        # Cargar tokenizer y modelo Flan-T5
        _tokenizer = T5Tokenizer.from_pretrained(
            model_name,
            cache_dir=str(cache_dir),
            legacy=False
        )

        _model = T5ForConditionalGeneration.from_pretrained(
            model_name,
            cache_dir=str(cache_dir)
        )

        # Mover modelo a GPU si esta disponible
        _model = _model.to(_device)

        # Modo evaluacion (no entrenamiento)
        _model.eval()

        _model_loaded = True
        device_name = "GPU (CUDA)" if _device.type == "cuda" else "CPU"
        print(f"[OK] Modelo de gramatica cargado en {device_name}")
        return True

    except ImportError as e:
        _load_error = "Libreria 'transformers' no instalada. Instala con: pip install transformers torch"
        _model_loaded = True
        print(f"[WARN] {_load_error}")
        return False

    except Exception as e:
        _load_error = f"Error cargando modelo: {str(e)}"
        _model_loaded = True
        print(f"[WARN] {_load_error}")
        return False


class NeuralGrammarLayer:
    """
    Capa neural de correccion gramatical con Flan-T5.

    Usa instrucciones (system prompt) para controlar la salida
    y evitar alucinaciones.

    Ejemplo:
        layer = NeuralGrammarLayer()
        result = layer.correct("YO QUERER AGUA")
        # -> "Yo quiero agua"
    """

    def __init__(self, auto_load: bool = False):
        """
        Inicializa la capa de gramatica neural.

        Args:
            auto_load: Si True, carga el modelo inmediatamente.
        """
        self.is_available = False
        self._fallback_enabled = True

        # Usar reglas en lugar del modelo neural (mas rapido y preciso para LSC)
        self._use_rules = GRAMMAR_MODEL_CONFIG.get('use_rules', True)

        # System prompt configurable
        self.system_prompt = GRAMMAR_MODEL_CONFIG['system_prompt']

        if auto_load and not self._use_rules:
            self._ensure_loaded()

    def _ensure_loaded(self) -> bool:
        """Asegura que el modelo este cargado."""
        if not _model_loaded:
            return _load_model()
        return _model is not None

    @property
    def model_loaded(self) -> bool:
        """Indica si el modelo esta cargado y disponible."""
        return _model is not None and _tokenizer is not None

    def set_system_prompt(self, prompt: str):
        """
        Configura el system prompt para controlar la salida.

        Args:
            prompt: Instruccion para el modelo
        """
        self.system_prompt = prompt

    def correct(self, text: str) -> str:
        """
        Corrige gramaticalmente una secuencia de senas LSC.

        Args:
            text: Secuencia de senas (ej: "YO QUERER AGUA")

        Returns:
            Texto corregido en espanol (ej: "Yo quiero agua")
        """
        if not text or not text.strip():
            return text

        # Usar reglas directamente si esta habilitado (recomendado)
        if self._use_rules:
            return self._basic_correction(text)

        # Intentar cargar modelo neural si no esta en modo reglas
        if not self._ensure_loaded():
            if self._fallback_enabled:
                return self._basic_correction(text)
            return text

        try:
            return self._generate_correction(text)
        except Exception as e:
            print(f"[WARN] Error en correccion neural: {e}")
            if self._fallback_enabled:
                return self._basic_correction(text)
            return text

    def _generate_correction(self, text: str) -> str:
        """Genera la correccion usando Flan-T5."""
        import torch

        # Formato simple: "Corrige a espanol: YO QUERER AGUA"
        # Flan-T5 responde directamente con la correccion
        input_text = f"{self.system_prompt} {text.upper()}"

        # Tokenizar
        inputs = _tokenizer(
            input_text,
            return_tensors='pt',
            max_length=64,
            truncation=True
        )

        # Mover inputs a GPU si esta disponible
        if _device is not None:
            inputs = {k: v.to(_device) for k, v in inputs.items()}

        # Generar (sin gradientes para eficiencia)
        with torch.no_grad():
            outputs = _model.generate(
                inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                max_new_tokens=GRAMMAR_MODEL_CONFIG['max_new_tokens'],
                num_beams=GRAMMAR_MODEL_CONFIG['num_beams'],
                do_sample=GRAMMAR_MODEL_CONFIG['do_sample'],
                early_stopping=GRAMMAR_MODEL_CONFIG['early_stopping'],
                repetition_penalty=GRAMMAR_MODEL_CONFIG.get('repetition_penalty', 1.0),
            )

        # Decodificar
        result = _tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Limpiar resultado
        result = self._clean_output(result)

        return result if result else self._basic_correction(text)

    def _clean_output(self, text: str) -> str:
        """Limpia el output generado."""
        text = text.strip()

        # Remover prefijos comunes que el modelo podria agregar
        prefixes_to_remove = [
            "Traduccion:", "traduccion:", "TRADUCCION:",
            "La traduccion es:", "La traducción es:",
            "Respuesta:", "respuesta:",
            "LSC:", "lsc:",
            "Corrige a espanol:", "Corrige:",
            "En espanol:", "En español:",
        ]
        for prefix in prefixes_to_remove:
            if text.lower().startswith(prefix.lower()):
                text = text[len(prefix):].strip()

        # Remover patrones como "XXX -> YYY" o "XXX: YYY"
        if "->" in text:
            text = text.split("->")[-1].strip()
        if ": " in text and len(text.split(": ")) == 2:
            parts = text.split(": ")
            # Si la segunda parte parece una oracion, usarla
            if len(parts[1]) > 3:
                text = parts[1].strip()

        # Tomar solo la primera linea
        lines = text.split('\n')
        text = lines[0].strip()

        # Tomar solo la primera oracion si hay varias
        for sep in ['.', '!', '?']:
            if sep in text:
                parts = text.split(sep)
                text = parts[0] + sep
                break

        # Capitalizar primera letra
        if text:
            text = text[0].upper() + text[1:] if len(text) > 1 else text.upper()

        # Asegurar puntuacion final
        if text and not text.endswith(('.', '!', '?')):
            text += '.'

        return text

    def _basic_correction(self, text: str) -> str:
        """
        Correccion basada en reglas para LSC -> Espanol.

        Maneja las señas específicas del modelo:
        - Pronombres: YO, TU, EL, ELLA
        - Saludos: HOLA, ADIOS, GRACIAS
        - Verbos: QUERER, NECESITAR, GUSTAR, IR, TENER
        - Sustantivos: AGUA, COMIDA, CASA, FAMILIA, AYUDA
        - Estados: BIEN, MAL
        - Preguntas: QUE, COMO
        - Afirmacion/Negacion: SI, NO
        """
        # Normalizar entrada
        words = [w.lower().strip() for w in text.strip().split() if w.strip()]
        if not words:
            return text

        # =====================================================================
        # CASO 1: Palabra unica (saludos, afirmaciones, preguntas)
        # =====================================================================
        if len(words) == 1:
            word = words[0]
            # Saludos y expresiones
            if word in GREETINGS:
                return GREETINGS[word]
            # Palabras de pregunta solas
            if word == 'como':
                return "¿Cómo?"
            if word == 'que':
                return "¿Qué?"
            # Sustantivo solo
            if word in NOUNS:
                article, noun, _ = NOUNS[word]
                if article:
                    return f"{article.capitalize()} {noun}."
                return f"{noun.capitalize()}."
            # Estados solos (implica "Estoy bien/mal")
            if word in STATES:
                return f"Estoy {word}."
            # Pronombre solo
            if word in PRONOUNS:
                return f"{word.capitalize()}."
            # Cualquier otra palabra
            return f"{word.capitalize()}."

        # =====================================================================
        # CASO 2: Detectar componentes de la oracion
        # =====================================================================
        subject = None
        verb = None
        negation = False
        question_word = None
        objects = []  # sustantivos, estados, etc.
        greeting_start = None  # Saludo al inicio

        for i, word in enumerate(words):
            if word == 'no':
                negation = True
            elif word in QUESTION_WORDS:
                question_word = word
            elif word in PRONOUNS and subject is None:
                subject = word
            elif word in VERB_CONJUGATIONS or word == 'gustar':
                verb = word
            elif word in NOUNS or word in STATES:
                objects.append(word)
            elif word in GREETINGS:
                # Guardar saludo si es al inicio
                if i == 0:
                    greeting_start = word
            else:
                objects.append(word)

        # =====================================================================
        # CASO 3: Preguntas con QUE o COMO
        # =====================================================================
        if question_word:
            if question_word == 'como':
                # "COMO TU" -> "¿Cómo estás?"
                # "COMO EL" -> "¿Cómo está?"
                if subject:
                    estar_form = VERB_CONJUGATIONS['estar'].get(subject, 'está')
                    return f"¿Cómo {estar_form}?"
                return "¿Cómo estás?"

            elif question_word == 'que':
                # "QUE TU QUERER" -> "¿Qué quieres?"
                # "QUE QUERER" -> "¿Qué quiere?"
                if verb and verb != 'gustar':
                    verb_form = VERB_CONJUGATIONS.get(verb, {}).get(subject or 'tu', verb)
                    return f"¿Qué {verb_form}?"
                return "¿Qué?"

        # =====================================================================
        # CASO 4: Oraciones con GUSTAR (construccion especial)
        # =====================================================================
        if verb == 'gustar':
            # "YO GUSTAR COMIDA" -> "Me gusta la comida"
            # "TU GUSTAR AGUA" -> "Te gusta el agua"
            gustar_form = GUSTAR_FORMS.get(subject, GUSTAR_FORMS['default'])

            if objects:
                obj = objects[0]
                if obj in NOUNS:
                    article, noun, _ = NOUNS[obj]
                    if article:
                        return f"{gustar_form} {article} {noun}."
                    return f"{gustar_form} {noun}."
                return f"{gustar_form} {obj}."
            return f"{gustar_form}."

        # =====================================================================
        # CASO 5: Oraciones con estados BIEN/MAL (requieren ESTAR)
        # =====================================================================
        if any(s in STATES for s in objects) and not verb:
            state = next(s for s in objects if s in STATES)
            other_objects = [o for o in objects if o != state]

            if subject:
                estar_form = VERB_CONJUGATIONS['estar'].get(subject, 'esta')
                subject_cap = subject.capitalize()
                if negation:
                    return f"{subject_cap} no {estar_form} {state}."
                return f"{subject_cap} {estar_form} {state}."
            else:
                if negation:
                    return f"No estoy {state}."
                return f"Estoy {state}."

        # =====================================================================
        # CASO 6: Oraciones normales con verbo
        # =====================================================================
        if verb:
            verb_forms = VERB_CONJUGATIONS.get(verb, {})
            conjugated = verb_forms.get(subject or 'el', verb_forms.get('default', verb))

            # Determinar si este verbo usa articulos
            use_article = verb not in VERBS_NO_ARTICLE

            # Construir oracion
            parts = []

            # Saludo al inicio si existe (con coma)
            if greeting_start:
                greeting_text = GREETINGS[greeting_start].rstrip('.!?')
                parts.append(greeting_text + ',')

            # Sujeto (minuscula si hay saludo antes)
            if subject:
                if greeting_start:
                    parts.append(subject.lower())
                else:
                    parts.append(subject.capitalize())

            # Negacion
            if negation:
                parts.append('no')

            # Verbo conjugado
            parts.append(conjugated)

            # Preposicion si es necesario (ej: "ir A casa")
            preposition = VERB_PREPOSITIONS.get(verb, '')

            # Objetos/complementos
            for obj in objects:
                if obj in NOUNS:
                    article, noun, alt_article = NOUNS[obj]
                    # Usar articulo alternativo si el verbo no usa articulo
                    if not use_article and alt_article is not None:
                        article = alt_article
                    if preposition:
                        if article:
                            parts.append(f"{preposition} {article} {noun}")
                        else:
                            parts.append(f"{preposition} {noun}")
                        preposition = ''  # Solo usar una vez
                    else:
                        if article:
                            parts.append(f"{article} {noun}")
                        else:
                            parts.append(noun)
                elif obj in STATES:
                    parts.append(obj)
                else:
                    if preposition:
                        parts.append(f"{preposition} {obj}")
                        preposition = ''
                    else:
                        parts.append(obj)

            result = ' '.join(parts)
            if result:
                result = result[0].upper() + result[1:]
                if not result.endswith(('.', '!', '?')):
                    result += '.'
            return result

        # =====================================================================
        # CASO 7: Sin verbo reconocido - solo unir palabras
        # =====================================================================
        # Si solo hay saludos, unirlos correctamente
        greetings_only = all(w in GREETINGS for w in words)
        if greetings_only:
            # "GRACIAS ADIOS" -> "Gracias. Adios."
            result_parts = [GREETINGS[w] for w in words]
            return ' '.join(result_parts)

        # Combinar otras palabras
        result_parts = []
        for word in words:
            if word in GREETINGS:
                result_parts.append(GREETINGS[word].rstrip('.!?'))
            elif word in NOUNS:
                article, noun, _ = NOUNS[word]
                if article:
                    result_parts.append(f"{article} {noun}")
                else:
                    result_parts.append(noun)
            elif word in PRONOUNS:
                result_parts.append(word.capitalize())
            else:
                result_parts.append(word)

        result = ' '.join(result_parts)
        if result:
            result = result[0].upper() + result[1:]
            if not result.endswith(('.', '!', '?')):
                result += '.'

        return result

    def correct_signs(self, signs: List[str]) -> str:
        """
        Corrige una lista de senas detectadas.

        Args:
            signs: Lista de nombres de senas

        Returns:
            Oracion corregida en espanol
        """
        text = " ".join(signs)
        return self.correct(text)

    def preload(self) -> bool:
        """Pre-carga el modelo en memoria."""
        return self._ensure_loaded()

    def set_fallback(self, enabled: bool):
        """Activa/desactiva el fallback a correccion basica."""
        self._fallback_enabled = enabled

    def get_model_info(self) -> Dict:
        """Obtiene informacion sobre el modelo cargado."""
        return {
            'model_name': GRAMMAR_MODEL_CONFIG['model_name'],
            'loaded': self.model_loaded,
            'error': _load_error,
            'cache_dir': str(_get_cache_dir()),
            'system_prompt': self.system_prompt[:50] + '...' if len(self.system_prompt) > 50 else self.system_prompt,
        }


# Instancia global
_layer_instance = None


def get_grammar_layer() -> NeuralGrammarLayer:
    """Obtiene la instancia global de la capa de gramatica."""
    global _layer_instance
    if _layer_instance is None:
        _layer_instance = NeuralGrammarLayer(auto_load=False)
    return _layer_instance


def correct_lsc_to_spanish(text: str) -> str:
    """Funcion de conveniencia para corregir texto LSC a espanol."""
    return get_grammar_layer().correct(text)


# Test
if __name__ == "__main__":
    print("=" * 60)
    print("Test de Correccion Gramatical con Flan-T5")
    print("=" * 60)

    layer = NeuralGrammarLayer(auto_load=True)

    if layer.model_loaded:
        test_cases = [
            "YO QUERER AGUA",
            "TU NECESITAR AYUDA",
            "DONDE ESTAR BANO",
            "NOSOTROS IR CASA",
        ]

        print("\nResultados:")
        print("-" * 60)
        for test in test_cases:
            result = layer.correct(test)
            print(f"LSC:     {test}")
            print(f"Espanol: {result}")
            print("-" * 60)
    else:
        print(f"\n[ERROR] No se pudo cargar el modelo: {_load_error}")
