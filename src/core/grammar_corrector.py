"""
Corrector Gramatical para LSC -> Español.

Sistema híbrido:
1. Modo REGLAS (por defecto): Rápido, sin alucinaciones, basado en conjugación y estructura
2. Modo NEURAL (opcional): Usa modelos de lenguaje (más lento, puede alucinar)

Para LSC a Español, las reglas cubren la mayoría de casos porque:
- LSC usa estructura SOV (Sujeto-Objeto-Verbo) vs SVO en español
- Los verbos en LSC están en infinitivo
- No hay artículos ni preposiciones en LSC
"""

from typing import Dict, List, Optional, Tuple
import re


# ============================================================================
# DICCIONARIOS DE CONJUGACIÓN
# ============================================================================

# Conjugaciones de verbos comunes (infinitivo -> presente indicativo)
VERB_CONJUGATIONS = {
    # Verbo: {sujeto: conjugación}
    "querer": {
        "yo": "quiero", "tu": "quieres", "el": "quiere", "ella": "quiere",
        "nosotros": "queremos", "ustedes": "quieren", "ellos": "quieren"
    },
    "necesitar": {
        "yo": "necesito", "tu": "necesitas", "el": "necesita", "ella": "necesita",
        "nosotros": "necesitamos", "ustedes": "necesitan", "ellos": "necesitan"
    },
    "tener": {
        "yo": "tengo", "tu": "tienes", "el": "tiene", "ella": "tiene",
        "nosotros": "tenemos", "ustedes": "tienen", "ellos": "tienen"
    },
    "ir": {
        "yo": "voy", "tu": "vas", "el": "va", "ella": "va",
        "nosotros": "vamos", "ustedes": "van", "ellos": "van"
    },
    "ser": {
        "yo": "soy", "tu": "eres", "el": "es", "ella": "es",
        "nosotros": "somos", "ustedes": "son", "ellos": "son"
    },
    "estar": {
        "yo": "estoy", "tu": "estas", "el": "esta", "ella": "esta",
        "nosotros": "estamos", "ustedes": "estan", "ellos": "estan"
    },
    "poder": {
        "yo": "puedo", "tu": "puedes", "el": "puede", "ella": "puede",
        "nosotros": "podemos", "ustedes": "pueden", "ellos": "pueden"
    },
    "hacer": {
        "yo": "hago", "tu": "haces", "el": "hace", "ella": "hace",
        "nosotros": "hacemos", "ustedes": "hacen", "ellos": "hacen"
    },
    "decir": {
        "yo": "digo", "tu": "dices", "el": "dice", "ella": "dice",
        "nosotros": "decimos", "ustedes": "dicen", "ellos": "dicen"
    },
    "ver": {
        "yo": "veo", "tu": "ves", "el": "ve", "ella": "ve",
        "nosotros": "vemos", "ustedes": "ven", "ellos": "ven"
    },
    "dar": {
        "yo": "doy", "tu": "das", "el": "da", "ella": "da",
        "nosotros": "damos", "ustedes": "dan", "ellos": "dan"
    },
    "saber": {
        "yo": "se", "tu": "sabes", "el": "sabe", "ella": "sabe",
        "nosotros": "sabemos", "ustedes": "saben", "ellos": "saben"
    },
    "venir": {
        "yo": "vengo", "tu": "vienes", "el": "viene", "ella": "viene",
        "nosotros": "venimos", "ustedes": "vienen", "ellos": "vienen"
    },
    "gustar": {
        "yo": "gusto", "tu": "gustas", "el": "gusta", "ella": "gusta",
        "nosotros": "gustamos", "ustedes": "gustan", "ellos": "gustan"
    },
    "llamar": {
        "yo": "llamo", "tu": "llamas", "el": "llama", "ella": "llama",
        "nosotros": "llamamos", "ustedes": "llaman", "ellos": "llaman"
    },
    "comer": {
        "yo": "como", "tu": "comes", "el": "come", "ella": "come",
        "nosotros": "comemos", "ustedes": "comen", "ellos": "comen"
    },
    "beber": {
        "yo": "bebo", "tu": "bebes", "el": "bebe", "ella": "bebe",
        "nosotros": "bebemos", "ustedes": "beben", "ellos": "beben"
    },
    "vivir": {
        "yo": "vivo", "tu": "vives", "el": "vive", "ella": "vive",
        "nosotros": "vivimos", "ustedes": "viven", "ellos": "viven"
    },
    "trabajar": {
        "yo": "trabajo", "tu": "trabajas", "el": "trabaja", "ella": "trabaja",
        "nosotros": "trabajamos", "ustedes": "trabajan", "ellos": "trabajan"
    },
    "estudiar": {
        "yo": "estudio", "tu": "estudias", "el": "estudia", "ella": "estudia",
        "nosotros": "estudiamos", "ustedes": "estudian", "ellos": "estudian"
    },
    "hablar": {
        "yo": "hablo", "tu": "hablas", "el": "habla", "ella": "habla",
        "nosotros": "hablamos", "ustedes": "hablan", "ellos": "hablan"
    },
    "escuchar": {
        "yo": "escucho", "tu": "escuchas", "el": "escucha", "ella": "escucha",
        "nosotros": "escuchamos", "ustedes": "escuchan", "ellos": "escuchan"
    },
    "ayudar": {
        "yo": "ayudo", "tu": "ayudas", "el": "ayuda", "ella": "ayuda",
        "nosotros": "ayudamos", "ustedes": "ayudan", "ellos": "ayudan"
    },
    "entender": {
        "yo": "entiendo", "tu": "entiendes", "el": "entiende", "ella": "entiende",
        "nosotros": "entendemos", "ustedes": "entienden", "ellos": "entienden"
    },
    "aprender": {
        "yo": "aprendo", "tu": "aprendes", "el": "aprende", "ella": "aprende",
        "nosotros": "aprendemos", "ustedes": "aprenden", "ellos": "aprenden"
    },
    "dormir": {
        "yo": "duermo", "tu": "duermes", "el": "duerme", "ella": "duerme",
        "nosotros": "dormimos", "ustedes": "duermen", "ellos": "duermen"
    },
    "sentir": {
        "yo": "siento", "tu": "sientes", "el": "siente", "ella": "siente",
        "nosotros": "sentimos", "ustedes": "sienten", "ellos": "sienten"
    },
    "pensar": {
        "yo": "pienso", "tu": "piensas", "el": "piensa", "ella": "piensa",
        "nosotros": "pensamos", "ustedes": "piensan", "ellos": "piensan"
    },
    "creer": {
        "yo": "creo", "tu": "crees", "el": "cree", "ella": "cree",
        "nosotros": "creemos", "ustedes": "creen", "ellos": "creen"
    },
    "conocer": {
        "yo": "conozco", "tu": "conoces", "el": "conoce", "ella": "conoce",
        "nosotros": "conocemos", "ustedes": "conocen", "ellos": "conocen"
    },
    "salir": {
        "yo": "salgo", "tu": "sales", "el": "sale", "ella": "sale",
        "nosotros": "salimos", "ustedes": "salen", "ellos": "salen"
    },
    "llegar": {
        "yo": "llego", "tu": "llegas", "el": "llega", "ella": "llega",
        "nosotros": "llegamos", "ustedes": "llegan", "ellos": "llegan"
    },
    "esperar": {
        "yo": "espero", "tu": "esperas", "el": "espera", "ella": "espera",
        "nosotros": "esperamos", "ustedes": "esperan", "ellos": "esperan"
    },
    "buscar": {
        "yo": "busco", "tu": "buscas", "el": "busca", "ella": "busca",
        "nosotros": "buscamos", "ustedes": "buscan", "ellos": "buscan"
    },
    "encontrar": {
        "yo": "encuentro", "tu": "encuentras", "el": "encuentra", "ella": "encuentra",
        "nosotros": "encontramos", "ustedes": "encuentran", "ellos": "encuentran"
    },
    "pedir": {
        "yo": "pido", "tu": "pides", "el": "pide", "ella": "pide",
        "nosotros": "pedimos", "ustedes": "piden", "ellos": "piden"
    },
    "preguntar": {
        "yo": "pregunto", "tu": "preguntas", "el": "pregunta", "ella": "pregunta",
        "nosotros": "preguntamos", "ustedes": "preguntan", "ellos": "preguntan"
    },
    "responder": {
        "yo": "respondo", "tu": "respondes", "el": "responde", "ella": "responde",
        "nosotros": "respondemos", "ustedes": "responden", "ellos": "responden"
    },
    "comprar": {
        "yo": "compro", "tu": "compras", "el": "compra", "ella": "compra",
        "nosotros": "compramos", "ustedes": "compran", "ellos": "compran"
    },
    "pagar": {
        "yo": "pago", "tu": "pagas", "el": "paga", "ella": "paga",
        "nosotros": "pagamos", "ustedes": "pagan", "ellos": "pagan"
    },
}

# Sujetos reconocidos
SUBJECTS = {
    "yo", "tu", "usted", "el", "ella", "nosotros", "ustedes", "ellos", "ellas"
}

# Palabras que indican pregunta
QUESTION_WORDS = {
    "que", "como", "donde", "cuando", "quien", "cual", "cuanto", "por_que", "porque"
}

# Sustantivos comunes (para agregar artículos)
NOUNS_MASCULINE = {
    "agua", "cafe", "te", "libro", "telefono", "carro", "trabajo", "dinero",
    "tiempo", "dia", "mes", "ano", "nombre", "numero", "lugar", "hospital",
    "doctor", "medico", "bano", "banco", "mercado", "parque", "cine",
    "pan", "arroz", "pollo", "pescado", "huevo", "queso", "jugo", "vaso"
}

# Palabras que NO necesitan artículo (sustantivos que funcionan como objeto directo simple)
NO_ARTICLE_NEEDED = {
    "agua", "comida", "ayuda", "hambre", "sed", "sueno", "frio", "calor"
}

NOUNS_FEMININE = {
    "casa", "escuela", "comida", "familia", "madre", "hermana", "amiga",
    "ciudad", "calle", "tienda", "iglesia", "biblioteca", "universidad"
}


class RuleBasedGrammarCorrector:
    """
    Corrector gramatical basado en reglas para LSC -> Español.

    Rápido, determinístico, sin alucinaciones.
    """

    def __init__(self):
        self.verb_conjugations = VERB_CONJUGATIONS
        self.subjects = SUBJECTS
        self.question_words = QUESTION_WORDS

    def correct(self, text: str) -> str:
        """
        Corrige una secuencia de señas LSC a español.

        Args:
            text: Secuencia de señas (ej: "YO QUERER AGUA")

        Returns:
            Texto corregido (ej: "Yo quiero agua")
        """
        if not text or not text.strip():
            return text

        # Normalizar: minúsculas y dividir en palabras
        words = text.strip().lower().split()

        if not words:
            return text

        # Detectar si es pregunta ANTES de conjugar (para evitar confundir "como" verbo con "como" pregunta)
        is_question = any(w in self.question_words for w in words)

        # Detectar sujeto y verbo
        subject, verb_idx, verb = self._find_subject_and_verb(words)

        # Conjugar verbo si se encontró
        if verb and subject:
            conjugated = self._conjugate_verb(verb, subject)
            if conjugated and verb_idx is not None:
                words[verb_idx] = conjugated

        # Reordenar palabras (LSC es SOV, español es SVO)
        words = self._reorder_to_svo(words, subject, verb_idx)

        # Agregar artículos donde sea necesario
        words = self._add_articles(words)

        # Construir oración final
        result = " ".join(words)

        # Capitalizar primera letra
        result = result[0].upper() + result[1:] if len(result) > 1 else result.upper()

        # Agregar puntuación (usar flag is_question ya calculado)
        result = self._add_punctuation(result, is_question)

        return result

    def _find_subject_and_verb(self, words: List[str]) -> Tuple[Optional[str], Optional[int], Optional[str]]:
        """Encuentra el sujeto y verbo en la oración."""
        subject = None
        verb = None
        verb_idx = None
        is_question = any(w in self.question_words for w in words)

        for i, word in enumerate(words):
            # Buscar sujeto
            if word in self.subjects:
                subject = word

            # Buscar verbo (en infinitivo)
            if word in self.verb_conjugations:
                verb = word
                verb_idx = i

        # Si no hay sujeto explícito
        if verb and not subject:
            # Para preguntas con "donde", "como", etc., usar tercera persona
            if is_question:
                subject = "el"  # Tercera persona para preguntas
            else:
                subject = "yo"

        return subject, verb_idx, verb

    def _conjugate_verb(self, verb: str, subject: str) -> Optional[str]:
        """Conjuga el verbo según el sujeto."""
        if verb not in self.verb_conjugations:
            return None

        conjugations = self.verb_conjugations[verb]

        # Normalizar sujeto
        subject_key = subject
        if subject in ["usted"]:
            subject_key = "el"  # Usted usa conjugación de tercera persona
        elif subject in ["ellas"]:
            subject_key = "ellos"

        return conjugations.get(subject_key, verb)

    def _reorder_to_svo(self, words: List[str], subject: Optional[str], verb_idx: Optional[int]) -> List[str]:
        """
        Reordena de SOV (LSC) a SVO (Español).
        LSC: YO AGUA QUERER -> Español: YO QUIERO AGUA
        """
        if verb_idx is None or len(words) < 2:
            return words

        # Si el verbo está al final y hay objeto antes, mover verbo
        if verb_idx == len(words) - 1 and verb_idx > 0:
            # Encontrar dónde insertar el verbo (después del sujeto)
            subject_idx = None
            for i, word in enumerate(words):
                if word in self.subjects:
                    subject_idx = i
                    break

            if subject_idx is not None:
                verb = words.pop(verb_idx)
                words.insert(subject_idx + 1, verb)

        return words

    def _add_articles(self, words: List[str]) -> List[str]:
        """Agrega artículos donde sea necesario."""
        result = []

        for i, word in enumerate(words):
            # No agregar artículo si la palabra anterior ya es un artículo
            prev_word = result[-1] if result else ""
            if prev_word in ["el", "la", "los", "las", "un", "una"]:
                result.append(word)
                continue

            # No agregar artículo después de sujeto o antes de verbo conjugado
            if word in self.subjects:
                result.append(word)
                continue

            # No agregar artículo para ciertas palabras
            if word in NO_ARTICLE_NEEDED:
                result.append(word)
                continue

            # Agregar artículo para sustantivos conocidos
            if word in NOUNS_MASCULINE:
                result.append("el")
                result.append(word)
            elif word in NOUNS_FEMININE:
                result.append("la")
                result.append(word)
            else:
                result.append(word)

        return result

    def _add_punctuation(self, text: str, is_question: bool) -> str:
        """Agrega puntuación apropiada."""
        if is_question:
            # Usar caracteres ASCII para mejor compatibilidad
            if not text.startswith("?"):
                text = "?" + text
            if not text.endswith("?"):
                text = text + "?"
        else:
            if not text.endswith((".", "!", "?")):
                text = text + "."

        return text


class GrammarCorrector:
    """
    Corrector gramatical híbrido.

    Modos:
    - "rules": Corrección basada en reglas (rápido, sin alucinaciones)
    - "neural": Corrección con modelo GPT-2 (lento, puede alucinar)
    """

    def __init__(self, mode: str = "rules"):
        """
        Inicializa el corrector.

        Args:
            mode: "rules" o "neural"
        """
        self.mode = mode
        self.rule_corrector = RuleBasedGrammarCorrector()
        self._neural_layer = None

    def correct(self, text: str) -> str:
        """
        Corrige una secuencia de señas LSC a español.

        Args:
            text: Secuencia de señas

        Returns:
            Texto corregido
        """
        if self.mode == "rules":
            return self.rule_corrector.correct(text)
        elif self.mode == "neural":
            return self._neural_correct(text)
        else:
            return self.rule_corrector.correct(text)

    def _neural_correct(self, text: str) -> str:
        """Corrección con modelo neural."""
        if self._neural_layer is None:
            try:
                from .neural_grammar_layer import NeuralGrammarLayer
                self._neural_layer = NeuralGrammarLayer(auto_load=True)
            except Exception as e:
                print(f"[WARN] No se pudo cargar modelo neural: {e}")
                return self.rule_corrector.correct(text)

        return self._neural_layer.correct(text)

    def set_mode(self, mode: str):
        """Cambia el modo de corrección."""
        if mode in ["rules", "neural"]:
            self.mode = mode

    def get_mode(self) -> str:
        """Retorna el modo actual."""
        return self.mode


# Instancia global
_corrector = None


def get_corrector(mode: str = "rules") -> GrammarCorrector:
    """Obtiene la instancia global del corrector."""
    global _corrector
    if _corrector is None:
        _corrector = GrammarCorrector(mode=mode)
    return _corrector


def correct_lsc(text: str, mode: str = "rules") -> str:
    """
    Función de conveniencia para corregir texto LSC.

    Args:
        text: Texto en LSC
        mode: "rules" (rápido) o "neural" (lento)

    Returns:
        Texto corregido en español
    """
    corrector = get_corrector(mode)
    corrector.set_mode(mode)
    return corrector.correct(text)


# Test
if __name__ == "__main__":
    print("=" * 60)
    print("Test de Corrector Gramatical LSC -> Espanol")
    print("=" * 60)

    test_cases = [
        "YO QUERER AGUA",
        "YO NECESITAR AYUDA",
        "TU COMO LLAMAR",
        "NOSOTROS IR CASA",
        "EL TENER HAMBRE",
        "YO COMER COMIDA",
        "DONDE ESTAR BANO",
        "QUE TU QUERER",
        "YO TRABAJAR HOSPITAL",
        "ELLA ESTUDIAR UNIVERSIDAD",
    ]

    corrector = RuleBasedGrammarCorrector()

    print("\nResultados:")
    print("-" * 60)
    for test in test_cases:
        result = corrector.correct(test)
        print(f"LSC:     {test}")
        print(f"Espanol: {result}")
        print("-" * 60)
