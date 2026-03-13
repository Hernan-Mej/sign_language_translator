# 🤟 Traductor de Lengua de Señas Colombiana (LSC)

Sistema de traducción de Lengua de Señas Colombiana a español utilizando inteligencia artificial, con soporte para detección dual de manos, construcción de oraciones y corrección gramatical neural.

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13+-orange.svg)
![GPT-2](https://img.shields.io/badge/GPT--2-Spanish-green.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## 📋 Descripción

Este proyecto es el resultado de una investigación académica orientada a favorecer la inclusión comunicativa de personas con discapacidad auditiva y del habla en el Distrito de Riohacha, Colombia. El sistema integra técnicas de visión por computador, aprendizaje profundo y procesamiento de lenguaje natural para interpretar señas de la LSC y convertirlas a español gramaticalmente correcto.

### 🎯 Características Principales

- **Detección Dual de Manos**: Reconoce señas que requieren una o ambas manos
- **Construcción de Oraciones**: Acumula señas para formar oraciones completas
- **Corrección Gramatical Neural**: Convierte secuencias LSC a español correcto usando GPT-2
- **Interfaz en Español**: UI completa diseñada para usuarios hispanohablantes
- **Soporte GPU**: Aceleración por hardware para entrenamiento e inferencia

## 🏗️ Arquitectura del Sistema

```
┌─────────────────────────────────────────────────────────────────┐
│                    FLUJO DE TRADUCCIÓN                          │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│   📹 Video (30 FPS)                                             │
│        │                                                         │
│        ▼                                                         │
│   ┌─────────────────────────────────────┐                       │
│   │  MediaPipe Hands                     │                       │
│   │  21 landmarks × 2 manos              │                       │
│   └─────────────────────────────────────┘                       │
│        │                                                         │
│        ▼                                                         │
│   ┌─────────────────────────────────────┐                       │
│   │  Extractor de Características        │                       │
│   │  Vector de 500 dimensiones           │                       │
│   └─────────────────────────────────────┘                       │
│        │                                                         │
│        ▼                                                         │
│   ┌─────────────────────────────────────┐                       │
│   │  Bi-LSTM + Multi-Head Attention     │                       │
│   │  Clasificación de señas              │                       │
│   └─────────────────────────────────────┘                       │
│        │                                                         │
│        ▼                                                         │
│   ┌─────────────────────────────────────┐                       │
│   │  Acumulador de Oraciones            │                       │
│   │  "YO QUERER AGUA"                    │                       │
│   └─────────────────────────────────────┘                       │
│        │                                                         │
│        ▼                                                         │
│   ┌─────────────────────────────────────┐                       │
│   │  GPT-2 Spanish (Capa Neural)        │                       │
│   │  Corrección gramatical               │                       │
│   └─────────────────────────────────────┘                       │
│        │                                                         │
│        ▼                                                         │
│   📝 "Yo quiero agua"                                           │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

## 📁 Estructura del Proyecto

```
sign_language_translator/
│
├── main.py                          # Punto de entrada
├── requirements.txt                 # Dependencias
├── README.md                        # Este archivo
│
├── src/
│   ├── config.py                    # Configuración centralizada
│   │
│   ├── core/                        # Módulos principales
│   │   ├── keypoints_extractor.py   # Extracción de características (500-dim)
│   │   ├── data_augmentation.py     # Aumentación de datos
│   │   ├── trainer.py               # Pipeline de entrenamiento
│   │   ├── translator.py            # Traducción en tiempo real
│   │   └── neural_grammar_layer.py  # Corrección gramatical GPT-2
│   │
│   ├── models/
│   │   └── advanced_model.py        # Arquitectura Bi-LSTM + Attention
│   │
│   └── ui/
│       └── main_app.py              # Interfaz gráfica (CustomTkinter)
│
├── data/
│   ├── raw/                         # Datos capturados
│   │   └── [nombre_seña]/
│   │       └── sample_XXXX.npy
│   ├── processed/                   # Datasets procesados
│   └── sign_map.json                # Mapeo de señas
│
├── models/
│   ├── *.keras                      # Modelos entrenados
│   └── grammar_models/              # Cache de GPT-2 Spanish
│
├── docs/                            # Documentación técnica
│   └── SECCION_TECNICA_MONOGRAFIA.md
│
└── logs/                            # Registros de entrenamiento
```

## 🚀 Instalación

### Requisitos Previos
- Python 3.9 o superior
- Cámara web funcional
- (Opcional) GPU NVIDIA con CUDA para aceleración

### Pasos de Instalación

```bash
# Clonar el repositorio
git clone https://github.com/Hernan-Mej/sign_language_translator.git
cd sign_language_translator

# Crear entorno virtual (recomendado)
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Instalar dependencias
pip install -r requirements.txt
```

### Soporte GPU (Opcional)

```bash
# Para TensorFlow con GPU
pip install tensorflow[and-cuda]

# Para PyTorch con GPU
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

## 💻 Uso

### Iniciar la Interfaz Gráfica

```bash
python main.py
# o
py -m src.main gui
```

### Línea de Comandos

```bash
# Capturar datos para una seña
python main.py --capture --sign "hola" --samples 15 --frames 30

# Entrenar modelo
python main.py --train --gpu --epochs 150

# Ejecutar traducción
python main.py --translate --model-path models/mi_modelo.keras
```

## 📸 Módulos de la Interfaz

### 1. Captura de Datos
- Especificar nombre de la seña
- Configurar número de muestras (15-20 recomendado)
- Frames por muestra (30 = ~1 segundo)
- Modo auto-captura disponible

### 2. Entrenamiento
- Visualización del dataset
- Habilitación de GPU
- Aumentación de datos
- Monitoreo de métricas en tiempo real

### 3. Traducción
- Selección de modelo entrenado
- Visualización de video en tiempo real
- Panel de señas detectadas (LSC)
- Panel de traducción corregida (Español)
- Toggle de corrección gramatical

## 📊 Diccionario de Señas Recomendado

Para una demostración funcional, se recomienda un diccionario de 20 señas:

| Categoría | Señas |
|-----------|-------|
| Pronombres | YO, TÚ, ÉL/ELLA |
| Saludos | HOLA, ADIÓS, GRACIAS |
| Verbos | QUERER, NECESITAR, GUSTAR, IR, TENER |
| Sustantivos | AGUA, COMIDA, CASA, FAMILIA, AYUDA |
| Estados | BIEN, MAL |
| Interrogativos | QUÉ, CÓMO |
| Respuestas | SÍ, NO |

### Ejemplos de Traducción

| Entrada (LSC) | Salida (Español) |
|---------------|------------------|
| YO QUERER AGUA | Yo quiero agua |
| TÚ IR CASA | Tú vas a la casa |
| CÓMO TÚ | ¿Cómo estás? |
| YO NECESITAR AYUDA | Yo necesito ayuda |

## 🔧 Características Técnicas

### Vector de Características (500 dimensiones)

| Tipo | Dims | Descripción |
|------|------|-------------|
| Espaciales | 126 | Coordenadas 21 landmarks × 2 manos |
| Geométricas | 70 | Ángulos y distancias |
| Morfológicas | 30 | Área, proporción, extensión |
| Temporales | 252 | Velocidad + aceleración |
| Inter-manuales | 20 | Relación entre manos |
| Lateralidad | 2 | Mano dominante |

### Modelo de Clasificación

```
Input (30 frames × 500 features)
    ↓
Proyección + Encoding Posicional
    ↓
Conv1D (patrones locales)
    ↓
Bi-LSTM × 2 (512 unidades)
    ↓
Multi-Head Attention (8 cabezas)
    ↓
Pooling Ponderado
    ↓
Dense + Dropout (0.4)
    ↓
Softmax (num_clases)
```

### Corrección Gramatical Neural

- **Modelo**: GPT-2 Spanish (pre-entrenado)
- **Modo**: Inferencia con pesos congelados
- **Función**: Conversión LSC → Español gramatical
- **Cache**: `models/grammar_models/` (~500MB primera descarga)

## 📚 API de Referencia

### SignLanguageTranslator

```python
from src.core import SignLanguageTranslator

# Inicializar traductor
translator = SignLanguageTranslator(
    model_path="models/mi_modelo.keras",
    sign_map_path="data/sign_map.json",
    use_grammar_correction=True  # Habilitar GPT-2
)

# Procesar frame
frame, translation, info = translator.process_frame(frame)

# Obtener oraciones
raw = translator.get_raw_sentence()        # "YO QUERER AGUA"
corrected = translator.get_corrected_sentence()  # "Yo quiero agua"

# Toggle corrección
translator.set_grammar_correction(True/False)
```

### NeuralGrammarLayer

```python
from src.core import NeuralGrammarLayer

# Inicializar capa de gramática
grammar = NeuralGrammarLayer(auto_load=False)

# Corregir texto
resultado = grammar.correct("YO QUERER AGUA")
# → "Yo quiero agua"

# Corregir lista de señas
resultado = grammar.correct_signs(["YO", "IR", "CASA"])
# → "Yo voy a la casa"
```

## 📖 Documentación Adicional

- [Sección Técnica para Monografía](docs/SECCION_TECNICA_MONOGRAFIA.md)
- [Diccionario LSC - Colombia Aprende](https://www.colombiaaprende.edu.co/)

## 🎓 Contexto Académico

Este proyecto fue desarrollado como parte de una investigación académica para analizar el potencial de la inteligencia artificial como alternativa para favorecer la inclusión comunicativa de personas con discapacidad auditiva y del habla en el Distrito de Riohacha, La Guajira, Colombia.

**Universidad de La Guajira**

## 📄 Licencia

MIT License - Libre para uso personal, académico y comercial.

## 🤝 Contribuciones

Las contribuciones son bienvenidas. Por favor, abra un issue para discutir cambios mayores antes de enviar un pull request.

---

*Desarrollado con ❤️ para la comunidad sorda colombiana*