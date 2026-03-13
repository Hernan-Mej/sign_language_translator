# Sección Técnica para la Monografía
## 4.3. Resultados del Modelo Exploratorio de IA

*Este documento contiene el texto actualizado para reemplazar/complementar la sección 4.3 de la monografía, reflejando la arquitectura actual del prototipo.*

---

### 4.3. Resultados del Modelo Exploratorio de IA

Como se planteó dentro del tercer objetivo específico, se elaboró un modelo conceptual y prototipo exploratorio que ilustra cómo la inteligencia artificial puede emplearse para apoyar la inclusión comunicativa de personas con discapacidad auditiva y del habla en el Distrito de Riohacha. Este modelo constituye una implementación funcional que integra técnicas de visión por computador, aprendizaje profundo y procesamiento de lenguaje natural para la interpretación de la Lengua de Señas Colombiana (LSC) y su conversión a español gramaticalmente correcto.

**Enlace al repositorio del proyecto con el código fuente y documentación técnica:**
https://github.com/Hernan-Mej/sign_language_translator.git

---

### 4.3.1. Arquitectura General del Sistema

El prototipo se estructura como un sistema modular de procesamiento en cascada, donde cada componente cumple una función específica dentro del flujo de traducción. La arquitectura general se compone de cuatro capas principales que operan de manera secuencial:

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    ARQUITECTURA DEL SISTEMA                              │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│   [1. ENTRADA]                                                           │
│        │                                                                 │
│        ▼                                                                 │
│   ┌─────────────────────────────────────────────┐                       │
│   │     Captura de Video (Cámara/Archivo)       │                       │
│   │     Resolución: 640×480 @ 30 FPS            │                       │
│   └─────────────────────────────────────────────┘                       │
│        │                                                                 │
│        ▼                                                                 │
│   [2. EXTRACCIÓN DE CARACTERÍSTICAS]                                     │
│        │                                                                 │
│   ┌─────────────────────────────────────────────┐                       │
│   │     MediaPipe Hands                          │                       │
│   │     21 landmarks × 2 manos = 42 puntos      │                       │
│   │     Vector de características: 500 dims      │                       │
│   └─────────────────────────────────────────────┘                       │
│        │                                                                 │
│        ▼                                                                 │
│   [3. CLASIFICACIÓN NEURONAL]                                           │
│        │                                                                 │
│   ┌─────────────────────────────────────────────┐                       │
│   │     Modelo Bi-LSTM + Multi-Head Attention   │                       │
│   │     Entrada: 30 frames × 500 features       │                       │
│   │     Salida: Clasificación de seña           │                       │
│   └─────────────────────────────────────────────┘                       │
│        │                                                                 │
│        ▼                                                                 │
│   [4. CORRECCIÓN GRAMATICAL NEURAL]                                     │
│        │                                                                 │
│   ┌─────────────────────────────────────────────┐                       │
│   │     GPT-2 Spanish (Modelo Pre-entrenado)    │                       │
│   │     Entrada: Secuencia LSC                  │                       │
│   │     Salida: Español gramaticalmente correcto│                       │
│   └─────────────────────────────────────────────┘                       │
│        │                                                                 │
│        ▼                                                                 │
│   [5. SALIDA]                                                           │
│        │                                                                 │
│   ┌─────────────────────────────────────────────┐                       │
│   │     Interfaz Gráfica / Texto / Audio        │                       │
│   └─────────────────────────────────────────────┘                       │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

Esta arquitectura permite que el sistema procese señas de manera continua, acumulándolas en oraciones y aplicando corrección gramatical para generar texto en español formalmente correcto.

---

### 4.3.2. Diccionario de Señas para Entrenamiento

Para la construcción del dataset de entrenamiento, se definió un diccionario base de señas seleccionadas a partir del Diccionario Básico de la Lengua de Señas Colombiana (INSOR - Instituto Nacional para Sordos, Revolución Educativa – Colombia Aprende, 2022). La selección de señas responde a criterios de funcionalidad comunicativa, frecuencia de uso en contextos cotidianos y viabilidad técnica para el reconocimiento visual.

#### Criterios de Selección del Diccionario

1. **Relevancia comunicativa**: Señas que permitan construir oraciones básicas con sentido completo.
2. **Diversidad gramatical**: Inclusión de pronombres, verbos, sustantivos y expresiones que permitan validar la corrección gramatical.
3. **Variabilidad gestual**: Señas con diferentes configuraciones manuales para evaluar la capacidad discriminativa del modelo.
4. **Factibilidad técnica**: Señas que puedan ser capturadas y diferenciadas mediante visión por computador.

#### Diccionario Base Propuesto (20 señas)

El diccionario se organiza en categorías funcionales que permiten la construcción de oraciones comunicativas básicas:

| Categoría | Señas | Justificación |
|-----------|-------|---------------|
| **Pronombres** | YO, TÚ, ÉL/ELLA | Permiten identificar sujetos en oraciones |
| **Saludos** | HOLA, ADIÓS, GRACIAS | Expresiones sociales de alta frecuencia |
| **Verbos** | QUERER, NECESITAR, GUSTAR, IR, TENER | Verbos de uso cotidiano que requieren conjugación |
| **Sustantivos** | AGUA, COMIDA, CASA, FAMILIA, AYUDA | Elementos básicos de comunicación |
| **Adjetivos/Estados** | BIEN, MAL | Expresiones de estado |
| **Interrogativos** | QUÉ, CÓMO | Permiten formular preguntas básicas |
| **Afirmación/Negación** | SÍ, NO | Respuestas fundamentales |

#### Especificaciones del Dataset

Para cada seña del diccionario, se establecen los siguientes parámetros de captura:

| Parámetro | Valor | Justificación |
|-----------|-------|---------------|
| Muestras por seña | 15-20 | Balance entre variabilidad y costo computacional |
| Frames por muestra | 30 | Aproximadamente 1 segundo de ejecución |
| Resolución | 640×480 | Estándar para detección de MediaPipe |
| Variaciones | Ángulo, velocidad, posición | Mejora la generalización del modelo |

#### Oraciones Objetivo para Validación

El diccionario seleccionado permite construir oraciones que demuestran la capacidad del sistema para:

1. **Traducción básica**:
   - LSC: `YO QUERER AGUA` → Español: "Yo quiero agua"

2. **Corrección gramatical**:
   - LSC: `TÚ IR CASA` → Español: "Tú vas a la casa"

3. **Preguntas**:
   - LSC: `CÓMO TÚ` → Español: "¿Cómo estás?"

4. **Expresiones compuestas**:
   - LSC: `YO NECESITAR AYUDA` → Español: "Yo necesito ayuda"

Esta selección permite validar tanto el reconocimiento individual de señas como la capacidad del módulo de corrección gramatical para generar español correcto a partir de secuencias LSC.

---

### 4.3.3. Componentes Técnicos del Prototipo

#### A. Módulo de Extracción de Características (keypoints_extractor.py)

El sistema emplea la biblioteca MediaPipe para la detección y seguimiento de manos en tiempo real. A diferencia de implementaciones básicas que solo detectan una mano, el prototipo incorpora soporte para detección dual, permitiendo interpretar señas que requieren el uso simultáneo de ambas manos.

Para cada fotograma procesado, el extractor genera un vector de características de 500 dimensiones que incluye:

| Tipo de Característica | Dimensiones | Descripción |
|------------------------|-------------|-------------|
| Espaciales | 126 | Coordenadas normalizadas (x, y, z) de 21 landmarks por mano |
| Geométricas | 70 | Ángulos articulares y distancias entre dedos |
| Morfológicas | 30 | Área de la palma, proporción de aspecto, extensión |
| Temporales | 252 | Velocidad y aceleración del movimiento |
| Inter-manuales | 20 | Distancia entre manos, simetría, superposición |
| Lateralidad | 2 | Codificación de mano dominante |

Esta representación vectorial permite capturar tanto la configuración estática de la seña como su componente dinámico, elementos fundamentales en la gramática de la LSC.

#### B. Módulo de Aumentación de Datos (data_augmentation.py)

Para mitigar el problema de sobreajuste y mejorar la capacidad de generalización del modelo, se implementó un sistema de aumentación de datos que aplica transformaciones controladas a las muestras de entrenamiento:

- **Aumentación temporal**: Variación en la velocidad de ejecución de la seña mediante interpolación de frames.
- **Aumentación espacial**: Rotación, escalado y traslación de los puntos clave.
- **Inyección de ruido**: Perturbaciones gaussianas que simulan variabilidad natural.
- **Espejado**: Inversión horizontal para simular ejecución con mano contraria.

Estas técnicas permiten que el modelo aprenda representaciones robustas de las señas, tolerando variaciones naturales en la ejecución entre diferentes usuarios.

#### C. Modelo de Clasificación (advanced_model.py)

El núcleo del sistema de reconocimiento consiste en una red neuronal profunda que combina arquitecturas recurrentes con mecanismos de atención:

```
Entrada: Secuencia temporal (30 frames × 500 características)
         │
         ▼
┌─────────────────────────────────────────┐
│  Capa de Proyección + Encoding Posicional│
│  Proyecta a espacio de dimensión fija   │
└─────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────┐
│  Capas Convolucionales 1D               │
│  Extracción de patrones locales         │
└─────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────┐
│  Bi-LSTM Apilado (2 capas, 512 unidades)│
│  Modelado de dependencias temporales    │
│  Procesamiento bidireccional            │
└─────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────┐
│  Multi-Head Self-Attention (8 cabezas)  │
│  Ponderación de frames relevantes       │
└─────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────┐
│  Pooling Ponderado por Atención         │
│  Agregación temporal informada          │
└─────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────┐
│  Capas Densas + Dropout (0.4)           │
│  Clasificación final                    │
└─────────────────────────────────────────┘
         │
         ▼
Salida: Distribución de probabilidad sobre señas
```

La arquitectura Bi-LSTM permite procesar la secuencia en ambas direcciones temporales, capturando contexto tanto del inicio como del final del gesto. El mecanismo de atención multi-cabeza permite al modelo identificar qué momentos de la secuencia son más informativos para la clasificación, asignando mayor peso a los frames que contienen la configuración distintiva de cada seña.

#### D. Capa de Corrección Gramatical Neural (neural_grammar_layer.py)

Una de las contribuciones distintivas del prototipo es la integración de un modelo de lenguaje pre-entrenado (GPT-2 Spanish) como capa de procesamiento lingüístico. Esta decisión arquitectónica responde a una característica fundamental de la LSC: su estructura gramatical difiere significativamente del español escrito.

La LSC, como otras lenguas de señas, emplea un orden sintáctico propio (frecuentemente Sujeto-Objeto-Verbo), omite artículos y preposiciones, y utiliza verbos en forma base. Por ejemplo:

| Secuencia LSC | Español Estándar |
|---------------|------------------|
| YO QUERER AGUA | Yo quiero agua |
| TÚ IR CASA | Tú vas a la casa |
| ELLA TENER HAMBRE | Ella tiene hambre |

El módulo de corrección gramatical opera de la siguiente manera:

1. **Acumulación de señas**: El traductor acumula las señas detectadas en una secuencia temporal.
2. **Detección de fin de oración**: Tras un período sin detección de nuevas señas (timeout configurable), se considera la oración completa.
3. **Corrección neural**: La secuencia de glosses LSC se procesa mediante GPT-2 Spanish, que genera la versión gramaticalmente correcta en español.

```
Flujo de Corrección Gramatical:

Señas detectadas: [YO] → [QUERER] → [AGUA] → [timeout]
                           │
                           ▼
Secuencia LSC acumulada: "YO QUERER AGUA"
                           │
                           ▼
┌─────────────────────────────────────────┐
│  GPT-2 Spanish (Modelo Congelado)       │
│  - Pre-entrenado en corpus español      │
│  - No requiere entrenamiento adicional  │
│  - Conocimiento gramatical integrado    │
└─────────────────────────────────────────┘
                           │
                           ▼
Salida corregida: "Yo quiero agua"
```

Esta arquitectura presenta ventajas significativas:

- **Sin entrenamiento adicional**: El modelo GPT-2 se utiliza en modo inferencia con pesos congelados.
- **Conocimiento gramatical robusto**: Aprovecha el entrenamiento previo en millones de textos en español.
- **Escalabilidad**: Puede procesar combinaciones de señas no vistas durante el entrenamiento del clasificador.
- **Integración arquitectónica**: Funciona como una capa más del sistema, no como un módulo externo.

---

### 4.3.4. Estructura Modular del Prototipo

El código fuente se organiza siguiendo principios de modularidad y separación de responsabilidades, facilitando su mantenimiento, extensión y comprensión:

```
sign_language_translator/
│
├── main.py                          # Punto de entrada principal
├── requirements.txt                 # Dependencias del proyecto
│
├── src/
│   ├── config.py                    # Configuración centralizada
│   │
│   ├── core/                        # Núcleo del sistema
│   │   ├── keypoints_extractor.py   # Extracción de características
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
│   ├── raw/                         # Datos capturados sin procesar
│   ├── processed/                   # Datasets procesados
│   └── sign_map.json                # Mapeo de índices a nombres de señas
│
├── models/
│   ├── *.keras                      # Modelos entrenados
│   └── grammar_models/              # Cache del modelo GPT-2
│
└── logs/                            # Registros de entrenamiento
```

Esta organización permite que cada componente pueda ser modificado, probado o reemplazado de manera independiente, siguiendo las mejores prácticas de ingeniería de software.

---

### 4.3.5. Interfaz Gráfica de Usuario

La interfaz gráfica se desarrolló utilizando CustomTkinter, proporcionando una experiencia visual moderna y accesible. Se estructura en tres módulos principales, cada uno accesible mediante pestañas:

#### Módulo de Captura de Datos
Permite la recolección estructurada de muestras de señas, ofreciendo:
- Especificación del nombre de la seña a registrar
- Configuración del número de muestras y frames por muestra
- Modo de captura automática (detección de presencia/ausencia de manos)
- Indicadores visuales de progreso y retroalimentación inmediata

#### Módulo de Entrenamiento
Facilita la construcción del modelo de clasificación mediante:
- Visualización del dataset disponible
- Habilitación de aceleración por GPU
- Configuración de hiperparámetros (épocas, tasa de aprendizaje)
- Monitoreo en tiempo real del progreso y métricas

#### Módulo de Traducción
Ejecuta la traducción en tiempo real, presentando:
- Selector de modelos entrenados
- Visualización de video con detección de manos
- Panel de señas detectadas (formato LSC original)
- Panel de traducción corregida (español gramatical)
- Control para activar/desactivar la corrección gramatical neural

---

### 4.3.6. Flujo Completo de Traducción

El proceso de traducción integra todos los componentes descritos en un flujo coherente:

1. **Captura**: La cámara obtiene frames a 30 FPS.
2. **Detección**: MediaPipe identifica las manos y extrae 42 landmarks.
3. **Vectorización**: Se genera el vector de 500 características.
4. **Acumulación**: Se acumulan 30 frames (1 segundo de video).
5. **Clasificación**: El modelo Bi-LSTM predice la seña.
6. **Construcción de oración**: Las señas se acumulan con control de cooldown.
7. **Corrección gramatical**: GPT-2 convierte la secuencia LSC a español.
8. **Presentación**: La interfaz muestra ambas versiones (LSC y español).

Este flujo permite una experiencia de traducción continua y natural, donde el usuario puede realizar secuencias de señas que se interpretan como oraciones completas y gramaticalmente correctas.

---

### 4.3.7. Procedimiento de Entrenamiento

El proceso de entrenamiento del modelo de clasificación sigue un procedimiento estructurado que garantiza la reproducibilidad y calidad de los resultados:

#### Fase 1: Recolección de Datos
1. Seleccionar las señas del diccionario base (20 señas propuestas).
2. Para cada seña, capturar 15-20 muestras utilizando el módulo de captura.
3. Variar ángulos, velocidad y posición entre muestras para aumentar la diversidad.
4. Verificar la calidad de las muestras mediante revisión visual.

#### Fase 2: Preparación del Dataset
1. El sistema procesa automáticamente las muestras capturadas.
2. Se aplica aumentación de datos para expandir el dataset.
3. Se genera el archivo `sign_map.json` con el mapeo de señas.
4. Se divide el dataset en conjuntos de entrenamiento (80%) y validación (20%).

#### Fase 3: Entrenamiento del Modelo
1. Configurar parámetros: épocas (150-200), uso de GPU, aumentación.
2. Iniciar el entrenamiento mediante la interfaz gráfica.
3. Monitorear métricas en tiempo real (precisión, pérdida).
4. El sistema aplica early stopping para evitar sobreajuste.
5. El modelo entrenado se guarda en formato `.keras`.

#### Fase 4: Validación
1. Evaluar el modelo con el conjunto de validación.
2. Realizar pruebas de traducción en tiempo real.
3. Verificar la corrección gramatical con oraciones de prueba.
4. Ajustar parámetros si es necesario y re-entrenar.

---

### 4.3.8. Requisitos Técnicos

El prototipo requiere las siguientes dependencias principales:

| Componente | Biblioteca | Versión | Propósito |
|------------|-----------|---------|-----------|
| Deep Learning | TensorFlow | ≥2.13.0 | Modelo de clasificación |
| Visión por Computador | OpenCV | ≥4.8.0 | Procesamiento de video |
| Detección de Manos | MediaPipe | ≥0.10.0 | Extracción de landmarks |
| NLP | Transformers | ≥4.30.0 | Modelo GPT-2 Spanish |
| NLP Backend | PyTorch | ≥2.0.0 | Inferencia de GPT-2 |
| Interfaz Gráfica | CustomTkinter | ≥5.0.0 | GUI moderna |
| Computación Científica | NumPy, SciPy | - | Operaciones numéricas |
| Machine Learning | Scikit-learn | ≥1.3.0 | Métricas y utilidades |

La ejecución del sistema se realiza mediante:
```bash
py -m src.main gui
```

---

### 4.3.9. Consideraciones sobre la Contribución Técnica

El prototipo desarrollado presenta varias contribuciones técnicas relevantes:

1. **Arquitectura híbrida CV+NLP**: La integración de visión por computador con procesamiento de lenguaje natural en una arquitectura unificada representa un enfoque innovador para la traducción de lenguas de señas.

2. **Corrección gramatical neural**: El uso de modelos de lenguaje pre-entrenados para la conversión LSC→Español evita la necesidad de reglas gramaticales codificadas manualmente, permitiendo mayor flexibilidad y naturalidad en las traducciones.

3. **Soporte dual-hand nativo**: La capacidad de procesar ambas manos simultáneamente, incluyendo características inter-manuales, amplía el vocabulario de señas interpretables.

4. **Diseño modular extensible**: La arquitectura del código facilita la incorporación de mejoras futuras, como nuevos modelos de lenguaje o técnicas de detección más avanzadas.

5. **Dataset contextualizado**: La selección de señas basada en el Diccionario de LSC del INSOR garantiza pertinencia cultural y lingüística para el contexto colombiano.

Estas características posicionan al prototipo no solo como una herramienta demostrativa, sino como una base técnica sólida para el desarrollo de soluciones de accesibilidad comunicativa en el contexto colombiano.

---

*Fin de la sección técnica actualizada.*