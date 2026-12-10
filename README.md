# Clasificación de texto en español con spaCy, NLTK y TensorFlow/Keras

Clasificador de sentimiento en español (negativo / neutral / positivo) sobre
tuits reales. Preprocesamiento con **spaCy** (lematización) y **NLTK**
(tokenización y stopwords), clasificador neuronal con **TensorFlow/Keras**
y una baseline de **scikit-learn** (TF-IDF + regresión logística) para comparar.

## Dataset

**`cardiffnlp/tweet_sentiment_multilingual`, configuración `spanish`**
([Hugging Face](https://huggingface.co/datasets/cardiffnlp/tweet_sentiment_multilingual)) —
tuits en español etiquetados en 3 clases (0 = negative, 1 = neutral,
2 = positive). Datos reales, sin fabricar.

| Split | Ejemplos | Distribución por clase |
|-------|----------|------------------------|
| Train | 1,839 | 613 / 613 / 613 (balanceado) |
| Test  | 870   | 290 / 290 / 290 (balanceado) |

Nota: el dataset usa un *loading script* que las versiones actuales de la
librería `datasets` ya no soportan; el código descarga directamente los
archivos JSONL oficiales (`data/spanish/train.jsonl` y `test.jsonl`) y los
parsea. Si Hugging Face no está disponible, el código usa como respaldo
`fetch_20newsgroups` de scikit-learn (en inglés, 4 categorías) y lo deja
registrado en `metrics.json` (`fallback_used: true`).

## Instalación

```bash
python3 -m venv nlp-venv
source nlp-venv/bin/activate
pip install -r requirements.txt
python -m spacy download es_core_news_sm
```

En el primer uso, NLTK descarga automáticamente `punkt`, `punkt_tab` y
`stopwords`. Si el descargador de NLTK está bloqueado por un proxy, descarga
manual: los ZIP de
`https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/`
(`tokenizers/punkt.zip`, `tokenizers/punkt_tab.zip`, `corpora/stopwords.zip`),
descomprimir en `~/nltk_data/` con la estructura
`tokenizers/punkt/`, `tokenizers/punkt_tab/`, `corpora/stopwords/` y
`chmod go-w ~/nltk_data`.

## Uso

Entrenar ambos modelos y guardar métricas (CPU, ~25 s con los valores por defecto):

```bash
python -m src.train --max-train 3000 --max-test 1000 --epochs 5
```

El modelo Keras queda en `models/keras_model.keras` (acepta texto crudo) y las
métricas en `metrics.json`. Predecir:

```bash
python -m src.predict "Me encanta este producto, funciona perfecto" "Qué pésimo servicio"
```

Tests (17 pruebas: preprocesamiento, vectorización, entrenamiento en un
subconjunto real, predicción y guardado/carga del modelo):

```bash
python -m pytest tests/ -v
```

## Resultados medidos (test, 870 tuits)

| Modelo | Accuracy | Precisión (macro) | Recall (macro) | F1 (macro) |
|--------|----------|-------------------|----------------|------------|
| Baseline TF-IDF + Regresión Logística | 0.5345 | 0.5339 | 0.5345 | 0.5341 |
| Keras (Embedding + pooling + Dense, 5 épocas) | 0.5149 | 0.5173 | 0.5149 | 0.5043 |

Entrenamiento completo: 24.9 s en CPU (4 núcleos). Los números son los de
`metrics.json`, medidos en la corrida guardada; el entrenamiento de Keras
tiene variabilidad entre corridas (sin semilla fija).

## Límites (honestos)

- **Dataset pequeño y ruidoso:** solo 1,839 tuits de entrenamiento; tuits
  cortos, con menciones, hashtags, jerga, faltas de ortografía y sarcasmo que
  el modelo no detecta.
- **La baseline lineal gana:** TF-IDF + regresión logística (F1 0.5341)
  supera a la red neuronal (F1 0.5043). Con tan pocos datos, el modelo lineal
  generaliza mejor.
- **La red sobreajusta:** accuracy de entrenamiento ~0.89 frente a ~0.51 de
  validación al final de las 5 épocas.
- **Modelo simple:** embedding entrenado desde cero (dim 32) promediado +
  una capa densa; sin transformers, sin embeddings preentrenados y sin
  ajuste de hiperparámetros.
- **Lematización limitada:** spaCy `es_core_news_sm` (modelo pequeño) no
  lematiza bien la jerga de Twitter.
- **Una sola partición de evaluación:** métricas en un único split test, sin
  validación cruzada; la confianza en textos neutros es baja (ej.:
  «El paquete llegó hoy por la tarde» se clasificó como negativo con 0.38).
- **Solo 3 clases de sentimiento:** no es detección de emociones, temas ni
  intención.
