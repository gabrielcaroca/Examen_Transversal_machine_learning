# Predicción de Popularidad de Canciones en Spotify

**Evaluación Final Transversal — MLY1101 Machine Learning (DuocUC)**
*Incorpora las mejoras sugeridas por el profesor después de la Evaluación Parcial N°3 (sección 11).*
**Caso C: Inteligencia musical y predicción de popularidad de canciones (Spotify Tracks)**

Integrantes: Gabriel Caroca

---

## Resumen ejecutivo

Se desarrolló una solución de Machine Learning para anticipar la popularidad (`popularity`, 0-100) de una canción nueva a partir de sus características de audio y su género, y para descubrir segmentos de canciones en el catálogo. El proyecto sigue la metodología CRISP-DM y entrega:

- **Modelos supervisados de regresión** comparados contra una línea base: regresión lineal, Gradient Boosting y tres ensambles (Random Forest, Voting y Stacking), con PCA de géneros, optimización de hiperparámetros y validación cruzada agrupada por artista.
- **Un enfoque complementario de clasificación** (tres niveles de popularidad y canciones "top") con balanceo de clases.
- **Un modelo no supervisado** (K-Means) que segmenta el catálogo en 7 grupos de sonido interpretables.
- **Recomendaciones de negocio** para una distribuidora/plataforma musical.
- **Mejoras tras el feedback del profesor** (sección 11): más componentes y alternativas al PCA, clasificador top vs no top, predicciones y residuos por clase, y alternativas de distancia y algoritmo para el clustering.

| Resultado clave | Valor |
|---|---|
| **Solución elegida** | Gradient Boosting + PCA de géneros, con hiperparámetros optimizados |
| Regresión (prueba, artistas no vistos) | RMSE 12,55 · MAE 8,95 · R² 0,524 (línea base: RMSE 18,21; regresión lineal: R² 0,466) |
| Validación cruzada por artista (5 pliegues) | R² 0,495 ± 0,026 |
| Canciones top (popularity > 70) capturadas al priorizar el 10% con mayor predicción | ≈ 56% (al azar: 10%) |
| Clasificación en 3 niveles | Accuracy 0,710 · F1 macro 0,707 (Gradient Boosting) |
| Detección de canciones top con clases balanceadas | Recall 0,77 · precisión 0,19 · AUC 0,92 |
| Segmentos de canciones (K-Means) | 7 |

**Alcance:** los modelos predicen la popularidad de canciones **con popularidad registrada**. Se excluyen las 9.413 canciones con `popularity = 0` porque la evidencia indica que son álbumes sin popularidad registrada y no canciones impopulares (sección 5.3).

---

## 1. Descripción del problema de negocio

Una distribuidora/plataforma musical quiere anticipar qué tan popular será una canción a partir de sus características de audio y metadatos, para priorizar qué temas promocionar en playlists y campañas, optimizando el uso de su presupuesto de marketing. Además, necesita entender qué tipos de canciones existen en su catálogo para diferenciar sus estrategias de promoción.

## 2. Objetivos del proyecto

**Objetivo general:** predecir la popularidad (`popularity`, escala 0-100) de una **canción nueva de un artista que el modelo no ha visto**, a partir de su audio y su género, para priorizar el catálogo antes de invertir en promoción.

**Objetivos específicos:**
1. Evaluar la calidad de los datos y prepararlos para el modelamiento (una fila por canción).
2. Identificar patrones y variables relevantes mediante análisis exploratorio, y decidir con evidencia cómo tratar las canciones con `popularity = 0`.
3. Construir y comparar modelos supervisados de regresión y técnicas de ensamble, optimizando sus hiperparámetros y evaluando su capacidad de generalización con validación cruzada.
4. Complementar con un enfoque de clasificación (niveles de popularidad y canciones top) que balancee las clases.
5. Descubrir segmentos de canciones con una técnica no supervisada.
6. Seleccionar y justificar la solución óptima, e interpretar los resultados en recomendaciones para la distribuidora.

## 3. Definición de KPIs

| KPI | Definición | Resultado |
|---|---|---|
| **Error de predicción** | RMSE y MAE sobre `popularity` (en puntos, escala 0-100) y R² | RMSE 12,55 · MAE 8,95 · R² 0,524 (Gradient Boosting + PCA optimizado, conjunto de prueba con artistas no vistos). Validación cruzada: R² 0,495 ± 0,026 |
| **Canciones "top" correctamente identificadas** | Proporción de canciones con `popularity > 70` capturadas al promocionar el 10% con mayor predicción; y recall/precisión con umbrales | Priorizando el 10%: **≈ 56%** de las top (modelo final), contra ≈ 10% al azar. Con umbral estricto (predicho > 70, Gradient Boosting con 114 géneros): recall 5,7%, precisión 50%. Clasificador balanceado: recall 0,77, precisión 0,19 |
| **Clasificación por niveles** | Accuracy y F1 macro en tres niveles (baja < 25, media 25-49, alta ≥ 50) | Accuracy 0,710 · F1 macro 0,707 (Gradient Boosting) |
| **Calidad de la segmentación** | Coeficiente de silueta, Calinski-Harabasz y Davies-Bouldin | k = 7: silueta 0,198 · Calinski-Harabasz 14.813 · Davies-Bouldin 1,383 |

## 4. Descripción de las fuentes de datos

- **Fuente:** [Spotify Tracks Dataset (Kaggle)](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset), publicado por MaharshiPandya.
- **Volumen original:** 114.000 filas y 21 columnas (una es un índice sobrante), 114 géneros musicales.
- **Variables:**
  - Metadatos: `track_id`, `artists`, `album_name`, `track_name`, `track_genre`, `explicit`.
  - Audio features calculadas por Spotify: `danceability`, `energy`, `loudness`, `valence`, `tempo`, `acousticness`, `instrumentalness`, `speechiness`, `liveness`, `key`, `mode`, `time_signature`, `duration_ms`.
- **Variable objetivo:** `popularity` (0-100).
- **Volumen usado en el modelado:** 78.001 canciones únicas, de 17.088 artistas (sección 5.4).
- **Herramientas colaborativas y su justificación:**
  - **GitHub:** versiona el proyecto (notebooks, README, modelos) y permite trabajar en equipo sin pisar el trabajo de los demás, con historial de cambios para volver atrás si algo falla.
  - **Kaggle:** repositorio público del dataset; permite que cualquier persona obtenga los mismos datos y reproduzca el análisis.
  - **Jupyter + Python (pandas, scikit-learn):** los notebooks documentan cada etapa junto a su código y resultados, de modo que otra persona puede ejecutarlos y revisarlos.

## 5. Preparación y análisis exploratorio de los datos (EDA)

### 5.1 Calidad de datos y limpieza (`01_preparacion_datos.ipynb`)

| Paso | Detalle |
|---|---|
| Columna índice | Se elimina `Unnamed: 0` antes de buscar duplicados (si no, cada fila parece distinta y salen 0 duplicados). |
| Duplicados exactos | **450** filas 100% duplicadas (eliminadas). |
| Nulos y duración inválida | **1** fila con nulos (artista, álbum y nombre) que además tiene `duration_ms = 0`: es la misma fila (eliminada). |
| Total eliminado | **451** filas → 114.000 pasan a 113.549. |
| Valores inválidos o extremos | `tempo = 0` (157 canciones, todas con `time_signature = 0`; en total hay 162 con `time_signature = 0`), `loudness > 0` dB (68), duración < 30 s (14) y > 20 min (73): **313 canciones (0,35%)**. Parecen fallos del análisis automático de audio; se **conservan y se documentan** (efecto marginal; ver `01_preparacion_datos.ipynb`, sección 2.4.1). |
| `track_id` repetidos | La misma canción aparece una vez por cada género en que está catalogada (hasta **9** veces). Dejarlas así infla el volumen y permite que la misma canción caiga en entrenamiento y en prueba (fuga de datos). |

**Corrección: una fila por canción con multi-hot encoding.** Cada género pasa a ser una columna `genre_*` con 0/1 (114 columnas); una canción en varios géneros tiene varios 1. Antes de juntar las filas se verificó que el artista, el álbum y las audio features son idénticos entre filas repetidas; solo `popularity` cambia (720 canciones, casi siempre por 1 punto), por lo que se usó el promedio. También se verificó que no se perdió información de género (113.549 pares canción-género = 113.549 unos en las nuevas columnas).

**Resultado:** 114.000 filas → 113.549 tras la limpieza → **89.740 canciones únicas** (73.441 con un solo género), con 133 columnas. Guardado en `data/processed/spotify_tracks_clean.csv`.

### 5.2 Hallazgos del EDA (`02_eda.ipynb`)

Calculados sobre las 89.740 canciones:

- **Distribución de `popularity`:** sesgada hacia valores bajos-medios (media ≈ 33). **10,5%** de las canciones tienen `popularity = 0` (9.413) y solo **3,0%** superan 70 (2.729).
- **Audio features:** correlación débil con `popularity`, todas por debajo de 0,13 en valor absoluto. Las más asociadas: `instrumentalness` (-0,13), `loudness` (0,07), `danceability` (0,06).
- **Género:** sí marca una diferencia grande. `pop-film` (59), `k-pop` (57) y `chill` (54) lideran; `latin` (8), `romance` (3,5) e `iranian` (2,2) quedan al final.
- **`popularity = 0` por género (sección 3.5 del EDA):** 12 de los 114 géneros tienen al menos 40% de canciones con 0 (`jazz` 68%, `iranian` 66%, `romance` 61%, `soul` 61%, `latin` 59%, `country` 59%), contra 0,2% en `pop-film` y una mediana de 6,9%.
- **Canciones explícitas:** popularidad promedio algo mayor (36,9 vs 32,9), pero son ~8,6% del catálogo.

| | |
|---|---|
| ![Distribución de popularity](images/distribucion_popularity.png) | ![Correlación](images/correlacion_features.png) |
| ![Popularidad por género](images/popularidad_por_genero.png) | ![Explícitas](images/popularity_explicit.png) |
| ![Ceros por género](images/popularity_cero_por_genero.png) | |

### 5.3 Por qué se excluyen las canciones con `popularity = 0` (`02_eda.ipynb`, sección 3.6)

Como los ceros se concentran en ciertos géneros, se investigó si son canciones realmente impopulares o un problema del dato. Tres análisis apuntan en la misma dirección:

| Análisis | Resultado |
|---|---|
| **¿Suenan distinto?** Diferencia estandarizada (d de Cohen) entre ceros y no ceros | Las audio features tienen efectos pequeños o despreciables (d de Cohen en valor absoluto ≤ 0,24: `energy` −0,24, `acousticness` 0,20, el resto < 0,17). La única diferencia grande es el **número de géneros por canción** (d = 0,72). |
| **¿Vienen por canción o por álbum?** Álbumes con 3 o más canciones (5.387) | 91,9% no tiene ningún cero, **6,3% tiene todas sus canciones en cero** y solo 1,8% es mixto. |
| **¿Qué los predice?** Clasificador cero vs no cero, partición por artista | Solo con audio: AUC 0,70. Con audio + géneros: **AUC 0,92**. |

| | | |
|---|---|---|
| ![d de Cohen](images/ceros_cohen_d.png) | ![Ceros por álbum](images/ceros_por_album.png) | ![ROC ceros](images/ceros_roc.png) |

**Decisión:** los ceros no se distinguen por cómo suenan, sino por cómo están catalogados; aparecen por álbum completo. Es consistente con álbumes cuya popularidad no fue registrada, y no con canciones impopulares. Por eso se excluyen del modelado y de la segmentación.

**Limitación:** con estos datos no se puede confirmar la causa de los ceros (no hay información del origen de la columna): es una hipótesis respaldada por la evidencia, no una prueba. Como consecuencia, **los resultados aplican a canciones con popularidad registrada**; el modelo no debe usarse para decidir sobre canciones sin popularidad registrada.

### 5.4 Limpieza adicional para el modelado (`03_modelado.ipynb`, sección 5.2)

| Paso | Canciones |
|---|---|
| Dataset limpio (sección 5.1) | 89.740 |
| Sin `popularity = 0` | 80.327 (−9.413, el 10,5%) |
| Sin duplicados (mismo artista principal, nombre y duración) | **78.001** (−2.326), de **17.088 artistas** |

Además se define el **artista principal** (`"A;B"` → `"A"`), para que una colaboración y el artista solista queden en el mismo grupo al partir los datos.

### 5.5 Evaluación de sesgos, ética y privacidad

- **Privacidad:** el dataset no contiene datos personales de usuarios, solo metadatos públicos de canciones y métricas agregadas. Riesgo bajo.
- **Sesgo de género musical:** el género es el predictor más informativo (sección 8.5), por lo que un modelo entrenado con estos datos podría predecir sistemáticamente baja popularidad para géneros de nicho. Se mitiga con el PCA de géneros (sección 7.2) y con la recomendación de comparar cada canción dentro de su género.
- **Dataset balanceado por construcción:** en el dataset original cada género aporta entre 904 y 1.000 canciones. Es un diseño de la muestra, no el reflejo del mercado: las proporciones de géneros, el % de canciones top o el tamaño de los segmentos **no deben leerse como estadísticas de la industria**.
- **Géneros con nombres engañosos:** `latin` es un género distinto de `reggaeton` o `latino`. Que `latin` tenga baja popularidad promedio **no implica que la música latina sea poco popular**.
- **Exclusión de los ceros:** quitar las canciones con `popularity = 0` afecta más a unos géneros que a otros (los 12 géneros con 40% o más de ceros pierden gran parte de sus canciones). Es una decisión justificada (sección 5.3) pero sesga el alcance del modelo hacia canciones con popularidad registrada.
- **Sesgo "long tail":** unos pocos artistas/canciones concentran la mayoría de las reproducciones, lo que puede sesgar el modelo hacia valores medios-bajos.
- **Limitación:** no hay variables temporales ni de contexto (fecha de lanzamiento, artista como variable, marketing).
- **Mitigación:** usar el modelo como apoyo a la decisión de promoción, no como reemplazo del criterio experto (A&R).

## 6. Metodología utilizada (CRISP-DM)

| Fase CRISP-DM | Qué se hizo | Dónde |
|---|---|---|
| 1. Comprensión del negocio | Problema, objetivos y KPIs | Secciones 1-3, `01_preparacion_datos.ipynb` |
| 2. Comprensión de los datos | Calidad, nulos, duplicados, canciones repetidas por género, EDA, análisis de los ceros | Sección 5, `01` y `02_eda.ipynb` |
| 3. Preparación de los datos | Limpieza, una fila por canción, multi-hot encoding de géneros, exclusión de ceros y duplicados, artista principal, PCA de géneros, partición 80/20 por artista | `01_preparacion_datos.ipynb`, `03_modelado.ipynb` (5.1 a 5.4) |
| 4. Modelado | Regresión: lineal, Gradient Boosting y ensambles (Random Forest, Voting, Stacking), con optimización de hiperparámetros. Clasificación con balanceo. K-Means (no supervisado). Alternativas al PCA y a la distancia de K-Means (sección 11) | `03_modelado.ipynb`, `04_clustering.ipynb` |
| 5. Evaluación | RMSE, MAE, R², validación cruzada por artista, KPI de canciones top, matrices de confusión, importancia de variables, silueta y perfil de clusters; selección de la solución | `03_modelado.ipynb` (5.12 a 5.16, 6), `04_clustering.ipynb` (8-9) |
| 6. Despliegue | Fuera del alcance de esta evaluación. Los modelos quedan guardados en `models/` y se pueden cargar con `joblib` (ver "Cómo usar el modelo final") | `models/` |

## 7. Modelado supervisado (`03_modelado.ipynb`)

Como `popularity` es numérica (0-100), el problema principal es de **regresión**. La clasificación se usa como enfoque complementario (sección 8.4).

### 7.1 Predictores y partición por artista

- **Predictores (128):** 13 audio features, `explicit` y las 114 columnas `genre_*`. Se excluyen `track_id`, `track_name`, `artists` y `album_name` (identificadores/texto). `key` y `mode` se usan como numéricas: para los árboles no es problema y, en la regresión lineal, el efecto de `key` es prácticamente nulo.
- **Partición por artista:** 80% entrenamiento (62.665 canciones, 13.670 artistas) y 20% prueba (15.336 canciones, 3.418 artistas), con `GroupShuffleSplit` agrupando por `artista_principal` y semilla fija (`random_state=42`). No hay artistas en común entre ambos conjuntos, así que el modelo se evalúa con artistas que nunca vio, que es la situación real de una distribuidora que evalúa un lanzamiento nuevo.
- **Predicciones recortadas a 0-100:** `popularity` solo existe en ese rango; antes de evaluar se recortan las predicciones fuera de él (8 de la regresión lineal y 3 de Gradient Boosting).

### 7.2 PCA de géneros

Con los 114 géneros en columnas 0/1, los géneros dominan el modelo (12 de las 15 variables más importantes, sección 8.5). Para reducir ese peso y las columnas redundantes, los géneros se resumen con **PCA ajustado solo con el entrenamiento** (sin fuga) y aplicado después a la prueba. Como los géneros son columnas casi independientes, el PCA los comprime poco: 10 componentes explican 15,2% de su varianza, 20 explican 27,5% y 40 explican 48,9%. Se usan **20 componentes**, con lo que los predictores pasan de 128 a 34.

| Modelo | R² con los 114 géneros | R² con PCA (20 componentes) |
|---|---|---|
| Gradient Boosting | 0,515 | 0,519 |
| Regresión lineal | 0,466 | 0,265 |

El PCA mejora levemente a Gradient Boosting (MAE de 9,15 a 8,98) y empeora mucho a la regresión lineal, que necesita cada género por separado. Por eso la línea base lineal se mantiene con los 114 géneros y el PCA se usa con los modelos de árboles. En la sección 11.1 se prueban otras cantidades de componentes y alternativas al PCA: no mejoran el resultado.

### 7.3 Modelos y técnicas de ensamble

| Modelo | Tipo | Justificación |
|---|---|---|
| Baseline (media) | Referencia | Referencia mínima: cualquier modelo útil debe superarla. |
| Regresión lineal (114 géneros) | Modelo base | Modelo interpretable y rápido. |
| Gradient Boosting (`HistGradientBoostingRegressor`) | Ensamble por boosting | Captura relaciones no lineales e interacciones (género × audio features). |
| Random Forest + PCA (150 árboles, `min_samples_leaf=20`, `max_features=0.5`) | Ensamble por bagging | Promedia muchos árboles independientes y reduce la varianza. |
| Voting (RF + GB) + PCA | Ensamble combinado | Promedio simple de Random Forest y Gradient Boosting. |
| Stacking (RF + GB) + PCA | Ensamble combinado | Un modelo final (Ridge) aprende cuánto pesar a cada uno: ≈ 0,61 Random Forest y ≈ 0,37 Gradient Boosting. Sus pliegues internos también se parten por artista. |

### 7.4 Optimización de hiperparámetros

Búsqueda aleatoria (`RandomizedSearchCV`, 15 combinaciones) con validación cruzada de 3 particiones agrupadas por artista (`GroupKFold`) **solo sobre el entrenamiento** y `early_stopping=False`, para que el número de árboles lo decida la búsqueda.

| Gradient Boosting | Hiperparámetros elegidos | RMSE validación cruzada (3 pliegues) | RMSE prueba |
|---|---|---|---|
| Con los 114 géneros | `learning_rate=0.1`, `max_iter=400`, `max_leaf_nodes=31`, `max_depth=12`, `min_samples_leaf=50`, `l2_regularization=10` | 12,98 | 12,67 |
| Con PCA (modelo final) | `learning_rate=0.03`, `max_iter=400`, `max_leaf_nodes=63`, `max_depth=None`, `min_samples_leaf=200`, `l2_regularization=10` | 12,74 | 12,55 |

**Antes y después de optimizar (con PCA):** R² 0,519 → 0,524, RMSE 12,62 → 12,55 y MAE 8,98 → 8,95. La configuración elegida con PCA es más regularizada y aprende más lento que la de los 114 géneros. La mejora es pequeña: el rendimiento se estabiliza en una meseta y el límite parece estar en la información disponible (audio y género), no en los hiperparámetros.

### 7.5 Validación cruzada (capacidad de generalización)

Validación cruzada de 5 pliegues agrupada por artista, con el PCA ajustado dentro de cada pliegue:

| Modelo | R² CV (media ± desv.) | MAE CV | R² en prueba |
|---|---|---|---|
| Regresión lineal (114 géneros) | 0,447 ± 0,024 | 9,62 | 0,466 |
| Random Forest + PCA | 0,498 ± 0,026 | 8,71 | 0,521 |
| Gradient Boosting + PCA (optimizado) | 0,495 ± 0,026 | 8,78 | 0,524 |

El R² de prueba queda a ≈ 1 desviación de la media de la validación cruzada (un poco por encima, porque cada pliegue entrena con menos datos) y la desviación entre pliegues es pequeña: el modelo generaliza y no depende de un reparto afortunado. Los ensambles superan a la regresión lineal en ≈ 0,05 de R², el doble de la desviación entre pliegues; Random Forest y Gradient Boosting son equivalentes (0,498 vs 0,495).

### 7.6 Partición por artista vs. partición aleatoria (control de fuga de datos)

Una misma canción puede aparecer con varios `track_id` (álbum, sencillo, recopilatorio) y un mismo artista tiene muchas canciones parecidas. Con una partición aleatoria por canción, **88,7% de las canciones de prueba tienen a su artista en el entrenamiento** y 3,3% tienen otra versión de la misma canción. Se entrenaron los mismos modelos con los mismos hiperparámetros con ambas particiones:

| Modelo | Partición | RMSE | MAE | R² prueba | R² entrenamiento |
|---|---|---|---|---|---|
| Regresión lineal | Aleatoria por canción | 13,08 | 9,55 | 0,465 | 0,474 |
| Regresión lineal | **Por artista (usada)** | 13,30 | 9,93 | 0,466 | 0,468 |
| Gradient Boosting | Aleatoria por canción | 12,40 | 8,68 | 0,519 | 0,614 |
| Gradient Boosting | **Por artista (usada)** | 12,67 | 9,15 | 0,515 | 0,614 |

**Con los datos actuales (sin ceros y sin duplicados) la diferencia entre ambas particiones es pequeña** (R² de Gradient Boosting 0,519 contra 0,515). En una versión anterior del trabajo, con ceros y canciones repetidas, la diferencia era mayor (0,427 contra 0,345); es probable que parte de ella viniera de esas filas, aunque no se probó por separado. Se mantiene la partición por artista porque corresponde al escenario de negocio (artistas nuevos) y es la evaluación más exigente. Que ambas den resultados parecidos es una buena señal: el modelo no depende de reconocer artistas. Gradient Boosting muestra sobreajuste moderado: R² 0,614 en entrenamiento contra 0,515 en prueba (la regresión lineal, 0,468 contra 0,466).

### 7.7 Nivel de análisis: canción vs. artista

El análisis es a **nivel canción** (una fila por canción) porque la decisión de negocio se toma canción por canción y el caso de uso son artistas nuevos o poco conocidos: de los 17.088 artistas, el 42% tiene una sola canción y la mediana es de 2. Como comparación se armó un dataset a **nivel artista** (una fila por artista, con el promedio de su audio y géneros) con los mismos artistas de entrenamiento y de prueba:

| Modelo | Predice | Filas de prueba | RMSE | MAE | R² |
|---|---|---|---|---|---|
| Canción (modelo final) | popularidad de cada canción | 15.336 | 12,55 | 8,95 | 0,524 |
| Artista (modelo propio) | popularidad media del artista | 3.418 | 10,48 | 7,46 | 0,564 |
| Canción promediada por artista | popularidad media del artista | 3.418 | 10,48 | 7,61 | 0,565 |

A nivel artista el R² es mayor, pero no se pueden comparar directamente (promediar elimina ruido). La comparación justa es la tercera fila: el modelo de canciones, con sus predicciones promediadas por artista, logra el mismo R² que el modelo hecho para artistas. **El nivel artista no aporta información adicional**; se mantiene el nivel canción.

## 8. Resultados y evaluación

### 8.1 Comparación final de modelos y selección de la solución (conjunto de prueba)

| Modelo | RMSE | MAE | R² | % top capturadas (10% mejor) | Entrenamiento (s) | R² CV (media ± desv.) |
|---|---|---|---|---|---|---|
| Baseline (media) | 18,21 | 15,32 | −0,001 | — | — | — |
| Regresión lineal (114 géneros) | 13,30 | 9,93 | 0,466 | 52,0 | 3 | 0,447 ± 0,024 |
| Gradient Boosting (114 géneros) | 12,67 | 9,15 | 0,515 | 51,4 | 43 | — |
| Random Forest + PCA | 12,60 | 8,93 | 0,521 | 56,0 | 28 | 0,498 ± 0,026 |
| Voting (RF + GB) + PCA | 12,56 | 8,91 | 0,524 | 57,2 | 48 | — |
| Stacking (RF + GB) + PCA | 12,57 | 8,97 | 0,523 | 57,0 | 165 | — |
| **Gradient Boosting + PCA (optimizado)** | **12,55** | 8,95 | **0,524** | 56,0 | 42 | 0,495 ± 0,026 |

Los tiempos (segundos, en el equipo del autor) dependen de la máquina y de su carga; sirven para comparar entre modelos. Todos predicen las 15.336 canciones de prueba en menos de 2 segundos. El baseline tiene R² ≈ 0 (−0,001) porque predice el promedio del entrenamiento (37,3), que difiere levemente del de la prueba (36,7); con el promedio de la prueba sería exactamente 0.

![Comparación de métricas](images/comparacion_metricas.png)

**Lectura:**
1. **Todos los ensambles superan a la regresión lineal:** el R² sube de 0,466 a 0,521-0,524, el MAE baja de 9,93 a 8,91-8,97, y al promocionar el 10% mejor rankeado se captura 56-57% de las canciones top contra 52% de la lineal (al azar sería 10%).
2. **Entre los ensambles las diferencias son mínimas** (R² de 0,521 a 0,524). Voting captura algo más de canciones top (57,2% frente a 56,0%), pero son ≈ 6 canciones más de las 477 de prueba, dentro del ruido.
3. **El costo solo distingue al Stacking:** es el más lento (≈ 165 s, entre 3 y 6 veces el de los demás modelos de árboles) sin mejorar el resultado.

**Solución elegida: Gradient Boosting + PCA optimizado.** Empata en precisión con el mejor (R² 0,524, RMSE 12,55), es un solo modelo (más simple de explicar y mantener que Voting o Stacking), es el único modelo con PCA que tiene búsqueda de hiperparámetros (su validación cruzada por artista es equivalente a la de Random Forest: 0,495 contra 0,498) y confirma su generalización, y usa el PCA, que reduce el peso del género. Voting es la alternativa si la prioridad fuera capturar el mayor número de canciones top, a costa de más complejidad.

**Aporte al negocio:** el modelo se equivoca en ≈ 9 puntos de popularidad (escala 0-100), suficiente para ordenar candidatas. Promocionar solo el 10% mejor rankeado captura ≈ 56% de las canciones top, 5,6 veces más que elegir al azar. Para detectar canciones de alto potencial, el clasificador balanceado (sección 8.4) encuentra ≈ 77% de las top. **Uso recomendado:** filtrar y priorizar el catálogo nuevo antes de invertir en marketing; no sirve para garantizar que una canción será un éxito.

![Real vs predicho](images/real_vs_predicho.png)

### 8.2 Análisis de errores

Los residuos (real − predicho) del modelo final están centrados en 0 (media 0,04) con una desviación de 12,55. En los gráficos de residuos (Gradient Boosting con 114 géneros frente a regresión lineal) la desviación estándar es ≈ 12,7 contra ≈ 13,3. Pero el error **no es parejo**: crece en los extremos de popularidad porque el modelo se comprime hacia el promedio.

| Popularity real | Canciones (prueba) | MAE regresión lineal | MAE Gradient Boosting | Sesgo GB (real − predicho) |
|---|---|---|---|---|
| 1-20 | 3.167 | 10,8 | 10,3 | −9,6 (sobreestima) |
| 21-40 | 5.869 | 7,5 | 6,9 | −4,6 |
| 41-60 | 4.554 | 8,8 | 8,2 | +6,3 |
| 61-70 | 1.269 | 17,0 | 15,1 | +14,8 |
| 71-100 (top) | 477 | 25,9 | 23,1 | +23,1 (subestima) |

| | |
|---|---|
| ![Residuos](images/residuos.png) | ![Error por rango](images/error_por_rango.png) |

El modelo es confiable para canciones de popularidad media (MAE ≈ 7) pero se equivoca ≈ 23 puntos en las canciones top. En el gráfico de residuos vs predicción, la línea diagonal corresponde a canciones con `popularity` muy baja (1-2), que el modelo predice mucho más alta. **Implicancia:** sirve para decidir entre canciones "medias" y ordenar candidatas, pero no para descartar una canción por tener predicción baja ni para asegurar un éxito.

**Predicciones y residuos por clase del modelo final** (`03_modelado.ipynb`, sección 6.8): ver sección 11.3.

### 8.3 KPI de canciones top (popularity > 70)

En el conjunto de prueba hay 477 canciones top (3,1%).

| Estrategia | Gradient Boosting (114 géneros) | Regresión lineal |
|---|---|---|
| Marcar como top si predicho > 70: canciones marcadas / recall / precisión | 54 / 5,7% / 50,0% | 9 / 0,6% / 33,3% |
| Marcar como top si predicho > 60: canciones marcadas / recall / precisión | 353 / 24,7% / 33,4% | 132 / 8,4% / 30,3% |
| Marcar como top si predicho > 50: canciones marcadas / recall / precisión | 2.072 / 60,4% / 13,9% | 1.729 / 55,1% / 15,2% |
| **Priorizar el 10% con mayor predicción: % de top capturadas** | **51,4%** (modelo final: **56,0%**) | 52,0% |

Los modelos de regresión tienden a predecir hacia el promedio y rara vez llegan a valores extremos, por lo que con un umbral estricto detectan pocas canciones top. Bajar el umbral encuentra más éxitos a costa de más falsas alarmas. Como **herramienta de priorización** el modelo sí es útil.

![Matrices de confusión](images/matrices_confusion_top.png)

Usando la predicción como puntaje, **AUC = 0,858 (Gradient Boosting) vs 0,846 (regresión lineal)**, con azar = 0,50, y precisión promedio (AP) = 0,226 vs 0,174 frente a una base de 3,1%. (El AUC ≈ 0,92 de la sección 8.4 corresponde a clasificadores entrenados para detectar canciones top; el 0,858 es un subproducto de usar la regresión como puntaje, por eso no son iguales.) El modelo separa bien las canciones top del resto, aunque la precisión cae rápido apenas se pide más recall.

![ROC y precisión-recall](images/roc_precision_recall_top.png)

La curva de ganancia acumulada muestra que, al priorizar el 5%, el 10% y el 20% con mayor predicción, Gradient Boosting captura 37,5%, 51,4% y 71,5% de las canciones top (regresión lineal: 35,4%, 52,0% y 68,8%; azar: 5%, 10% y 20%). Para priorizar, ambos modelos son prácticamente equivalentes.

![Ganancia acumulada](images/ganancia_acumulada.png)

### 8.4 Enfoque complementario: clasificación con balanceo de clases (`03_modelado.ipynb`, sección 5.15)

Se convirtió `popularity` en tres niveles (baja < 25, media 25-49, alta ≥ 50) y en una clase binaria "top" (> 70). Con tres niveles las clases están parejas (29%, 45% y 26% en entrenamiento); las canciones top son solo ≈ 3%.

![Distribución de clases](images/clasificacion_clases.png)

El balanceo (`class_weight='balanced'`) se aplica **solo al entrenamiento**; el conjunto de prueba no se toca. Se compararon una regresión logística (con los 114 géneros) y Gradient Boosting (con PCA).

**Tres niveles:**

| Modelo | Accuracy | F1 macro | Recall baja | Recall media | Recall alta |
|---|---|---|---|---|---|
| Regresión logística (sin balancear) | 0,676 | 0,669 | 0,757 | 0,708 | 0,532 |
| Regresión logística (balanceado) | 0,666 | 0,666 | 0,819 | 0,526 | 0,707 |
| Gradient Boosting (sin balancear) | 0,710 | 0,707 | 0,779 | 0,720 | 0,613 |
| Gradient Boosting (balanceado) | 0,702 | 0,702 | 0,843 | 0,563 | 0,753 |

**Top (`popularity > 70`):**

| Modelo | Accuracy | Recall top | Precisión top | F1 top | AUC |
|---|---|---|---|---|---|
| Regresión logística (sin balancear) | 0,969 | 0,086 | 0,539 | 0,148 | 0,921 |
| Regresión logística (balanceado) | 0,846 | 0,864 | 0,152 | 0,259 | 0,925 |
| Gradient Boosting (sin balancear) | 0,969 | 0,107 | 0,486 | 0,175 | 0,924 |
| Gradient Boosting (balanceado) | 0,892 | 0,769 | 0,192 | 0,308 | 0,924 |

![Matrices de confusión de la clasificación](images/clasificacion_matrices.png)

**Lectura:**
- **Tres niveles:** balancear no mejora las métricas globales (las clases ya están parejas), pero cambia dónde acierta el modelo: el recall de la clase alta sube de 0,61 a 0,75 y el de la baja de 0,78 a 0,84, a costa de la media (de 0,72 a 0,56).
- **Top:** sin balancear, la accuracy de 96,9% engaña, porque un modelo que nunca marca una canción como top también tendría ≈ 97%; detecta solo el 11% de las top. Balanceando, el recall sube a 0,77 y el F1 casi se duplica, a costa de la precisión (≈ 0,19: de cada 5 canciones marcadas, 4 no son top).
- **El AUC no cambia (≈ 0,92):** el balanceo no mejora la capacidad de ordenar las canciones, solo mueve el punto de operación entre recall y precisión.
- Los hiperparámetros de los clasificadores no se optimizaron.

### 8.5 Importancia de variables y coeficientes

![Importancia de variables](images/importancia_variables.png)

**12 de las 15 variables más importantes son géneros** (`kids`, `detroit-techno`, `iranian`, `k-pop`, `idm`, `happy`, entre otros); las audio features que aparecen son `loudness` (puesto 11), `energy` (13) e `instrumentalness` (15). Saber el género dice mucho sobre qué tan popular será una canción, incluso para artistas que el modelo no ha visto. Este análisis usa el modelo con los 114 géneros por separado.

![Coeficientes de la regresión lineal](images/coeficientes_regresion_lineal.png)

Los coeficientes de la regresión lineal van en el mismo sentido: pertenecer a `iranian`, `romance`, `chicago-house`, `kids` o `detroit-techno` resta ≈ 27-34 puntos, y `pop` suma ≈ 15 y `k-pop`, `pop-film` y `piano` ≈ 12, mientras que ninguna audio feature mueve la popularidad más de ≈ 1,3 puntos por desviación estándar (`loudness` +1,01, `danceability` +0,88, `energy` −1,30). Los géneros con coeficientes extremos tienen relativamente pocas canciones en el entrenamiento (por ejemplo `iranian` 183, `romance` 273), así que esos coeficientes son menos estables.

Por eso **"el género es el predictor más informativo" se sostiene, pero "el género determina la popularidad" es exagerado**. Importancia no implica causalidad.

## 9. Aprendizaje no supervisado: segmentación de canciones (`04_clustering.ipynb`)

**Técnica:** K-Means sobre 9 audio features estandarizadas (`danceability`, `energy`, `loudness`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo`) de las **78.001 canciones** del modelado (misma limpieza). El género y `popularity` **no** entran al algoritmo: se usan después para interpretar los grupos.

**Elección de k = 7** con cuatro criterios:

| k | Silueta (mayor) | Calinski-Harabasz (mayor) | Davies-Bouldin (menor) |
|---|---|---|---|
| 5 | 0,176 | 14.899 | 1,520 |
| 6 | 0,189 | 14.712 | 1,446 |
| **7** | **0,198** | 14.813 | **1,383** |
| 8 | 0,181 | 14.067 | 1,389 |
| 9 | 0,183 | 13.452 | 1,380 |

El codo no muestra un quiebre claro. La silueta es máxima con k = 2 (0,256), pero eso solo separa "intensas" de "suaves", poco útil para el negocio. Desde k = 3 el valor más alto está en **k = 7**, que también es mejor que k = 6 en Davies-Bouldin y Calinski-Harabasz. Las diferencias son pequeñas: los datos de audio son un continuo y no existe un k "correcto", pero k = 7 supera a k = 6 en las tres métricas y tiene la mejor silueta desde k = 3. Una silueta de ≈ 0,20 indica grupos que se solapan: son tendencias, no categorías cerradas. (La versión anterior del trabajo usaba k = 6 por interpretabilidad; se revisó con más métricas y con los datos limpios.)

| Cluster | Perfil | Géneros característicos | Canciones | Popularity media | % top |
|---|---|---|---|---|---|
| 0 | Bailables y alegres | dancehall, salsa, kids, funk, disco | 22.951 | 39,7 | **5,4%** |
| 1 | Intensas (metal) | metalcore, heavy-metal, grunge, metal | 17.840 | 38,6 | 3,8% |
| 2 | Acústicas y suaves | tango, honky-tonk, cantopop, singer-songwriter | 15.677 | 38,9 | 3,2% |
| 3 | Electrónicas e instrumentales | minimal-techno, detroit-techno, techno, study, trance | 9.406 | 28,7 | 0,6% |
| 4 | En vivo (`liveness` alta) | pagode, sertanejo, samba, mpb | 5.615 | 37,4 | 1,3% |
| 5 | Ambientales | sleep, new-age, ambient, classical, piano | 5.515 | 33,8 | 0,5% |
| 6 | Habladas | comedy (80% del cluster) | 997 | 25,0 | 0,5% |

Los clusters se numeran de mayor a menor tamaño, así que la numeración es estable. K-Means, sin conocer el género, redescubrió agrupaciones de géneros coherentes. El cluster **explica solo ≈ 4,5% de la variabilidad de `popularity`**: el sonido por sí solo determina poco la popularidad, pero el segmento bailable y alegre concentra la mayor proporción de canciones top y el de techno/electrónica es el menos popular entre los musicales.

| | |
|---|---|
| ![Codo y silueta](images/clustering_codo_silueta.png) | ![Calinski-Harabasz y Davies-Bouldin](images/clustering_ch_db.png) |
| ![Perfil de clusters](images/clustering_perfil.png) | ![Popularity por cluster](images/clustering_popularity.png) |
| ![PCA](images/clustering_pca.png) | ![Géneros por cluster](images/clustering_generos_lift.png) |
| ![Tamaño y silueta por cluster](images/clustering_tamano_silueta.png) | |

### 9.1 Robustez y limitaciones del clustering

Se evaluó qué tan sólida es la segmentación (sección 8.8 del notebook `04_clustering.ipynb`). Ninguna de estas pruebas modifica el modelo final (k = 7, variables estandarizadas).

| Aspecto | Resultado | Implicancia |
|---|---|---|
| Calidad por cluster | Silueta por cluster: 0,51 en el cluster 6 (habladas), 0,25 en el 5 y 0,22 en el 2; pero 0,16 (cluster 3) y 0,17 (cluster 4), bajo el promedio global de 0,20; 3,5% de canciones con silueta negativa | Asignar una canción a los clusters 6, 5 o 2 es bastante confiable; a los clusters 3 y 4, bastante menos |
| Variables asimétricas | `speechiness` (asimetría 4,48), `liveness` (2,02), `instrumentalness` (1,49) y `loudness` (−1,97) se estandarizaron sin transformar; los clusters 6 (`speechiness` +6,5 desv.) y 4 (`liveness` +2,7 desv.) están definidos por valores extremos | Los segmentos "extremos" son sensibles a esta decisión |
| Transformaciones probadas | Silueta (k = 7): estandarizada 0,198; log1p 0,189; Yeo-Johnson 0,156. Concordancia con la partición original (ARI): 0,88 y 0,39 | Ninguna transformación mejora la silueta, pero la partición cambia; se mantuvo la estandarización simple |
| Estabilidad | Las 10 semillas reproducen el modelo (ARI entre 0,994 y 0,998); con submuestras del 80%, 8 de 10 tienen ARI > 0,99 y las otras dos 0,985 y 0,990 | La segmentación es estable frente a la semilla y a los datos |
| Silueta sobre muestra | Calculada con 10.000 canciones; varía ≈ 0,003 entre 5 muestras distintas | El valor bajo refleja solapamiento real, no efecto del muestreo |
| k = 6 vs. k = 7 | Silueta 0,188 vs. 0,196 (promedio de 5 muestras). k = 7 separa un segmento de **techno** (popularity media 28,7; 0,6% top) del de metal (38,6; 3,8% top), que con k = 6 quedaban mezclados (35,7 y 2,7% top); eta² de popularity 1,5% vs. 4,5% | k = 6 sigue siendo una alternativa válida y más simple; k = 7 distingue la música electrónica |
| Alternativas de distancia y algoritmo | Con coseno, Manhattan, Mahalanobis, mezcla gaussiana y Ward, el K-Means euclídeo tuvo la mayor silueta y fue el más estable (sección 11.4) | Otras distancias no mejoran la separación; Ward da una partición parecida (ARI 0,75) |
| Poder explicativo | El cluster explica ≈ 4,5% de la variabilidad de `popularity` | El clustering sirve para segmentar el catálogo y diferenciar campañas, no para predecir popularidad |
| Dataset balanceado | Cada género del dataset original tiene entre 904 y 1.000 canciones | El tamaño de los clusters refleja la composición del dataset y no la del mercado real |

## 10. Conclusiones y recomendaciones para la distribuidora

1. **Los modelos de ensamble son los mejores.** La solución elegida, Gradient Boosting + PCA optimizado, logra RMSE 12,55, MAE 8,95 y R² 0,524 con artistas no vistos, frente a 0,466 de la regresión lineal y 18,21 de RMSE de la línea base. Entre los ensambles casi no hay diferencia; se eligió el más simple y eficiente (sección 8.1).
2. **El R² de Gradient Boosting subió de 0,345 a 0,515 tras excluir los ceros y los duplicados**, pero no se aisló el aporte de cada cambio y las poblaciones de prueba no son comparables (el nuevo resultado se mide solo sobre canciones con popularidad registrada). La exclusión de los ceros está respaldada por la evidencia de la sección 5.3, con la limitación de que la causa de los ceros no se puede confirmar.
3. **El modelo generaliza:** la validación cruzada por artista da R² de 0,495 ± 0,026 y es cercana a la de prueba. La partición por artista corresponde al negocio; con los datos actuales la partición aleatoria da un resultado casi igual, así que el resultado no depende de reconocer artistas. El rendimiento tiene un **techo** por la falta de variables de contexto.
4. **Úsese como herramienta de priorización, no como predictor exacto:** al promocionar solo el 10% de canciones con mayor predicción se captura ≈ 56% de las canciones top (≈ 10% al azar). El clasificador balanceado encuentra ≈ 77% de las top, con una precisión de ≈ 19%. Debe complementar el criterio de A&R.
5. **Las mejoras sugeridas no cambiaron la solución.** Más componentes de PCA, alternativas al PCA, un clasificador top vs no top con más componentes y otras distancias para K-Means no mejoraron de forma relevante el modelo ni los segmentos; el primer modelo se deja (sección 11).
6. **Comparar cada canción dentro de su género o segmento**, no contra todo el catálogo: el género es una de las señales más informativas, aunque no determina la popularidad.
7. **Diferenciar campañas por segmento:**
   - Segmento **bailable y alegre** (mayor % de canciones top, 5,4%): priorizar promoción en playlists masivas.
   - Segmentos **de nicho** (electrónicas, ambientales, habladas, en vivo): apuntar a playlists temáticas (concentración, sueño, humor, música regional) y fijar metas de reproducciones acordes. El segmento de techno es el menos popular entre los musicales.
8. **Limitaciones y trabajo futuro:**
   - El modelo solo aplica a canciones con popularidad registrada.
   - Falta información de contexto (artista, fecha de lanzamiento, inversión en marketing); se recomienda incorporarla.
   - Error alto en los extremos (MAE ≈ 23 en canciones top): el modelo se comprime hacia el promedio.
   - Los hiperparámetros de los clasificadores no se optimizaron.
   - Los clusters se solapan (silueta ≈ 0,20) y dos de ellos están definidos por valores extremos de una sola variable (sección 9.1).

## 11. Mejoras incorporadas tras el feedback del profesor

Después de la EP3 el profesor pidió: probar más componentes y alternativas al PCA, mostrar un gráfico de predicciones y los residuos por clase, crear un modelo top vs no top si el modelo con más componentes resultaba peor, y probar alternativas de distancia para K-Means. Las mejoras se incorporaron en los notebooks existentes y **ninguna cambió la solución**: el primer modelo está bien y se deja.

| Pedido | Dónde | Resultado | Decisión |
|---|---|---|---|
| Más componentes y alternativas al PCA | `03_modelado.ipynb`, 5.18 | R² plano (0,524-0,527) con 10 a 80 componentes; PLS 0,530; codificación por objetivo 0,518 | Se mantiene el PCA de 20 |
| Modelo top vs no top | `03_modelado.ipynb`, 5.15 y 5.19 | Con 60 componentes el AUC es el mismo (≈ 0,92) | Se mantiene (complemento) |
| Gráfico de predicciones y residuos por clase | `03_modelado.ipynb`, 6.8 | Ordena bien (correlación 0,72) pero se comprime hacia el centro | Sirve para priorizar |
| Alternativas de distancia para K-Means | `04_clustering.ipynb`, 8.8.6 | El K-Means euclídeo es el de mayor silueta y el más estable | Se mantiene k = 7 |

### 11.1 Más componentes y alternativas al PCA

Mismo Gradient Boosting (hiperparámetros de la sección 7.4) y misma partición por artista; solo cambia cómo se resumen los 114 géneros. Todas las alternativas se ajustan solo con el entrenamiento.

| Variante | Predictores | R² prueba | MAE |
|---|---|---|---|
| PCA 5 componentes | 19 | 0,517 | 9,07 |
| PCA 10 componentes | 24 | 0,525 | 8,97 |
| **PCA 20 componentes (modelo final)** | 34 | **0,524** | 8,95 |
| PCA 40 componentes | 54 | 0,524 | 8,90 |
| PCA 60 componentes | 74 | 0,527 | 8,85 |
| PCA 80 componentes | 94 | 0,525 | 8,88 |
| Codificación por objetivo (4 variables) | 18 | 0,518 | 9,13 |
| PLS supervisado (20 componentes) | 34 | 0,530 | 8,88 |
| Sin PCA (114 géneros) | 128 | 0,503 | 9,36 |
| Solo audio (sin géneros) | 14 | 0,215 | 13,01 |

![Más componentes y alternativas al PCA](images/pca_componentes_alternativas.png)

Desde 10 componentes el R² queda plano: más componentes solo agregan columnas, porque los géneros son casi independientes entre sí y el PCA los comprime poco. La codificación por objetivo y el PLS quedan dentro del ruido (la diferencia de ≈ 0,006 con el PCA es mucho menor que la desviación de la validación cruzada, ≈ 0,026, así que no es una mejora real). Sin géneros el R² cae a 0,215: el género es la señal principal. Los 114 géneros sin comprimir rinden algo peor con estos hiperparámetros (0,503; con su propia búsqueda, 0,515).

### 11.2 Clasificador top vs no top con más componentes (`03_modelado.ipynb`, sección 5.19)

| Variante | Accuracy | Recall top | Precisión top | F1 top | AUC |
|---|---|---|---|---|---|
| PCA 20, sin balancear | 0,969 | 0,107 | 0,486 | 0,175 | 0,924 |
| PCA 20, balanceado | 0,892 | 0,769 | 0,192 | 0,308 | 0,924 |
| PCA 60, sin balancear | 0,969 | 0,090 | 0,512 | 0,153 | 0,921 |
| PCA 60, balanceado | 0,888 | 0,776 | 0,187 | 0,301 | 0,925 |

Más componentes no mejoran la detección de top (AUC ≈ 0,92 en ambos casos); lo que cambia el resultado es el balanceo de clases, como en la sección 8.4.

### 11.3 Predicciones y residuos por clase del modelo final (`03_modelado.ipynb`, sección 6.8)

| Clase (popularity real) | Canciones | Real medio | Predicho medio | Residuo medio (real − predicho) | MAE | % con error > 15 |
|---|---|---|---|---|---|---|
| Baja (< 25) | 4.787 | 16,4 | 24,6 | −8,2 | 8,8 | 15,5 |
| Media (25-49) | 6.418 | 36,7 | 38,4 | −1,8 | 6,6 | 10,3 |
| Alta (50-70) | 3.654 | 58,4 | 47,2 | +11,1 | 11,6 | 30,4 |
| Top (> 70) | 477 | 76,3 | 53,8 | +22,5 | 22,5 | 77,1 |

| | |
|---|---|
| ![Predicho vs real](images/prediccion_vs_real_final.png) | ![Residuos por clase](images/residuos_por_clase.png) |

El modelo ordena bien (correlación real-predicho ≈ 0,72) pero se comprime hacia el centro: sobreestima las canciones bajas, casi no sesga las medias y subestima las altas y las top. Por eso sirve para priorizar y no para estimar el valor exacto de una canción muy popular.

### 11.4 Alternativas de distancia y de algoritmo para el clustering (`04_clustering.ipynb`, sección 8.8.6)

Con k = 7 y las mismas 9 variables estandarizadas; todas se comparan con la misma vara (silueta euclídea sobre una muestra de 10.000 canciones, Calinski-Harabasz y Davies-Bouldin).

| Método | Silueta | Calinski-Harabasz | Davies-Bouldin | ARI vs K-Means | Estabilidad (ARI entre semillas) |
|---|---|---|---|---|---|
| **K-Means (euclídea)** | **0,198** | **14.813** | **1,383** | 1,000 | **0,995** |
| Jerárquico Ward (muestra 8.000) | 0,192 | 14.519 | 1,415 | 0,749 | — |
| K-Means + blanqueo (Mahalanobis) | 0,154 | 11.696 | 1,508 | 0,423 | — |
| K-Means esférico (coseno) | 0,153 | 12.437 | 1,543 | 0,657 | 0,813 |
| K-Medianas (Manhattan) | 0,137 | 12.018 | 1,776 | 0,578 | 0,581 |
| Mezcla gaussiana (covarianza diagonal) | 0,019 | 6.672 | 2,509 | 0,234 | — |
| Mezcla gaussiana (covarianza completa) | −0,026 | 4.356 | 6,303 | 0,168 | — |

![Alternativas de distancia](images/clustering_alternativas.png)

El K-Means euclídeo es el de mayor silueta y el más estable. El coseno da grupos más parejos (9% a 23% de las canciones) pero menos separados; Manhattan es claramente inestable; Mahalanobis pierde la estructura de los grupos y la mezcla gaussiana no encuentra grupos separados (las variables de audio forman una nube continua). Ward produce una partición parecida (ARI 0,75), por lo que los segmentos principales no dependen del algoritmo. Se mantiene K-Means euclídeo con k = 7.

## Estructura del proyecto

```
ev1_machine_learning/
├── data/
│   ├── raw/
│   │   └── dataset.csv                    # Dataset original (Kaggle)
│   └── processed/
│       ├── spotify_tracks_clean.csv       # Una fila por canción, géneros multi-hot
│       └── clusters_canciones.csv         # Cluster asignado a cada canción (78.001)
├── notebooks/
│   ├── 01_preparacion_datos.ipynb         # Negocio, calidad de datos, limpieza, multi-hot
│   ├── 02_eda.ipynb                       # Análisis exploratorio, sesgos y evidencia de los ceros
│   ├── 03_modelado.ipynb                  # Regresión, ensambles, clasificación, alternativas al PCA y evaluación
│   ├── 04_clustering.ipynb                # K-Means, segmentación y alternativas de distancia
│   └── 05_lazypredict.ipynb               # Extra opcional (exploratorio; no se usa en los resultados)
├── models/
│   ├── regresion_lineal.joblib            # Línea base (114 géneros)
│   ├── gradient_boosting.joblib           # Gradient Boosting (114 géneros)
│   ├── columnas_modelo.joblib             # Columnas originales: audio + explicit + 114 géneros
│   ├── pca_generos.joblib                 # PCA de géneros (20 componentes)
│   ├── gradient_boosting_pca_optimizado.joblib   # MODELO FINAL
│   ├── columnas_modelo_pca.joblib         # Columnas esperadas por el modelo final
│   ├── metricas_modelos.csv               # Métricas: línea base, lineal y Gradient Boosting
│   ├── comparacion_final.csv              # Tabla comparativa final de los modelos
│   ├── kmeans.joblib
│   └── scaler_clustering.joblib
├── images/                                # Gráficos generados por los notebooks
├── requirements.txt
└── README.md
```

## Cómo reproducir el proyecto

1. Clonar el repositorio e instalar las dependencias (se verificó con Python 3.12):
   ```bash
   pip install -r requirements.txt
   ```
2. Abrir Jupyter y ejecutar los notebooks **en orden** (cada uno usa rutas relativas, por lo que deben ejecutarse desde la carpeta `notebooks/`):
   1. `01_preparacion_datos.ipynb` genera `data/processed/spotify_tracks_clean.csv`.
   2. `02_eda.ipynb` genera los gráficos del EDA y de la evidencia de los ceros en `images/`.
   3. `03_modelado.ipynb` entrena y guarda los modelos en `models/` y genera los gráficos de evaluación en `images/`. Es el más lento (dos búsquedas de hiperparámetros, la validación cruzada y el Stacking; varios minutos).
   4. `04_clustering.ipynb` entrena K-Means y guarda el modelo y las asignaciones.
3. Las cifras de este informe se obtuvieron con `random_state=42`. Se verificaron con pandas 3.0.2, numpy 2.4.4 y scikit-learn 1.8.0 (versiones fijadas en `requirements.txt`; el notebook 03 imprime las versiones que usa). Con otra versión de scikit-learn los resultados pueden variar levemente, los números de cluster pueden cambiar (los perfiles se mantienen) y **los modelos guardados en `models/` solo se cargan con la misma versión de scikit-learn con la que se guardaron**.

### Cómo usar el modelo final

```python
import joblib, pandas as pd

pca = joblib.load('models/pca_generos.joblib')
modelo = joblib.load('models/gradient_boosting_pca_optimizado.joblib')
cols_pca = joblib.load('models/columnas_modelo_pca.joblib')
cols_originales = joblib.load('models/columnas_modelo.joblib')   # audio + explicit + 114 géneros
genre_cols = [c for c in cols_originales if c.startswith('genre_')]

def predecir(X):   # X: DataFrame con las columnas de columnas_modelo.joblib
    pcs = pd.DataFrame(pca.transform(X[genre_cols]), index=X.index,
                       columns=[f'pc_gen_{i+1}' for i in range(pca.n_components_)])
    return modelo.predict(pd.concat([X.drop(columns=genre_cols), pcs], axis=1)[cols_pca]).clip(0, 100)
```
