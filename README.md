# Clasificador de textos deportivos en esperanto

Proyecto de la asignatura de Minería de Textos (Grupo 8: Alberto Sainz, José Emparanza e Inés Devis).

La idea es sencilla: le das un texto en esperanto y el modelo te dice si habla de fútbol, baloncesto o tenis. Lo interesante es que lo hemos hecho todo desde cero. El dataset lo hemos construido nosotros descargando artículos de la Wikipedia en esperanto, y el procesamiento del lenguaje (tokenizador, lematizador, etiquetas gramaticales y stop-words) también lo hemos programado a mano, sin usar spaCy ni NLTK.

Elegimos estos tres deportes a propósito porque comparten mucho vocabulario (*teamo, matĉo, ludanto, gajni, ĉampionado*...), así que el problema no es tan fácil como parece.

---

## Índice

- [Resultados principales](#resultados-principales)
- [Estructura del repositorio](#estructura-del-repositorio)
- [Cómo ejecutarlo](#cómo-ejecutarlo)
- [Visión general del proyecto](#visión-general-del-proyecto)
- [Fase 1 · Dataset](#fase-1--dataset)
- [Fase 2 · Modelo de NLP para esperanto](#fase-2--modelo-de-nlp-para-esperanto)
- [Fase 3 · Clasificación](#fase-3--clasificación)
- [Clasificación de páginas web reales](#clasificación-de-páginas-web-reales)
- [Limitaciones y posibles mejoras](#limitaciones-y-posibles-mejoras)
- [Autores](#autores)

---

## Resultados principales

| | |
|---|---|
| **Modelo final** | Regresión logística (`C=10`, `class_weight="balanced"`) sobre TF-IDF |
| **Accuracy en test** | **0.895** |
| **F1 macro en test** | **0.894** |
| **F1 macro en validación cruzada (5 folds)** | 0.900 ± 0.013 |
| **Línea base (clase mayoritaria)** | F1 macro 0.176 |
| **Mejora que aporta nuestro NLP** | +1.7 puntos de F1 frente a no usarlo |

Además, las tres páginas web de un solo deporte con las que lo probamos se clasifican bien, incluida una de la revista *Monato*, que no es de Wikipedia.

---

## Estructura del repositorio

```
.
├── Grupo8_Deportes.ipynb              # Cuaderno con todo el proyecto (las 3 fases)
├── dataset_esperanto_deportes2.csv    # Dataset que generamos en la Fase 1
└── README.md
```

---

## Cómo ejecutarlo

### En Google Colab

Lo más fácil es abrir el cuaderno en [Google Colab](https://colab.research.google.com/github/albertoosg/Practica_Mineria_de_Textos/blob/main/Grupo8_Deportes.ipynb) y ejecutar todas las celdas. Colab ya trae todas las librerías que hacen falta.

### En local

```bash
git clone https://github.com/albertoosg/Practica_Mineria_de_Textos.git
cd Practica_Mineria_de_Textos
pip install pandas numpy scikit-learn requests beautifulsoup4 matplotlib jupyter
jupyter notebook Grupo8_Deportes.ipynb
```

Nosotros lo hemos probado con pandas 2.2.3, numpy 2.4.6 y scikit-learn 1.6.1.

### El parámetro `GENERAR_DATASET`

Al principio del cuaderno hay un parámetro que decide de dónde sale el dataset:

| Valor | Qué hace | Tiempo aproximado |
|---|---|---|
| `False` (por defecto) | Lee el CSV de este repositorio | Algo más de 1 minuto en total |
| `True` | Vuelve a descargar todos los artículos de Wikipedia | Varios minutos |

Si por lo que sea no puede descargar el CSV, el cuaderno lo genera desde Wikipedia él solo. También hemos dejado listas y textos de respaldo por si falla la conexión al descargar las stop-words o las páginas web de prueba, así que el cuaderno no se para por un problema de red.

---

## Visión general del proyecto

```mermaid
flowchart LR
    A[Wikipedia en esperanto<br/>API MediaWiki] --> B[Fase 1<br/>Dataset de párrafos<br/>text;class]
    B --> C[Fase 2<br/>EsperantoNLP<br/>tokens · lemas · POS · stop-words]
    C --> D[TF-IDF<br/>unigramas + bigramas]
    D --> E[Fase 3<br/>Regresión logística]
    E --> F[Predicción<br/>fútbol / baloncesto / tenis]
    G[Páginas web reales] --> C
```

El trabajo tiene las tres fases que pedía el enunciado: primero construimos el dataset, luego programamos nuestro propio modelo de NLP para esperanto y por último lo usamos para entrenar y evaluar el clasificador.

---

## Fase 1 · Dataset

### De dónde salen los datos

Usamos la API de la Wikipedia en esperanto (`eo.wikipedia.org/w/api.php`). Para cada deporte seguimos estos pasos:

1. **Semillas:** empezamos con una lista de artículos que elegimos a mano (*Futbalo*, *Lionel Messi*, *Korbopilkado*, *NBA*, *Teniso*, *Rafael Nadal*...). En esperanto el baloncesto se dice *korbopilkado* o *basketbalo*, así que usamos las dos formas.
2. **Categorías:** si con eso no llegábamos a 350 párrafos, añadíamos artículos de la categoría del deporte (`Kategorio:Futbalo`, `Kategorio:Korbopilkado`, `Kategorio:Teniso`) y de sus subcategorías.
3. **Búsquedas:** si aún faltaban, tirábamos del buscador de Wikipedia.

Cada artículo se parte en párrafos, y cada párrafo se queda con la etiqueta de su artículo.

### Limpieza

- Quitamos enlaces, referencias tipo `[1]` y los `;`, que cambiamos por `,` porque es el separador del CSV.
- Descartamos los párrafos de menos de 60 caracteres y los que son casi todo números, como listas de años o de resultados.
- Dejamos de leer un artículo cuando llega a secciones como *Referencoj*, *Eksteraj ligiloj* o *Vidu ankaŭ*, que solo tienen enlaces.
- Los artículos que salen de categorías o búsquedas solo los aceptamos si su título o su principio contienen alguna raíz típica del deporte (`futbal`, `korbopilk`, `tenis`, `fifa`, `nba`, `wimbledon`...). Lo añadimos porque en una primera versión se nos colaban cosas raras, como un club de fútbol alemán en baloncesto o un artículo sobre política griega.
- Un mismo artículo no puede acabar en dos deportes, no repetimos párrafos y, si un párrafo aparecía en dos deportes, lo quitábamos de los dos.
- Si un deporte pasaba de 450 párrafos lo recortábamos, para que no dominara al resto.

### Formato y tamaño

El CSV está en UTF-8, con `;` como separador y dos columnas: `text` y `class`.

| Clase | Párrafos |
|---|---:|
| `futbol` | 394 |
| `baloncesto` | 350 |
| `tenis` | 350 |
| **Total** | **1.094** |

Cada párrafo tiene de media unas 52 palabras. Un ejemplo de fila:

```
Li gajnis en Wimbledon por la unua fojo en 1985, kiam li aĝis 17 jarojn.;tenis
```

### El ruido del dataset

No todos los párrafos de un artículo hablan realmente del deporte. En el artículo de un tenista hay párrafos sobre dónde nació o sobre su familia, y esos párrafos llevan la etiqueta de tenis igualmente. Para hacernos una idea, contamos como **genérico** un párrafo que no tiene ninguna palabra típica de su deporte:

| Clase | % de párrafos genéricos |
|---|---:|
| baloncesto | 37,4 % |
| fútbol | 28,9 % |
| tenis | 27,1 % |

Es una medida aproximada, pero luego en la Fase 3 se ve que estos párrafos son justo los que más fallan.

---

## Fase 2 · Modelo de NLP para esperanto

Esta es la parte que más nos gustó hacer. Programamos un modelo basado en reglas que se usa de forma parecida a spaCy:

```python
nlp = EsperantoNLP()
doc = nlp("La famaj futbalistoj rapide ludis en la granda hispana stadiono.")

for token in doc:
    print(token.text, token.lemma_, token.pos_, token.is_stop)
```

```
La           la           DET    True
famaj        fama         ADJ    False
futbalistoj  futbalisto   NOUN   False
rapide       rapide       ADV    False
ludis        ludi         VERB   False
...
```

También funcionan `doc.sents`, `doc[i]`, `len(doc)` y `nlp.pipe([...])`, además de atributos como `token.lower_`, `token.is_alpha`, `token.like_num` o `token.is_punct`.

### Por qué se puede hacer con reglas

El esperanto tiene una gramática muy regular: la terminación de una palabra te dice qué tipo de palabra es, y no hay excepciones. Eso nos permite lematizar y etiquetar con reglas bastante simples:

| Terminación | Categoría | Ejemplo | Lema |
|---|---|---|---|
| `-o`, `-oj`, `-on`, `-ojn` | Sustantivo (`NOUN`) | *tenisojn* | *teniso* |
| `-a`, `-aj`, `-an`, `-ajn` | Adjetivo (`ADJ`) | *flavan* | *flava* |
| `-e` | Adverbio (`ADV`) | *rapide* | *rapide* |
| `-i`, `-as`, `-is`, `-os`, `-us`, `-u` | Verbo (`VERB`) | *ludis* | *ludi* |

### Componentes

| Componente | Cómo funciona |
|---|---|
| **Tokenizador** | Una expresión regular que reconoce palabras (incluidas las letras ĉ ĝ ĥ ĵ ŝ ŭ), números y signos de puntuación. |
| **Listas cerradas** | Artículo, pronombres, posesivos, correlativos (*tio, kiu, ĉiam, neniel*...), preposiciones, conjunciones, partículas y números. Se comprueban antes que las terminaciones, porque si no, *tri* (tres) saldría como verbo por acabar en *-i*. |
| **Lematizador** | Cambia la terminación por la forma base (`-o`, `-a`, `-i`) y quita el acusativo y el plural (*siajn → sia*, *ĝin → ĝi*, *tion → tio*). |
| **Nombres propios** | Los detectamos por la mayúscula cuando no están a principio de frase. A principio de frase solo si acaban en consonante (*Nadal*, *Federer*), porque una palabra normal en esperanto solo puede acabar en *a, e, i, o, u, j, n*. Las siglas (*NBA*, *UEFA*) siempre son nombre propio. |
| **Stop-words** | Las descargamos de la lista del repositorio [nlp-esperantilo](https://github.com/jparisu/nlp-esperantilo) del profesor y les añadimos los posesivos, que no venían. Si no hay conexión usamos una lista nuestra. |
| **División en frases** | Cada frase termina en `.`, `!` o `?`. |

### Tests

El cuaderno tiene 24 pruebas que comparan lo que devuelve el modelo con lo que esperamos (lemas, categorías, nombres propios, números, stop-words...). Si al cambiar algo rompemos una regla, la celda avisa de cuál. Ahora mismo pasan todas.

---

## Fase 3 · Clasificación

### Preprocesado

Cada párrafo lo pasamos por nuestro modelo de NLP y nos quedamos con:

- el **lema** de cada palabra, para que *futbalistoj*, *futbalisto* y *futbalistojn* cuenten como la misma;
- solo las palabras con significado: sustantivos, verbos, adjetivos, adverbios y **nombres propios**. Los nombres propios los dejamos porque ayudan mucho: si sale *Messi* o *Nadal*, está bastante claro de qué va el texto;
- sin stop-words ni signos de puntuación.

### Representación

Usamos `TfidfVectorizer` con palabras sueltas y parejas de palabras, `min_df=2` y `sublinear_tf=True`. Con todo el dataset sale una matriz de **1.094 párrafos × 5.108 términos**.

### Cómo lo evaluamos

- Separamos un **20 % para test** de forma estratificada (875 párrafos de train y 219 de test) y no lo tocamos hasta el final.
- Para elegir el modelo hicimos **validación cruzada de 5 folds** solo sobre el train.
- En cada fold ajustamos un TF-IDF nuevo solo con los datos de entrenamiento de ese fold, para no colar información de validación.
- Usamos accuracy, **F1 macro** (que da el mismo peso a los tres deportes) y la matriz de confusión.

### Comparación de modelos (validación cruzada)

| Modelo | Accuracy | F1 macro | Desv. F1 |
|---|---:|---:|---:|
| **Regresión logística (C=10)** | **0.901** | **0.900** | 0.013 |
| Regresión logística (C=1) | 0.896 | 0.895 | 0.016 |
| K-NN (k=5) | 0.853 | 0.852 | 0.025 |
| Árbol de decisión | 0.746 | 0.745 | 0.021 |
| Línea base (clase mayoritaria) | 0.360 | 0.176 | 0.013 |

La regresión logística es claramente la mejor. Con tantos términos y una matriz casi toda llena de ceros, K-NN funciona peor y un solo árbol se ajusta demasiado al train. Además, la regresión logística da probabilidades, que nos hacían falta para clasificar páginas web enteras.

### Resultado final en test

| Clase | Precision | Recall | F1 |
|---|---:|---:|---:|
| baloncesto | 0.870 | 0.857 | 0.863 |
| fútbol | 0.935 | 0.911 | 0.923 |
| tenis | 0.877 | 0.914 | 0.895 |
| **Media macro** | **0.894** | **0.894** | **0.894** |

**Matriz de confusión** (en las filas la clase real y en las columnas la predicha):

| | baloncesto | fútbol | tenis | % acierto |
|---|---:|---:|---:|---:|
| **baloncesto** | **60** | 2 | 8 | 85,7 % |
| **fútbol** | 6 | **72** | 1 | 91,1 % |
| **tenis** | 3 | 3 | **64** | 91,4 % |

El resultado en test sale prácticamente igual que en la validación cruzada. Fútbol es el deporte que mejor se clasifica y baloncesto el que peor, y el error más típico es confundir baloncesto con tenis. Tiene sentido, porque baloncesto es la clase con más párrafos genéricos.

### Análisis de los resultados

**¿Sirve de algo nuestro NLP?** Repetimos la validación cruzada con el mismo modelo pero cambiando el preprocesado:

| Preprocesado | Vocabulario | F1 macro |
|---|---:|---:|
| **Completo** (lemas + filtro por categoría + stop-words) | 7.021 | **0.900** |
| Sin lematizar | 8.672 | 0.882 |
| Sin nuestro NLP (solo minúsculas) | 9.591 | 0.883 |

Nuestro modelo mejora el resultado unos 2 puntos y reduce bastante el vocabulario. Ayuda, aunque no es una diferencia enorme. Creemos que es porque las palabras que más distinguen cada deporte (*NBA*, *rakedo*, *golulo*) suelen aparecer siempre igual.

**El efecto del ruido.** Los párrafos que tienen alguna palabra típica de su deporte se aciertan un **96 %** de las veces, y los genéricos solo un **76 %**. Muchos fallos no son culpa del modelo, sino de párrafos que en realidad no hablan del deporte, como uno del artículo de tenis que cuenta la invención del cortacésped en 1830.

**Qué ha aprendido el modelo.** Estas son las palabras con más peso en cada clase:

| Clase | Términos con más peso |
|---|---|
| baloncesto | *nba, korbopilkado, korbopilko, korbopilkisto, korbo, jordan, cali, kolombia, faŭlo, korbopilka* |
| fútbol | *futbalo, mondpokalo, futbala, penalŝotado, futbalisto, golejo, golo, golulo, matĉestro, fifa* |
| tenis | *teniso, tenisisto, tenisa, rakedo, turniro, serio, tenisistino, reto, konkurso, larĝa* |

Casi todas tienen sentido. Las únicas raras son *cali* y *kolombia* en baloncesto, que vienen de artículos de clubes colombianos con varias secciones deportivas. Es una muestra del ruido que todavía queda en el dataset.

---

## Clasificación de páginas web reales

Por último probamos el modelo con páginas que no estaban en el dataset. Descargamos cada una con `requests`, sacamos el texto de los párrafos con `BeautifulSoup`, le aplicamos la misma limpieza que en la Fase 1 y clasificamos cada párrafo. La probabilidad de la página es la media de la de sus párrafos. También comprobamos qué parte de cada página ya estaba en el dataset, para asegurarnos de que el modelo no la había visto antes.

| Página | Párrafos | En dataset | Esperada | Baloncesto | Fútbol | Tenis | Predicción |
|---|---:|---:|---|---:|---:|---:|---|
| Neymar (Wikipedia) | 2 | 0 % | fútbol | 0.142 | **0.811** | 0.047 | fútbol (acierto) |
| Naomi Osaka (Wikipedia) | 1 | 0 % | tenis | 0.157 | 0.046 | **0.797** | tenis (acierto) |
| *Multvizaĝa futbalo* (revista Monato) | 7 | 0 % | fútbol | 0.190 | **0.676** | 0.134 | fútbol (acierto) |
| Olimpikaj Ludoj (Wikipedia) | 31 | 0 % | mixta | **0.423** | 0.242 | 0.334 | - |
| Sporto (Wikipedia) | 32 | 0 % | mixta | 0.294 | 0.342 | **0.364** | - |

Las tres páginas de un solo deporte salen bien. La de *Monato* era la que más nos interesaba, porque no es de Wikipedia y tiene un estilo de revista. Además habla de varios tipos de "fútbol" (americano, australiano, rugby), y por eso la probabilidad es algo más baja. En las páginas que hablan de muchos deportes las probabilidades salen repartidas, que es lo que esperábamos.

También se puede clasificar cualquier texto suelto:

```python
clasificar_texto("La korbopilkistoj ĵetis la pilkon en la korbon. Post la tria kvarono "
                 "la teamo gvidis per dek poentoj kaj la trejnisto petis tempopaŭzon.")
# {'baloncesto': 0.986, 'futbol': 0.01, 'tenis': 0.004}
```

---

## Limitaciones y posibles mejoras

- **Ruido en el dataset.** Cada párrafo hereda la etiqueta de su artículo aunque no hable del deporte, y esos párrafos son los que más fallan. Se podría filtrar por párrafo o etiquetar una parte a mano.
- **Partición por párrafo.** Como el CSV no guarda de qué artículo viene cada párrafo, puede que párrafos del mismo artículo acaben unos en train y otros en test. Eso haría los resultados un poco optimistas. Lo ideal sería guardar el artículo de origen y separar por artículos.
- **Solo Wikipedia.** El modelo solo ha visto textos de Wikipedia, así que con noticias o blogs probablemente funcione algo peor.
- **NLP con reglas.** No trata participios (*ludanta*), prefijos y sufijos (*mal-*, *-ist-*) ni palabras compuestas. Además, los nombres propios a principio de frase que acaban en vocal (*Messi*) se toman por palabras normales.
- **Sin clase "otros".** Cualquier texto acaba en uno de los tres deportes aunque no tenga nada que ver.

---

## Autores

Grupo 8 de Minería de Textos:

- Alberto Sainz
- José Emparanza
- Inés Devis

Los textos del dataset son de la [Wikipedia en esperanto](https://eo.wikipedia.org) y tienen licencia [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
