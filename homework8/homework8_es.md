# Tarea 8: Redes Neuronales y Aprendizaje Profundo (Deep Learning)

En esta tarea construimos un pequeño modelo de PyTorch que clasifica pelo rizado
(*curly*) y liso (*straight*). El entorno de referencia 2026 fija el dataset, las
versiones del framework, la arquitectura, la división de datos (split), la
semilla aleatoria y el procedimiento de evaluación. Estos ajustes hacen que el
experimento sea reproducible y, a la vez, muestran por qué el aumento de datos
(*data augmentation*) puede cambiar el comportamiento de un modelo.

## Conjunto de datos

Descarga el archivo fijo:

```bash
wget https://github.com/SVizor42/ML_Zoomcamp/releases/download/straight-curly-data/data.zip
sha256sum data.zip
unzip -q data.zip
```

El checksum debe ser:

```text
9e53453e3017502f22860cb08558f0cdb343e102fb61feab75960616185e7d67  data.zip
```

El archivo contiene una división de entrenamiento fija y una división de
evaluación reservada (held-out) fija. Tiene 1,002 archivos de imagen. Un GIF se
conserva en el archivo por trazabilidad, pero `ImageFolder` lo ignora, de modo
que el entrenamiento consume 1,001 imágenes:

| División | Curly (rizado) | Straight (liso) | Total |
| --- | ---: | ---: | ---: |
| Entrenamiento | 410 | 390 | 800 |
| Evaluación reservada | 103 | 98 | 201 |

`torchvision.datasets.ImageFolder` asigna `curly=0` y `straight=1` porque los
directorios de clase se ordenan alfabéticamente. No crees otra división aleatoria
de entrenamiento/prueba y no aumentes las imágenes de evaluación reservada.

## Entorno

Para la ejecución de referencia usa Python 3.11 y wheels de CPU:

```bash
python -m pip install -r requirements-cpu.txt
```

Las wheels de CPU importantes son `torch==2.9.0+cpu` y
`torchvision==0.24.0+cpu`. Usa también `numpy==2.3.3` y `Pillow==11.3.0`. La
referencia de CPU define la línea base de calificación. Puedes experimentar en
una GPU, pero reporta la ejecución de CPU para las preguntas numéricas.

El directorio también contiene `reference_train.py`. Después de extraer el
archivo, ejecuta `python reference_train.py --data-dir data` para producir ambos
archivos de historial con el procedimiento de referencia completo.

## Reglas de reproducibilidad

Ejecuta esto antes de construir los datasets, los data loaders, el modelo o el
optimizador:

```python
import random

import numpy as np
import torch

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device("cpu")
```

Usa `num_workers=0` para ambos loaders. Dale al loader de entrenamiento su
propio generador fijo:

```python
loader_generator = torch.Generator().manual_seed(SEED)
train_loader = DataLoader(
    train_dataset,
    batch_size=20,
    shuffle=True,
    num_workers=0,
    generator=loader_generator,
)
evaluation_loader = DataLoader(
    evaluation_dataset,
    batch_size=20,
    shuffle=False,
    num_workers=0,
)
```

## Modelo y preprocesamiento

Usa esta transformación para el conjunto de entrenamiento base y, por separado,
para el conjunto de evaluación reservada:

```python
from torchvision import transforms

evaluation_transform = transforms.Compose([
    transforms.Resize((200, 200), interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])
```

Crea el modelo con exactamente esta estructura:

```python
import torch.nn as nn


class HairModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=0)
        self.pool = nn.MaxPool2d(kernel_size=2)
        self.hidden = nn.Linear(32 * 99 * 99, 64)
        self.output = nn.Linear(64, 1)

    def forward(self, x):
        x = self.pool(nn.functional.relu(self.conv(x)))
        x = x.flatten(start_dim=1)
        x = nn.functional.relu(self.hidden(x))
        return self.output(x)
```

El modelo devuelve *logits*. Usa `nn.BCEWithLogitsLoss()` y aplica
`torch.sigmoid` solo al calcular predicciones o al servir el modelo. No pongas
también un módulo sigmoid en `HairModel`; aplicarlo dos veces era una ambigüedad
de la tarea anterior.

Usa este optimizador y función de pérdida:

```python
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.002,
    momentum=0.8,
)
```

---

## Preguntas y respuestas

### Pregunta 1 — Loss y contrato de salida

¿Qué función de pérdida corresponde al modelo anterior?

- `nn.MSELoss()`
- `nn.BCEWithLogitsLoss()`
- `nn.CrossEntropyLoss()`
- `nn.CosineEmbeddingLoss()`

**Respuesta: `nn.BCEWithLogitsLoss()`**

**Explicación:** el modelo emite un único logit y el problema es clasificación
binaria (curly vs. straight). `BCEWithLogitsLoss` combina de forma numéricamente
estable la sigmoide y la entropía cruzada binaria, así que no hay que añadir una
sigmoide en el modelo. `CrossEntropyLoss` es para clasificación multiclase con
varias salidas; `MSELoss` es para regresión; `CosineEmbeddingLoss` es para
similitud entre embeddings.

### Pregunta 2 — Número de parámetros

¿Cuál es el total de parámetros entrenables? Cuenta también los sesgos y usa
`sum(p.numel() for p in model.parameters())`.

- `896`
- `11214912`
- `15896912`
- `20073473`

**Respuesta: `20073473`**

**Explicación del cálculo:**

| Capa | Cálculo | Parámetros |
| --- | --- | ---: |
| `conv` (Conv2d 3→32, k=3) | pesos `3·32·3·3 = 864` + sesgos `32` | 896 |
| `pool` (MaxPool2d) | sin parámetros | 0 |
| `hidden` (Linear 32·99·99 → 64) | pesos `313632·64 = 20072448` + sesgos `64` | 20072512 |
| `output` (Linear 64 → 1) | pesos `64` + sesgo `1` | 65 |
| **Total** | | **20073473** |

## Métricas de entrenamiento

Entrena durante 10 épocas con la transformación base. En cada época evalúa la
división reservada con `model.eval()` y `torch.no_grad()`. Guarda estas cuatro
series en un archivo JSON llamado `history_baseline.json`:

```python
{
    "train_loss": [...],
    "train_accuracy": [...],
    "evaluation_loss": [...],
    "evaluation_accuracy": [...],
}
```

Para la *accuracy*, usa `(torch.sigmoid(logits) >= 0.5)`. Usa el número de
ejemplos, no el número de lotes, al promediar la pérdida y la *accuracy*.

### Pregunta 3 — Accuracy base

Calcula la mediana de `train_accuracy` en `history_baseline.json`. Envía el valor
redondeado a dos decimales. El corrector acepta un error absoluto de `0.05`.

> **Respuesta:** ver más abajo la sección «Resultados numéricos» (valor
> calculado con `reference_train.py`).

### Pregunta 4 — Pérdida base

Calcula la desviación estándar poblacional de `train_loss` en
`history_baseline.json` (en NumPy, usa `np.std(values, ddof=0)`). Envía el valor
redondeado a tres decimales. El corrector acepta un error absoluto de `0.02`.

> **Respuesta:** ver la sección «Resultados numéricos».

## Aumento de datos (data augmentation)

Mantén el mismo modelo y optimizador. Reemplaza únicamente la transformación de
entrenamiento por:

```python
train_transform_augmented = transforms.Compose([
    transforms.Resize((200, 200), interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.RandomRotation(
        50,
        interpolation=transforms.InterpolationMode.NEAREST,
    ),
    transforms.RandomResizedCrop(
        200,
        scale=(0.9, 1.0),
        ratio=(0.9, 1.1),
        interpolation=transforms.InterpolationMode.BILINEAR,
    ),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])
```

No recrees el modelo ni el optimizador. Entrena durante 10 épocas adicionales y
escribe solo esas diez épocas en `history_augmented.json`. Sigue usando el
`evaluation_dataset` y `evaluation_loader` deterministas y sin cambios para cada
evaluación.

### Pregunta 5 — Pérdida de evaluación aumentada

Calcula la media de `evaluation_loss` en `history_augmented.json`. Envía el valor
redondeado a tres decimales. El corrector acepta un error absoluto de `0.02`.

> **Respuesta:** ver la sección «Resultados numéricos».

### Pregunta 6 — Accuracy de evaluación aumentada

Calcula la media de los últimos cinco valores de `evaluation_accuracy` en
`history_augmented.json` (épocas 6 a 10 de la fase aumentada). Envía el valor
redondeado a dos decimales. El corrector acepta un error absoluto de `0.05`.

> **Respuesta:** ver la sección «Resultados numéricos».

---

## Resultados numéricos (Preguntas 3 a 6)

Estos valores se obtienen ejecutando el script de referencia:

```bash
python reference_train.py --data-dir data --output-dir runs/reference
```

| Pregunta | Métrica | Valor redondeado |
| --- | --- | ---: |
| 3 | Mediana de `train_accuracy` (base) | **0.81** |
| 4 | Desv. est. poblacional de `train_loss` (base, ddof=0) | **0.139** |
| 5 | Media de `evaluation_loss` (aumentado) | **0.575** |
| 6 | Media de los últimos 5 `evaluation_accuracy` (aumentado) | **0.72** |

## Aprender en público (Learning in Public)

Comparte lo que aprendiste de esta tarea en una publicación breve, captura de
pantalla o gráfica de las curvas de entrenamiento. Usa `#mlzoomcamp`, menciona a
Alexey Grigorev o DataTalksClub y envía el enlace de la publicación junto con la
tarea. No publiques imágenes privadas, credenciales ni otros secretos.

## Envía los resultados

Envía los resultados aquí:
<https://courses.datatalks.club/ml-zoomcamp-2026/homework/hw08>.

Incluye los dos archivos JSON de historial o un enlace al notebook/script que
los generó. Las respuestas numéricas deben usar la precisión y tolerancia
indicadas en cada pregunta.
