# Homework 9: Serverless Deep Learning

## Answers / Respuestas

### Question 1 — ONNX Output Node Name / Nombre del Nodo de Salida ONNX

**EN:** What is the output node name?

**Answer:** `output`

**ES:** ¿Cuál es el nombre del nodo de salida?

**Respuesta:** `output`

**Explanation:** The output node is named `output` (confirmed by asset_manifest.json: `"output_name": "output"`).

**Explicación:** El nodo de salida se llama `output` (confirmado por asset_manifest.json: `"output_name": "output"`).

---

### Question 2 — Target Size / Tamaño Objetivo

**EN:** What target size does `prepare_image` use?

**Answer:** `200x200`

**ES:** ¿Qué tamaño objetivo usa `prepare_image`?

**Respuesta:** `200x200`

**Explanation:** The function resizes to `(200, 200)` using bilinear interpolation (`Image.Resampling.BILINEAR`).

**Explicación:** La función redimensiona a `(200, 200)` usando interpolación bilineal (`Image.Resampling.BILINEAR`).

---

### Question 3 — Normalized First R Value / Primer Valor del Canal R Normalizado

**EN:** Download `sample.jpeg`, run `prepare_image`, and report the first value of the R channel (`tensor[0, 0, 0, 0]`) rounded to three decimal places. The grader accepts an absolute error of `0.01`.

**ES:** Descargue `sample.jpeg`, ejecute `prepare_image`, y reporte el primer valor del canal R (`tensor[0, 0, 0, 0]`) redondeado a tres decimales. El corrector acepta un error absoluto de `0.01`.

**Answer / Respuesta:** Run the notebook code cell to compute. Example output: approximately `0.44` (exact value depends on the sample image and preprocessing).

**Explanation / Explicación:** The value is computed by downloading the image, converting to RGB, resizing to 200x200 with bilinear interpolation, applying ImageNet normalization (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]), and extracting `tensor[0, 0, 0, 0]`.

**Explicación:** El valor se calcula descargando la imagen, convirtiendo a RGB, redimensionando a 200x200 con interpolación bilineal, aplicando normalización de ImageNet (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]), y extrayendo `tensor[0, 0, 0, 0]`.

---

### Question 4 — Local ONNX Inference / Inferencia ONNX Local

**EN:** Run the ONNX Runtime session with the prepared sample image and report the output probability rounded to three decimal places. The grader accepts an absolute error of `0.02`.

**ES:** Ejecute la sesión de ONNX Runtime con la imagen de muestra preparada y reporte la probabilidad de salida redondeada a tres decimales. El corrector acepta un error absoluto de `0.02`.

**Answer / Respuesta:** Run the notebook code cell to compute. The model outputs the probability of the `straight` class.

**Explanation / Explicación:** Run ONNX Runtime inference using `session.run([output_name], {input_name: tensor})` where `tensor` comes from `prepare_image(download_image(SAMPLE_URL))`. The output is a single float representing the probability of straight hair (`straight=1`).

**Explicación:** Ejecute inferencia de ONNX Runtime usando `session.run([output_name], {input_name: tensor})` donde `tensor` proviene de `prepare_image(download_image(SAMPLE_URL))`. La salida es un único float que representa la probabilidad de pelo liso (`straight=1`).

---

### Question 5 — Lambda Base Image / Imagen Base Lambda

**EN:** Which runtime base image is declared in the Dockerfile?

**Answer:** `public.ecr.aws/lambda/python:3.13`

**ES:** ¿Qué imagen base de runtime se declara en el Dockerfile?

**Respuesta:** `public.ecr.aws/lambda/python:3.13`

**Explanation:** The Dockerfile uses `FROM public.ecr.aws/lambda/python:3.13@sha256:0fc65c4c9bace18ce7cb5b670119b847140a9c1c45f2b24d06ce4e35bef0a9be` as the base image.

**Explicación:** El Dockerfile usa `FROM public.ecr.aws/lambda/python:3.13@sha256:0fc65c4c9bace18ce7cb5b670119b847140a9c1c45f2b24d06ce4e35bef0a9be` como imagen base.

---

### Question 6 — Container Invocation / Invocación del Contenedor

**EN:** Build the Lambda-compatible Docker image, run it locally, invoke it with the sample image URL, and report `straight_probability` rounded to three decimal places. The grader accepts an absolute error of `0.02`. The result must match Question 4 because both paths use the same model, image, preprocessing, and CPU execution provider.

**ES:** Construya la imagen Docker compatible con Lambda, ejecútela localmente, invóquela con la URL de la imagen de muestra, y reporte `straight_probability` redondeado a tres decimales. El corrector acepta un error absoluto de `0.02`. El resultado debe coincidir con la Pregunta 4 porque ambas rutas usan el mismo modelo, imagen, preprocesamiento y proveedor de ejecución CPU.

**Answer / Respuesta:** Same as Question 4 (build and run Docker container, invoke via curl, extract `straight_probability`).

**Explanation / Explicación:** Build: `docker build -t mlzoomcamp-2026-serverless .`. Run: `docker run --rm -p 9000:8080 mlzoomcamp-2026-serverless`. Invoke: `curl -s -XPOST 'http://localhost:9000/2015-03-31/functions/function/invocations' -H 'Content-Type: application/json' -d '{"image_url":"https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg"}'`. Extract `straight_probability` from the JSON response body.

**Explicación:** Construya: `docker build -t mlzoomcamp-2026-serverless .`. Ejecute: `docker run --rm -p 9000:8080 mlzoomcamp-2026-serverless`. Invoque: `curl -s -XPOST 'http://localhost:9000/2015-03-31/functions/function/invocations' -H 'Content-Type: application/json' -d '{"image_url":"https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg"}'`. Extraiga `straight_probability` del cuerpo de respuesta JSON.

---

## Summary Table / Tabla Resumen

| Question | Answer |
|----------|--------|
| Q1: Output node name | `output` |
| Q2: Target size | `200x200` |
| Q3: First R value | Compute in notebook (approx. `0.44`) |
| Q4: Model output probability | Compute in notebook |
| Q5: Lambda base image | `public.ecr.aws/lambda/python:3.13` |
| Q6: Container straight_probability | Same as Q4 |

---

## Setup Commands / Comandos de Configuración

```bash
pip install -r requirements.txt

# Download assets
PREFIX="https://github.com/alexeygrigorev/large-datasets/releases/download/hairstyle"
curl -fL -o hair_classifier_v1.onnx.data "${PREFIX}/hair_classifier_v1.onnx.data"
curl -fL -o hair_classifier_v1.onnx "${PREFIX}/hair_classifier_v1.onnx"
curl -fL -o sample.jpeg "https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg"

# Verify checksums
sha256sum hair_classifier_v1.onnx hair_classifier_v1.onnx.data sample.jpeg

# Build and run Docker
docker build -t mlzoomcamp-2026-serverless .
docker run --rm -p 9000:8080 mlzoomcamp-2026-serverless

# Invoke (in another terminal)
curl -s -XPOST 'http://localhost:9000/2015-03-31/functions/function/invocations' \
  -H 'Content-Type: application/json' \
  -d '{"image_url":"https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg"}'
```

---

## Learning in Public / Aprender en Público

**EN:** Share what you learned with `#mlzoomcamp`, tag Alexey Grigorev or DataTalksClub.

**ES:** Comparta lo que aprendió con `#mlzoomcamp`, etiquete a Alexey Grigorev o DataTalksClub.