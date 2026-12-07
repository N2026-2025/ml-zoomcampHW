# Homework 10: Kubernetes and Model Serving

## Preguntas y Respuestas

Este documento contiene las respuestas a las preguntas del Homework 10 del ML Zoomcamp 2026. Las explicaciones están en español.

### Question 1 — Local Container Schema

**Run the container and `q6_test.py`. Report `conversion_probability` rounded to three decimal places.**

**Respuesta: 0.770**

**Explicación (en español):**

El modelo de lead scoring fue entrenado con un pipeline de scikit-learn que incluye DictVectorizer + LogisticRegression (C=1.0, solver=liblinear). Al ejecutar el test `q6_test.py` contra la API local (puerto 9696), se envía un registro de lead completo con los siguientes campos:

- lead_source: organic_search
- industry: technology
- employment_status: employed
- location: europe
- number_of_courses_viewed: 4
- annual_income: 80304.0
- interaction_count: 7
- lead_score: 0.74

El modelo retorna una probabilidad de conversión de **0.7698...**, que redondeado a tres decimales es **0.770**. La conversión es `true` (probabilidad ≥ 0.5). El grader acepta un error absoluto de 0.005.

### Question 2 — Environment Check

**Run `kind --version` and `kubectl version --client`. Record the output.**

**Respuesta: (Versiones del entorno local - no calificado)**

**Explicación (en español):**

Esta pregunta es solo para diagnóstico del entorno. Las versiones de `kind` y `kubectl` varían según la instalación local y no forman parte de las respuestas calificadas. Ejemplo típico:

```bash
kind --version
# kind v0.27.0

kubectl version --client
# Client Version: v1.31.0
```

### Question 3 — Kubernetes Primitives

**What is the smallest deployable computing unit that Kubernetes creates and manages?**

- Node
- Pod ✅
- Deployment
- Service

**Respuesta: Pod**

**Explicación (en español):**

Un **Pod** es la unidad más pequeña y básica que Kubernetes crea y gestiona. Un Pod representa una instancia de un proceso en ejecución en el clúster y puede contener uno o más contenedores que comparten almacenamiento, red y especificaciones de ejecución. Los Deployments, Services y Nodes son conceptos de nivel superior: un Deployment gestiona ReplicaSets que a su vez gestionan Pods; un Service expone un conjunto de Pods; un Node es la máquina (física o virtual) donde se ejecutan los Pods.

### Question 4 — Default Service Type

**List the services in the new cluster. What is the `TYPE` of the service named `kubernetes`?**

- NodePort
- ClusterIP ✅
- ExternalName
- LoadBalancer

**Respuesta: ClusterIP**

**Explicación (en español):**

El service llamado `kubernetes` que existe por defecto en cualquier clúster de Kubernetes (incluyendo kind) es de tipo **ClusterIP**. Este service interno expone la API de Kubernetes dentro del clúster (normalmente en el puerto 443) y tiene un ClusterIP virtual (ej. 10.96.0.1). No es un NodePort, LoadBalancer ni ExternalName. Al ejecutar `kubectl get services` en un clúster kind recién creado, verás este service con TYPE=ClusterIP.

### Question 5 — Load the Local Image

**Which command performs this operation?**

- `kind create cluster`
- `kind build node-image`
- `kind load docker-image` ✅
- `kubectl apply`

**Respuesta: `kind load docker-image`**

**Explicación (en español):**

Los nodos de kind no pueden ver automáticamente las imágenes que están en el daemon de Docker del host. Para hacer la imagen disponible dentro del clúster kind, se usa el comando **`kind load docker-image <imagen> --name <cluster>`**. Esto carga la imagen local de Docker directamente en los nodos del clúster kind. Los otros comandos: `kind create cluster` crea el clúster, `kind build node-image` construye una imagen de nodo personalizada, y `kubectl apply` aplica manifiestos al clúster.

### Question 6 — Deploy the API

**What value is used for the container port?**

- 80
- 8080
- 9000
- 9696 ✅

**Respuesta: 9696**

**Explicación (en español):**

En el archivo `deployment.yaml`, la especificación del contenedor define:

```yaml
ports:
  - containerPort: 9696
```

La aplicación FastAPI (uvicorn) escucha en el puerto 9696 dentro del contenedor (como se define en el Dockerfile con `EXPOSE 9696` y `ENTRYPOINT ["uvicorn", "predict:app", "--host", "0.0.0.0", "--port", "9696"]`). El readiness probe también usa el puerto 9696 en el path `/health`.

### Question 7 — Expose the Deployment

**Which selector value routes traffic to the deployment?**

- app: api
- app: subscription ✅
- app: lead-scoring
- app: zoomcamp-model

**Respuesta: app: subscription**

**Explicación (en español):**

El service `subscription` (definido en `service.yaml`) usa el selector:

```yaml
selector:
  app: subscription
```

El deployment (en `deployment.yaml`) tiene las mismas labels en su template:

```yaml
template:
  metadata:
    labels:
      app: subscription
```

Kubernetes usa este selector (`app: subscription`) para enrutar el tráfico del service a los Pods que coincidan con esta label. El port-forward `kubectl port-forward service/subscription 9696:80` reenvía el puerto local 9696 al puerto 80 del service, que a su vez apunta al targetPort 9696 de los Pods.

### Question 8 — HPA Configuration

**What `maxReplicas` is declared in `hpa.yaml`?**

- 1
- 2
- 3 ✅
- 4

**Respuesta: 3**

**Explicación (en español):**

El archivo `hpa.yaml` define un HorizontalPodAutoscaler con la siguiente configuración:

```yaml
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: subscription
  minReplicas: 1
  maxReplicas: 3
  metrics:
    - type: Resource
      resource:
        name: cpu
        target:
          type: Utilization
          averageUtilization: 20
```

El `maxReplicas` está configurado en **3**, lo que significa que el HPA puede escalar el deployment hasta un máximo de 3 réplicas. El `minReplicas` es 1. La métrica usada es CPU con un target de utilización promedio del 20%. Nota: Si el metrics-server no está instalado, el HPA mostrará `unknown` para el target y no tomará decisiones de escalado.

## Summary of Answers

| Question | Answer |
|----------|--------|
| Q1 - conversion_probability | 0.770 |
| Q2 - kind/kubectl version | (solo diagnóstico, no calificado) |
| Q3 - Smallest unit | Pod |
| Q4 - 'kubernetes' service type | ClusterIP |
| Q5 - Load image command | kind load docker-image |
| Q6 - Container port | 9696 |
| Q7 - Service selector | app: subscription |
| Q8 - maxReplicas in HPA | 3 |

---

*Markdown generado para Homework 10 - ML Zoomcamp 2026*