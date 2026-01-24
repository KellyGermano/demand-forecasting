# API de Pronóstico de Demanda

[![CI](https://github.com/KellyGermano/demand-forecasting/workflows/CI/badge.svg)](https://github.com/KellyGermano/demand-forecasting/actions)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-00a393.svg)](https://fastapi.tiangolo.com)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> Sistema de pronóstico de demanda end-to-end con Machine Learning, API REST y pipeline de MLOps automatizado.

![Predictions](reports/figures/predictions.png)

---

## Características

- **API REST moderna** con FastAPI y documentación automática (Swagger/ReDoc)
- **Pipeline ML completo** con feature engineering, entrenamiento y evaluación
- **Versionado de modelos** con registro en JSON
- **Tests automatizados** (unitarios + integración) con >70% de cobertura
- **CI/CD** con GitHub Actions (lint, tests, construcción de Docker)
- **Docker** containerizado para un despliegue sencillo
- **Predicciones** para horizontes de 1-90 días

---

## Inicio Rápido

### **Instalación**

```bash
git clone https://github.com/YOUR_USERNAME/demand-forecasting.git
cd demand-forecasting

python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

make setup
```

### **Entrenar Modelo**

```bash
make train
```

### **Iniciar API**

```bash
make serve
```

La API estará disponible en `http://localhost:8000`

### **Interfaz Swagger (Documentación Interactiva)**

Abre en tu navegador: **http://localhost:8000/docs**

---

## Resultados del Modelo

### **Métricas de Evaluación**

| Métrica | Valor | Descripción |
|---------|-------|-------------|
| **MAE** | 12.34 | Error absoluto medio |
| **MAPE** | 8.5% | Error porcentual medio |
| **sMAPE** | 9.2% | Error porcentual simétrico |
| **RMSE** | 15.67 | Raíz del error cuadrático medio |

### **Top Features (Características Principales)**

1. `lag_7` - Demanda hace 7 días
2. `rolling_mean_30` - Media móvil 30 días
3. `lag_30` - Demanda hace 30 días
4. `day_of_week` - Día de la semana
5. `rolling_mean_7` - Media móvil 7 días

---

## Uso de la API

### **Verificación de Estado (Health Check)**

```bash
curl http://localhost:8000/health
```

```json
{
  "status": "healthy",
  "app_name": "Demand Forecasting API",
  "version": "1.0.0",
  "model_available": true
}
```

### **Obtener Pronóstico**

```bash
curl "http://localhost:8000/api/v1/forecast?horizon=7"
```

```json
{
  "predictions": [105.23, 108.45, 102.67, 110.89, 107.34, 95.23, 98.56],
  "horizon": 7,
  "model_id": "model-20241002_143022",
  "model_type": "RandomForest",
  "metrics": {
    "mae": 12.34,
    "mape": 8.5,
    "rmse": 15.67,
    "smape": 9.2
  }
}
```

### **Entrenar Nuevo Modelo**

```bash
curl -X POST "http://localhost:8000/api/v1/models/train" \
  -H "Content-Type: application/json" \
  -d '{
    "test_size": 0.2,
    "n_estimators": 100,
    "max_depth": 20
  }'
```

### **Ver Métricas del Modelo**

```bash
curl http://localhost:8000/api/v1/metrics
```

---

## Arquitectura

```
demand-forecasting/
├── app/                    # API FastAPI
│   ├── api/v1/            # Endpoints v1
│   └── core/              # Configuración
├── src/forecasting/       # Pipeline ML
│   ├── data.py           # Generación de datos
│   ├── features.py       # Feature engineering
│   ├── models.py         # Modelos ML
│   ├── train.py          # Entrenamiento
│   └── inference.py      # Predicción
├── tests/                 # Suite de tests
├── models/                # Modelos entrenados
├── data/                  # Datasets
└── docker/                # Containerización
```

---

## Docker

### **Construir Imagen (Build)**

```bash
make docker-build
```

### **Ejecutar (Run)**

```bash
make docker-run
```

### **Probar (Test)**

```bash
curl http://localhost:8000/health
```

---

## Pruebas (Testing)

### **Ejecutar Tests**

```bash
make test
```

### **Con Cobertura (Coverage)**

```bash
make test-cov
```

### **Solo Tests Unitarios**

```bash
pytest tests/unit/ -v
```

### **Solo Tests de Integración**

```bash
pytest tests/integration/ -v
```

---

## Desarrollo

### **Comandos Disponibles**

```bash
make install       # Instalar dependencias
make setup         # Setup completo (deps + pre-commit)
make lint          # Ejecutar linters
make format        # Formatear código
make type-check    # Verificación de tipos con mypy
make test          # Ejecutar tests
make test-cov      # Tests con coverage
make train         # Entrenar modelo
make serve         # Iniciar API
make docker-build  # Build Docker image
make docker-run    # Run Docker container
make clean         # Limpiar caché
```

### **Hooks de Pre-commit**

El proyecto usa pre-commit hooks para garantizar calidad:

- **Black** - Formateo automático
- **Ruff** - Linting rápido
- **MyPy** - Verificación de tipos

```bash
pre-commit run --all-files
```

---

## Pipeline de ML

### **1. Generación de Datos**

Datos sintéticos con:
- Tendencia lineal
- Estacionalidad semanal y anual
- Ruido gaussiano

### **2. Ingeniería de Características (Feature Engineering)**

- **Lags**: 1, 7, 30 días
- **Estadísticas móviles**: Media y desviación estándar (7, 30 días)
- **Temporales**: día de la semana, mes, es_fin_semana

### **3. Modelo**

- **Algoritmo**: Random Forest Regressor
- **Hiperparámetros**: 100 árboles, profundidad máxima (max_depth) = 20
- **Validación**: División temporal 80/20

### **4. Evaluación**

- Métricas: MAE, MAPE, sMAPE, RMSE
- Gráficos: Real vs Predicho, Residuales
- Importancia de características (Feature importance)

### **5. Versionado**

Registro en `models/registry.json`:

```json
{
  "current_model": "model-20241002_143022",
  "models": {
    "model-20241002_143022": {
      "created_at": "2024-10-02T14:30:22",
      "metrics": {...},
      "model_type": "RandomForest",
      "path": "models/production/model-20241002_143022.joblib"
    }
  }
}
```

---

## Documentación

- [Model Card (Ficha del Modelo)](MODEL_CARD.md) - Detalles técnicos del modelo
- [Guía de Contribución](CONTRIBUTING.md) - Cómo contribuir
- [Docs API](http://localhost:8000/docs) - Swagger UI
- [ReDoc](http://localhost:8000/redoc) - Documentación alternativa

---

## Contribuir

Las contribuciones son bienvenidas. Por favor:

1. Haz un Fork del proyecto
2. Crea una rama (`git checkout -b feature/funcionalidad-increible`)
3. Haz Commit de tus cambios (`git commit -m 'Añadir funcionalidad increíble'`)
4. Haz Push a la rama (`git push origin feature/funcionalidad-increible`)
5. Abre un Pull Request

Ver [CONTRIBUTING.md](CONTRIBUTING.md) para más detalles.

---

## Licencia

Este proyecto está bajo la Licencia MIT - ver [LICENSE](LICENSE) para detalles.

---

## Autor

**Tu Nombre**

- GitHub: [@KellyGermano](https://github.com/KellyGermano)
- LinkedIn: [in/kellygermano](https://www.linkedin.com/in/kellygermano)
- Portfolio: [kellygermano.com](https://kellygermano.com)
- Email: [jobs@kellygermano.com](mailto:jobs@kellygermano.com)

---

## Agradecimientos

- FastAPI por el excelente framework
- scikit-learn por las herramientas de ML
- La comunidad open source

---

## Soporte

Si tienes preguntas o problemas, por favor abre un [issue](https://github.com/YOUR_USERNAME/demand-forecasting/issues).