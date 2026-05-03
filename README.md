# Optimizador Adam — Pruebas de Optimización Numérica

Implementación del algoritmo **Adam (Adaptive Moment Estimation)** para optimización numérica.
Resuelve 6 problemas clásicos de ML/matemáticas y genera visualizaciones de convergencia, trayectorias y fronteras de decisión.

## Archivo

| Archivo | Descripción |
|---|---|
| `adam.py` | Implementación de Adam + 6 pruebas integradas + visualización automática |
| `adam_results.png` | Figura generada con todos los resultados (se crea al ejecutar) |

## Requisitos

- Python 3.10+
- `numpy`
- `matplotlib`

Instalación de dependencias:
```bash
pip install numpy matplotlib
```

## Ejecución

```bash
# Ejecutar todas las pruebas y generar la figura de resultados
python adam.py
```

La figura `adam_results.png` se guarda automáticamente en el mismo directorio.

## Parámetros del Optimizador

| Parámetro | Valor por defecto | Descripción |
|---|---|---|
| `learning_rate` | 0.001 | Tasa de aprendizaje (α) |
| `beta1` | 0.9 | Decaimiento del 1er momento |
| `beta2` | 0.999 | Decaimiento del 2do momento |
| `epsilon` | 1e-8 | Estabilidad numérica |

## Pruebas incluidas

| # | Función | α (lr) | Iteraciones | Punto inicial |
|---|---|---|---|---|
| 1 | Cuadrática `f(x,y) = x² + y²` | 0.1 | 500 | (-3, 4) |
| 2 | Rosenbrock `(1-x)² + 100(y-x²)²` | 0.001 | 10 000 | (-1.5, 2.5) |
| 3 | Beale (mínimo en (3, 0.5)) | 0.005 | 5 000 | (0.5, 0.5) |
| 4 | Regresión Lineal (MSE, mini-batch) | 0.01 | 200 épocas | w = 0 |
| 5 | Clasificación Logística (BCE) | 0.05 | 300 | w = 0 |
| 6 | Comparación de Learning Rates | Var. | 3 000 | (-1.5, 2.5) |

## Operadores / Mecanismo Adam

- **1er momento (m):** Media móvil exponencial de los gradientes (momentum).
- **2do momento (v):** Media móvil exponencial del cuadrado de los gradientes (RMSProp).
- **Corrección de sesgo:** `m̂ = m / (1 - β₁ᵗ)` y `v̂ = v / (1 - β₂ᵗ)`.
- **Actualización:** `θ ← θ − α · m̂ / (√v̂ + ε)`.

## Salida esperada

```
========================================================
   PRUEBAS DEL OPTIMIZADOR ADAM
========================================================

=======================================================
PRUEBA 1: Cuadrática  f(x,y) = x² + y²
=======================================================
  Inicio: [-3.  4.]  →  Final: [-1.03e-07  1.43e-07]
  Pérdida final: 2.09e-14
  Convergió en: 291 iter. (umbral 1e-4)
...
  Figura guardada → .../adam_results.png

========================================================
   Todas las pruebas completadas exitosamente  OK
========================================================
```

## Uso como librería

```python
import numpy as np
from adam import AdamOptimizer

optimizer = AdamOptimizer(learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8)

params = np.array([5.0, -3.0])
for step in range(1000):
    grads = 2 * params          # gradiente de f(x) = x²
    params = optimizer.update(params, grads)

print("Solución:", params)      # ≈ [0, 0]
```

## Referencia

> Kingma, D. P., & Ba, J. (2014). *Adam: A Method for Stochastic Optimization*. arXiv:1412.6980.
