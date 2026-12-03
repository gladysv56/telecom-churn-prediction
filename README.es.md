# Predicción de Fuga de Clientes (Churn) en Telecomunicaciones

[🇬🇧 Read in English](README.md)

Proyecto de machine learning (bootcamp de Data Science de TripleTen) para **Interconnect**, un operador de telecomunicaciones que quiere identificar a los clientes con probabilidad de cancelar para que marketing les ofrezca promociones antes de que se vayan.

**Resultado:** LightGBM con pesos de clase alcanza un **AUC-ROC de 0.866** y un **Recall de 0.813** en un conjunto de prueba reservado. Si se contacta solo a los clientes que el modelo marca (40% de la base), se alcanza al 81% de quienes realmente se van.

## Objetivo

Predecir si un cliente se dará de baja (sí/no). Métrica principal: **AUC-ROC**; métrica adicional: **Recall** (dejar ir a un cliente cuesta más que ofrecer una promoción a uno que se habría quedado).

## Datos

Cuatro tablas unidas por `customerID` (7,043 clientes, 26.5% de fuga), incluidas en `data/`:

- `contract.csv`: tipo de contrato, facturación, método de pago, cargos y fechas de inicio y fin.
- `personal.csv`: datos demográficos.
- `internet.csv`: servicios de internet (fibra/DSL, seguridad, respaldo, streaming, etc.).
- `phone.csv`: servicio telefónico (líneas múltiples).

Los datos provienen del proyecto del bootcamp de TripleTen.

## Enfoque

1. **Unión** de las tablas partiendo de `contract` (left join). Los nulos que genera la unión significan *el cliente no tiene ese servicio*, así que se rellenan con `"No"` y no se tratan como datos perdidos.
2. **Objetivo:** no existe una columna de churn. Se deriva de `EndDate`: una fecha significa que el cliente se fue (1); `"No"` significa que sigue activo (0).
3. **Antigüedad:** días desde `BeginDate` hasta la fecha de corte (2020-02-01, la última fecha de los datos), con la misma regla para todos los clientes. `EndDate` nunca se usa para construir características, porque contiene la respuesta.
4. **Control de fuga de información:** se excluye `TotalCharges`, porque acumula cobros hasta la baja y no estaría disponible al momento de predecir.
5. **Preprocesamiento:** One-Hot Encoding de variables categóricas; escalado dentro del pipeline para los modelos lineales.
6. **División:** 80/20 estratificada; el conjunto de prueba se usa una sola vez, al final.
7. **Modelos:** Regresión Logística, Random Forest y LightGBM, primero sin balanceo, luego con pesos de clase y luego optimizados con `GridSearchCV` y validación cruzada estratificada de 5 folds.

## Resultados

Resultados con validación cruzada sobre el conjunto de entrenamiento:

| Etapa | Modelo | AUC-ROC | Recall |
|---|---|---|---|
| Baseline | Regresión Logística | 0.831 | 0.518 |
| Baseline | Random Forest | 0.829 | 0.493 |
| Pesos de clase | Regresión Logística | 0.830 | 0.793 |
| Pesos de clase | Random Forest | 0.845 | 0.765 |
| Optimizado + pesos | Regresión Logística | 0.831 | 0.792 |
| Optimizado + pesos | Random Forest | 0.846 | 0.766 |
| Optimizado + pesos | **LightGBM** | **0.855** | **0.827** |

Modelos optimizados en el conjunto de prueba reservado (umbral de decisión 0.5). Cada modelo se evalúa una sola vez; LightGBM se eligió antes con validación cruzada:

| Modelo | AUC-ROC | Recall | Precisión |
|---|---|---|---|
| Regresión Logística | 0.848 | 0.794 | 0.508 |
| Random Forest | 0.859 | 0.773 | 0.560 |
| **LightGBM (seleccionado)** | **0.866** | **0.813** | **0.534** |

**Qué significa para el negocio:** de 1,409 clientes de prueba, el modelo marca a 569 (40%) y detecta a 304 de los 374 que realmente se van (81%). Entre los clientes marcados, la tasa real de fuga es de 53%, el doble que el 26.5% de toda la base. El costo es que unos 47 de cada 100 clientes marcados se habrían quedado de todos modos. El umbral se puede ajustar según el costo de una promoción frente al de perder a un cliente.

Variables más influyentes: tipo de contrato (cerca de 43% sumando los de uno y dos años), antigüedad (26%), internet de fibra óptica y pago con cheque electrónico. La importancia indica qué usa el modelo, no qué causa la baja.

## Limitaciones

- Evaluado en una sola partición de prueba del 20%.
- La antigüedad se mide hasta una fecha de corte fija, igual para todos los clientes.
- El umbral de decisión de 0.5 no se optimizó.

## Tecnologías

Python, pandas, NumPy, scikit-learn, LightGBM, seaborn, matplotlib. Jupyter Notebook.

## Contenido del repositorio

- `churn_prediction_interconnect.ipynb`: análisis completo, modelos e informe para negocio.
- `data/`: los cuatro archivos CSV.
- `requirements.txt`: dependencias (`pip install -r requirements.txt`). El notebook se ejecuta en cerca de un minuto desde la raíz del repositorio.

## Autora

Gladys Vanesa M. G. — [LinkedIn](https://www.linkedin.com/in/gladysvanesamg) · [GitHub](https://github.com/gladysv56)
