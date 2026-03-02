# TFG: Diseño y Dimensionamiento de Satélite de Observación (Jordania)

Este repositorio contiene los scripts de cálculo desarrollados en Python (entorno Spyder) para el diseño preliminar de la carga útil y la plataforma del satélite.

## Contenido del Repositorio

### 1. Dimensionamiento Óptico (Criterios Dmin)
* **`Dmin_MTF_bandas.py`**: Calcula el diámetro mínimo del telescopio basándose en el criterio de la MTF (Modulation Transfer Function) para las 5 bandas de trabajo, identificando cuál es la más restrictiva.
* **`Dmin_SNR_bandas.py`**: Determina el diámetro mínimo necesario para cumplir con los requisitos de la relación señal-ruido (SNR) en cada banda para un detector y telescopio de referencia.
* **`Dmin_SNR&MTF.py`**: Unifica ambos criterios para obtener el diámetro mínimo global que verifica simultáneamente las restricciones de resolución y calidad de señal.
    * *Extra*: Estos scripts incluyen una función final para que el usuario introduzca una altura personalizada y obtenga el diámetro mínimo resultante.

### 2. Estimación de Masas
* **`Masas.py`**: Calcula la masa de la estructura y de los diferentes subsistemas del satélite a partir del diámetro de la apertura óptica.
    * *Extra*: Incluye un módulo que, una vez fijada la altura y los diámetros mínimos totales, dimensiona la estructura completa del satélite.

### 3. Análisis de Órbita
* **`Orbita.py`**: Implementa las ecuaciones orbitales para determinar la inclinación y parámetros óptimos. 
    * El script busca la altura óptima aproximándose al valor donde la masa total del sistema se minimiza, garantizando la viabilidad de la misión.

## Requisitos
Desarrollado en **Python 3.x** utilizando la distribución **Anaconda (Spyder)**. Requiere las librerías:
* `numpy`
* `matplotlib`

## Licencia
Este proyecto está bajo la Licencia MIT.
