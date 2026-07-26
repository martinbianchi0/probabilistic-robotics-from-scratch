#!/usr/bin/env python3

import math
import os

import matplotlib.pyplot as plt
import numpy as np


def logit(p):
    """
    Convierte una probabilidad a log-odds.

    Parámetros:
      - p: Probabilidad entre 0 y 1.

    Returns:
      - Valor en log-odds.
    """
    return math.log(p / (1.0 - p))


def logistic(l):
    """
    Convierte log-odds a probabilidad.

    Parámetros:
      - l: Valor en log-odds.

    Returns:
      - Probabilidad entre 0 y 1.
    """
    return 1.0 / (1.0 + math.exp(-l))


def inverse_sensor_model(cell, measurement):
    """
    Modelo inverso del sensor para una celda.

    Según la consigna:
      - antes de la medición: p(ocupada) = 0.3
      - hasta 20 cm después de la medición: p(ocupada) = 0.6
      - más de 20 cm después: no se actualiza

    Parámetros:
      - cell: Posición de la celda en cm.
      - measurement: Medición del sensor en cm.

    Returns:
      - Probabilidad de ocupación o None si no se actualiza.
    """
    if cell < measurement:
        return 0.3

    if measurement <= cell <= measurement + 20:
        return 0.6

    return None


def update_map(cells, log_odds, measurement, prior_log_odds):
    """
    Actualiza el mapa de ocupación con una medición.

    Parámetros:
      - cells: Coordenadas de las celdas.
      - log_odds: Mapa actual en log-odds.
      - measurement: Medición actual del sensor.
      - prior_log_odds: Log-odds del prior.

    Returns:
      - Nuevo mapa actualizado en log-odds.
    """
    updated_log_odds = log_odds.copy()

    for i, cell in enumerate(cells):
        p_occ = inverse_sensor_model(cell, measurement)

        if p_occ is None:
            continue

        updated_log_odds[i] += logit(p_occ) - prior_log_odds

    return updated_log_odds


def save_final_plot(cells, probabilities, output_dir):
    """
    Guarda el gráfico final del mapa 1D.
    """
    plt.figure(figsize=(8, 5))
    plt.plot(cells, probabilities, marker="o")
    plt.xlabel("Celda / distancia [cm]")
    plt.ylabel("Probabilidad de ocupación")
    plt.title("Mapa de ocupación 1D final")
    plt.grid(True)
    plt.ylim(0, 1)
    plt.savefig(os.path.join(output_dir, "01_mapeo_1d.jpg"), dpi=200)
    plt.close()


def save_evolution_plot(cells, probability_history, measurements, output_dir):
    """
    Guarda un gráfico con la evolución del mapa después de cada medición.
    """
    fig, axes = plt.subplots(2, 5, figsize=(16, 7))
    axes = axes.flatten()

    for i, ax in enumerate(axes):
        ax.plot(cells, probability_history[i], marker="o", linewidth=1.5)
        ax.axvline(measurements[i], linestyle="--", linewidth=1)
        ax.set_title(f"Paso {i + 1} | Medición {measurements[i]} cm")
        ax.set_ylim(0, 1)
        ax.set_xlabel("Celda [cm]")
        ax.set_ylabel("P(ocupada)")
        ax.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "01_mapeo_1d_evolucion.jpg"), dpi=200)
    plt.close()


def main():
    # Celdas de 0 a 200 cm con resolución de 10 cm.
    cells = np.arange(0, 201, 10)

    # Mediciones dadas por la consigna, en cm.
    measurements = [101, 82, 91, 112, 99, 151, 96, 85, 99, 105]

    # Prior inicial: cada celda arranca con probabilidad 0.5.
    prior = 0.5
    prior_log_odds = logit(prior)
    log_odds = np.full(len(cells), prior_log_odds)

    probability_history = []

    for measurement in measurements:
        log_odds = update_map(cells, log_odds, measurement, prior_log_odds)
        probabilities = np.array([logistic(l) for l in log_odds])
        probability_history.append(probabilities)

    final_probabilities = probability_history[-1]

    output_dir = "src/paquetes/tp5/resultados"
    os.makedirs(output_dir, exist_ok=True)

    save_final_plot(cells, final_probabilities, output_dir)
    save_evolution_plot(cells, probability_history, measurements, output_dir)

    print("Gráficos guardados en:")
    print(os.path.join(output_dir, "01_mapeo_1d.jpg"))
    print(os.path.join(output_dir, "01_mapeo_1d_evolucion.jpg"))


if __name__ == "__main__":
    main()