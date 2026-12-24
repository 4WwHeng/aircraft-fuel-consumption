# Aircraft Fuel Consumption Prediction and Cruise Optimisation

## Project Overview

This project investigates whether aircraft fuel consumption can be predicted using Physics-Informed Gaussian Processes (GPs), and whether the resulting models can support more fuel-efficient cruise decisions.

The project uses OpenAP as the aircraft performance model and real flight data from the EUROCONTROL PRC Fuel Burn Estimation Dataset.

## Part I – Fuel Consumption Prediction

Part I develops and evaluates Gaussian Process models for aircraft fuel consumption.

The experiments compare:
- OpenAP physics baseline
- Data-only Gaussian Process
- Physics-informed Gaussian Process
- Constant and quantisation-aware noise models

The selected model is a physics-informed GP with quantisation-aware noise.

## Part II – Cruise Optimisation

Part II investigates...

## Repository Structure

- `notebooks/`: Jupyter notebooks
- `results/`: Experiment results and summaries
- `README.md`: Project documentation
- `requirements.txt`: Python dependencies

## Tools

- Python
- Jupyter Notebook
- OpenAP
- GPyTorch
- PyTorch
- NumPy
- Pandas
- Matplotlib

## Reproducibility

The notebooks require the relevant Python dependencies and access to the flight dataset. Raw data are not included in this repository.