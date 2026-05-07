<div align="center">
  <img src="doc/logo.png" alt="Logo" width="80" height="80">
  <h1>Industrial Anomaly Detection</h1>
  <p>Unsupervised surface defect detection using PatchCore, served as a REST API and deployed on GCP Cloud Run.</p>

  <a href="https://your-cloudrun-url"><img src="https://img.shields.io/badge/API-live-00C853?style=for-the-badge&logo=googlecloud&logoColor=white" /></a>
  <a href="https://huggingface.co/spaces/ThomasPRZilliox/industrial-anomaly-detection"><img src="https://img.shields.io/badge/demo-HuggingFace-FF9A00?style=for-the-badge&logo=huggingface&logoColor=white" /></a>
  <img src="https://img.shields.io/badge/python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/pytorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/docker-ready-2496ED?style=for-the-badge&logo=docker&logoColor=white" />
  <img src="https://img.shields.io/badge/mlflow-tracking-0194E2?style=for-the-badge&logo=mlflow&logoColor=white" />
</div>

---

This project detects surface defects on industrial materials (leather, wood, tile) without requiring any labeled defect examples. The model is trained exclusively on defect-free images and flags anomalies at inference time by measuring how much a new image deviates from the learned "normal" distribution.

![Architecture](doc/architecture.png)

## Table of Contents

- [Industrial Anomaly Detection](#industrial-anomaly-detection)
  - [Table of Contents](#table-of-contents)
- [The Decisions Behind the Design](#the-decisions-behind-the-design)
  - [Why Anomaly Detection over Classification?](#why-anomaly-detection-over-classification)
  - [Why PatchCore?](#why-patchcore)
  - [Why GCP Cloud Run?](#why-gcp-cloud-run)
  - [Why MLflow?](#why-mlflow)
- [Results](#results)
- [Acknowledgements](#acknowledgements)
- [Built With](#built-with)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Local Setup](#local-setup)
  - [Run the API](#run-the-api)
- [API Reference](#api-reference)
- [Project Structure](#project-structure)
- [License](#license)

---

# The Decisions Behind the Design

## Why Anomaly Detection over Classification?

In real industrial settings, defects are rare events. A factory cannot label thousands of defective parts to train a classifier: defective samples are hard to collect and often unpredictable in appearance. Training only on *good* samples and detecting deviations is a much more realistic and scalable approach. It also means a new production line can be onboarded quickly, without waiting to accumulate defect data.

## Why PatchCore?

PatchCore works by extracting patch-level feature embeddings from a pretrained ResNet backbone and building a **memory bank** of normal patch features. At inference, each patch of a new image is compared against this memory bank — a high distance score indicates an anomaly. The anomaly score map can then be visualised as a heatmap overlaid on the original image, making results immediately interpretable.

Compared to other approaches (e.g. autoencoders, normalizing flows), PatchCore offers:
- State-of-the-art AUROC on the MVTec benchmark
- No GPU training required — just a forward pass over training images
- Built-in spatial explainability via the anomaly heatmap
- Fast "training" (minutes, not hours)

The [anomalib](https://github.com/openvinotoolkit/anomalib) library by Intel provides a production-grade implementation that integrates natively with MLflow.

## Why GCP Cloud Run?

Cloud Run is a serverless container platform: it scales to zero when idle, meaning **zero cost when the API is not being used**. This was a deliberate choice after a previous project on Railway incurred ongoing costs for low-traffic usage. The API is containerised with Docker, pushed to GCP Artifact Registry, and deployed to Cloud Run in a single CI/CD step.

## Why MLflow?

MLflow provides experiment tracking across the three MVTec categories (leather, wood, tile). Each run logs the backbone used, coreset sampling ratio, and per-category AUROC. This makes it easy to compare configurations and promotes good ML engineering habits: reproducibility, versioning, and auditability of model artifacts.

---

# Results

Evaluated on the MVTec Anomaly Detection dataset:

| Category | Backbone          | AUROC  |
|----------|------------------|--------|
| Leather  | wide_resnet50_2  | 1.0000 |
| Wood     | wide_resnet50_2  | 0.9868 |
| Tile     | wide_resnet50_2  | 1.0000 |

> Results will be updated as training runs complete.

---

# Acknowledgements

This project would not have been possible without the following tools and libraries:

- [anomalib](https://github.com/openvinotoolkit/anomalib) — Intel's anomaly detection library, providing a production-grade PatchCore implementation with MLflow integration.
- [MVTec Anomaly Detection Dataset](https://www.mvtec.com/company/research/datasets/mvtec-ad) — The benchmark dataset for industrial surface defect detection.
- [Othneil Drew](https://github.com/othneildrew/Best-README-Template) — For great README structure inspiration.
- [Img Shields](https://shields.io) — For the badges.
- [SVG Repo](https://www.svgrepo.com/) — For open-licensed SVGs.

---

# Built With

[![Python](https://img.shields.io/badge/python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/pytorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/fastapi-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
[![GCP](https://img.shields.io/badge/google%20cloud-4285F4?style=for-the-badge&logo=googlecloud&logoColor=white)](https://cloud.google.com/)
[![MLflow](https://img.shields.io/badge/mlflow-0194E2?style=for-the-badge&logo=mlflow&logoColor=white)](https://mlflow.org/)
[![GitHub Actions](https://img.shields.io/badge/github%20actions-2088FF?style=for-the-badge&logo=githubactions&logoColor=white)](https://github.com/features/actions)

---

# Getting Started

## Prerequisites

- Python 3.11+
- Docker
- A GCP project with Cloud Run and Artifact Registry enabled (for deployment)

## Local Setup

```bash
# Clone the repository
git clone https://github.com/ThomasPRZilliox/industrial-anomaly-detection
cd industrial-anomaly-detection

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download the MVTec dataset (leather category)
python src/download_data.py --category leather
```

## Run the API

**Locally with Python:**
```bash
python src/api.py
```

**With Docker:**
```bash
docker build -t anomaly-detection .
docker run -p 8000:8000 anomaly-detection
```

The API will be available at `http://localhost:8000`. Interactive docs at `http://localhost:8000/docs`.

---

# API Reference

### `POST /predict`

Accepts an image and returns an anomaly score, binary prediction, and heatmap.

**Request:**
```json
{
  "image": "<base64-encoded image>",
  "category": "leather"
}
```

**Response:**
```json
{
  "anomaly_score": 0.87,
  "is_anomaly": true,
  "threshold": 0.5,
  "heatmap": "<base64-encoded PNG>"
}
```

### `GET /health`

Returns the service status and loaded model categories.

---

# Project Structure

```
industrial-anomaly-detection/
├── src/
│   ├── train.py           # Build memory bank, log to MLflow
│   ├── model.py           # PatchCore wrapper
│   ├── evaluate.py        # AUROC, F1, anomaly maps
│   ├── api.py             # FastAPI /predict endpoint
│   └── download_data.py   # MVTec dataset downloader
├── app/
│   └── gradio_app.py      # Demo UI (deployed on HF Spaces)
├── doc/                   # Architecture diagrams, assets
├── .github/
│   └── workflows/
│       └── deploy.yml     # CI/CD: build → push → deploy to Cloud Run
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

# License

Distributed under the MIT License. See `LICENSE.txt` for more information.