# NIH ChestX-ray14: Multi-label Thoracic Disease Classification with CNNs + RAG-grounded LLM Interpretation Layer

## Project Overview
This project builds a multi-label chest X-ray classifier using the NIH ChestX-ray14 dataset.
It compares three CNN architectures (ResNet-18, VGG-19, and a Custom CNN) and adds a RAG-grounded LLM layer to provide interpreted, citation-backed summaries of the model findings.

## Problem Statement
Build a system for:
1.  **Multi-label Classification**: Detect 14 thoracic diseases.
2.  **Explainability**: Grad-CAM visualizations.
3.  **Interpretation**: RAG + LLM to generate clinical summaries with citations from a known knowledge base.

## Technologies
- **Core**: PyTorch, Python 3.9+
- **Models**: ResNet-18, VGG-19, Custom CNN
- **LLM/RAG**: LangChain/LlamaIndex (TBD), Vector DB (Chroma/FAISS)
- **Deployment**: FastAPI
- **Tracking**: MLflow

## Structure
- `data/`: Dataset storage (not included in git).
- `src/`: Source code.
  - `data/`: Dataset classes and splitting logic.
  - `models/`: CNN architectures.
  - `training/`: Training loops.
  - `evaluation/`: Metrics and Grad-CAM.
  - `rag/`: RAG pipeline and LLM integration.
  - `app/`: FastAPI application.
- `notebooks/`: Exploratory Data Analysis (EDA) and prototypes.
- `scripts/`: Execution scripts.

## Setup
1. Installation: `pip install -r requirements.txt`
2. Data: Download NIH ChestX-ray14 from Kaggle and place in `data/`.

## Author
Project developed and documented by Faheem Mohamed Rafi