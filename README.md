# Advanced Diabetes Type Identifier 🩺

This project features an advanced machine-learning pipeline designed to classify Diabetes Type (None, Type 2, Type 1, Gestational). It utilizes an advanced ensemble technique combining structured Electronic Health Record (EHR) vitals with unstructured physician clinical notes.

## Project Inspiration
Inspired by studies where researchers linked survey and EHR data with ML models to classify diabetes types accurately. This project bridges **Conditional Inference Trees / Random Forests** on tabular health records with robust **BERT** state-of-the-art Natural Language Processing techniques on clinical text. Emphasizes rigorous validation natively handling imbalanced medical data.

## Key Features
- **Handling Imbalanced Medical Data**: Employs `SMOTE` (Synthetic Minority Over-sampling Technique) coupled with stratification and balanced class-weights to manage naturally imbalanced diabetes occurrences (~70% Negative, ~20% Type 2, ~5% Type 1, ~5% Gestational).
- **Tabular Features**: Powered natively by a robust `RandomForestClassifier` acting as proxy for massive conditional inference trees.
- **NLP Context via BERT**: Captures the syntactic meaning of clinical notes using HuggingFace's `SentenceTransformers` (`all-MiniLM-L6-v2`), scaling text context into continuous, usable vector embeddings.
- **Production-Ready & Deployable**: Equipped with a highly aesthetic Streamlit Front-End Interface and fully dockerized for instant deployment.

---

## Directory Structure
```
├── app.py                     # Streamlit web application
├── Dockerfile                 # Docker container instructions
├── requirements.txt           # Python dependencies
├── src/
│   ├── data_generator.py      # Generates synthetic, realistic, imbalanced EHR data
│   ├── train.py               # ML Pipeline: preprocessing, SMOTE, Tree Model, joblib exports
```

## Setup & Running Locally

1. **Setup Python environment:**
```bash
python -m venv venv
# Windows:
.\venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate
```

2. **Install requirements:**
```bash
pip install -r requirements.txt sentence-transformers
```

3. **Establish Data & Train the Model:**
```bash
python src/data_generator.py
python src/train.py
```
*(This will generate synthetic records and seamlessly extract their linguistic embeddings alongside training the SMOTE random forest.)*

4. **Launch the Web Interface:**
```bash
streamlit run app.py
```

---

## Deployment via Docker

Build the unified app + model container:
```bash
docker build -t diabetes-identifier .
```

Spin up the container instantly locally or onto AWS/GCP/Azure:
```bash
docker run -p 8501:8501 diabetes-identifier
```
Navigate to `http://localhost:8501` to test the state-of-the-art diagnosis pipeline.
