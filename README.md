# Explainix AI

A modern explainable AI web application with a clean light UI, Flask backend, dataset upload, model training, interactive charts, and feature explanations.

## Features

- CSV upload with automatic target detection
- Data summary and missing value analysis
- Model training using Scikit-learn
- Accuracy, precision, recall, and ROC-AUC metrics
- Feature importance using SHAP
- Local explanation using LIME
- Correlation heatmap and distribution charts
- Responsive light-themed dashboard UI with TailwindCSS

## Project Structure

- `app.py` — Flask backend
- `templates/` — HTML template files
- `static/css/` — custom stylesheet
- `static/js/` — frontend JavaScript
- `uploads/` — saved CSV uploads
- `requirements.txt` — Python dependencies

## Setup

1. Create a virtual environment:

```bash
python -m venv venv
```

2. Activate the environment:

```bash
venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the application:

```bash
python app.py
```

5. Open your browser at:

```text
http://127.0.0.1:5000
```

## Notes

- Uploaded CSV files are saved to the `uploads/` folder.
- The app currently supports binary and multiclass classification targets.
- Target selection can be typed manually or auto-detected by the backend.
