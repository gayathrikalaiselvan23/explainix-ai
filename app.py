import os
import uuid
import json
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, flash, session
from werkzeug.utils import secure_filename
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
import shap
from lime.lime_tabular import LimeTabularExplainer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
ALLOWED_EXTENSIONS = {"csv"}

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "change-me-please")
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

DATA_STORE = {}


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def ensure_upload_folder():
    if not os.path.exists(UPLOAD_FOLDER):
        os.makedirs(UPLOAD_FOLDER, exist_ok=True)


def auto_detect_target(df):
    priority = ["target", "label", "churn", "outcome", "approved", "status"]
    columns = [col for col in df.columns if 2 <= df[col].nunique() <= min(20, len(df) - 1)]
    for key in priority:
        for col in columns:
            if key in col.lower():
                return col
    if columns:
        return columns[-1]
    return None


def summarize_dataset(df):
    numeric = df.select_dtypes(include=[np.number])
    summary_rows = []
    for col in numeric.columns[:6]:
        summary_rows.append(
            {
                "name": col,
                "mean": round(numeric[col].mean(), 3),
                "median": round(numeric[col].median(), 3),
                "missing": int(df[col].isna().sum()),
            }
        )
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_values": int(df.isna().sum().sum()),
        "numeric_columns": int(numeric.shape[1]),
        "summary_rows": summary_rows,
    }


def get_target_summary(df, target_col):
    counts = df[target_col].value_counts(dropna=False).to_dict()
    return [{"label": str(k), "value": int(v)} for k, v in counts.items()]


def build_correlation(df):
    numeric = df.select_dtypes(include=[np.number])
    corr = numeric.corr()
    return {
        "labels": numeric.columns.tolist(),
        "matrix": corr.fillna(0).round(3).values.tolist(),
    }


def encode_features(df, target_col):
    df = df.copy()
    df[target_col] = df[target_col].astype(str)
    for col in df.columns:
        if df[col].dtype == object or df[col].dtype.name == "category":
            df[col] = df[col].fillna(df[col].mode().iloc[0] if not df[col].mode().empty else "")
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].median())
    for col in df.select_dtypes(include=["object", "category"]).columns:
        if col != target_col:
            df[col] = df[col].fillna("missing")
    X = df.drop(columns=[target_col])
    y = df[target_col]

    encoders = {}
    for col in X.select_dtypes(include=["object", "category"]).columns:
        encoder = LabelEncoder()
        X[col] = encoder.fit_transform(X[col].astype(str))
        encoders[col] = encoder

    target_encoder = LabelEncoder()
    y_encoded = target_encoder.fit_transform(y)

    return X, y_encoded, X.columns.tolist(), target_encoder.classes_.astype(str).tolist()


def train_model(X, y):
    model = RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42, n_jobs=-1)
    return model


def compute_metrics(model, X_test, y_test, class_names):
    y_pred = model.predict(X_test)
    proba = model.predict_proba(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    if proba.shape[1] == 2:
        roc_auc = roc_auc_score(y_test, proba[:, 1])
    else:
        roc_auc = roc_auc_score(y_test, proba, multi_class="ovo")
    return {
        "accuracy": round(accuracy * 100, 1),
        "precision": round(precision * 100, 1),
        "recall": round(recall * 100, 1),
        "roc_auc": round(roc_auc, 3),
    }


def compute_feature_importance(model, X_sample, feature_names):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    if isinstance(shap_values, list):
        shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
    shap_importance = np.abs(shap_values).mean(axis=0)
    importance = sorted(
        [{"feature": feature, "importance": float(value)} for feature, value in zip(feature_names, shap_importance)],
        key=lambda row: row["importance"],
        reverse=True,
    )
    return importance[:8]


def build_local_explanation(model, X_train, X_sample, class_names):
    explainer = LimeTabularExplainer(
        X_train.values,
        feature_names=X_train.columns.tolist(),
        class_names=class_names,
        discretize_continuous=True,
    )
    explanation = explainer.explain_instance(X_sample.values, model.predict_proba, num_features=5)
    return [
        {
            "feature": feature,
            "weight": round(weight, 3),
            "effect": "increases" if weight > 0 else "decreases",
        }
        for feature, weight in explanation.as_list()
    ]


def generate_insights(feature_importance):
    top = feature_importance[:3]
    insights = []
    if top:
        first = top[0]
        insights.append(f"🔥 {first['feature']} is the most influential feature for model outcomes.")
    for item in top[1:3]:
        if item["importance"] > 0.8 * top[0]["importance"]:
            insights.append(f"{item['feature']} also plays a strong role in predictions.")
        else:
            insights.append(f"{item['feature']} has a moderate impact on results.")
    insights.append("The model is ready for inspection and the explanation page highlights local behavior.")
    return insights


def store_job(content):
    job_id = str(uuid.uuid4())
    DATA_STORE[job_id] = content
    session["job_id"] = job_id
    return job_id


def get_job_data():
    job_id = session.get("job_id")
    if not job_id:
        return None
    return DATA_STORE.get(job_id)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["GET", "POST"])
def upload():
    if request.method == "POST":
        if "data_file" not in request.files:
            flash("Please choose a CSV file before uploading.", "warning")
            return redirect(request.url)

        file = request.files["data_file"]
        if file.filename == "":
            flash("No file selected. Please upload a CSV file.", "warning")
            return redirect(request.url)

        if not allowed_file(file.filename):
            flash("Only CSV files are supported.", "danger")
            return redirect(request.url)

        ensure_upload_folder()
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(file_path)

        df = pd.read_csv(file_path)
        if df.empty:
            flash("Uploaded dataset is empty. Please try another file.", "danger")
            return redirect(request.url)

        selected_target = request.form.get("target_column")
        if selected_target:
            selected_target = selected_target.strip()
        if not selected_target or selected_target not in df.columns:
            selected_target = auto_detect_target(df)

        if not selected_target:
            flash(
                "Could not auto-detect the target column. Please choose a column with a small number of categories.",
                "danger",
            )
            return redirect(request.url)

        df = df.dropna(subset=[selected_target])
        data_summary = summarize_dataset(df)
        target_summary = get_target_summary(df, selected_target)
        correlation = build_correlation(df)

        X, y, feature_names, class_names = encode_features(df, selected_target)
        if len(np.unique(y)) < 2:
            flash(
                "The chosen target does not contain multiple classes. Please upload a dataset with at least two outcome categories.",
                "danger",
            )
            return redirect(request.url)
        if X.shape[1] == 0:
            flash(
                "Your dataset contains no feature columns after removing the target. Please upload a dataset with predictor columns.",
                "danger",
            )
            return redirect(request.url)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y if len(np.unique(y)) > 1 else None
        )

        model = train_model(X_train, y_train)
        model.fit(X_train, y_train)

        metrics = compute_metrics(model, X_test, y_test, class_names)
        importance = compute_feature_importance(model, X_test.sample(min(len(X_test), 80), random_state=42), feature_names)
        local = build_local_explanation(model, X_train, X_test.iloc[[0]], class_names)
        insights = generate_insights(importance)

        store_job(
            {
                "dataset_name": filename,
                "target_column": selected_target,
                "data_summary": data_summary,
                "target_summary": target_summary,
                "correlation": correlation,
                "metrics": metrics,
                "feature_importance": importance,
                "insights": insights,
                "top_feature": importance[0]["feature"] if importance else "Unknown",
                "local_explanation": local,
                "class_names": class_names,
            }
        )

        flash("Dataset uploaded and model trained successfully.", "success")
        return redirect(url_for("dashboard"))

    return render_template("upload.html")


@app.route("/dashboard")
def dashboard():
    data = get_job_data()
    if not data:
        flash("Please upload a dataset before viewing the dashboard.", "info")
        return redirect(url_for("upload"))
    return render_template("dashboard.html", data=data)


@app.route("/explain")
def explain():
    data = get_job_data()
    if not data:
        flash("Please upload a dataset before viewing explanations.", "info")
        return redirect(url_for("upload"))
    return render_template("explain.html", data=data)


@app.route("/about")
def about():
    return render_template("about.html")


if __name__ == "__main__":
    ensure_upload_folder()
    app.run(host="127.0.0.1", port=5000, debug=True)
