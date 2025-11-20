import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap

import numpy as np
np.int = int

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    RocCurveDisplay,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ===============================
# PATHS
# ===============================
DATA_PATH = "/Users/ariel/github/heart_disease_classification_project/data/heart.csv"
MODEL_PATH = "/Users/ariel/github/heart_disease_classification_project/models/heart_model.pkl"
OUTPUT_DIR = "/Users/ariel/github/heart_disease_classification_project/outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ===============================
# 1. LOAD MODEL + DATA
# ===============================
print("📥 Loading model and dataset...")

df = pd.read_csv(DATA_PATH)
model = joblib.load(MODEL_PATH)

preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["model"]

X = df.drop("HeartDisease", axis=1)
y = df["HeartDisease"]

X_transformed = preprocessor.transform(X)

# ===============================
# 2. PREDICTIONS
# ===============================
print("🔍 Running predictions...")

y_pred = model.predict(X)
y_proba = model.predict_proba(X)[:, 1]

# ===============================
# 3. METRICS
# ===============================
print("📊 Calculating metrics...")

metrics = {
    "Accuracy": accuracy_score(y, y_pred),
    "Precision": precision_score(y, y_pred),
    "Recall": recall_score(y, y_pred),
    "F1-score": f1_score(y, y_pred),
    "ROC-AUC": roc_auc_score(y, y_proba)
}

for k, v in metrics.items():
    print(f"{k}: {v:.4f}")

# Save metrics to file
with open(os.path.join(OUTPUT_DIR, "metrics.txt"), "w") as f:
    for k, v in metrics.items():
        f.write(f"{k}: {v:.4f}\n")

# ===============================
# 4. ROC CURVE
# ===============================
print("📈 Saving ROC curve...")

RocCurveDisplay.from_estimator(model, X, y)
plt.title("ROC Curve")
plt.savefig(os.path.join(OUTPUT_DIR, "roc_curve.png"), dpi=300, bbox_inches="tight")
plt.close()

# ===============================
# 5. CONFUSION MATRIX
# ===============================
print("🟦 Saving Confusion Matrix...")

cm = confusion_matrix(y, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap="Blues")
plt.title("Confusion Matrix")
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=300, bbox_inches="tight")
plt.close()

# ===============================
# 6. SHAP EXPLANATION (1 sample)
# ===============================
print("🧠 Generating SHAP explanation...")

# Pick sample
sample = X.iloc[[0]]
sample_transformed = preprocessor.transform(sample)

# SHAP Kernel Explainer (universal)
explainer = shap.KernelExplainer(classifier.predict_proba, X_transformed[:50])
shap_values = explainer.shap_values(sample_transformed)

plt.figure(figsize=(10, 7))
shap.waterfall_plot(
    shap.Explanation(
        values=shap_values[1][0],
        base_values=explainer.expected_value[1],
        data=sample_transformed[0]
    ),
    show=False
)

plt.savefig(os.path.join(OUTPUT_DIR, "shap_waterfall.png"), dpi=300, bbox_inches="tight")
plt.close()

print("✅ Evaluation completed! All results saved in /outputs/")