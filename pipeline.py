"""
Full ML Pipeline: Preprocessing → Training → Evaluation → Figures
Diabetic Patient Readmission | Advanced Machine Learning Capstone
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, roc_auc_score, roc_curve, auc
)
from sklearn.utils.class_weight import compute_sample_weight
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore")

# ── Paths ───────────────────────────────────────────────────────────────
DATA_PATH = "/Users/minniezhou/Downloads/Diabetes Kaggle Set/diabetic_data.csv"
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
FIG_DIR   = os.path.join(BASE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# ── Style ───────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", font_scale=1.1)
BLUE    = "#1f4e79"
TEAL    = "#008080"
CORAL   = "#c0392b"
PALETTE = [BLUE, TEAL, CORAL]
CLASS_NAMES = ["No Readmit", ">30 Days", "<30 Days"]


# ════════════════════════════════════════════════════════════════════════
# 1.  PREPROCESSING
# ════════════════════════════════════════════════════════════════════════

def map_icd9(code):
    """Collapse ICD-9 code to broad disease category."""
    if pd.isna(code):
        return "Other"
    code = str(code).strip()
    if code.startswith(("V", "E")):
        return "External"
    try:
        c = float(code)
        if c == 250:                    return "Diabetes"
        if 390 <= c < 460:              return "Circulatory"
        if 460 <= c < 520:              return "Respiratory"
        if 520 <= c < 580:              return "Digestive"
        if 140 <= c < 240:              return "Neoplasms"
        if 240 <= c < 280:              return "Endocrine"
        if 280 <= c < 290:              return "Blood"
        if 290 <= c < 320:              return "Mental"
        if 320 <= c < 390:              return "Nervous"
        if 580 <= c < 630:              return "Genitourinary"
        if 680 <= c < 710:              return "Skin"
        if 710 <= c < 740:              return "Musculoskeletal"
        if 800 <= c < 1000:             return "Injury"
        return "Other"
    except ValueError:
        return "Other"


def preprocess(path: str):
    print("Loading data …")
    df = pd.read_csv(path, na_values=["?"])

    # Deduplication: keep the first hospitalisation per patient
    df = (df.sort_values("encounter_id")
            .drop_duplicates("patient_nbr", keep="first")
            .reset_index(drop=True))
    print(f"  After dedup          : {len(df):,} rows")

    # Drop identifier and high-missingness columns
    df.drop(columns=["encounter_id", "patient_nbr",
                      "weight", "payer_code", "medical_specialty"],
            inplace=True)

    # Remove the 3 invalid-gender rows
    df = df[df["gender"] != "Unknown/Invalid"].reset_index(drop=True)

    # ── Target ──────────────────────────────────────────────────────
    target_map = {"NO": 0, ">30": 1, "<30": 2}
    y = df.pop("readmitted").map(target_map).astype(int)

    # ── Ordinal: age ────────────────────────────────────────────────
    age_map = {f"[{i*10}-{i*10+10})": i for i in range(10)}
    df["age"] = df["age"].map(age_map)

    # ── Binary: gender ──────────────────────────────────────────────
    df["gender"] = (df["gender"] == "Male").astype(int)

    # ── Ordinal: glucose & A1C ──────────────────────────────────────
    glu_map = {"None": 0, "Norm": 1, ">200": 2, ">300": 3}
    a1c_map = {"None": 0, "Norm": 1, ">7":  2, ">8":  3}
    df["max_glu_serum"] = df["max_glu_serum"].map(glu_map).fillna(0).astype(int)
    df["A1Cresult"]     = df["A1Cresult"].map(a1c_map).fillna(0).astype(int)

    # ── Ordinal: 23 medication columns ─────────────────────────────
    med_map  = {"No": 0, "Steady": 1, "Up": 2, "Down": 3}
    med_cols = [
        "metformin","repaglinide","nateglinide","chlorpropamide",
        "glimepiride","acetohexamide","glipizide","glyburide",
        "tolbutamide","pioglitazone","rosiglitazone","acarbose",
        "miglitol","troglitazone","tolazamide","examide","citoglipton",
        "insulin","glyburide-metformin","glipizide-metformin",
        "glimepiride-pioglitazone","metformin-rosiglitazone",
        "metformin-pioglitazone",
    ]
    for col in med_cols:
        df[col] = df[col].map(med_map).fillna(0).astype(int)

    # ── Binary flags ────────────────────────────────────────────────
    df["change"]      = (df["change"]      == "Ch").astype(int)
    df["diabetesMed"] = (df["diabetesMed"] == "Yes").astype(int)

    # ── ICD-9 → category → one-hot ──────────────────────────────────
    for col in ["diag_1", "diag_2", "diag_3"]:
        df[col] = df[col].apply(map_icd9)
    df = pd.get_dummies(df, columns=["diag_1", "diag_2", "diag_3"],
                         prefix=["d1", "d2", "d3"])

    # ── Race → one-hot ──────────────────────────────────────────────
    df["race"] = df["race"].fillna("Unknown")
    df = pd.get_dummies(df, columns=["race"], prefix="race")

    # ── Nominal admission IDs → one-hot ─────────────────────────────
    for col in ["admission_type_id", "discharge_disposition_id",
                "admission_source_id"]:
        df[col] = df[col].astype(str)
    df = pd.get_dummies(df,
                         columns=["admission_type_id",
                                  "discharge_disposition_id",
                                  "admission_source_id"],
                         prefix=["adm_type", "disc_disp", "adm_src"])

    df = df.astype(float)
    print(f"  Feature matrix       : {df.shape[1]} features")
    return df, y


# ════════════════════════════════════════════════════════════════════════
# 2.  SPLIT
# ════════════════════════════════════════════════════════════════════════
X, y = preprocess(DATA_PATH)
feature_names = X.columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"\nTrain : {len(X_train):,}  |  Test : {len(X_test):,}")
print(f"Class distribution (train): { {k: int(v) for k,v in y_train.value_counts().sort_index().items()} }")

# Scaled version for Logistic Regression
scaler      = StandardScaler()
X_train_sc  = scaler.fit_transform(X_train)
X_test_sc   = scaler.transform(X_test)

# XGBoost sample weights (handles class imbalance)
sw_train = compute_sample_weight("balanced", y_train)


# ════════════════════════════════════════════════════════════════════════
# 3.  DEFINE MODELS
# ════════════════════════════════════════════════════════════════════════
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000, class_weight="balanced",
        C=1.0, solver="lbfgs", random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, class_weight="balanced",
        max_depth=20, min_samples_leaf=4,
        random_state=42, n_jobs=-1
    ),
    "XGBoost": xgb.XGBClassifier(
        n_estimators=100, max_depth=6, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8,
        eval_metric="mlogloss", random_state=42, verbosity=0
    ),
    "LightGBM": lgb.LGBMClassifier(
        n_estimators=100, num_leaves=63, learning_rate=0.1,
        class_weight="balanced", random_state=42, verbose=-1
    ),
}


# ════════════════════════════════════════════════════════════════════════
# 4.  TRAIN & EVALUATE
# ════════════════════════════════════════════════════════════════════════
results        = {}
trained_models = {}

for name, model in models.items():
    print(f"\n{'─'*55}\nTraining {name} …")

    if name == "Logistic Regression":
        model.fit(X_train_sc, y_train)
        y_pred  = model.predict(X_test_sc)
        y_proba = model.predict_proba(X_test_sc)
    elif name == "XGBoost":
        model.fit(X_train, y_train, sample_weight=sw_train)
        y_pred  = model.predict(X_test)
        y_proba = model.predict_proba(X_test)
    else:
        model.fit(X_train, y_train)
        y_pred  = model.predict(X_test)
        y_proba = model.predict_proba(X_test)

    macro_f1  = f1_score(y_test, y_pred, average="macro")
    auc_score = roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro")
    report    = classification_report(
        y_test, y_pred, target_names=CLASS_NAMES, output_dict=True
    )

    results[name] = {
        "macro_f1": macro_f1,
        "auc":      auc_score,
        "report":   report,
        "y_pred":   y_pred,
        "y_proba":  y_proba,
    }
    trained_models[name] = model

    print(f"  Macro F1 : {macro_f1:.4f}   AUC (OvR) : {auc_score:.4f}")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))


# ════════════════════════════════════════════════════════════════════════
# 5.  HYPERPARAMETER TUNING (LightGBM — fastest model)
# ════════════════════════════════════════════════════════════════════════
print("\n── Tuning LightGBM (RandomizedSearchCV, 15 iter, cv=3) ─────────")
param_dist = {
    "n_estimators":  [100, 200, 300],
    "num_leaves":    [31, 63, 127],
    "learning_rate": [0.05, 0.10, 0.15],
    "max_depth":     [-1, 10, 20],
    "min_child_samples": [10, 20, 50],
}
lgb_base = lgb.LGBMClassifier(class_weight="balanced", random_state=42, verbose=-1)
rscv = RandomizedSearchCV(
    lgb_base, param_dist, n_iter=15, cv=3,
    scoring="f1_macro", n_jobs=-1, random_state=42
)
rscv.fit(X_train, y_train)
best_lgb   = rscv.best_estimator_
y_pred_t   = best_lgb.predict(X_test)
y_proba_t  = best_lgb.predict_proba(X_test)
tuned_f1   = f1_score(y_test, y_pred_t, average="macro")
tuned_auc  = roc_auc_score(y_test, y_proba_t, multi_class="ovr", average="macro")
tuned_rep  = classification_report(y_test, y_pred_t, target_names=CLASS_NAMES, output_dict=True)
print(f"  Best params : {rscv.best_params_}")
print(f"  Tuned Macro F1 : {tuned_f1:.4f}   AUC : {tuned_auc:.4f}")
print(classification_report(y_test, y_pred_t, target_names=CLASS_NAMES))

results["LightGBM (Tuned)"] = {
    "macro_f1": tuned_f1,
    "auc":      tuned_auc,
    "report":   tuned_rep,
    "y_pred":   y_pred_t,
    "y_proba":  y_proba_t,
}
trained_models["LightGBM (Tuned)"] = best_lgb


# ════════════════════════════════════════════════════════════════════════
# 6.  BEST MODEL
# ════════════════════════════════════════════════════════════════════════
best_name = max(results, key=lambda k: results[k]["macro_f1"])
print(f"\n★  Best model : {best_name}  "
      f"(Macro F1 = {results[best_name]['macro_f1']:.4f})")


# ════════════════════════════════════════════════════════════════════════
# 7.  FIGURES
# ════════════════════════════════════════════════════════════════════════

# ── Fig 7: Model comparison (F1 + AUC side-by-side) ─────────────────
plot_names = list(results.keys())
f1s  = [results[n]["macro_f1"] for n in plot_names]
aucs = [results[n]["auc"]      for n in plot_names]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
bar_colors = [BLUE, TEAL, CORAL, "#6a0dad", "#2ecc71"]

for ax, vals, title in zip(
    axes, [f1s, aucs],
    ["Macro F1-Score", "ROC-AUC (OvR, Macro)"]
):
    bars = ax.bar(plot_names, vals,
                  color=bar_colors[:len(plot_names)], edgecolor="white", width=0.55)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{bar.get_height():.3f}",
                ha="center", va="bottom", fontsize=9.5)
    ax.set_ylim(0, 1.05)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xticklabels(plot_names, rotation=20, ha="right", fontsize=9)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)

plt.suptitle("Model Comparison", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig_07_model_comparison.png"),
            dpi=150, bbox_inches="tight")
plt.close()
print("✓ fig_07_model_comparison.png")

# ── Fig 8: Confusion matrix (best model, row-normalised) ─────────────
y_pred_best  = results[best_name]["y_pred"]
cm = confusion_matrix(y_test, y_pred_best, normalize="true")

fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues",
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
            linewidths=0.5, ax=ax, vmin=0, vmax=1)
ax.set_xlabel("Predicted Label", fontsize=12)
ax.set_ylabel("True Label", fontsize=12)
ax.set_title(f"Normalised Confusion Matrix\n{best_name}",
             fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig_08_confusion.png"), dpi=150)
plt.close()
print("✓ fig_08_confusion.png")

# ── Fig 9: ROC curves (best model, OvR) ─────────────────────────────
y_proba_best = results[best_name]["y_proba"]
fig, ax = plt.subplots(figsize=(7, 5))
for i, (label, color) in enumerate(zip(CLASS_NAMES, PALETTE)):
    fpr, tpr, _ = roc_curve((y_test == i).astype(int),
                              y_proba_best[:, i])
    roc_auc_val = auc(fpr, tpr)
    ax.plot(fpr, tpr, color=color, lw=2,
            label=f"{label}  (AUC = {roc_auc_val:.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.set_xlim([0, 1]); ax.set_ylim([0, 1.05])
ax.set_xlabel("False Positive Rate", fontsize=12)
ax.set_ylabel("True Positive Rate", fontsize=12)
ax.set_title(f"ROC Curves (One-vs-Rest)\n{best_name}",
             fontsize=13, fontweight="bold")
ax.legend(loc="lower right", fontsize=10)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig_09_roc.png"), dpi=150)
plt.close()
print("✓ fig_09_roc.png")

# ── Fig 10: Feature importance (best tree model) ─────────────────────
tree_models = ["LightGBM (Tuned)", "LightGBM", "Random Forest", "XGBoost"]
fi_model_name = next((n for n in tree_models if n in trained_models), None)

if fi_model_name:
    fi_model = trained_models[fi_model_name]
    importances = fi_model.feature_importances_
    fi = (pd.Series(importances, index=feature_names)
            .sort_values(ascending=False)
            .head(20))

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(fi.index[::-1], fi.values[::-1], color=BLUE, edgecolor="white")
    ax.set_xlabel("Feature Importance (Gain)", fontsize=12)
    ax.set_title(f"Top 20 Feature Importances\n{fi_model_name}",
                 fontsize=13, fontweight="bold")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig_10_feature_importance.png"), dpi=150)
    plt.close()
    print("✓ fig_10_feature_importance.png")


# ════════════════════════════════════════════════════════════════════════
# 8.  SAVE JSON SUMMARY (used by report)
# ════════════════════════════════════════════════════════════════════════
summary = {}
for name in results:
    r = results[name]["report"]
    summary[name] = {
        "macro_f1": round(results[name]["macro_f1"], 4),
        "auc":      round(results[name]["auc"], 4),
        "accuracy": round(r["accuracy"], 4),
        "f1_no":    round(r["No Readmit"]["f1-score"], 4),
        "f1_gt30":  round(r[">30 Days"]["f1-score"], 4),
        "f1_lt30":  round(r["<30 Days"]["f1-score"], 4),
        "prec_lt30":round(r["<30 Days"]["precision"], 4),
        "rec_lt30": round(r["<30 Days"]["recall"], 4),
    }

json_path = os.path.join(BASE_DIR, "results_summary.json")
with open(json_path, "w") as f:
    json.dump({"best_model": best_name, "results": summary}, f, indent=2)
print(f"\nResults saved → {json_path}")

# ════════════════════════════════════════════════════════════════════════
# 9.  PRINT FINAL RESULTS TABLE
# ════════════════════════════════════════════════════════════════════════
print("\n" + "═"*90)
print("FINAL RESULTS SUMMARY")
print("═"*90)
hdr = f"{'Model':<24} {'Accuracy':>9} {'Macro F1':>10} {'AUC':>8}  {'F1(NO)':>8}  {'F1(>30)':>8}  {'F1(<30)':>8}"
print(hdr)
print("─"*90)
for name, s in summary.items():
    marker = " ◀ best" if name == best_name else ""
    print(f"{name:<24} {s['accuracy']:>9.4f} {s['macro_f1']:>10.4f} "
          f"{s['auc']:>8.4f}  {s['f1_no']:>8.4f}  {s['f1_gt30']:>8.4f}  "
          f"{s['f1_lt30']:>8.4f}{marker}")
print("═"*90)
