"""
MLP Experiments — Diabetic Patient Readmission
Advanced Machine Learning | Capstone Project

Tries multiple MLP architectures with random oversampling to address
class imbalance (MLPClassifier does not support class_weight or
sample_weight natively).
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, roc_auc_score, roc_curve, auc
)

warnings.filterwarnings("ignore")

# ── Paths ───────────────────────────────────────────────────────────────
DATA_PATH = "/Users/minniezhou/Downloads/Diabetes Kaggle Set/diabetic_data.csv"
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
FIG_DIR   = os.path.join(BASE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

BLUE    = "#1f4e79"
TEAL    = "#008080"
CORAL   = "#c0392b"
PALETTE = [BLUE, TEAL, CORAL]
CLASS_NAMES = ["No Readmit", ">30 Days", "<30 Days"]

sns.set_theme(style="whitegrid", font_scale=1.1)


# ════════════════════════════════════════════════════════════════════════
# 1.  PREPROCESSING  (identical to pipeline.py)
# ════════════════════════════════════════════════════════════════════════

def map_icd9(code):
    if pd.isna(code):
        return "Other"
    code = str(code).strip()
    if code.startswith(("V", "E")):
        return "External"
    try:
        c = float(code)
        if c == 250:               return "Diabetes"
        if 390 <= c < 460:         return "Circulatory"
        if 460 <= c < 520:         return "Respiratory"
        if 520 <= c < 580:         return "Digestive"
        if 140 <= c < 240:         return "Neoplasms"
        if 240 <= c < 280:         return "Endocrine"
        if 280 <= c < 290:         return "Blood"
        if 290 <= c < 320:         return "Mental"
        if 320 <= c < 390:         return "Nervous"
        if 580 <= c < 630:         return "Genitourinary"
        if 680 <= c < 710:         return "Skin"
        if 710 <= c < 740:         return "Musculoskeletal"
        if 800 <= c < 1000:        return "Injury"
        return "Other"
    except ValueError:
        return "Other"


def preprocess(path):
    print("Loading & preprocessing data …")
    df = pd.read_csv(path, na_values=["?"])
    df = (df.sort_values("encounter_id")
            .drop_duplicates("patient_nbr", keep="first")
            .reset_index(drop=True))
    df.drop(columns=["encounter_id", "patient_nbr",
                      "weight", "payer_code", "medical_specialty"],
            inplace=True)
    df = df[df["gender"] != "Unknown/Invalid"].reset_index(drop=True)

    target_map = {"NO": 0, ">30": 1, "<30": 2}
    y = df.pop("readmitted").map(target_map).astype(int)

    age_map = {f"[{i*10}-{i*10+10})": i for i in range(10)}
    df["age"] = df["age"].map(age_map)
    df["gender"] = (df["gender"] == "Male").astype(int)

    glu_map = {"None": 0, "Norm": 1, ">200": 2, ">300": 3}
    a1c_map = {"None": 0, "Norm": 1, ">7":  2, ">8":  3}
    df["max_glu_serum"] = df["max_glu_serum"].map(glu_map).fillna(0).astype(int)
    df["A1Cresult"]     = df["A1Cresult"].map(a1c_map).fillna(0).astype(int)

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

    df["change"]      = (df["change"]      == "Ch").astype(int)
    df["diabetesMed"] = (df["diabetesMed"] == "Yes").astype(int)

    for col in ["diag_1", "diag_2", "diag_3"]:
        df[col] = df[col].apply(map_icd9)
    df = pd.get_dummies(df, columns=["diag_1","diag_2","diag_3"],
                         prefix=["d1","d2","d3"])

    df["race"] = df["race"].fillna("Unknown")
    df = pd.get_dummies(df, columns=["race"], prefix="race")

    for col in ["admission_type_id","discharge_disposition_id","admission_source_id"]:
        df[col] = df[col].astype(str)
    df = pd.get_dummies(df,
                         columns=["admission_type_id",
                                  "discharge_disposition_id",
                                  "admission_source_id"],
                         prefix=["adm_type","disc_disp","adm_src"])
    df = df.astype(float)
    print(f"  {len(df):,} rows  |  {df.shape[1]} features")
    return df, y


# ════════════════════════════════════════════════════════════════════════
# 2.  RANDOM OVERSAMPLING
#     MLPClassifier has no class_weight/sample_weight support, so we
#     oversample minority classes in the training set to full balance.
# ════════════════════════════════════════════════════════════════════════

def random_oversample(X, y, random_state=42):
    """Upsample each class to match the majority class count."""
    rng       = np.random.RandomState(random_state)
    X_arr     = X.values if hasattr(X, "values") else X
    y_arr     = y.values if hasattr(y, "values") else y
    classes, counts = np.unique(y_arr, return_counts=True)
    max_count = counts.max()

    X_parts, y_parts = [X_arr], [y_arr]
    for cls, cnt in zip(classes, counts):
        if cnt < max_count:
            idx     = np.where(y_arr == cls)[0]
            extra   = rng.choice(idx, size=max_count - cnt, replace=True)
            X_parts.append(X_arr[extra])
            y_parts.append(np.full(max_count - cnt, cls))

    X_bal = np.vstack(X_parts)
    y_bal = np.concatenate(y_parts)

    # Shuffle
    perm  = rng.permutation(len(y_bal))
    return X_bal[perm], y_bal[perm]


# ════════════════════════════════════════════════════════════════════════
# 3.  LOAD, SPLIT, SCALE
# ════════════════════════════════════════════════════════════════════════
X, y = preprocess(DATA_PATH)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"Train : {len(X_train):,}  |  Test : {len(X_test):,}")

# MLP requires feature scaling
scaler     = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# Oversample on the scaled training set
X_train_bal, y_train_bal = random_oversample(X_train_sc, y_train.values)
print(f"After oversampling: {len(X_train_bal):,} training samples  "
      f"(class counts: { {int(c): int(n) for c,n in zip(*np.unique(y_train_bal, return_counts=True))} })")


# ════════════════════════════════════════════════════════════════════════
# 4.  MLP ARCHITECTURES TO COMPARE
# ════════════════════════════════════════════════════════════════════════
architectures = {
    "MLP — Small (128, 64)": dict(
        hidden_layer_sizes=(128, 64),
        activation="relu", solver="adam",
        alpha=1e-3, learning_rate_init=1e-3,
        max_iter=300, early_stopping=True,
        validation_fraction=0.1, n_iter_no_change=15,
        random_state=42, batch_size=256,
    ),
    "MLP — Medium (256, 128, 64)": dict(
        hidden_layer_sizes=(256, 128, 64),
        activation="relu", solver="adam",
        alpha=1e-3, learning_rate_init=1e-3,
        max_iter=300, early_stopping=True,
        validation_fraction=0.1, n_iter_no_change=15,
        random_state=42, batch_size=256,
    ),
    "MLP — Large (512, 256, 128, 64)": dict(
        hidden_layer_sizes=(512, 256, 128, 64),
        activation="relu", solver="adam",
        alpha=1e-4, learning_rate_init=5e-4,
        max_iter=300, early_stopping=True,
        validation_fraction=0.1, n_iter_no_change=15,
        random_state=42, batch_size=512,
    ),
}


# ════════════════════════════════════════════════════════════════════════
# 5.  TRAIN & EVALUATE
# ════════════════════════════════════════════════════════════════════════
mlp_results = {}

for name, params in architectures.items():
    print(f"\n{'─'*60}\nTraining {name} …")
    model = MLPClassifier(**params)
    model.fit(X_train_bal, y_train_bal)

    y_pred  = model.predict(X_test_sc)
    y_proba = model.predict_proba(X_test_sc)

    macro_f1  = f1_score(y_test, y_pred, average="macro")
    auc_score = roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro")
    report    = classification_report(
        y_test, y_pred, target_names=CLASS_NAMES, output_dict=True
    )

    mlp_results[name] = {
        "macro_f1": macro_f1,
        "auc":      auc_score,
        "accuracy": report["accuracy"],
        "report":   report,
        "y_pred":   y_pred,
        "y_proba":  y_proba,
        "model":    model,
    }

    print(f"  Macro F1 : {macro_f1:.4f}   AUC : {auc_score:.4f}   "
          f"Iterations : {model.n_iter_}")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))


# ════════════════════════════════════════════════════════════════════════
# 6.  BEST MLP
# ════════════════════════════════════════════════════════════════════════
best_mlp_name = max(mlp_results, key=lambda k: mlp_results[k]["macro_f1"])
best_mlp      = mlp_results[best_mlp_name]
print(f"\n★  Best MLP : {best_mlp_name}  "
      f"(Macro F1 = {best_mlp['macro_f1']:.4f})")


# ════════════════════════════════════════════════════════════════════════
# 7.  FIGURES
# ════════════════════════════════════════════════════════════════════════

# ── Fig 11: MLP architecture comparison (bar chart) ──────────────────
short_names = ["Small\n(128,64)", "Medium\n(256,128,64)", "Large\n(512,256,128,64)"]
f1s  = [mlp_results[n]["macro_f1"] for n in architectures]
aucs = [mlp_results[n]["auc"]      for n in architectures]

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
colors = [BLUE, TEAL, CORAL]
for ax, vals, title in zip(axes, [f1s, aucs],
                            ["Macro F1-Score", "ROC-AUC (OvR, Macro)"]):
    bars = ax.bar(short_names, vals, color=colors, edgecolor="white", width=0.5)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.set_title(title, fontsize=13, fontweight="bold")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
plt.suptitle("MLP Architecture Comparison", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig_11_mlp_comparison.png"), dpi=150, bbox_inches="tight")
plt.close()
print("✓ fig_11_mlp_comparison.png")

# ── Fig 12: Confusion matrix — best MLP ─────────────────────────────
cm = confusion_matrix(y_test, best_mlp["y_pred"], normalize="true")
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues",
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
            linewidths=0.5, ax=ax, vmin=0, vmax=1)
ax.set_xlabel("Predicted Label", fontsize=12)
ax.set_ylabel("True Label", fontsize=12)
ax.set_title(f"Normalised Confusion Matrix\n{best_mlp_name}",
             fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig_12_mlp_confusion.png"), dpi=150)
plt.close()
print("✓ fig_12_mlp_confusion.png")

# ── Fig 13: All-model comparison including best MLP ──────────────────
# Load existing results
json_path = os.path.join(BASE_DIR, "results_summary.json")
with open(json_path) as f:
    existing = json.load(f)["results"]

all_names = list(existing.keys()) + [best_mlp_name]
all_f1s   = [existing[n]["macro_f1"] for n in existing] + [best_mlp["macro_f1"]]
all_aucs  = [existing[n]["auc"]      for n in existing] + [best_mlp["auc"]]

bar_colors = [BLUE, TEAL, CORAL, "#6a0dad", "#2ecc71", "#e67e22"]

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for ax, vals, title in zip(axes, [all_f1s, all_aucs],
                            ["Macro F1-Score", "ROC-AUC (OvR, Macro)"]):
    bars = ax.bar(all_names, vals,
                  color=bar_colors[:len(all_names)], edgecolor="white", width=0.55)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.004,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_ylim(0, 1.05)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xticklabels(all_names, rotation=22, ha="right", fontsize=8.5)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
plt.suptitle("All Models Comparison (incl. MLP)", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig_13_all_models.png"), dpi=150, bbox_inches="tight")
plt.close()
print("✓ fig_13_all_models.png")

# ── Fig 14: ROC curves — best MLP ───────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 5))
for i, (label, color) in enumerate(zip(CLASS_NAMES, PALETTE)):
    fpr, tpr, _ = roc_curve((y_test == i).astype(int),
                              best_mlp["y_proba"][:, i])
    roc_auc_val = auc(fpr, tpr)
    ax.plot(fpr, tpr, color=color, lw=2,
            label=f"{label}  (AUC = {roc_auc_val:.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.set_xlim([0, 1]); ax.set_ylim([0, 1.05])
ax.set_xlabel("False Positive Rate", fontsize=12)
ax.set_ylabel("True Positive Rate", fontsize=12)
ax.set_title(f"ROC Curves (One-vs-Rest)\n{best_mlp_name}", fontsize=13, fontweight="bold")
ax.legend(loc="lower right", fontsize=10)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig_14_mlp_roc.png"), dpi=150)
plt.close()
print("✓ fig_14_mlp_roc.png")


# ════════════════════════════════════════════════════════════════════════
# 8.  UPDATE results_summary.json
# ════════════════════════════════════════════════════════════════════════
with open(json_path) as f:
    full_results = json.load(f)

for name in mlp_results:
    r = mlp_results[name]["report"]
    full_results["results"][name] = {
        "macro_f1": round(mlp_results[name]["macro_f1"], 4),
        "auc":      round(mlp_results[name]["auc"], 4),
        "accuracy": round(r["accuracy"], 4),
        "f1_no":    round(r["No Readmit"]["f1-score"], 4),
        "f1_gt30":  round(r[">30 Days"]["f1-score"], 4),
        "f1_lt30":  round(r["<30 Days"]["f1-score"], 4),
        "prec_lt30":round(r["<30 Days"]["precision"], 4),
        "rec_lt30": round(r["<30 Days"]["recall"], 4),
    }

# Update overall best model
overall_best = max(full_results["results"],
                   key=lambda k: full_results["results"][k]["macro_f1"])
full_results["best_model"] = overall_best

with open(json_path, "w") as f:
    json.dump(full_results, f, indent=2)
print(f"\nresults_summary.json updated. Overall best: {overall_best}")


# ════════════════════════════════════════════════════════════════════════
# 9.  FINAL SUMMARY TABLE
# ════════════════════════════════════════════════════════════════════════
print("\n" + "═"*90)
print("FULL MODEL COMPARISON (all models)")
print("═"*90)
hdr = f"{'Model':<34} {'Accuracy':>9} {'Macro F1':>10} {'AUC':>8}  {'F1(NO)':>8}  {'F1(>30)':>8}  {'F1(<30)':>8}"
print(hdr)
print("─"*90)
for name, s in full_results["results"].items():
    marker = " ◀ best" if name == overall_best else ""
    f1_no   = s.get("f1_no",   "—")
    f1_gt30 = s.get("f1_gt30", "—")
    f1_lt30 = s.get("f1_lt30", "—")
    print(f"{name:<34} {s['accuracy']:>9.4f} {s['macro_f1']:>10.4f} "
          f"{s['auc']:>8.4f}  {f1_no:>8}  {f1_gt30:>8}  {f1_lt30:>8}{marker}")
print("═"*90)
