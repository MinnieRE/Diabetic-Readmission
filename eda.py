"""
Exploratory Data Analysis — Diabetic Patient Readmission
Advanced Machine Learning | Capstone Project
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

warnings.filterwarnings("ignore")

# ── Paths ───────────────────────────────────────────────────────────────
DATA_PATH = "/Users/minniezhou/Downloads/Diabetes Kaggle Set/diabetic_data.csv"
FIG_DIR   = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# ── Style ───────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", font_scale=1.1)
BLUE    = "#1f4e79"
TEAL    = "#008080"
CORAL   = "#c0392b"
PALETTE = [BLUE, TEAL, CORAL]
ORDER   = ["NO", ">30", "<30"]

# ── Load ────────────────────────────────────────────────────────────────
print("Loading data …")
df = pd.read_csv(DATA_PATH, na_values=["?"])
print(f"Raw shape: {df.shape[0]:,} rows × {df.shape[1]} columns")

# ════════════════════════════════════════════════════════════════════════
# Fig 1 — Target class distribution
# ════════════════════════════════════════════════════════════════════════
counts = df["readmitted"].value_counts().reindex(ORDER)
pct    = counts / counts.sum() * 100

fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(ORDER, counts.values, color=PALETTE, edgecolor="white", width=0.55)
for bar, p in zip(bars, pct.values):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 400,
            f"{bar.get_height():,.0f}\n({p:.1f}%)",
            ha="center", va="bottom", fontsize=10)
ax.set_xlabel("Readmission Status", fontsize=12)
ax.set_ylabel("Number of Encounters", fontsize=12)
ax.set_title("Distribution of Readmission Classes", fontsize=14, fontweight="bold")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
ax.set_ylim(0, counts.max() * 1.18)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig_01_target_dist.png"), dpi=150)
plt.close()
print("✓ fig_01_target_dist.png")

# ════════════════════════════════════════════════════════════════════════
# Fig 2 — Missing values
# ════════════════════════════════════════════════════════════════════════
missing = (df.isnull().mean() * 100).sort_values(ascending=False)
missing = missing[missing > 0].head(15)

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.barh(missing.index[::-1], missing.values[::-1],
               color=BLUE, edgecolor="white")
for bar in bars:
    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
            f"{bar.get_width():.1f}%", va="center", fontsize=9)
ax.set_xlabel("Missing (%)", fontsize=12)
ax.set_title("Missing Values by Feature (top 15)", fontsize=14, fontweight="bold")
ax.axvline(50, color=CORAL, linestyle="--", linewidth=1.3, label="50% threshold")
ax.legend(fontsize=10)
ax.set_xlim(0, missing.max() * 1.15)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig_02_missing.png"), dpi=150)
plt.close()
print("✓ fig_02_missing.png")

# ════════════════════════════════════════════════════════════════════════
# Fig 3 — Readmission by age group (stacked bar)
# ════════════════════════════════════════════════════════════════════════
age_order = [f"[{i*10}-{i*10+10})" for i in range(10)]
age_df = (df.groupby(["age", "readmitted"])
            .size().unstack(fill_value=0)
            .reindex(age_order)[ORDER])

fig, ax = plt.subplots(figsize=(10, 4.5))
age_df.plot(kind="bar", stacked=True, color=PALETTE,
            edgecolor="white", width=0.7, ax=ax)
ax.set_xlabel("Age Group", fontsize=12)
ax.set_ylabel("Number of Encounters", fontsize=12)
ax.set_title("Readmission by Age Group", fontsize=14, fontweight="bold")
ax.legend(title="Readmitted", bbox_to_anchor=(1.01, 1), loc="upper left")
ax.set_xticklabels(age_order, rotation=40, ha="right")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig_03_age_readmit.png"), dpi=150)
plt.close()
print("✓ fig_03_age_readmit.png")

# ════════════════════════════════════════════════════════════════════════
# Fig 4 — Time in hospital by readmission class
# ════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(7, 4))
for label, color in zip(ORDER, PALETTE):
    vals = df[df["readmitted"] == label]["time_in_hospital"]
    ax.hist(vals, bins=range(1, 15), alpha=0.65, label=label,
            color=color, edgecolor="white", density=True)
ax.set_xlabel("Time in Hospital (days)", fontsize=12)
ax.set_ylabel("Density", fontsize=12)
ax.set_title("Time in Hospital by Readmission Class", fontsize=14, fontweight="bold")
ax.legend(title="Readmitted")
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig_04_time_in_hosp.png"), dpi=150)
plt.close()
print("✓ fig_04_time_in_hosp.png")

# ════════════════════════════════════════════════════════════════════════
# Fig 5 — HbA1c result vs readmission
# ════════════════════════════════════════════════════════════════════════
a1c_order = ["None", "Norm", ">7", ">8"]
a1c_df = (df.assign(A1Cresult=df["A1Cresult"].fillna("None"))
            .groupby(["A1Cresult", "readmitted"])
            .size().unstack(fill_value=0)
            .reindex(a1c_order)[ORDER])

fig, ax = plt.subplots(figsize=(7, 4))
a1c_df.plot(kind="bar", color=PALETTE, edgecolor="white", width=0.65, ax=ax)
ax.set_xlabel("HbA1c (A1C) Result", fontsize=12)
ax.set_ylabel("Number of Encounters", fontsize=12)
ax.set_title("Readmission by HbA1c Result", fontsize=14, fontweight="bold")
ax.legend(title="Readmitted", bbox_to_anchor=(1.01, 1), loc="upper left")
ax.set_xticklabels(a1c_order, rotation=0)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig_05_a1c.png"), dpi=150)
plt.close()
print("✓ fig_05_a1c.png")

# ════════════════════════════════════════════════════════════════════════
# Fig 6 — Numeric feature correlation with readmission (ordinal target)
# ════════════════════════════════════════════════════════════════════════
target_map = {"NO": 0, ">30": 1, "<30": 2}
df_c = df.copy()
df_c["target_num"] = df_c["readmitted"].map(target_map)
num_cols = ["time_in_hospital", "num_lab_procedures", "num_procedures",
            "num_medications", "number_outpatient", "number_emergency",
            "number_inpatient", "number_diagnoses"]
corrs = (df_c[num_cols + ["target_num"]]
         .corr()["target_num"]
         .drop("target_num"))
corrs = corrs.reindex(corrs.abs().sort_values(ascending=False).index)

fig, ax = plt.subplots(figsize=(8, 4))
bar_colors = [BLUE if v >= 0 else CORAL for v in corrs.values[::-1]]
ax.barh(corrs.index[::-1], corrs.values[::-1],
        color=bar_colors, edgecolor="white")
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("Pearson Correlation with Readmission Class", fontsize=12)
ax.set_title("Numeric Feature Correlations with Readmission", fontsize=13, fontweight="bold")
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig_06_correlation.png"), dpi=150)
plt.close()
print("✓ fig_06_correlation.png")

# ════════════════════════════════════════════════════════════════════════
# Summary stats
# ════════════════════════════════════════════════════════════════════════
print("\n── Dataset Summary ─────────────────────────────────────────────")
print(f"Total encounters : {len(df):,}")
print(f"Unique patients  : {df['patient_nbr'].nunique():,}")
print(f"Features         : {df.shape[1] - 1}")
print(f"\nTarget distribution:")
for cls in ORDER:
    n = counts[cls]
    print(f"  {cls:>5} : {n:>7,}  ({n/len(df)*100:.1f}%)")
print(f"\nMissing (cols > 0%):")
print(missing.round(1).to_string())
print(f"\nNumeric stats:")
print(df[num_cols].describe().round(2).to_string())
print(f"\nAll EDA figures saved to: {FIG_DIR}")
