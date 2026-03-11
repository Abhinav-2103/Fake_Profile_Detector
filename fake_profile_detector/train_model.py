"""
train_model.py
Preprocessing → Feature Engineering → Model Training → Evaluation → Save model
"""

import pandas as pd
import numpy as np
import os, pickle, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)

os.makedirs("models", exist_ok=True)
os.makedirs("plots",  exist_ok=True)

# ══════════════════════════════════════════════════════════════════════
# 1. LOAD DATA
# ══════════════════════════════════════════════════════════════════════
print("=" * 55)
print("  FAKE PROFILE DETECTION — MODEL TRAINING PIPELINE")
print("=" * 55)

# ── Load Kaggle dataset (train.csv + test.csv) if available,
#    otherwise fall back to synthetic dataset ─────────────────────
train_path = "data/train.csv"
test_path  = "data/test.csv"
synth_path = "data/instagram_fake_accounts.csv"

if os.path.exists(train_path):
    train_df = pd.read_csv(train_path)
    if os.path.exists(test_path):
        test_df = pd.read_csv(test_path)
        df = pd.concat([train_df, test_df], ignore_index=True)
        print(f"\n📂 Kaggle dataset loaded (train + test combined)")
    else:
        df = train_df
        print(f"\n📂 Kaggle train.csv loaded")
else:
    df = pd.read_csv(synth_path)
    print(f"\n📂 Synthetic dataset loaded (place train.csv in data/ to use Kaggle data)")

print(f"   Rows × Cols   : {df.shape[0]} × {df.shape[1]}")
print(f"   Real accounts : {(df['fake']==0).sum()}")
print(f"   Fake accounts : {(df['fake']==1).sum()}")

# ══════════════════════════════════════════════════════════════════════
# 2. PREPROCESSING
# ══════════════════════════════════════════════════════════════════════
print("\n🔧 Step 1 — Preprocessing")

# Drop missing values
before = len(df)
df.dropna(inplace=True)
print(f"   Dropped {before - len(df)} rows with missing values")

# ══════════════════════════════════════════════════════════════════════
# 3. FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════
print("\n🔧 Step 2 — Feature Engineering")

# Follower-to-following ratio
df["follower_follow_ratio"] = df["#followers"] / (df["#follows"] + 1)

# Engagement proxy: posts per follower
df["posts_per_follower"] = df["#posts"] / (df["#followers"] + 1)

# Low activity flag
df["low_activity"] = ((df["#posts"] < 5) & (df["#followers"] < 50)).astype(int)

# High following / low follower flag (typical bot pattern)
df["bot_pattern"] = ((df["#follows"] > 1000) & (df["#followers"] < 100)).astype(int)

print("   ✅ follower_follow_ratio")
print("   ✅ posts_per_follower")
print("   ✅ low_activity flag")
print("   ✅ bot_pattern flag")

FEATURES = [
    "profile pic",
    "nums/length username",
    "fullname words",
    "nums/length fullname",
    "name==username",
    "description length",
    "external URL",
    "private",
    "#posts",
    "#followers",
    "#follows",
    "follower_follow_ratio",
    "posts_per_follower",
    "low_activity",
    "bot_pattern",
]

X = df[FEATURES]
y = df["fake"]

# ══════════════════════════════════════════════════════════════════════
# 4. TRAIN / TEST SPLIT + SCALING
# ══════════════════════════════════════════════════════════════════════
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print(f"\n📊 Train size: {X_train.shape[0]}   Test size: {X_test.shape[0]}")

# ══════════════════════════════════════════════════════════════════════
# 5. TRAIN THREE MODELS
# ══════════════════════════════════════════════════════════════════════
print("\n🤖 Step 3 — Training Models")

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree":       DecisionTreeClassifier(max_depth=8, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42),
}

results = {}
for name, model in models.items():
    # Logistic Regression needs scaled features
    Xtr = X_train_sc if name == "Logistic Regression" else X_train
    Xte = X_test_sc  if name == "Logistic Regression" else X_test

    model.fit(Xtr, y_train)
    preds = model.predict(Xte)
    proba = model.predict_proba(Xte)[:, 1]

    results[name] = {
        "model":     model,
        "accuracy":  round(accuracy_score(y_test, preds)  * 100, 2),
        "precision": round(precision_score(y_test, preds) * 100, 2),
        "recall":    round(recall_score(y_test, preds)    * 100, 2),
        "f1":        round(f1_score(y_test, preds)        * 100, 2),
        "roc_auc":   round(roc_auc_score(y_test, proba)   * 100, 2),
        "preds":     preds,
    }
    print(f"   {name:22s} → Acc: {results[name]['accuracy']}%  F1: {results[name]['f1']}%")

# ══════════════════════════════════════════════════════════════════════
# 6. PICK BEST MODEL
# ══════════════════════════════════════════════════════════════════════
best_name = max(results, key=lambda k: results[k]["f1"])
best_model = results[best_name]["model"]
print(f"\n🏆 Best model: {best_name}  (F1 = {results[best_name]['f1']}%)")

# ══════════════════════════════════════════════════════════════════════
# 7. PLOTS
# ══════════════════════════════════════════════════════════════════════
print("\n📈 Step 4 — Generating Evaluation Plots")

palette = ["#1a1a2e", "#e94560", "#16213e", "#0f3460"]

# --- (a) Confusion Matrix for best model ---
cm = confusion_matrix(y_test, results[best_name]["preds"])
fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="RdYlGn",
            xticklabels=["Real", "Fake"], yticklabels=["Real", "Fake"], ax=ax)
ax.set_xlabel("Predicted", fontsize=11)
ax.set_ylabel("Actual",    fontsize=11)
ax.set_title(f"Confusion Matrix — {best_name}", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig("plots/confusion_matrix.png", dpi=150)
plt.close()

# --- (b) Model comparison bar chart ---
model_names = list(results.keys())
metrics = ["accuracy", "precision", "recall", "f1"]
x = np.arange(len(model_names))
width = 0.2
colors = ["#e94560", "#0f3460", "#533483", "#16213e"]

fig, ax = plt.subplots(figsize=(9, 5))
for i, m in enumerate(metrics):
    vals = [results[n][m] for n in model_names]
    bars = ax.bar(x + i * width, vals, width, label=m.capitalize(), color=colors[i], alpha=0.88)
    for b in bars:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.4,
                f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7)

ax.set_xticks(x + width * 1.5)
ax.set_xticklabels(model_names, fontsize=10)
ax.set_ylim(60, 108)
ax.set_ylabel("Score (%)", fontsize=11)
ax.set_title("Model Comparison", fontsize=13, fontweight="bold")
ax.legend(fontsize=9)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("plots/model_comparison.png", dpi=150)
plt.close()

# --- (c) Feature importance (Random Forest) ---
rf = results["Random Forest"]["model"]
importances = rf.feature_importances_
feat_df = pd.DataFrame({"Feature": FEATURES, "Importance": importances})
feat_df.sort_values("Importance", ascending=True, inplace=True)

fig, ax = plt.subplots(figsize=(7, 6))
colors_bar = ["#e94560" if v > feat_df["Importance"].median() else "#0f3460"
              for v in feat_df["Importance"]]
ax.barh(feat_df["Feature"], feat_df["Importance"], color=colors_bar)
ax.set_xlabel("Importance Score", fontsize=11)
ax.set_title("Feature Importances (Random Forest)", fontsize=12, fontweight="bold")
ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig("plots/feature_importance.png", dpi=150)
plt.close()

print("   ✅ plots/confusion_matrix.png")
print("   ✅ plots/model_comparison.png")
print("   ✅ plots/feature_importance.png")

# ══════════════════════════════════════════════════════════════════════
# 8. SAVE MODEL & METADATA
# ══════════════════════════════════════════════════════════════════════
print("\n💾 Step 5 — Saving Model")

with open("models/best_model.pkl", "wb") as f:
    pickle.dump(best_model, f)

with open("models/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

meta = {
    "best_model_name": best_name,
    "features": FEATURES,
    "metrics": {k: {m: results[k][m] for m in ["accuracy","precision","recall","f1","roc_auc"]}
                for k in results},
}
with open("models/metadata.json", "w") as f:
    json.dump(meta, f, indent=2)

print(f"   ✅ models/best_model.pkl  ({best_name})")
print(f"   ✅ models/scaler.pkl")
print(f"   ✅ models/metadata.json")
print("\n✅ Training pipeline complete!\n")
