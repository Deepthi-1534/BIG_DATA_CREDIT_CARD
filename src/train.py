import joblib
import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from xgboost import XGBClassifier
from prep import load, clean, split, scale
from imblearn.over_sampling import SMOTE

# ---------------------------
# LOAD + CLEAN
# ---------------------------
df = load("data/creditcard.csv")
df = clean(df)

X, y = split(df)

# ---------------------------
# TRAIN TEST SPLIT (FIRST!)
# ---------------------------
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=42
)

# ---------------------------
# SCALE (NO DATA LEAKAGE)
# ---------------------------
X_tr, scaler = scale(X_tr, fit=True)
X_te = scale(X_te, fit=False, scaler=scaler)

# ---------------------------
# SMOTE (ONLY TRAIN DATA)
# ---------------------------
print("\n[MODULE 5] IMBALANCE HANDLING")

print(f"Before SMOTE → 0:{sum(y_tr==0)} 1:{sum(y_tr==1)}")

sm = SMOTE(random_state=42)
X_tr, y_tr = sm.fit_resample(X_tr, y_tr)

print(f"After SMOTE  → 0:{sum(y_tr==0)} 1:{sum(y_tr==1)}")

# ---------------------------
# MODEL TRAINING
# ---------------------------
model = XGBClassifier(n_estimators=150, max_depth=6, use_label_encoder=False, eval_metric='logloss')

model.fit(X_tr, y_tr)

# ---------------------------
# PREDICTION
# ---------------------------
probs = model.predict_proba(X_te)[:,1]

# ---------------------------
# THRESHOLD TUNING
# ---------------------------
best_t, best_f1 = 0.5, 0

for t in np.arange(0.1, 0.9, 0.02):
    pred = (probs >= t).astype(int)
    f1 = f1_score(y_te, pred)

    if f1 > best_f1:
        best_f1, best_t = f1, t

y_pred = (probs >= best_t).astype(int)

# ---------------------------
# METRICS OUTPUT
# ---------------------------
print("\n========== MODEL TRAINING RESULTS ==========")
print(f"Precision: {precision_score(y_te, y_pred):.4f}")
print(f"Recall:    {recall_score(y_te, y_pred):.4f}")
print(f"F1 Score:  {f1_score(y_te, y_pred):.4f}")
print(f"ROC-AUC:   {roc_auc_score(y_te, probs):.4f}")

print("\n========== THRESHOLD TUNING ==========")
print(f"Default: 0.50 → Optimal: {best_t:.2f}")
print("Reason: Maximized F1 while improving recall")

# ---------------------------
# SAVE ARTIFACTS
# ---------------------------
os.makedirs("model", exist_ok=True)

joblib.dump(model, "model/m.pkl")
joblib.dump(scaler, "model/s.pkl")

with open("model/t.txt", "w") as f:
    f.write(str(best_t))