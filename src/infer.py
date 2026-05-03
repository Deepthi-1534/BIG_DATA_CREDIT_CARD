import joblib
import numpy as np

m = joblib.load("D:/CREDIT_CARD/model/m.pkl")
s = joblib.load("D:/CREDIT_CARD/model/s.pkl")
T = float(open("D:/CREDIT_CARD/model/t.txt").read())

def predict_row(d, tx_id=None):
    x = np.array(list(d.values())).reshape(1,-1)
    x[0][-1] = s.transform([[x[0][-1]]])[0][0]

    p = m.predict_proba(x)[0][1]
    y = int(p >= T)

    label = "FRAUD" if y else "NORMAL"
    print(f"[INFER] Tx {tx_id} → {label} ({p:.2f})")

    return y, p