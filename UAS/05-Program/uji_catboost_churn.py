"""
Pengujian sampel: prediksi customer churn dengan CatBoost (IBM Telco).
Hanya CatBoost. Skrip ini versi ringkas dari eksperimen pada paper.

Cara pakai:
    pip install catboost scikit-learn pandas matplotlib shap
    python uji_catboost_churn.py --data WA_Fn-UseC_-Telco-Customer-Churn.csv

Opsi:
    --sampel 2000     pakai sampel acak terstratifikasi 2.000 baris (lebih cepat)
    --seed 42         random_state pembagian data (42 = pembagian utama pada paper)
    --keluar hasil    folder untuk gambar dan tabel
"""
import argparse
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import StratifiedKFold, train_test_split

warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="WA_Fn-UseC_-Telco-Customer-Churn.csv")
ap.add_argument("--sampel", type=int, default=0, help="0 = pakai seluruh data")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--keluar", default="hasil")
args = ap.parse_args()
os.makedirs(args.keluar, exist_ok=True)


# ---------------------------------------------------------------- 1. Data
df = pd.read_csv(args.data).drop(columns=["customerID"])
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype(str).str.strip().replace("", np.nan),
                                   errors="coerce")           # 11 baris kosong -> NaN
df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})  # diperlakukan kategorikal
if args.sampel:
    df, _ = train_test_split(df, train_size=args.sampel, stratify=df["Churn"], random_state=args.seed)

y = (df["Churn"] == "Yes").astype(int)
X = df.drop(columns=["Churn"])
kategori = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
print(f"Data: {len(df)} pelanggan, {X.shape[1]} fitur ({len(kategori)} kategorikal), "
      f"churn {y.mean():.1%}")


def isi_median(a, b):
    """Imputasi TotalCharges dengan median data latih (tanpa kebocoran data)."""
    med = a["TotalCharges"].median()
    return a.assign(TotalCharges=a["TotalCharges"].fillna(med)), b.assign(TotalCharges=b["TotalCharges"].fillna(med))


def kategori_ke_object(a):
    a = a.copy()
    for c in kategori:
        a[c] = a[c].astype(object)
    return a


def model(berbobot=True):
    kw = dict(cat_features=kategori, random_seed=args.seed, verbose=0)
    if berbobot:
        kw["auto_class_weights"] = "Balanced"                  # class weight, tanpa resampling
    return CatBoostClassifier(**kw)                            # hiperparameter bawaan


def ukur(yt, p, ambang=0.5):
    yp = (p >= ambang).astype(int)
    return {"Accuracy": accuracy_score(yt, yp), "Precision": precision_score(yt, yp),
            "Recall": recall_score(yt, yp), "F1-score": f1_score(yt, yp),
            "ROC-AUC": roc_auc_score(yt, p)}


# ------------------------------------------------- 2. Pembagian data 80:20
Xtr_r, Xte_r, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=args.seed)
Xtr, Xte = isi_median(Xtr_r, Xte_r)
print(f"Latih {len(Xtr)} | Uji {len(Xte)} (churn uji {int(yte.sum())})")

# ------------------------------------- 3. Validasi silang 5-lipatan (data latih)
cv = []
for a, b in StratifiedKFold(5, shuffle=True, random_state=args.seed).split(Xtr_r, ytr):
    A, B = isi_median(Xtr_r.iloc[a], Xtr_r.iloc[b])
    m = model().fit(kategori_ke_object(A), ytr.iloc[a])
    cv.append(ukur(ytr.iloc[b], m.predict_proba(kategori_ke_object(B))[:, 1]))
cv = pd.DataFrame(cv)
print("\nValidasi silang 5-lipatan (rata-rata ± SD):")
for k in cv.columns:
    print(f"  {k:<10} {cv[k].mean():.3f} ± {cv[k].std():.3f}")

# ------------------------------------------ 4. Pengujian pada data uji
hasil, prob = {}, {}
for nama, bobot in [("Dengan class weight", True), ("Tanpa class weight", False)]:
    m = model(bobot).fit(kategori_ke_object(Xtr), ytr)
    prob[nama] = m.predict_proba(kategori_ke_object(Xte))[:, 1]
    hasil[nama] = ukur(yte, prob[nama])
    if bobot:
        model_utama = m
tabel = pd.DataFrame(hasil).T.round(3)
print("\nHasil pada data uji (ambang 0,5):")
print(tabel.to_string())
tabel.to_csv(f"{args.keluar}/hasil_uji.csv")

cm = confusion_matrix(yte, (prob["Dengan class weight"] >= 0.5).astype(int))
print("\nMatriks konfusi (dengan class weight)  [[TN FP] [FN TP]]:")
print(cm)

# --------------------------------------------------- 5. Gambar ROC + konfusi
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
fpr, tpr, _ = roc_curve(yte, prob["Dengan class weight"])
ax[0].plot(fpr, tpr, label=f"CatBoost (AUC = {hasil['Dengan class weight']['ROC-AUC']:.3f})")
ax[0].plot([0, 1], [0, 1], "--", color="gray", label="Acak")
ax[0].set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="(a) Kurva ROC")
ax[0].legend(loc="lower right")
ax[1].imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        ax[1].text(j, i, cm[i, j], ha="center", va="center",
                   color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
ax[1].set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Tidak churn", "Churn"],
          yticklabels=["Tidak churn", "Churn"], xlabel="Kelas prediksi", ylabel="Kelas aktual",
          title="(b) Matriks konfusi")
fig.tight_layout()
fig.savefig(f"{args.keluar}/roc_konfusi.png", dpi=200)

# ------------------------------------------- 6. SHAP (rata-rata |SHAP|, 10 teratas)
sv = model_utama.get_feature_importance(Pool(kategori_ke_object(Xte), cat_features=kategori), type="ShapValues")
penting = pd.Series(np.abs(sv[:, :-1]).mean(0), index=Xte.columns).sort_values(ascending=False)
print("\n10 faktor teratas menurut rata-rata |SHAP|:")
print(penting.head(10).round(3).to_string())
penting.head(10)[::-1].plot.barh(figsize=(6, 4), color="#D63A55")
plt.xlabel("Rata-rata |SHAP|"); plt.title("Faktor paling berpengaruh")
plt.tight_layout(); plt.savefig(f"{args.keluar}/shap_bar.png", dpi=200)
print(f"\nGambar dan tabel disimpan di folder '{args.keluar}/'.")
