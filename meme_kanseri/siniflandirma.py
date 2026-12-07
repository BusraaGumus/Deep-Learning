"""Wisconsin verisiyle ikili sınıflandırma. --tam ile 30 ek eğitim yapılır."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn import metrics as m
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

SEED = 31
DIZIN = Path(__file__).resolve().parent


def veri_bol(seed):
    X, etiket = load_breast_cancer(return_X_y=True)
    y = 1 - etiket  # Kötü huylu sınıfı pozitif (1) kabul ediyoruz.
    # Önce %30 ayırıp bunu doğrulama ve test için ikiye bölüyoruz.
    x_egitim, x_kalan, y_egitim, y_kalan = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=seed)
    x_dogrulama, x_test, y_dogrulama, y_test = train_test_split(
        x_kalan, y_kalan, test_size=0.50, stratify=y_kalan, random_state=seed)

    # Test verisi ortalamayı ve standart sapmayı etkilememeli.
    olcek = StandardScaler().fit(x_egitim)
    egitim = (olcek.transform(x_egitim), y_egitim)
    dogrulama = (olcek.transform(x_dogrulama), y_dogrulama)
    test = (olcek.transform(x_test), y_test)
    return egitim, dogrulama, test


def optimizer(ad):
    opt = keras.optimizers
    if ad in ["SGD", "Momentum", "Nesterov"]:
        return opt.SGD(0.01, momentum=0.0 if ad == "SGD" else 0.9, nesterov=ad == "Nesterov")
    if ad == "AdamW":
        return opt.AdamW(0.001, weight_decay=0.004)
    return {"Adam": opt.Adam, "RMSprop": opt.RMSprop}[ad](0.001)


def egit(ad, seed, tur):
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    (X, y), dogrulama, (test, gercek) = veri_bol(seed)
    # Az sayıdaki sınıfın hatalarına daha fazla ağırlık veriyoruz.
    agirlik = compute_class_weight("balanced", classes=np.array([0, 1]), y=y)
    model = keras.Sequential([
        keras.Input(shape=(30,)),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer=optimizer(ad), loss="binary_crossentropy")
    dur = keras.callbacks.EarlyStopping(patience=20, restore_best_weights=True)
    azalt = keras.callbacks.ReduceLROnPlateau(patience=8, factor=0.5, min_lr=1e-6)
    gecmis = model.fit(X, y, validation_data=dogrulama, batch_size=32, epochs=tur,
                       callbacks=[dur, azalt], class_weight=dict(enumerate(agirlik)), verbose=0)
    puan = model(test, training=False).numpy().ravel()
    return gercek, puan, gecmis.history


def olc(y, p):
    tahmin = (p >= .5).astype(int)
    tn, fp, fn, tp = m.confusion_matrix(y, tahmin).ravel()
    return {"Doğruluk": m.accuracy_score(y, tahmin), "Dengeli doğruluk": m.balanced_accuracy_score(y, tahmin),
            "Precision": m.precision_score(y, tahmin, zero_division=0), "Recall": tp/(tp+fn),
            "Özgüllük": tn/(tn+fp), "F1": m.f1_score(y, tahmin), "ROC-AUC": m.roc_auc_score(y, p),
            "AP": m.average_precision_score(y, p), "MCC": m.matthews_corrcoef(y, tahmin),
            "Brier": m.brier_score_loss(y, p)}


def guven_araligi(y, p):
    # Bootstrap örnekleminde aynı kayıt birden fazla kez seçilebilir.
    rng = np.random.default_rng(SEED)
    skorlar = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            skorlar.append([m.roc_auc_score(y[i], p[i]), m.f1_score(y[i], p[i] >= .5)])
    return np.percentile(skorlar, [2.5, 97.5], axis=0)


def grafik(y, p, gecmis):
    fig, ax = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
    for k, isim in [("loss", "Eğitim"), ("val_loss", "Doğrulama")]:
        ax[0, 0].plot(np.arange(len(gecmis[k]))+1, gecmis[k], label=isim)
    ax[0, 0].set(title="Kayıp", xlabel="Epoch")
    ax[0, 0].legend()
    m.RocCurveDisplay.from_predictions(y, p, ax=ax[0, 1], name="Adam")
    ax[0, 1].plot([0, 1], [0, 1], "--", color="gray")
    ax[0, 1].set(title="ROC", xlabel="Yanlış pozitif oranı", ylabel="Doğru pozitif oranı")
    m.PrecisionRecallDisplay.from_predictions(y, p, ax=ax[1, 0], name="Adam")
    ax[1, 0].axhline(y.mean(), ls="--", color="gray")
    ax[1, 0].set(title="Kesinlik ve duyarlılık", xlabel="Duyarlılık", ylabel="Kesinlik")
    m.ConfusionMatrixDisplay.from_predictions(y, p >= .5, display_labels=["İyi huylu", "Kötü huylu"],
                                              ax=ax[1, 1], cmap="Blues", colorbar=False)
    ax[1, 1].set(title="Test sonuçları", xlabel="Tahmin", ylabel="Gerçek")
    fig.savefig(DIZIN / "siniflandirma_sonuclari.png", dpi=145)
    plt.close(fig)


def karsilastir():
    satirlar = []
    for ad in ["SGD", "Momentum", "Nesterov", "RMSprop", "Adam", "AdamW"]:
        for seed in range(SEED, SEED+5):
            y, p, _ = egit(ad, seed, 150)
            s = olc(y, p)
            satirlar.append([ad, seed, s["ROC-AUC"], s["F1"]])
            print(ad, seed, round(s["F1"], 4), flush=True)
    tablo = pd.DataFrame(satirlar, columns=["Yöntem", "Seed", "ROC-AUC", "F1"])
    tablo.to_csv(DIZIN / "deneyler.csv", index=False)
    ozet = tablo.groupby("Yöntem")[["ROC-AUC", "F1"]].agg(["mean", "std"])
    print(ozet.round(4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tam", action="store_true", help="Altı optimizer ve beş seed karşılaştır")
    args = parser.parse_args()
    tf.config.experimental.enable_op_determinism()
    y, p, gecmis = egit("Adam", SEED, 200)
    skor = pd.Series(olc(y, p), name="Değer")
    print(skor.round(4), "\nEpoch", len(gecmis["loss"]))
    print(m.confusion_matrix(y, p >= .5))
    skor.to_csv(DIZIN / "metrikler.csv")
    grafik(y, p, gecmis)
    aralik = pd.DataFrame(guven_araligi(y, p), index=["Alt", "Üst"], columns=["ROC-AUC", "F1"])
    print(aralik)
    aralik.to_csv(DIZIN / "guven.csv")
    if args.tam:
        karsilastir()
