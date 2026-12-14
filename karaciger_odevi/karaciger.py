# %% 1. Veriyi tanıma
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import confusion_matrix, roc_auc_score, f1_score, roc_curve

SEED = 31
keras.utils.set_random_seed(SEED)
tf.config.experimental.enable_op_determinism()
klasor = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
sonuclar = klasor / "sonuclar"
sonuclar.mkdir(exist_ok=True)
sutunlar = ["Yaş", "Cinsiyet", "Toplam bilirubin", "Direkt bilirubin",
            "ALP", "ALT", "AST", "Protein", "Albümin", "A/G", "Etiket"]
veri = pd.read_csv(klasor / "veri/ilpd.csv", names=sutunlar)
print("Boyut", veri.shape, "Tekrar", veri.duplicated().sum())
print(veri.head().to_string(index=False))
print("Eksik değerler", veri.isna().sum().to_dict())
print("Ham etiket sayıları", veri.Etiket.value_counts().to_dict())

# %% 2. Eğitim ve test ayrımı
veri = veri.drop_duplicates().copy()
veri["Cinsiyet"] = veri.Cinsiyet.map({"Female": 0, "Male": 1})
X = veri.drop(columns="Etiket")
y = veri.Etiket.map({1: 1, 2: 0})
Xeg, Xtest, yeg, ytest = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=SEED)
print("Eğitim", len(Xeg), "Test", len(Xtest))
print("Eğitim sınıf sayıları", yeg.value_counts().to_dict())

def hazirla():
    # Medyan ve ölçek her eğitim bölümünde yeniden öğrenilir.
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler())

# %% 3. Modeller
def klasik_modeller():
    return {
        "Çoğunluk": DummyClassifier(strategy="most_frequent"),
        "Lojistik": LogisticRegression(max_iter=1000),
        "Naive Bayes": GaussianNB(),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Karar ağacı": DecisionTreeClassifier(random_state=SEED),
        "SVM": SVC(),
        "LDA": LinearDiscriminantAnalysis()
    }

def sinir_agi(x, hedef, degerlendirme):
    # Erken durdurma için yalnızca eğitim bölümünden doğrulama ayır.
    xa, xv, ya, yv = train_test_split(x, hedef, test_size=0.2,
                                       stratify=hedef, random_state=SEED)
    donusum = hazirla()
    a = donusum.fit_transform(xa)
    v = donusum.transform(xv)
    keras.backend.clear_session()
    keras.utils.set_random_seed(SEED)
    model = keras.Sequential([
        keras.Input(shape=(10,)),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    dur = keras.callbacks.EarlyStopping(monitor="val_loss", patience=10,
                                         restore_best_weights=True)
    gecmis = model.fit(a, ya.to_numpy(), validation_data=(v, yv.to_numpy()),
                       epochs=100, batch_size=16, callbacks=[dur], verbose=0)
    puan = model(donusum.transform(degerlendirme), training=False).numpy().ravel()
    return puan, gecmis.history

# %% 4. Aynı ölçütlerle karşılaştırma
def degerlendir(gercek, tahmin, puan):
    tn, fp, fn, tp = confusion_matrix(gercek, tahmin, labels=[0, 1]).ravel()
    duyarlilik = tp / (tp + fn)
    ozgulluk = tn / (tn + fp)
    return {"Doğruluk": (tn + tp) / len(gercek),
            "Dengeli doğruluk": (duyarlilik + ozgulluk) / 2,
            "Precision": tp / max(tp + fp, 1), "Recall": duyarlilik,
            "Özgüllük": ozgulluk, "F1": f1_score(gercek, tahmin),
            "ROC-AUC": roc_auc_score(gercek, puan)}

def karsilastir(x, hedef, kontrol, gercek):
    donusum = hazirla()
    a = donusum.fit_transform(x)
    b = donusum.transform(kontrol)
    puanlar, tahminler = {}, {}
    for ad, model in klasik_modeller().items():
        model.fit(a, hedef)
        tahminler[ad] = model.predict(b)
        # SVM için ROC eğrisinde karar fonksiyonunu kullanıyoruz.
        if ad == "SVM":
            puanlar[ad] = model.decision_function(b)
        else:
            puanlar[ad] = model.predict_proba(b)[:, 1]
    puanlar["YSA"], gecmis = sinir_agi(x, hedef, kontrol)
    tahminler["YSA"] = (puanlar["YSA"] >= 0.5).astype(int)
    tablo = {ad: degerlendir(gercek, tahminler[ad], puanlar[ad]) for ad in puanlar}
    return pd.DataFrame(tablo).T, tahminler, puanlar, gecmis

# %% 5. Eğitim kümesinde beş katlı çapraz doğrulama
bolucu = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
katlar = []
for eg, dog in bolucu.split(Xeg, yeg):
    tablo, _, _, _ = karsilastir(Xeg.iloc[eg], yeg.iloc[eg], Xeg.iloc[dog], yeg.iloc[dog])
    katlar.append(tablo)
tum = pd.concat(katlar, keys=range(1, 6), names=["Kat", "Model"])
tum.to_csv(sonuclar / "katlar.csv")
ozet = tum.groupby("Model")["Dengeli doğruluk"].agg(["mean", "std"])
ozet = ozet.sort_values("mean", ascending=False)
secilen = ozet.index[0]
print(ozet.round(3))
print("Çapraz doğrulamayla seçilen model", secilen)

# %% 6. Ayrılmış test kümesinde son değerlendirme
test, tahminler, puanlar, gecmis = karsilastir(Xeg, yeg, Xtest, ytest)
test.to_csv(sonuclar / "test.csv", index_label="Model")
print(test.round(3).to_string())
print("YSA eğitim turu", len(gecmis["loss"]))

# %% 7. Grafikler
def kaydet(fig, ad):
    fig.tight_layout()
    fig.savefig(sonuclar / ad, dpi=130, bbox_inches="tight")
    if "__file__" not in globals():
        plt.show()
    plt.close(fig)

mavi, yesil = "#214971", "#008574"
fig, ax = plt.subplots(figsize=(6, 2.5))
ax.barh(["Etiket 0", "Etiket 1"], yeg.value_counts().sort_index(), color=[mavi, yesil])
ax.set_title("Eğitim verisi • Sınıf başına kayıt sayısı")
kaydet(fig, "sinif.png")

fig, ax = plt.subplots(figsize=(7, 5))
renk = ax.imshow(Xeg.corr(), cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(10), X.columns, rotation=55, ha="right")
ax.set_yticks(range(10), X.columns)
ax.set_title("Eğitim verisi • Pearson korelasyonu")
fig.colorbar(renk, ax=ax)
kaydet(fig, "korelasyon.png")

fig, eksenler = plt.subplots(1, 2, figsize=(9, 3))
for ax, ad, baslik in zip(eksenler, ["loss", "accuracy"], ["Kayıp", "Doğruluk"]):
    for onek, isim, renk in [("", "Eğitim", mavi), ("val_", "Doğrulama", yesil)]:
        seri = gecmis[onek + ad]
        ax.plot(range(1, len(seri)+1), seri, label=isim, color=renk)
    ax.set(title=baslik, xlabel="Epoch")
    ax.legend()
kaydet(fig, "egitim.png")

fig, eksenler = plt.subplots(2, 4, figsize=(10, 5))
for ax, (ad, tahmin) in zip(eksenler.flat, tahminler.items()):
    matris = confusion_matrix(ytest, tahmin)
    ax.imshow(matris, cmap="Blues", vmin=0, vmax=ytest.value_counts().max())
    ax.set(title=ad, xticks=[0, 1], yticks=[0, 1])
    for (i, j), sayi in np.ndenumerate(matris):
        ax.text(j, i, sayi, ha="center", va="center", color="white" if sayi>40 else mavi)
fig.suptitle("Test • Satır = gerçek, sütun = tahmin")
kaydet(fig, "matris.png")

fig, ax = plt.subplots(figsize=(7, 4))
for ad, puan in puanlar.items():
    fp, tp, _ = roc_curve(ytest, puan)
    ax.plot(fp, tp, label=ad)
ax.set(title="Test • ROC eğrileri", xlabel="Yanlış pozitif oranı", ylabel="Doğru pozitif oranı")
ax.legend(loc="center left", bbox_to_anchor=(1, .5))
kaydet(fig, "roc.png")

fig, ax = plt.subplots(figsize=(8, 4))
ax.barh(ozet.index, ozet["mean"], xerr=ozet["std"], color=mavi, capsize=3)
ax.invert_yaxis()
ax.set(xlim=(0, 1), title="Dengeli doğruluk • 5 kat ortalaması ± standart sapma")
kaydet(fig, "modeller.png")
