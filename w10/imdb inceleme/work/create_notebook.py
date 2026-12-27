from pathlib import Path

import nbformat as nbf


OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs"
NOTEBOOK_PATH = OUTPUT_DIR / "IMDb_Duygu_Analizi_TensorFlow.ipynb"

nb = nbf.v4.new_notebook()
nb["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3 (IMDb TensorFlow)",
        "language": "python",
        "name": "python3",
    },
    "language_info": {"name": "python", "version": "3.12"},
}

cells = []

cells.append(nbf.v4.new_markdown_cell(r"""# IMDb Film Yorumlarında İkili Duygu Sınıflandırması

Bu projede Kaggle'dan indirilen **IMDb Dataset** kullanılarak İngilizce film yorumları iki sınıfa ayrılır:

- **Girdi (X):** Serbest biçimli İngilizce film yorumu (`review` sütunu)
- **Çıktı (y):** Duygu etiketi (`sentiment` sütunu): `negative = 0`, `positive = 1`

Notebook; veri keşfi, veri temizleme, veri sızıntısını önleyen bölme, metin vektörleştirme, dört farklı Keras modeli, gerçek eğitim, test metrikleri, confusion matrix'ler ve eğitim/doğrulama grafiklerini içerir.

> **Önemli:** Orijinal ZIP/CSV değiştirilmez. Veriler bellekte işlenir. Yinelenen kayıtların kaldırılması yalnızca çalışma DataFrame'i üzerinde yapılır."""))

cells.append(nbf.v4.new_markdown_cell(r"""## 1. Kütüphaneler ve tekrar üretilebilirlik

Rastgele tohum (`SEED`) sabitlenerek veri bölme ve model başlangıç ağırlıklarının mümkün olduğunca tekrar üretilebilir olması sağlanır. TensorFlow bu bilgisayarda CPU üzerinde çalışır."""))

cells.append(nbf.v4.new_code_cell(r'''# Standart kütüphaneler: dosya yolları, düzenli ifadeler ve çalışma ortamı bilgisi
from pathlib import Path
import os
import re
import sys
import time
import html
import platform
import importlib.metadata as metadata

# Veri işleme ve görselleştirme kütüphaneleri
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Veri bölme ve değerlendirme metrikleri
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# Derin öğrenme kütüphaneleri
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Sonuçların her çalıştırmada olabildiğince benzer olması için sabit tohum kullanılır.
SEED = 42
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

# Grafiklerin okunaklı ve Türkçe açıklamalara uygun görünmesi sağlanır.
sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.max_colwidth", 120)

print(f"Python: {sys.version.split()[0]}")
print(f"İşletim sistemi: {platform.platform()}")
print(f"TensorFlow: {tf.__version__}")
print(f"Keras: {keras.__version__}")
print(f"Kullanılabilir TensorFlow aygıtları: {tf.config.list_physical_devices()}")'''))

cells.append(nbf.v4.new_code_cell(r'''# Projede kullanılan temel paketlerin kurulu olup olmadığını ve sürümlerini kontrol ederiz.
gerekli_paketler = [
    "tensorflow", "keras", "pandas", "numpy", "scikit-learn",
    "matplotlib", "seaborn", "nbformat"
]

paket_durumu = []
for paket in gerekli_paketler:
    try:
        surum = metadata.version(paket)
        paket_durumu.append({"Paket": paket, "Durum": "Kurulu", "Sürüm": surum})
    except metadata.PackageNotFoundError:
        paket_durumu.append({"Paket": paket, "Durum": "Eksik", "Sürüm": "-"})

paket_df = pd.DataFrame(paket_durumu)
display(paket_df)

if (paket_df["Durum"] == "Eksik").any():
    raise RuntimeError("Eksik paket var. requirements.txt içindeki paketleri kurun.")
print("Kütüphane kontrolü başarılı.")'''))

cells.append(nbf.v4.new_markdown_cell(r"""## 2. IMDb verisini yükleme

İlk çalıştırmada 50.000 film yorumunu [Kaggle’dan](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) indiriyoruz. Keras, arşivin SHA-256 değerini kontrol ederek aynı veriyle çalıştığımızı doğrular. Sonraki çalıştırmalarda kayıtlı kopyayı kullanır.

Çevrimdışı çalışmak için orijinal ZIP dosyasını defteri çalıştırdığınız klasöre `imdb.zip` adıyla koyabilirsiniz."""))

cells.append(nbf.v4.new_code_cell(r'''# Önce yerel arşive bak, yoksa Keras önbelleğini kullan.
import hashlib

adres = "https://www.kaggle.com/api/v1/datasets/download/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews"
sha256 = "73a235bc5fc4df57bb5d517afa480fe6bfd4e2afc25dc5e5867fc87f2d25614d"
veri_yolu = Path("imdb.zip")

if veri_yolu.is_file():
    with veri_yolu.open("rb") as dosya:
        if hashlib.file_digest(dosya, "sha256").hexdigest() != sha256:
            raise ValueError("imdb.zip beklenen arşivle eşleşmiyor. Orijinal Kaggle ZIP dosyasını kullanın.")
else:
    # Bazı Python kurulumlarında varsayılan SSL sertifika dosyası eksiktir.
    import ssl
    import certifi

    sertifika_ekle = not ssl.get_default_verify_paths().cafile and "SSL_CERT_FILE" not in os.environ
    if sertifika_ekle:
        os.environ["SSL_CERT_FILE"] = certifi.where()
    try:
        veri_yolu = Path(keras.utils.get_file(
            "imdb-50k-reviews.zip", origin=adres, file_hash=sha256, hash_algorithm="sha256"
        ))
    except Exception as hata:
        raise RuntimeError(
            "IMDb arşivi indirilemedi veya doğrulanamadı. Yukarıdaki Kaggle bağlantısından "
            "orijinal ZIP dosyasını indirip çalışma klasörüne imdb.zip adıyla koyun."
        ) from hata
    finally:
        if sertifika_ekle:
            os.environ.pop("SSL_CERT_FILE", None)

df_orijinal = pd.read_csv(veri_yolu)
print(f"Veri boyutu: {df_orijinal.shape[0]:,} satır x {df_orijinal.shape[1]} sütun")
display(df_orijinal.head(3))'''))

cells.append(nbf.v4.new_markdown_cell(r"""## 3. Girdi ve çıktı değerlerinin ayrıntılı incelenmesi

Önce şema, veri tipleri, eksik değerler, sınıf dağılımı ve tekrarlar incelenir. Ardından karakter ve sözcük uzunlukları hesaplanır. Bu istatistikler, metinleri kaç sözcükle sınırlayacağımıza karar vermeye yardımcı olur."""))

cells.append(nbf.v4.new_code_cell(r'''# Beklenen iki sütunun gerçekten mevcut olduğunu doğrularız.
beklenen_sutunlar = {"review", "sentiment"}
eksik_sutunlar = beklenen_sutunlar - set(df_orijinal.columns)
if eksik_sutunlar:
    raise ValueError(f"Beklenen sütunlar eksik: {eksik_sutunlar}")

print("Sütun veri tipleri:")
display(df_orijinal.dtypes.rename("Veri tipi").to_frame())

print("Eksik değer sayıları:")
display(df_orijinal.isna().sum().rename("Eksik değer").to_frame())

print("Çıktı sınıflarının dağılımı:")
sinif_dagilimi = df_orijinal["sentiment"].value_counts().rename_axis("Duygu").to_frame("Adet")
sinif_dagilimi["Oran (%)"] = 100 * sinif_dagilimi["Adet"] / len(df_orijinal)
display(sinif_dagilimi)

tam_tekrar = int(df_orijinal.duplicated().sum())
yorum_tekrari = int(df_orijinal["review"].duplicated().sum())
print(f"Tam yinelenen satır sayısı: {tam_tekrar}")
print(f"Yinelenen yorum sayısı: {yorum_tekrari}")'''))

cells.append(nbf.v4.new_code_cell(r'''# Yorum uzunluklarını karakter ve boşlukla ayrılmış sözcük sayısı olarak ölçeriz.
uzunluk_df = pd.DataFrame({
    "Karakter sayısı": df_orijinal["review"].str.len(),
    "Sözcük sayısı": df_orijinal["review"].str.split().str.len(),
})

display(uzunluk_df.describe(percentiles=[0.50, 0.90, 0.95, 0.99]).round(2))

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
sns.histplot(uzunluk_df["Sözcük sayısı"], bins=60, ax=axes[0], color="#4472C4")
axes[0].set_xlim(0, 1200)
axes[0].set_title("Yorumların Sözcük Uzunluğu Dağılımı")
axes[0].set_xlabel("Sözcük sayısı")

sns.countplot(data=df_orijinal, x="sentiment", hue="sentiment", legend=False, ax=axes[1], palette="Set2")
axes[1].set_title("Olumlu ve Olumsuz Sınıf Dağılımı")
axes[1].set_xlabel("Duygu")
axes[1].set_ylabel("Yorum sayısı")
plt.tight_layout()
plt.show()'''))

cells.append(nbf.v4.new_markdown_cell(r"""### İlk incelemenin yorumu

- Veri seti 50.000 satır ve iki sütundan oluşur.
- Sınıflar dengelidir; bu nedenle accuracy tek başına yanıltıcı olma riski daha düşüktür. Yine de Precision, Recall ve F1-score da raporlanır.
- Eksik değer yoktur.
- Yinelenen yorumlar farklı veri bölümlerine düşerse model aynı metni hem eğitimde hem testte görebilir. Bu **veri sızıntısıdır**. Bu yüzden tekrarlar yalnızca çalışma kopyasında kaldırılır.
- HTML satır sonları (`<br />`) ve noktalama işaretleri metin ön işleme katmanında temizlenir."""))

cells.append(nbf.v4.new_markdown_cell(r"""## 4. Veri ön işleme

İşlem sırası:

1. Orijinal DataFrame'in bağımsız bir kopyası oluşturulur.
2. Eksik metin/etiketler varsa kaldırılır.
3. Aynı yorumun tekrarları kaldırılır.
4. Etiketler `negative → 0`, `positive → 1` biçiminde sayısallaştırılır.
5. Veri `%80 eğitim`, `%10 doğrulama`, `%10 test` olarak **stratified** bölünür.
6. `TextVectorization` yalnızca eğitim yorumlarına adapte edilir. Böylece doğrulama/test sözcüklerinden bilgi sızmaz.
7. Metinler küçük harfe çevrilir; HTML etiketleri ve noktalama işaretleri temizlenir; en sık 15.000 sözcükten bir sözlük ve 250 token uzunluğunda diziler oluşturulur."""))

cells.append(nbf.v4.new_code_cell(r'''# Orijinal DataFrame korunur; tüm değişiklikler bu kopyada yapılır.
df = df_orijinal.copy(deep=True)

# Gerekirse boş kayıtları kaldırır, metinleri string'e dönüştürür ve kenar boşluklarını temizleriz.
df = df.dropna(subset=["review", "sentiment"]).copy()
df["review"] = df["review"].astype(str).str.strip()
df["sentiment"] = df["sentiment"].astype(str).str.strip().str.lower()
df = df[df["review"].str.len() > 0].copy()

# Veri sızıntısını engellemek için aynı yorumun yalnızca ilk örneğini tutarız.
onceki_satir = len(df)
df = df.drop_duplicates(subset=["review"], keep="first").reset_index(drop=True)
print(f"Çalışma kopyasından kaldırılan tekrar: {onceki_satir - len(df):,}")

# İkili sınıflandırma etiketleri sayısal değerlere dönüştürülür.
etiket_haritasi = {"negative": 0, "positive": 1}
df["label"] = df["sentiment"].map(etiket_haritasi)
if df["label"].isna().any():
    bilinmeyen = df.loc[df["label"].isna(), "sentiment"].unique()
    raise ValueError(f"Bilinmeyen duygu etiketi bulundu: {bilinmeyen}")
df["label"] = df["label"].astype("int32")

display(df[["review", "sentiment", "label"]].head(3))
print(f"Temiz çalışma verisi boyutu: {df.shape}")'''))

cells.append(nbf.v4.new_code_cell(r'''# Önce %20'lik geçici doğrulama+test bölümü ayrılır.
X_egitim, X_gecici, y_egitim, y_gecici = train_test_split(
    df["review"],
    df["label"],
    test_size=0.20,
    random_state=SEED,
    stratify=df["label"],
)

# Geçici bölüm iki eşit parçaya ayrılır: toplam verinin %10'u doğrulama, %10'u test olur.
X_dogrulama, X_test, y_dogrulama, y_test = train_test_split(
    X_gecici,
    y_gecici,
    test_size=0.50,
    random_state=SEED,
    stratify=y_gecici,
)

# Keras'a uygun NumPy dizileri oluşturulur.
# Keras 3, NumPy'nin sabit uzunluklu Unicode dtype'ını (örn. ``<U13704``)
# giriş türü olarak kabul etmez. Python string nesnelerini taşıyan object dizisi kullanılır.
X_egitim = X_egitim.astype(str).to_numpy(dtype=object)
X_dogrulama = X_dogrulama.astype(str).to_numpy(dtype=object)
X_test = X_test.astype(str).to_numpy(dtype=object)
y_egitim = y_egitim.to_numpy(dtype=np.int32)
y_dogrulama = y_dogrulama.to_numpy(dtype=np.int32)
y_test = y_test.to_numpy(dtype=np.int32)

bolum_ozeti = pd.DataFrame({
    "Bölüm": ["Eğitim", "Doğrulama", "Test"],
    "Örnek sayısı": [len(X_egitim), len(X_dogrulama), len(X_test)],
    "Pozitif oranı": [y_egitim.mean(), y_dogrulama.mean(), y_test.mean()],
})
display(bolum_ozeti.style.format({"Pozitif oranı": "{:.3f}"}))'''))

cells.append(nbf.v4.new_code_cell(r'''# HTML etiketlerini kaldıran ve Keras'ın varsayılan temizlemesini uygulayan özel fonksiyon.
@tf.keras.utils.register_keras_serializable()
def metni_standartlastir(girdi):
    kucuk_harf = tf.strings.lower(girdi)
    htmlsiz = tf.strings.regex_replace(kucuk_harf, r"<br\s*/?>", " ")
    htmlsiz = tf.strings.regex_replace(htmlsiz, r"<[^>]+>", " ")
    # Harf, rakam ve kesme işareti dışındaki karakterleri boşlukla değiştiririz.
    temiz = tf.strings.regex_replace(htmlsiz, r"[^a-z0-9']+", " ")
    return tf.strings.regex_replace(temiz, r"\s+", " ")

MAKS_KELIME = 15_000       # Sözlükte tutulacak en sık sözcük sayısı
DIZI_UZUNLUGU = 250        # Her yorumun sabit token uzunluğu
EMBEDDING_BOYUTU = 48      # Her sözcüğü temsil eden öğrenilebilir vektör boyutu

vektorlestirici = layers.TextVectorization(
    max_tokens=MAKS_KELIME,
    output_mode="int",
    output_sequence_length=DIZI_UZUNLUGU,
    standardize=metni_standartlastir,
    name="metin_vektorlestirme",
)

# Çok önemli: sözlük yalnızca eğitim metinlerinden öğrenilir.
vektorlestirici.adapt(X_egitim)
gercek_sozluk_boyutu = len(vektorlestirici.get_vocabulary())
print(f"Öğrenilen sözlük boyutu: {gercek_sozluk_boyutu:,}")
print("İlk 20 token:", vektorlestirici.get_vocabulary()[:20])

# Dönüşümü somut olarak görmek için bir örnek gösterilir.
ornek_metin = X_egitim[0]
ornek_tokenlar = vektorlestirici(tf.constant([ornek_metin]))[0].numpy()
print("\nHam yorum (ilk 300 karakter):\n", ornek_metin[:300])
print("\nİlk 30 sayısal token:\n", ornek_tokenlar[:30])'''))

cells.append(nbf.v4.new_markdown_cell(r"""## 5. Dört farklı yapay sinir ağı modeli

Tüm modeller aynı giriş, sözlük, eğitim/doğrulama/test kümeleri, optimizer ve erken durdurma yaklaşımını kullanır.

| Model | Temel yapı | Gizli aktivasyon | Dropout | Amaç |
|---|---|---|---:|---|
| Model 1 | Embedding → GlobalAveragePooling → Dense(32) | ReLU | 0.20 | Basit ve hızlı başlangıç modeli |
| Model 2 | Embedding → GlobalAveragePooling → Dense(64) → Dense(32) | tanh | 0.40 / 0.30 | Daha derin tam bağlı ağ ve daha güçlü düzenlileştirme |
| Model 3 | Embedding → Conv1D → GlobalMaxPooling → Dense(32) | ReLU | 0.30 | Yerel sözcük kalıplarını (n-gram benzeri) yakalama |
| Model 4 | Embedding → SpatialDropout → 2×SeparableConv1D → Dense(64) | ELU | 0.20 / 0.50 | Daha derin, parametre-verimli evrişim ve güçlü Dropout |

Çıkış katmanı bütün modellerde tek nöron ve `sigmoid` aktivasyonu kullanır; çünkü çıktı iki olasılıktan (`0/1`) biridir."""))

cells.append(nbf.v4.new_code_cell(r'''# Her modelin ortak giriş, vektörleştirme ve embedding bölümünü hazırlayan yardımcı fonksiyon.
def ortak_giris():
    metin_girdisi = keras.Input(shape=(), dtype=tf.string, name="yorum")
    tokenlar = vektorlestirici(metin_girdisi)
    gomulu = layers.Embedding(
        input_dim=gercek_sozluk_boyutu,
        output_dim=EMBEDDING_BOYUTU,
        mask_zero=False,
        name="embedding",
    )(tokenlar)
    return metin_girdisi, gomulu


def model_1_olustur():
    """Az katmanlı, ReLU ve düşük Dropout kullanan temel model."""
    girdi, x = ortak_giris()
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(0.20)(x)
    cikti = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(girdi, cikti, name="Model_1_Basit_ReLU")


def model_2_olustur():
    """İki Dense katmanı, tanh ve daha yüksek Dropout kullanan model."""
    girdi, x = ortak_giris()
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(64, activation="tanh")(x)
    x = layers.Dropout(0.40)(x)
    x = layers.Dense(32, activation="tanh")(x)
    x = layers.Dropout(0.30)(x)
    cikti = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(girdi, cikti, name="Model_2_Derin_Tanh")


def model_3_olustur():
    """Bir boyutlu evrişimle kısa sözcük kalıplarını öğrenen model."""
    girdi, x = ortak_giris()
    x = layers.Conv1D(64, kernel_size=5, activation="relu", padding="same")(x)
    x = layers.GlobalMaxPooling1D()(x)
    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(0.30)(x)
    cikti = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(girdi, cikti, name="Model_3_CNN_ReLU")


def model_4_olustur():
    """İki ayrılabilir evrişim, ELU ve yüksek Dropout kullanan derin model."""
    girdi, x = ortak_giris()
    x = layers.SpatialDropout1D(0.20)(x)
    x = layers.SeparableConv1D(64, kernel_size=5, activation="elu", padding="same")(x)
    x = layers.SeparableConv1D(64, kernel_size=3, activation="elu", padding="same")(x)
    x = layers.GlobalMaxPooling1D()(x)
    x = layers.Dense(64, activation="elu")(x)
    x = layers.Dropout(0.50)(x)
    cikti = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(girdi, cikti, name="Model_4_Derin_CNN_ELU")


model_uretici = {
    "Model 1 - Basit ReLU": model_1_olustur,
    "Model 2 - Derin tanh": model_2_olustur,
    "Model 3 - CNN ReLU": model_3_olustur,
    "Model 4 - Derin CNN ELU": model_4_olustur,
}

# Modellerin katman ve parametre yapılarını eğitimden önce gösteririz.
for ad, uretici in model_uretici.items():
    print("\n" + "=" * 90)
    print(ad)
    gecici_model = uretici()
    gecici_model.summary()
    del gecici_model'''))

cells.append(nbf.v4.new_markdown_cell(r"""## 6. Modellerin gerçek eğitimi

- Kayıp fonksiyonu: `binary_crossentropy`
- Optimizer: `Adam`
- En fazla epoch: 5
- `EarlyStopping`: doğrulama kaybı iki epoch iyileşmezse durur ve en iyi ağırlıkları geri yükler.
- `ReduceLROnPlateau`: doğrulama kaybı durakladığında öğrenme oranını düşürür.

Her model test kümesini eğitim sırasında görmez. Test metrikleri yalnızca eğitim bittikten sonra hesaplanır."""))

cells.append(nbf.v4.new_code_cell(r'''MAKS_EPOCH = 5
BATCH_BOYUTU = 256

modeller = {}
gecmisler = {}
sonuclar = []
tahminler = {}

for model_adi, uretici in model_uretici.items():
    print("\n" + "#" * 100)
    print(f"EĞİTİLİYOR: {model_adi}")
    print("#" * 100)

    # Her model aynı optimizer ayarları ve kayıp fonksiyonuyla derlenir.
    model = uretici()
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    # Callback nesneleri her model için yeniden oluşturulur; durumları modeller arasında taşınmaz.
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=2,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=1,
            min_lr=1e-5,
            verbose=1,
        ),
    ]

    baslangic = time.perf_counter()
    history = model.fit(
        X_egitim,
        y_egitim,
        validation_data=(X_dogrulama, y_dogrulama),
        epochs=MAKS_EPOCH,
        batch_size=BATCH_BOYUTU,
        callbacks=callbacks,
        verbose=2,
    )
    egitim_suresi = time.perf_counter() - baslangic

    # Test kaybı Keras ile, sınıf metrikleri ise sabit 0.5 eşiğiyle sklearn üzerinden hesaplanır.
    test_loss, _ = model.evaluate(X_test, y_test, batch_size=BATCH_BOYUTU, verbose=0)
    olasilik = model.predict(X_test, batch_size=BATCH_BOYUTU, verbose=0).ravel()
    sinif_tahmini = (olasilik >= 0.5).astype(np.int32)

    metrikler = {
        "Model": model_adi,
        "Accuracy": accuracy_score(y_test, sinif_tahmini),
        "Loss": float(test_loss),
        "Precision": precision_score(y_test, sinif_tahmini, zero_division=0),
        "Recall": recall_score(y_test, sinif_tahmini, zero_division=0),
        "F1-score": f1_score(y_test, sinif_tahmini, zero_division=0),
        "Epoch": len(history.history["loss"]),
        "Süre (sn)": egitim_suresi,
        "Parametre": model.count_params(),
    }

    modeller[model_adi] = model
    gecmisler[model_adi] = history.history
    tahminler[model_adi] = sinif_tahmini
    sonuclar.append(metrikler)

    print(f"\n{model_adi} test sonuçları:")
    print(pd.Series(metrikler).to_string())

sonuc_df = pd.DataFrame(sonuclar).sort_values("F1-score", ascending=False).reset_index(drop=True)
display(sonuc_df.style.format({
    "Accuracy": "{:.4f}", "Loss": "{:.4f}", "Precision": "{:.4f}",
    "Recall": "{:.4f}", "F1-score": "{:.4f}", "Süre (sn)": "{:.1f}",
    "Parametre": "{:,}",
}).background_gradient(subset=["Accuracy", "Precision", "Recall", "F1-score"], cmap="Greens"))'''))

cells.append(nbf.v4.new_markdown_cell(r"""## 7. Eğitim ve doğrulama grafikleri

Eğitim ve doğrulama eğrileri arasındaki fark modelin genelleme davranışını gösterir:

- Eğitim başarısı artarken doğrulama başarısı düşüyorsa **overfitting (aşırı öğrenme)** olabilir.
- Her ikisi de düşük kalıyorsa model yetersiz öğreniyor olabilir.
- Doğrulama kaybının en düşük olduğu nokta genellikle en iyi ağırlıkları temsil eder."""))

cells.append(nbf.v4.new_code_cell(r'''# Her model için accuracy ve loss eğrilerini yan yana çizeriz.
fig, axes = plt.subplots(len(gecmisler), 2, figsize=(14, 4 * len(gecmisler)))

for satir, (model_adi, history) in enumerate(gecmisler.items()):
    epochlar = range(1, len(history["loss"]) + 1)

    axes[satir, 0].plot(epochlar, history["accuracy"], marker="o", label="Eğitim")
    axes[satir, 0].plot(epochlar, history["val_accuracy"], marker="o", label="Doğrulama")
    axes[satir, 0].set_title(f"{model_adi} - Accuracy")
    axes[satir, 0].set_xlabel("Epoch")
    axes[satir, 0].set_ylabel("Accuracy")
    axes[satir, 0].legend()

    axes[satir, 1].plot(epochlar, history["loss"], marker="o", label="Eğitim")
    axes[satir, 1].plot(epochlar, history["val_loss"], marker="o", label="Doğrulama")
    axes[satir, 1].set_title(f"{model_adi} - Loss")
    axes[satir, 1].set_xlabel("Epoch")
    axes[satir, 1].set_ylabel("Binary cross-entropy")
    axes[satir, 1].legend()

plt.tight_layout()
plt.savefig("egitim_dogrulama_grafikleri.png", dpi=150, bbox_inches="tight")
plt.show()'''))

cells.append(nbf.v4.new_markdown_cell(r"""## 8. Confusion Matrix ve sınıflandırma raporları

Confusion matrix dört tür sonucu gösterir:

- **TN:** Olumsuz yorum doğru biçimde olumsuz tahmin edildi.
- **FP:** Olumsuz yorum yanlışlıkla olumlu tahmin edildi.
- **FN:** Olumlu yorum yanlışlıkla olumsuz tahmin edildi.
- **TP:** Olumlu yorum doğru biçimde olumlu tahmin edildi."""))

cells.append(nbf.v4.new_code_cell(r'''fig, axes = plt.subplots(2, 2, figsize=(12, 10))

for ax, (model_adi, y_tahmin) in zip(axes.ravel(), tahminler.items()):
    cm = confusion_matrix(y_test, y_tahmin)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Olumsuz", "Olumlu"],
        yticklabels=["Olumsuz", "Olumlu"],
        ax=ax,
    )
    ax.set_title(model_adi)
    ax.set_xlabel("Tahmin edilen sınıf")
    ax.set_ylabel("Gerçek sınıf")

plt.tight_layout()
plt.savefig("confusion_matrixler.png", dpi=150, bbox_inches="tight")
plt.show()

# Her modelin precision, recall ve F1 ayrıntısını sınıf bazında yazdırırız.
for model_adi, y_tahmin in tahminler.items():
    print("\n" + "=" * 90)
    print(model_adi)
    print(classification_report(
        y_test,
        y_tahmin,
        target_names=["Olumsuz", "Olumlu"],
        digits=4,
        zero_division=0,
    ))'''))

cells.append(nbf.v4.new_markdown_cell(r"""## 9. Modellerin karşılaştırılması ve en başarılı modelin açıklanması

Ana seçim metriği **F1-score** olarak belirlenmiştir. Veri dengeli olsa da F1, Precision ve Recall arasında denge kurduğu için tek başına Accuracy'den daha kapsamlıdır. Eşitliğe yakın durumda daha düşük test loss tercih edilebilir."""))

cells.append(nbf.v4.new_code_cell(r'''# Başarı metriklerini aynı ölçekte karşılaştırırız.
metrik_sutunlari = ["Accuracy", "Precision", "Recall", "F1-score"]
uzun_sonuc = sonuc_df.melt(
    id_vars="Model",
    value_vars=metrik_sutunlari,
    var_name="Metrik",
    value_name="Değer",
)

plt.figure(figsize=(14, 6))
sns.barplot(data=uzun_sonuc, x="Model", y="Değer", hue="Metrik")
plt.ylim(max(0, uzun_sonuc["Değer"].min() - 0.05), 1.0)
plt.title("Dört Modelin Test Metrikleri")
plt.xlabel("")
plt.ylabel("Skor")
plt.xticks(rotation=15, ha="right")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("model_karsilastirma.png", dpi=150, bbox_inches="tight")
plt.show()

display(sonuc_df.style.format({
    "Accuracy": "{:.4f}", "Loss": "{:.4f}", "Precision": "{:.4f}",
    "Recall": "{:.4f}", "F1-score": "{:.4f}", "Süre (sn)": "{:.1f}",
    "Parametre": "{:,}",
}))'''))

cells.append(nbf.v4.new_code_cell(r'''# Sonuçlara dayalı, otomatik ve tekrar üretilebilir yorum.
en_iyi = sonuc_df.iloc[0]
en_iyi_ad = en_iyi["Model"]

model_aciklamalari = {
    "Model 1 - Basit ReLU": (
        "GlobalAveragePooling tüm yorumun genel sözcük eğilimini özetledi. "
        "Az katman ve düşük Dropout, bu veri üzerinde yeterli temsil gücü sağlarken optimizasyonu kolay tuttu."
    ),
    "Model 2 - Derin tanh": (
        "İki Dense katmanı daha karmaşık doğrusal olmayan ilişkiler öğrendi. "
        "Yüksek Dropout aşırı öğrenmeyi sınırladı; tanh aktivasyonu ise pozitif ve negatif ara temsiller üretti."
    ),
    "Model 3 - CNN ReLU": (
        "Conv1D katmanı, 'not good' veya 'very enjoyable' gibi yerel sözcük kalıplarını yakalayabildi. "
        "GlobalMaxPooling en güçlü duygu sinyallerini seçti ve ReLU eğitimi verimli tuttu."
    ),
    "Model 4 - Derin CNN ELU": (
        "Ardışık separable convolution katmanları daha geniş yerel bağlamları az parametreyle öğrendi. "
        "ELU negatif bölgede de bilgi taşıdı; yüksek Dropout ise derin modelin aşırı öğrenmesini sınırladı."
    ),
}

print("SONUCA DAYALI DEĞERLENDİRME")
print("-" * 80)
print(f"F1-score'a göre en başarılı model: {en_iyi_ad}")
print(f"Accuracy : {en_iyi['Accuracy']:.4f}")
print(f"Loss     : {en_iyi['Loss']:.4f}")
print(f"Precision: {en_iyi['Precision']:.4f}")
print(f"Recall   : {en_iyi['Recall']:.4f}")
print(f"F1-score : {en_iyi['F1-score']:.4f}")
print("\nNeden başarılı?")
print(model_aciklamalari[en_iyi_ad])

# En iyi ve ikinci model arasındaki farkı da sayısal olarak gösteririz.
if len(sonuc_df) > 1:
    fark = sonuc_df.iloc[0]["F1-score"] - sonuc_df.iloc[1]["F1-score"]
    print(f"\nİkinci modele göre F1 farkı: {fark:.4f}")

# Karşılaştırma tablosu daha sonra tekrar kullanılabilsin diye CSV olarak kaydedilir.
sonuc_df.to_csv("model_sonuclari.csv", index=False)
print("\nSonuç tablosu 'model_sonuclari.csv' dosyasına kaydedildi.")'''))

cells.append(nbf.v4.new_markdown_cell(r"""## 10. Yeni bir yorumu olumlu/olumsuz sınıflandırma

Aşağıdaki fonksiyon ham bir İngilizce yorum alır. Ön işleme modelin içinde bulunduğu için kullanıcı ayrıca token üretmek zorunda değildir. Olasılık `0.5` veya üzerindeyse yorum olumlu kabul edilir."""))

cells.append(nbf.v4.new_code_cell(r'''# F1-score'a göre seçilen en iyi eğitilmiş modeli kullanırız.
en_iyi_model = modeller[en_iyi_ad]

def duygu_tahmin_et(yorum):
    """Tek bir yorumu sınıflandırır ve pozitif olasılığıyla birlikte döndürür."""
    # Tek yorum da eğitim verisiyle aynı biçimde object dizisi olarak modele verilir.
    pozitif_olasilik = float(
        en_iyi_model.predict(np.array([yorum], dtype=object), verbose=0)[0, 0]
    )
    etiket = "olumlu" if pozitif_olasilik >= 0.5 else "olumsuz"
    guven = pozitif_olasilik if etiket == "olumlu" else 1 - pozitif_olasilik
    return {
        "yorum": yorum,
        "tahmin": etiket,
        "pozitif_olasilik": round(pozitif_olasilik, 4),
        "tahmin_guveni": round(guven, 4),
    }

ornekler = [
    "This movie was wonderful, moving and beautifully acted.",
    "The plot was boring and the acting was absolutely terrible.",
]

for yorum in ornekler:
    print(duygu_tahmin_et(yorum))'''))

cells.append(nbf.v4.new_markdown_cell(r"""## 11. Sonuç ve öğrenilenler

- Metin verisi doğrudan sinir ağına verilemez; önce standartlaştırma, tokenlaştırma ve sayısal vektörlere dönüştürme gerekir.
- Tekrarların bölme işleminden önce kaldırılması test sonuçlarının yapay biçimde yükselmesini önler.
- Katman sayısı arttıkça modelin kapasitesi artar; fakat bu her zaman daha iyi sonuç anlamına gelmez.
- Dropout aşırı öğrenmeyi azaltabilir, ancak oran çok yüksekse modelin öğrenmesini zorlaştırabilir.
- ReLU hızlı ve güçlü bir varsayılandır; tanh sınırlı çıktı üretir; ELU negatif bölgede de gradyan taşıyabilir.
- CNN tabanlı metin modelleri kısa ve anlamlı sözcük örüntülerini yakalamada etkilidir.
- Nihai model seçimi yalnızca Accuracy ile değil Loss, Precision, Recall, F1-score, confusion matrix, eğitim süresi ve genelleme eğrileri birlikte değerlendirilerek yapılmalıdır."""))

nb["cells"] = cells
nbf.validate(nb)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
nbf.write(nb, NOTEBOOK_PATH)
print(NOTEBOOK_PATH)
