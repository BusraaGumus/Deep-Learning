# Diyabet DNN Ödev 2

Bu proje, Drive'daki `deep1.py` başlangıç uygulamasını ve ödevde istenen beş değişikliği ayrı deneyler hâlinde karşılaştırır:

1. `drop_first=True` yerine `drop_first=False`
2. Tek eğitim yerine 5-fold eğitim/ensemble
3. `StandardScaler` kullanmama
4. Son katmanda tek nöronlu `sigmoid` yerine, yönergede yazdığı hâliyle tek nöronlu `softmax`
5. `binary_crossentropy` yerine `MSE`

Her deney aynı stratified test kümesinde Confusion Matrix, F1, AUC, Precision, Specificity ve Recall ile değerlendirilir.

## Çalıştırma

VS Code terminalinde:

```bash
cd /Users/busragumus/Documents/DeepL/w10/diyabet_dnn_odev
python3 diyabet_dnn_odev.py
```

Hızlı kontrol için:

```bash
python3 diyabet_dnn_odev.py --max-rows 10000 --epochs 1 --output-dir hizli_sonuclar
```

Varsayılan tam çalışma 100.000 satırın tamamını, 10 epoch ve batch size 64 ile kullanır. Sonuçlar `sonuclar/` altına yazılır.

## Notlar

- Kod, veri sızıntısını önlemek için scaler'i yalnızca ilgili eğitim parçası üzerinde fit eder.
- 5-fold deneyinin beş modeli de dışarıda tutulan aynı test kümesinde değerlendirilir; böylece confusion matrix sayıları diğer deneylerle karşılaştırılabilir.
- Tek çıkış nöronlu softmax her zaman 1 ürettiği için bilerek kötü bir deneydir. Ödevde verilen değişikliğin neden ikili sınıflandırmaya uygun olmadığını sonuçlar açıkça gösterir.
- Bu bilgisayardaki mevcut TensorFlow/Protobuf kombinasyonu için TensorFlow'un sunduğu geçici sürüm-kontrol bayrağı kod içinde ayarlanır. Yeni paket kurulmaz.
