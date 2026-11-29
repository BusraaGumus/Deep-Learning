# Ödev 2: Diyabet Tahmini için DNN Karşılaştırması

## Yöntem

- Veri sayısı: **100,000**
- Tüm deneylerde aynı stratified %80 eğitim / %20 test ayrımı kullanıldı.
- Eğitim: **10 epoch**, batch size **64**, eşik **0.5**.
- 5-fold deneyinde yalnızca eğitim bölümü 5 kata ayrıldı; beş modelin ortak test kümesindeki olasılıkları ortalandı.
- Ölçekleme kullanılan deneylerde `StandardScaler` yalnızca ilgili eğitim verisine fit edildi.

## Sonuçlar

| Deney | F1 | AUC | Precision | Specificity | Recall | Confusion Matrix [[TN, FP], [FN, TP]] |
|---|---:|---:|---:|---:|---:|---|
| Başlangıç | 0.7945 | 0.9767 | 0.9886 | 0.9993 | 0.6641 | [[18287, 13], [571, 1129]] |
| drop_first=False | 0.7969 | 0.9769 | 0.9895 | 0.9993 | 0.6671 | [[18288, 12], [566, 1134]] |
| 5-fold | 0.8011 | 0.9775 | 0.9922 | 0.9995 | 0.6718 | [[18291, 9], [558, 1142]] |
| Ölçekleme yok | 0.5723 | 0.9654 | 0.9942 | 0.9998 | 0.4018 | [[18296, 4], [1017, 683]] |
| Softmax (1 nöron) | 0.1567 | 0.5000 | 0.0850 | 0.0000 | 1.0000 | [[0, 18300], [0, 1700]] |
| MSE kaybı | 0.7857 | 0.9748 | 0.9875 | 0.9992 | 0.6524 | [[18286, 14], [591, 1109]] |

## Kısa yorum

- En yüksek F1: **5-fold** (0.8011)
- En yüksek AUC: **5-fold** (0.9775)
- En yüksek PRECISION: **Ölçekleme yok** (0.9942)
- En yüksek SPECIFICITY: **Ölçekleme yok** (0.9998)
- En yüksek RECALL: **Softmax (1 nöron)** (1.0000)

- Başlangıç modelinin F1 skoru **0.7945**, AUC skoru **0.9767**.
- Tek çıkış nöronunda softmax matematiksel olarak her zaman 1 üretir. Bu nedenle bu deneyde model tüm örnekleri pozitif sınıfa atar; burada AUC **0.5000** ve specificity **0.0000** çıkmıştır. İkili sınıflandırmada tek nöron için sigmoid doğru seçimdir; softmax kullanılacaksa iki çıkış nöronu ve uyumlu kategorik kayıp gerekir.
- MSE çalışır, ancak olasılıksal ikili sınıflandırmada binary cross-entropy genellikle daha uygun optimizasyon sinyali verir.
- Karışıklık matrisi sayıları aynı test kümesinden geldiği için deneyler arasında doğrudan karşılaştırılabilir.

## Dosyalar

- `sonuclar.csv`: tüm sayısal metrikler
- `metrik_karsilastirmasi.png`: F1, AUC, precision, specificity ve recall grafiği
- `karisiklik_matrisleri.png`: altı deneyin karışıklık matrisleri
