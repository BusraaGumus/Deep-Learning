# Çoklu regresyon

[Önceki uygulamada](../w8/lineer1.py) tek girdi kan şekeriydi. Bu kez yaş, vücut kitle indeksi ve diğer değişkenleri de kullanarak diyabet etiketini tahmin ettim.

Cinsiyet ve sigara geçmişini sayısal sütunlara dönüştürünce 13 girdi oluştu. Veriyi 80.000 eğitim ve 20.000 test örneğine ayırdım (seed 31). Beş modeli de aynı test verisiyle karşılaştırdım.

## Sonuç

[Sonuç tablosunda](sonuclar.csv) en düşük tahmin hatası Random Forest modelinde çıktı. RMSE değeri 0,1505, çoklu doğrusal regresyonda ise 0,2219 oldu.

Random Forest için R² yaklaşık 0,70 çıktı. Bu değer, modelin test verisindeki değişimin yaklaşık %70’ini açıkladığını gösterir. Tahminlerin %70’inin doğru olduğu anlamına gelmez.

![Katsayılar, model karşılaştırması ve tahminler](multi_regression_results.png)

Sağdaki grafikte etiketler 0 ve 1 olduğu hâlde bazı tahminler sıfırın altında. Bunun nedeni doğrusal regresyonun sürekli değer üretmesi ve çıktıyı 0 ile 1 arasında sınırlamamasıdır.

## Çalıştırma

Depo ana klasöründe `python3 coklu_regresyon/multi_regression.py` komutunu çalıştırın. Program [w8 klasöründeki veriyi](../w8/diabetes_prediction_dataset.csv) kullanır.

[Ders örneği](https://drive.google.com/drive/folders/1MzJFAwgM0-kp8aGhAg39rITXZIlRAQLF) · [Kütüphaneler](requirements.txt)
