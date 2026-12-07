# Keras ile meme tümörü sınıflandırması

Wisconsin veri setindeki 569 örneği 30 ölçüme göre iyi huylu (0) veya kötü huylu (1) olarak sınıflandırdım. Bu çalışma ders amaçlıdır.

398 örneği eğitim, 85 örneği doğrulama ve 86 örneği test için ayırdım (seed 31). Ağda 32 ve 16 nöronlu iki gizli katman kullandım. Aşırı öğrenmeyi azaltmak için Dropout ekledim. Doğrulama kaybı 20 tur boyunca iyileşmeyince eğitim 49. turda durdu.

## Model nerede hata yaptı?

| Gerçek sınıf | İyi huylu tahmini | Kötü huylu tahmini |
|---|---:|---:|
| İyi huylu | 53 | 1 |
| Kötü huylu | 0 | 32 |

Model 86 örneğin 85’ini doğru sınıflandırdı (%98,84). Tek hata, iyi huylu bir örneği kötü huylu saymasıydı. Bu yüzden duyarlılık %100 iken kesinlik %96,97 çıktı.

![Kayıp, ROC, kesinlik ve duyarlılık eğrileri ile hata matrisi](siniflandirma_sonuclari.png)

ROC-AUC 1,00 iken nasıl hata oldu? Model kötü huylu örneklerin hepsine iyi huylulardan daha yüksek puan verdi. Ancak bir iyi huylu örneğin puanı da 0,5 karar eşiğine ulaştı.

## Optimizasyon deneyi

Altı yöntemi aynı beş seed değeriyle (31–35) denedim. [30 deneyde](deneyler.csv) ortalama F1 değerleri birbirine çok yakındı. Tek bir yöntem belirgin şekilde öne çıkmadı.

<details>
<summary>Ortalama ve standart sapmalar</summary>

| Yöntem | ROC-AUC (ortalama ± standart sapma) | F1 (ortalama ± standart sapma) |
|---|---:|---:|
| Adam | 0.9917 ± 0.0119 | 0.9654 ± 0.0262 |
| AdamW | 0.9917 ± 0.0119 | 0.9654 ± 0.0262 |
| Momentum | 0.9924 ± 0.0118 | 0.9653 ± 0.0212 |
| Nesterov | 0.9924 ± 0.0118 | 0.9653 ± 0.0212 |
| RMSprop | 0.9909 ± 0.0119 | 0.9591 ± 0.0215 |
| SGD | 0.9921 ± 0.0122 | 0.9649 ± 0.0215 |

</details>

## Çalıştırma

Depo ana klasöründe ana deney için `python3 meme_kanseri/siniflandirma.py` komutunu çalıştırın. 30 ek deneyi çalıştırmak için komutun sonuna `--tam` ekleyin.

[Ders örneği](https://drive.google.com/drive/folders/1DLQJQFbWk3XHUZFrVrh1RORvKLG3ylov) · [Kütüphaneler](requirements.txt) · [Test sonuçları](metrikler.csv) · [Bootstrap güven aralıkları](guven.csv)
