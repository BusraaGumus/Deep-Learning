# Derin Öğrenme

Marmara Üniversitesi Derin Öğrenme dersi için hazırladığım ödevler. Ödev adına tıklayarak kodu veya ayrıntılı açıklamayı açabilirsiniz.

## Kurulum

Repoyu indirip arşivden çıkarın. Terminali bu README'nin bulunduğu klasörde açın. **Perceptron için yalnızca Python yeterli.** Sanal ortam kurmadan çalıştırıyorsanız macOS ve Linux’ta `python` yerine `python3`, Windows’ta `py` kullanabilirsiniz. Diğer Python dosyaları için Python 3.12 ile aşağıdaki kurulumu bir kez yapın.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r w8/requirements.txt -r karaciger_odevi/requirements.txt
```

Windows PowerShell'de ilk iki komut yerine `py -3.12 -m venv .venv` ve `.\.venv\Scripts\Activate.ps1` kullanın. Yeni bir terminal açtığınızda ortamı tekrar etkinleştirin.

## Ödevler

Aşağıdaki komutları repo ana klasöründe çalıştırın. Diyabet ve karaciğer verileri repoda bulunur. Meme kanseri verisi scikit-learn ile gelir.

| Ödev | Ne yapıyor? | Çalıştırma |
|---|---|---|
| [Perceptron](perceptron_odev/) | Dört örnekten AND kapısını öğrenir ve her turda ağırlıkların nasıl değiştiğini gösterir. | `python perceptron_odev/perceptron.py` |
| [W5 · Regresyon](w5/odev1.py) | Bir sinüs eğrisini öğrenirken aktivasyon, öğrenme oranı ve ağ yapısının hataya etkisini karşılaştırır. | `python w5/odev1.py` |
| [W8 · Regresyon tekrarı](w8/w5_odev_Tekrar.py) | W5 deneylerini tekrarlar ve en iyi modelin eğitim sürecini grafikle gösterir. | `python w8/w5_odev_Tekrar.py` |
| [W8 · Tek değişkenli regresyon](w8/lineer1.py) | Yalnızca kan şekeriyle diyabet etiketini tahmin eden yedi modelin hatalarını karşılaştırır. | `python w8/lineer1.py` |
| [Çoklu regresyon](coklu_regresyon/) | Yaş ve vücut kitle indeksi gibi ek özelliklerle beş modelin tahminlerini karşılaştırır. | `python coklu_regresyon/multi_regression.py` |
| [W8 · Diyabet sınıflandırması](w8/deep1.py) | Sinir ağıyla diyabet tahmini yapar. Karışıklık matrisiyle hatalı tahminleri gösterir. | `python w8/deep1.py` |
| [W10 · Diyabet deneyleri](w10/diyabet_dnn_odev/) | Ölçekleme, veri bölme, çıkış aktivasyonu ve kayıp fonksiyonunun sonuçları nasıl değiştirdiğini ölçer. | `python w10/diyabet_dnn_odev/diyabet_dnn_odev.py` |
| [Karaciğer hastalığı](karaciger_odevi/) | Altı klasik makine öğrenmesi modeliyle bir sinir ağını aynı test verisi üzerinde karşılaştırır. | `python karaciger_odevi/karaciger.py` |
| [Meme kanseri](meme_kanseri/) | Tümörleri 30 ölçüme göre iyi veya kötü huylu olarak sınıflandırır. | `python meme_kanseri/siniflandirma.py` |

## [W10 · IMDb duygu analizi](w10/imdb%20inceleme/)

Dört modeli film yorumlarını olumlu veya olumsuz olarak ayırma başarısına göre karşılaştırır. Bu defterin paket sürümleri farklı olduğu için **yeni bir terminalde**, repo ana klasöründen ayrı bir ortam oluşturun.

```sh
cd "w10/imdb inceleme/outputs"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter notebook IMDb_Duygu_Analizi_TensorFlow.ipynb
```

Jupyter'da **Run All** ile tüm hücreleri çalıştırın. İlk çalıştırmada veri Kaggle'dan indirilir. İnternetsiz kullanım için [IMDb açıklamasına](w10/imdb%20inceleme/README.md) bakın.
