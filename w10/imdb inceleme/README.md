# IMDb duygu analizi

50.000 İngilizce film yorumuyla dört modeli eğitip olumlu ve olumsuz yorumları ne kadar iyi ayırdıklarını karşılaştırıyorum.

## Çalıştırma

Python 3.12 ile bir sanal ortam açın. Terminalde bu README'nin yanındaki `outputs` klasörüne girip şu komutları çalıştırın.

```sh
python -m pip install -r requirements.txt
python -m jupyter notebook IMDb_Duygu_Analizi_TensorFlow.ipynb
```

Aynı Python ortamını seçip **Run All** ile tüm hücreleri çalıştırın. Karşılaştırma tablosu `model_sonuclari.csv` dosyasına yazılır.

## Veri seti

İlk çalıştırmada Keras yaklaşık 26 MB boyutundaki [IMDb arşivini Kaggle’dan](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) indirir. Arşivin SHA-256 değeri kontrol edilir. Sonraki çalıştırmalarda Keras önbelleğindeki kopya kullanılır.

İndirme engellenirse aynı bağlantıdan orijinal ZIP dosyasını alın. Açmadan `imdb.zip` adıyla `outputs` klasörüne koyup defteri oradan çalıştırın. Paketler kuruluysa bu yöntem internet gerektirmez.
