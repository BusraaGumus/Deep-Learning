# W8 · Diyabet verisiyle iki deney

İki program da bu klasördeki `diabetes_prediction_dataset.csv` dosyasını kullanır. Veri setini ayrıca indirmeniz gerekmez.

## Çalıştırma

Python 3.12 ile repo ana klasöründe bir sanal ortam oluşturun.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r w8/requirements.txt
python w8/lineer1.py
python w8/deep1.py
```

Windows PowerShell'de ilk iki komut yerine `py -3.12 -m venv .venv` ve `.\.venv\Scripts\Activate.ps1` kullanın. İlk programın grafik pencereleri açılırsa ikinci programa geçmek için kapatın. Her iki program da grafiklerini `w8` klasörüne kaydeder. Tekrar çalıştırıldığında aynı adlı grafikler yenilenir.

## Sonuçları nasıl okuyabilirim?

### 1. Tek değişkenli regresyon · [lineer1.py](lineer1.py)

Yalnızca kan şekeri değerini kullanarak 0 veya 1 ile kodlanmış diyabet etiketini tahmin ederiz. Yedi modelin sürekli sayısal tahminlerini aynı test örneklerinde karşılaştırırız. RMSE küçüldükçe tahminler hedefe yaklaşır. R², doğru sınıflandırma yüzdesini göstermez.

- `dataset_distributions.png` verinin dağılımını gösterir.
- `regression_results.png` modellerin tahminlerini karşılaştırır.

### 2. Sinir ağıyla sınıflandırma · [deep1.py](deep1.py)

Yaş ve kan şekeri gibi ölçümlerin yanında cinsiyet ve sigara geçmişini de kullanırız. Kategorileri sayısal sütunlara dönüştürür, ölçeklemeyi eğitim verisinden öğreniriz. Ağın sigmoid çıktısı 0,5 veya üzerindeyse tahmin 1 olur.

`deep_training_history.png` dosyasında eğitim ve doğrulama eğrileri ile karışıklık matrisi yer alır. Sınıflar dengesiz olduğu için doğruluğun yanında pozitif sınıfın duyarlılığına (recall) bakın. Bu değer, gerçekten 1 etiketli örneklerin ne kadarını yakaladığımızı gösterir.
