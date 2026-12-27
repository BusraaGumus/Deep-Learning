# Perceptron ile AND kapısı

AND kapısı yalnızca iki giriş de 1 olduğunda 1 üretir. Bu çalışmada tek bir yapay sinir hücresi, dört örnek üzerinden bu kuralı öğrenir.

## Çalıştırma

Repo ana klasöründe aşağıdaki komutu çalıştırın. Python 3 dışında paket gerekmez.

```sh
python3 perceptron_odev/perceptron.py
```

## Öğrenme kuralı

Başlangıçta `w1 = -0.7`, `w2 = -0.3`, `bias = 0.1` ve öğrenme oranı 1 olarak seçildi.
Model, `w1 × x1 + w2 × x2 + bias` değerini hesaplar. Sonuç sıfır veya daha büyükse 1, küçükse 0 tahmin eder.

Her örnekten sonra hata, hedeften tahmin çıkarılarak hesaplanır. Her ağırlığa `öğrenme oranı × hata × ilgili giriş` eklenir. Bias için giriş her zaman 1 kabul edilir.

**İlk örnek** (0, 0) için net değer 0.1 olduğu için model 1 tahmin eder. Hedef 0 olduğundan hata −1 olur. İki giriş de sıfır olduğu için ağırlıklar değişmez. Bias ise 0.1 değerinden −0.9 değerine düşer. Model bundan sonra (0, 0) için 0 tahmin eder.

## Eğitim sonucu

Dört örneğin bir kez işlenmesi bir epoch oluşturur. Model her örnekten sonra güncellenir (batch size = 1). Bir tur boyunca hiç hata yapılmazsa eğitim biter. Üst sınır 100 turdur.

| Epoch | w1 | w2 | Bias | Turdaki hata sayısı |
|---:|---:|---:|---:|---:|
| 1 | 0.3 | 0.7 | 0.1 | 2 |
| 2 | 0.3 | 0.7 | −0.9 | 1 |
| 3 | 0.3 | 0.7 | −0.9 | 0 |

Son model yalnızca (1, 1) için 1 üretir. Diğer üç girişte sonuç 0 olur. Böylece AND doğruluk tablosunun dört satırı da doğrulanır.

![AND kapısında dört giriş ve öğrenilen karar sınırı](karar_siniri.png)

Yeşil alan modelin 1 tahmin ettiği bölgedir. Karar sınırı `0.3 × x1 + 0.7 × x2 − 0.9 = 0` doğrusudur. Tek bir doğru iki sınıfı ayırabildiği için bu problem tek katmanlı Perceptron ile çözülebilir.
