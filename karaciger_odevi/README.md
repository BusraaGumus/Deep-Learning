# Karaciğer hastalığı etiketinin sınıflandırılması

Indian Liver Patient verisinde altı klasik model ve Keras sinir ağı aynı test örneklerinde karşılaştırıldı. Çoğunluk modeli referanstır. Bu çalışma yalnızca eğitim amaçlıdır.

## Çalıştırma

Python 3.12 ve requirements.txt içindeki sürümlerle bu klasörde `python3 karaciger.py` çalıştırın. Alternatif olarak aynı Python ortamını kullanan Jupyter ile `karaciger.ipynb` dosyasını açıp tüm hücreleri sırayla çalıştırın. Veri yereldir. Her çalıştırmada sonuclar klasöründeki iki CSV ve altı grafik yenilenir.

## Yöntem

SEED = 31. 583 kayıttan birebir aynı 13 satır çıkarıldı. Kalan 570 kaydın 456’sı eğitim, 114’ü test için ayrıldı. Dört eksik A/G değeri için medyan, ölçekleme için ortalama ve standart sapma yalnızca ilgili eğitim bölümünden hesaplandı. Hastalık etiketi 1, diğer sınıf 0 olarak kodlandı.

Model seçimi eğitim verisinde beş katlı çapraz doğrulamanın ortalama dengeli doğruluğuna dayanır. Aynı dış katlarda Keras ağı kendi eğitim bölümünün %20’sini erken durdurma için ayırır. Gizli katmanlar 64, 32 ve 16 ReLU nöronu içerir. Çıkış tek sigmoid nöronudur. Adam ve ikili çapraz entropi kullanılır.

## Sonuç

Çapraz doğrulamada Naive Bayes %67,9 ortalama dengeli doğrulukla ilk sıradaydı. Testte 33 negatif kaydın 32’sini doğru ayırdı ancak 81 pozitif kaydın yalnızca 28’ini buldu.

YSA aynı testte 81 pozitif kaydın 78’ini, 33 negatif kaydın 12’sini doğru sınıflandırdı. Doğruluğu %78,9 iken dengeli doğruluğu %66,3 oldu. Her örneğe pozitif diyen referans bile %71,1 doğruluk elde etti. Bu yüzden iki sınıfın hatalarını ayrı inceledik.

YSA’nın çapraz doğrulama ortalaması %54,7 idi. Tek test bölmesindeki daha yüksek skor, ağın genel olarak üstün olduğunu göstermiyor. Küçük örneklem ve sınıf dengesizliği bu karşılaştırmayı sınırlıyor.

## Kaynak

B. Ramana ve N. Venkateswarlu (2022). [ILPD, UCI Machine Learning Repository](https://doi.org/10.24432/C5D02C). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Orijinal CSV yalnızca yeniden adlandırıldı. Dönüşümler bellekte yapılır.
