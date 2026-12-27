"""Bir Perceptron'a AND kapısını öğretme."""

# Her satırda iki giriş ve beklenen çıkış var.
VERILER = [(0, 0, 0), (0, 1, 0), (1, 0, 0), (1, 1, 1)]


def tahmin(x1, x2, w1, w2, bias):
    net = w1 * x1 + w2 * x2 + bias
    return 1 if net >= 0 else 0


def egit(maksimum_epoch=100):
    w1, w2, bias = -0.7, -0.3, 0.1
    ogrenme_orani = 1

    print("Epoch     w1     w2   bias   Hatalı örnek")
    for epoch in range(1, maksimum_epoch + 1):
        hata_sayisi = 0

        # Bir epoch boyunca dört örneği sırayla işle.
        for x1, x2, hedef in VERILER:
            cikti = tahmin(x1, x2, w1, w2, bias)
            hata = hedef - cikti

            if hata != 0:
                hata_sayisi += 1
                w1 += ogrenme_orani * hata * x1
                w2 += ogrenme_orani * hata * x2
                bias += ogrenme_orani * hata

        print(f"{epoch:5} {w1:6.1f} {w2:6.1f} {bias:6.1f} {hata_sayisi:8}")
        if hata_sayisi == 0:
            return w1, w2, bias

    raise RuntimeError("Epoch sınırına ulaşıldı. Eğitim hatasız tamamlanamadı.")


if __name__ == "__main__":
    w1, w2, bias = egit()
    print("\nx1  x2  Hedef  Tahmin")
    for x1, x2, hedef in VERILER:
        cikti = tahmin(x1, x2, w1, w2, bias)
        print(f"{x1:2}  {x2:2}  {hedef:5}  {cikti:6}")
