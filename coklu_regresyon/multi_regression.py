"""Diyabet etiketini birden fazla değişkenle sürekli değer olarak tahmin et."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 31
DIZIN = Path(__file__).resolve().parent

# Diyabet etiketi tahmin edilecek değer olduğu için girdilerden çıkarılır.
veri = pd.read_csv(DIZIN.parent / "w8" / "diabetes_prediction_dataset.csv")
y = veri.pop("diabetes")
X = pd.get_dummies(veri, columns=["gender", "smoking_history"], drop_first=True)
xeg, xtest, yeg, ytest = train_test_split(X, y, test_size=0.2, random_state=SEED)
olcek = StandardScaler()
egitim = olcek.fit_transform(xeg)
test = olcek.transform(xtest)
n, p = test.shape
print("Eğitim, test, özellik sayıları", len(egitim), n, p)

# Aynı test kümesini kullanmak modelleri karşılaştırmayı kolaylaştırır.
modeller = {
    "Doğrusal": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "Lasso": Lasso(alpha=0.005),
    "ElasticNet": ElasticNet(alpha=0.005, l1_ratio=0.5),
    "Random Forest": RandomForestRegressor(n_estimators=50, max_depth=6, random_state=SEED)
}
skorlar = {}
for ad, model in modeller.items():
    model.fit(egitim, yeg)
    tahmin = model.predict(test)
    r2 = r2_score(ytest, tahmin)
    mse = mean_squared_error(ytest, tahmin)
    # Ders örneğindeki düzeltme, ağaçlarda model karmaşıklığını tam yansıtmaz.
    duzeltilmis = 1 - (1-r2) * (n-1) / (n-p-1)
    skorlar[ad] = [r2, duzeltilmis, mse, np.sqrt(mse), mean_absolute_error(ytest, tahmin)]

tablo = pd.DataFrame.from_dict(skorlar, orient="index",
                               columns=["R²", "Düzeltilmiş R²", "MSE", "RMSE", "MAE"])
tablo = tablo.sort_values("R²", ascending=False)
print(tablo.round(5))
tablo.to_csv(DIZIN / "sonuclar.csv", index_label="Model")

# Ölçekleme sayesinde katsayıları farklı ölçü birimlerinden bağımsız okuyabiliriz.
dogrusal = modeller["Doğrusal"]
beta = pd.Series(dogrusal.coef_, index=X.columns, name="Katsayı").sort_values()
print("Sabit terim", dogrusal.intercept_)
print(beta.round(5))
beta.to_csv(DIZIN / "katsayilar.csv", index_label="Özellik")

# Üst üste gelen noktaları yalnızca grafikte yatay olarak kaydırıyoruz.
fig, (a, b, c) = plt.subplots(1, 3, figsize=(16, 5.4), layout="constrained")
a.barh(beta.index, beta, color=np.where(beta > 0, "#087f78", "#b45335"))
a.axvline(0, color="black", lw=0.8)
a.set(title="Doğrusal model", xlabel="Standartlaştırılmış girdinin katsayısı")
tablo[["R²", "Düzeltilmiş R²"]].plot.barh(ax=b, color=["#244875", "#ddb255"])
b.set(title="Açıklanan varyans", xlabel="Skor")
b.legend(loc="center right", frameon=False)
rng = np.random.default_rng(SEED)
i = rng.choice(n, 120, replace=False)
c.scatter(ytest.iloc[i] + rng.normal(0, .03, len(i)), dogrusal.predict(test[i]),
          color="#244875", alpha=.65)
c.axhline(.5, color="#b45335", ls="--", label="0,5 çizgisi")
c.set(title="Doğrusal model • 120 test örneği", xticks=[0, 1],
      xlabel="Gerçek etiket", ylabel="Sürekli tahmin")
c.legend()
fig.savefig(DIZIN / "multi_regression_results.png", dpi=140)
plt.close(fig)
