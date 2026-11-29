#!/usr/bin/env python3
"""Diyabet tahmini DNN odevi: baslangic modeli ve bes degisikligin karsilastirmasi.

Tum deneyler ayni, stratified %20 test kumesinde degerlendirilir. 5-fold
deneyinde egitim bolumu icinde bes model egitilir ve test olasiliklari
ortalama alinarak adil bir karsilastirma yapilir.
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass
from pathlib import Path

# Bu bilgisayardaki TensorFlow 2.21, Protobuf 5.29 ile calisabiliyor; yalnizca
# gencode surum kontrolu daha yeni bir surum bekliyor. TensorFlow/Protobuf'un
# kendi destekledigi gecici uyumluluk bayragi importtan once ayarlanir.
os.environ.setdefault("TEMPORARILY_DISABLE_PROTOBUF_VERSION_CHECK", "true")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers


SEED = 42
TARGET_COLUMN = "diabetes"
CATEGORICAL_COLUMNS = ["gender", "smoking_history"]


@dataclass(frozen=True)
class Experiment:
    key: str
    label: str
    drop_first: bool = True
    use_scaler: bool = True
    activation: str = "sigmoid"
    loss: str = "binary_crossentropy"
    use_kfold: bool = False


EXPERIMENTS = [
    Experiment("baseline", "Başlangıç"),
    Experiment("drop_first_false", "drop_first=False", drop_first=False),
    Experiment("five_fold", "5-fold", use_kfold=True),
    Experiment("no_scaler", "Ölçekleme yok", use_scaler=False),
    # Odevde istendigi gibi tek cikis noronunda softmax kullanilir. Tek noronlu
    # softmax her zaman 1 uretecegi icin bu deneyin neden uygun olmadigi da
    # sonuclarda gorulecektir.
    Experiment("softmax", "Softmax (1 nöron)", activation="softmax"),
    Experiment("mse", "MSE kaybı", loss="mse"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).resolve().parent / "diabetes_prediction_dataset.csv",
        help="CSV veri setinin yolu",
    )
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "sonuclar")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Hizli dogrulama icin stratified ornek sayisi; varsayilan tum veri",
    )
    parser.add_argument("--verbose", type=int, choices=(0, 1, 2), default=0)
    return parser.parse_args()


def set_seed(seed: int = SEED) -> None:
    keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


def stratified_sample(df: pd.DataFrame, max_rows: int | None) -> pd.DataFrame:
    if max_rows is None or max_rows >= len(df):
        return df.reset_index(drop=True)
    if max_rows < 100:
        raise ValueError("--max-rows en az 100 olmalidir.")
    sampled, _ = train_test_split(
        df,
        train_size=max_rows,
        random_state=SEED,
        stratify=df[TARGET_COLUMN],
    )
    return sampled.reset_index(drop=True)


def encode_features(df: pd.DataFrame, drop_first: bool) -> np.ndarray:
    encoded = pd.get_dummies(
        df.drop(columns=[TARGET_COLUMN]),
        columns=CATEGORICAL_COLUMNS,
        drop_first=drop_first,
        dtype=np.float32,
    )
    return encoded.to_numpy(dtype=np.float32)


def build_model(input_size: int, activation: str, loss: str) -> keras.Model:
    model = keras.Sequential(
        [
            layers.Input(shape=(input_size,)),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.2),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.2),
            layers.Dense(32, activation="relu"),
            layers.Dense(1, activation=activation),
        ]
    )
    model.compile(optimizer="adam", loss=loss, metrics=["accuracy"])
    return model


def maybe_scale(
    x_train: np.ndarray,
    x_eval: np.ndarray,
    enabled: bool,
) -> tuple[np.ndarray, np.ndarray]:
    if not enabled:
        return x_train, x_eval
    scaler = StandardScaler()
    return scaler.fit_transform(x_train), scaler.transform(x_eval)


def fit_single(
    experiment: Experiment,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    epochs: int,
    batch_size: int,
    verbose: int,
) -> np.ndarray:
    x_train_ready, x_test_ready = maybe_scale(x_train, x_test, experiment.use_scaler)
    keras.backend.clear_session()
    set_seed()
    model = build_model(x_train_ready.shape[1], experiment.activation, experiment.loss)
    model.fit(
        x_train_ready,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.2,
        verbose=verbose,
        shuffle=True,
    )
    probabilities = model.predict(x_test_ready, batch_size=1024, verbose=0).reshape(-1)
    return probabilities.astype(np.float64)


def fit_five_fold(
    experiment: Experiment,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    epochs: int,
    batch_size: int,
    verbose: int,
) -> np.ndarray:
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    test_probabilities: list[np.ndarray] = []

    for fold, (fit_idx, val_idx) in enumerate(splitter.split(x_train, y_train), start=1):
        print(f"    Fold {fold}/5")
        x_fit, x_val = x_train[fit_idx], x_train[val_idx]
        y_fit, y_val = y_train[fit_idx], y_train[val_idx]

        if experiment.use_scaler:
            scaler = StandardScaler()
            x_fit = scaler.fit_transform(x_fit)
            x_val = scaler.transform(x_val)
            x_test_ready = scaler.transform(x_test)
        else:
            x_test_ready = x_test

        keras.backend.clear_session()
        set_seed(SEED + fold)
        model = build_model(x_fit.shape[1], experiment.activation, experiment.loss)
        model.fit(
            x_fit,
            y_fit,
            validation_data=(x_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            verbose=verbose,
            shuffle=True,
        )
        fold_probabilities = model.predict(x_test_ready, batch_size=1024, verbose=0).reshape(-1)
        test_probabilities.append(fold_probabilities)

    return np.mean(np.vstack(test_probabilities), axis=0).astype(np.float64)


def calculate_metrics(
    experiment: Experiment,
    y_true: np.ndarray,
    probabilities: np.ndarray,
    duration_seconds: float,
) -> dict[str, object]:
    predictions = (probabilities >= 0.5).astype(np.int32)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    try:
        auc = roc_auc_score(y_true, probabilities)
    except ValueError:
        auc = float("nan")

    return {
        "deney": experiment.key,
        "aciklama": experiment.label,
        "accuracy": accuracy_score(y_true, predictions),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "auc": auc,
        "precision": precision_score(y_true, predictions, zero_division=0),
        "specificity": specificity,
        "recall": recall_score(y_true, predictions, zero_division=0),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "sure_saniye": duration_seconds,
    }


def save_comparison_chart(results: pd.DataFrame, output_dir: Path) -> None:
    metric_columns = ["f1", "auc", "precision", "specificity", "recall"]
    labels = ["F1", "AUC", "Precision", "Specificity", "Recall"]
    x = np.arange(len(results))
    width = 0.15
    fig, ax = plt.subplots(figsize=(15, 7))
    for index, (column, label) in enumerate(zip(metric_columns, labels)):
        offset = (index - (len(metric_columns) - 1) / 2) * width
        ax.bar(x + offset, results[column], width, label=label)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Skor")
    ax.set_title("DNN Deneylerinin Metrik Karşılaştırması")
    ax.set_xticks(x, results["aciklama"], rotation=18, ha="right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    fig.tight_layout()
    fig.savefig(output_dir / "metrik_karsilastirmasi.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrices(results: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    for ax, (_, row) in zip(axes.flat, results.iterrows()):
        matrix = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]], dtype=int)
        image = ax.imshow(matrix, cmap="Blues")
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, f"{value:,}", ha="center", va="center", fontsize=11)
        ax.set_title(str(row["aciklama"]))
        ax.set_xticks([0, 1], ["Tahmin 0", "Tahmin 1"])
        ax.set_yticks([0, 1], ["Gerçek 0", "Gerçek 1"])
        ax.set_xlabel("Tahmin")
        ax.set_ylabel("Gerçek")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Karışıklık Matrisleri", fontsize=15)
    fig.tight_layout()
    fig.savefig(output_dir / "karisiklik_matrisleri.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def save_report(results: pd.DataFrame, output_dir: Path, row_count: int, epochs: int) -> None:
    baseline = results.loc[results["deney"] == "baseline"].iloc[0]
    metric_columns = ["f1", "auc", "precision", "specificity", "recall"]
    best_lines = []
    for metric in metric_columns:
        best = results.loc[results[metric].idxmax()]
        best_lines.append(f"- En yüksek {metric.upper()}: **{best['aciklama']}** ({best[metric]:.4f})")

    table_rows = []
    for _, row in results.iterrows():
        table_rows.append(
            "| {aciklama} | {f1:.4f} | {auc:.4f} | {precision:.4f} | "
            "{specificity:.4f} | {recall:.4f} | [[{tn}, {fp}], [{fn}, {tp}]] |".format(**row)
        )

    softmax = results.loc[results["deney"] == "softmax"].iloc[0]
    report = f"""# Ödev 2: Diyabet Tahmini için DNN Karşılaştırması

## Yöntem

- Veri sayısı: **{row_count:,}**
- Tüm deneylerde aynı stratified %80 eğitim / %20 test ayrımı kullanıldı.
- Eğitim: **{epochs} epoch**, batch size **64**, eşik **0.5**.
- 5-fold deneyinde yalnızca eğitim bölümü 5 kata ayrıldı; beş modelin ortak test kümesindeki olasılıkları ortalandı.
- Ölçekleme kullanılan deneylerde `StandardScaler` yalnızca ilgili eğitim verisine fit edildi.

## Sonuçlar

| Deney | F1 | AUC | Precision | Specificity | Recall | Confusion Matrix [[TN, FP], [FN, TP]] |
|---|---:|---:|---:|---:|---:|---|
{chr(10).join(table_rows)}

## Kısa yorum

{chr(10).join(best_lines)}

- Başlangıç modelinin F1 skoru **{baseline['f1']:.4f}**, AUC skoru **{baseline['auc']:.4f}**.
- Tek çıkış nöronunda softmax matematiksel olarak her zaman 1 üretir. Bu nedenle bu deneyde model tüm örnekleri pozitif sınıfa atar; burada AUC **{softmax['auc']:.4f}** ve specificity **{softmax['specificity']:.4f}** çıkmıştır. İkili sınıflandırmada tek nöron için sigmoid doğru seçimdir; softmax kullanılacaksa iki çıkış nöronu ve uyumlu kategorik kayıp gerekir.
- MSE çalışır, ancak olasılıksal ikili sınıflandırmada binary cross-entropy genellikle daha uygun optimizasyon sinyali verir.
- Karışıklık matrisi sayıları aynı test kümesinden geldiği için deneyler arasında doğrudan karşılaştırılabilir.

## Dosyalar

- `sonuclar.csv`: tüm sayısal metrikler
- `metrik_karsilastirmasi.png`: F1, AUC, precision, specificity ve recall grafiği
- `karisiklik_matrisleri.png`: altı deneyin karışıklık matrisleri
"""
    (output_dir / "RAPOR.md").write_text(report, encoding="utf-8")


def main() -> None:
    args = parse_args()
    if not args.data.exists():
        raise FileNotFoundError(f"Veri seti bulunamadi: {args.data}")
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("Epoch ve batch size pozitif olmalidir.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_seed()
    df = stratified_sample(pd.read_csv(args.data), args.max_rows)
    y = df[TARGET_COLUMN].to_numpy(dtype=np.float32)
    all_indices = np.arange(len(df))
    train_indices, test_indices = train_test_split(
        all_indices,
        test_size=0.2,
        random_state=SEED,
        stratify=y,
    )
    y_train, y_test = y[train_indices], y[test_indices]

    encoded_cache: dict[bool, np.ndarray] = {}
    rows: list[dict[str, object]] = []
    print(f"Veri: {len(df):,} satir | Egitim: {len(train_indices):,} | Test: {len(test_indices):,}")

    for number, experiment in enumerate(EXPERIMENTS, start=1):
        print(f"[{number}/{len(EXPERIMENTS)}] {experiment.label}")
        if experiment.drop_first not in encoded_cache:
            encoded_cache[experiment.drop_first] = encode_features(df, experiment.drop_first)
        features = encoded_cache[experiment.drop_first]
        x_train, x_test = features[train_indices], features[test_indices]

        started = time.perf_counter()
        if experiment.use_kfold:
            probabilities = fit_five_fold(
                experiment,
                x_train,
                y_train,
                x_test,
                args.epochs,
                args.batch_size,
                args.verbose,
            )
        else:
            probabilities = fit_single(
                experiment,
                x_train,
                y_train,
                x_test,
                args.epochs,
                args.batch_size,
                args.verbose,
            )
        duration = time.perf_counter() - started
        row = calculate_metrics(experiment, y_test, probabilities, duration)
        rows.append(row)
        print(
            f"    F1={row['f1']:.4f} AUC={row['auc']:.4f} "
            f"Precision={row['precision']:.4f} Specificity={row['specificity']:.4f} "
            f"Recall={row['recall']:.4f} ({duration:.1f} sn)"
        )

    results = pd.DataFrame(rows)
    results.to_csv(args.output_dir / "sonuclar.csv", index=False, float_format="%.6f")
    save_comparison_chart(results, args.output_dir)
    save_confusion_matrices(results, args.output_dir)
    save_report(results, args.output_dir, len(df), args.epochs)
    print(f"\nTamamlandi. Sonuclar: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
