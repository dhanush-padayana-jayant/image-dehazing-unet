"""Dilated-residual CNN dehazing with a dark-channel-prior loss (TensorFlow / Keras).

The network maps a hazy image to its clear counterpart. Seven residual blocks with
dilation rates 1, 2, 4, 8, 16, 32, 64 give a large receptive field without
downsampling. The loss is MSE plus a dark-channel term, so the output also matches
the haze-sensitive dark channel of the clear image.

Dataset layout (Kaggle "Hazy Clear Dataset", pulavendranselvaraj/hazy-clear-dataset):
    <data_dir>/input/hazy/*.png     <data_dir>/input/clear/*.png
Pairs are matched by the number in the file name.

Usage:
    python can_dcp_dehazing.py --data_dir dataset --epochs 50
"""
import argparse
import os
import re

import cv2
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from skimage.metrics import peak_signal_noise_ratio as psnr
from sklearn.model_selection import train_test_split
from tensorflow.keras.layers import Activation, Add, BatchNormalization, Conv2D, Input
from tensorflow.keras.models import Model


def dark_channel(img, patch_size=15):
    """Per-pixel minimum over colour channels, then a minimum filter over a patch."""
    min_channel = tf.reduce_min(img, axis=-1, keepdims=True)
    return -tf.nn.max_pool2d(-min_channel, ksize=patch_size, strides=1, padding="SAME")


def dark_channel_prior_loss(y_true, y_pred, alpha=0.5):
    mse = tf.reduce_mean(tf.square(y_true - y_pred))
    dcp = tf.reduce_mean(tf.square(dark_channel(y_true) - dark_channel(y_pred)))
    return mse + alpha * dcp


def dilated_residual_block(x, dilation_rate):
    skip = x
    for _ in range(2):
        x = Conv2D(64, 3, padding="same", dilation_rate=dilation_rate, activation="relu")(x)
        x = BatchNormalization()(x)
    return Add()([x, skip])


def build_model(input_shape):
    inputs = Input(shape=input_shape)
    x = Conv2D(64, 3, padding="same", activation="relu")(inputs)
    x = BatchNormalization()(x)
    for rate in (1, 2, 4, 8, 16, 32, 64):
        x = dilated_residual_block(x, rate)
    x = Conv2D(128, 3, padding="same", activation="relu")(x)
    x = BatchNormalization()(x)
    x = Conv2D(64, 3, padding="same", activation="relu")(x)
    x = BatchNormalization()(x)
    x = Conv2D(3, 3, padding="same")(x)
    return Model(inputs, Activation("sigmoid")(x))


def load_pairs(hazy_dir, clear_dir, size):
    def index(folder):
        out = {}
        for name in os.listdir(folder):
            match = re.search(r"\d+", name)
            if match and name.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif")):
                out[int(match.group(0))] = os.path.join(folder, name)
        return out

    hazy, clear = index(hazy_dir), index(clear_dir)
    keys = sorted(set(hazy) & set(clear))
    if not keys:
        raise SystemExit("No matching hazy/clear pairs found.")

    def read(path):
        img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        return cv2.resize(img, (size, size)).astype("float32") / 255.0

    X = np.stack([read(hazy[k]) for k in keys])
    y = np.stack([read(clear[k]) for k in keys])
    return X, y


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="dataset")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--out_dir", default="results")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    X, y = load_pairs(
        os.path.join(args.data_dir, "input", "hazy"),
        os.path.join(args.data_dir, "input", "clear"),
        args.size,
    )
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=args.seed)
    print(f"Pairs: {len(X)} (train {len(X_train)}, test {len(X_test)})")

    model = build_model((args.size, args.size, 3))
    model.compile(optimizer="adam", loss=dark_channel_prior_loss)
    model.fit(X_train, y_train, validation_split=0.1, epochs=args.epochs, batch_size=args.batch_size)

    print(f"Test loss: {model.evaluate(X_test, y_test, batch_size=args.batch_size, verbose=0):.4f}")

    preds = np.clip(model.predict(X_test, batch_size=args.batch_size, verbose=0), 0, 1)
    values = [psnr(y_test[i], preds[i], data_range=1.0) for i in range(len(X_test))]
    mean_psnr = float(np.mean(values))
    print(f"Average test PSNR: {mean_psnr:.2f} dB")

    plt.figure(figsize=(10, 5))
    plt.plot(values, marker="o", label="PSNR per test image")
    plt.axhline(mean_psnr, color="r", linestyle="--", label=f"Average: {mean_psnr:.2f} dB")
    plt.xlabel("Test image index")
    plt.ylabel("PSNR (dB)")
    plt.legend()
    plt.savefig(os.path.join(args.out_dir, "psnr_per_image.png"), dpi=120)

    model.save(os.path.join(args.out_dir, "can_dcp_dehazing.keras"))


if __name__ == "__main__":
    main()
