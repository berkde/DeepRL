import re

import matplotlib.pyplot as plt
import numpy as np
import os

def smooth(y, window=500):
    y = np.array(y, dtype=float)
    if len(y) < window:
        return y
    return np.convolve(y, np.ones(window)/window, mode="valid")

def downsample(y, every=50):
    return y[::every]

def training_visualize(curves, title, key_label="λ"):
    os.makedirs("plots", exist_ok=True)

    plt.figure(figsize=(12, 7))

    for key, returns in sorted(curves.items(), key=lambda kv: kv[0]):
        ds = downsample(returns, every=50)
        smoothed = smooth(ds, window=50)
        x = np.arange(len(smoothed)) * 50

        plt.plot(x, smoothed, linewidth=2, label=f"{key_label} = {key}")

    plt.xlabel("Episode", fontsize=14)
    plt.ylabel("Return (smoothed)", fontsize=14)
    plt.title(title, fontsize=16)
    plt.legend(fontsize=12)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    file_name = re.sub(r'[^a-zA-Z0-9]+', '_', title) + ".png"
    filepath = os.path.join("plots", file_name)

    plt.savefig(filepath, dpi=300)
    print(f"[SAVED] Plot saved to: {filepath}")



    plt.show()
