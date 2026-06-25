import os

import matplotlib.pyplot as plt
import numpy as np


COHERENCE_FILE = os.path.join(
    os.getcwd(),
    "derivatives",
    "connectivity",
    "SEED",
    "coherence",
    "full",
    "sub-01_ses-01_trial-01_label-2_happy_coherence.npz",
)

data = np.load(COHERENCE_FILE, allow_pickle=True)

coherence = data["coherence"]
bands = data["bands"]
band_limits = data["band_limits_hz"]
channels = data["channels"]

figure, axes = plt.subplots(2, 3, figsize=(18, 11))
axes = axes.flatten()

for index, (band, limits) in enumerate(zip(bands, band_limits)):
    image = axes[index].imshow(
        coherence[index],
        cmap="RdBu_r",
        vmin=0,
        vmax=1,
        origin="upper",
    )
    axes[index].set_title(f"{band.title()} ({limits[0]}–{limits[1]} Hz)")
    axes[index].set_xticks(range(0, len(channels), 5))
    axes[index].set_yticks(range(0, len(channels), 5))
    axes[index].set_xticklabels(channels[::5], rotation=90)
    axes[index].set_yticklabels(channels[::5])
    axes[index].set_xlabel("Channel")
    axes[index].set_ylabel("Channel")

axes[-1].axis("off")

figure.suptitle(
    "Coherence: sub-01, session 01, trial 01, happy",
    fontsize=16,
)
figure.colorbar(
    image,
    ax=axes.tolist(),
    label="Magnitude-squared coherence",
    shrink=0.8,
)

plt.show()
