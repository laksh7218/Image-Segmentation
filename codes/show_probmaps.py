import os, sys, numpy as np, matplotlib.pyplot as plt
from PIL import Image

split = sys.argv[1] if len(sys.argv) > 1 else "val"
root = f"dataset_split/{split}"
name = sys.argv[2] if len(sys.argv) > 2 else sorted(os.listdir(f"{root}/sar_probmaps"))[0]
base = name.replace(".npy", "")

sar = np.load(f"{root}/sar/{base}.npy")
vv, vh = sar[..., 0], sar[..., 1]
rgb = np.stack([vv, vh, vv / (vh + 1e-5)], -1)
lo, hi = np.percentile(rgb, 2), np.percentile(rgb, 98)
rgb = np.clip((rgb - lo) / (hi - lo + 1e-8), 0, 1)

p = np.load(f"{root}/sar_probmaps/{base}.npy")[..., 1]          # P(building)
opt = Image.open(f"{root}/optical/{base}.png").convert("RGB")
mask = np.array(Image.open(f"{root}/masks/{base}.png").convert("L")) > 0

panels = [(rgb, "Sentinel-1 SAR", None), (opt, "Sentinel-2 optical", None),
          (p, "P(building)", "inferno"), (mask, "WorldCover reference", "gray")]
fig, axs = plt.subplots(1, 4, figsize=(16, 4.4), dpi=300)
for ax, (img, title, cmap) in zip(axs, panels):
    im = ax.imshow(img, cmap=cmap, vmin=0 if cmap else None, vmax=1 if cmap else None)
    ax.set_title(title, fontsize=13, fontweight="bold"); ax.axis("off")
    if title == "P(building)":
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label="probability")
plt.tight_layout()
plt.savefig(f"probmap_{base}.png", facecolor="white")
print("saved", f"probmap_{base}.png")