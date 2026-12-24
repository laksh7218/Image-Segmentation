"""
Step 2: Generate SAR built-up probability maps.
Uses the trained SAR segmentation model (best_sar_seg.pth) to produce
2-channel probability maps for every SAR tile.
These maps are the DEM (Data Enhancement Module) input from the paper.
"""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights
from tqdm import tqdm

# ==============================================================================
# CONFIGURATION
# ==============================================================================
SAR_SEG_WEIGHTS = "best_sar_seg.pth"
DATA_DIR        = "dataset_split"
SPLITS          = ["train", "val", "test"]   # generate for all splits
DEVICE          = 'cuda' if torch.cuda.is_available() else 'cpu'
NUM_CLASSES     = 2

# ==============================================================================
# SAR LOADER (same as training)
# ==============================================================================
def load_sar_tensor(path):
    arr = np.load(path)
    vv, vh = arr[:,:,0], arr[:,:,1]
    ratio  = vv / (vh + 1e-5)
    arr3   = np.stack([vv, vh, ratio], axis=-1)
    lo, hi = np.percentile(arr3, 2), np.percentile(arr3, 98)
    arr3   = np.clip((arr3 - lo) / (hi - lo + 1e-8), 0.0, 1.0)
    mean   = np.array([0.485, 0.456, 0.406])
    std    = np.array([0.229, 0.224, 0.225])
    arr3   = (arr3 - mean) / std
    return torch.from_numpy(arr3).permute(2,0,1).float().unsqueeze(0)

# ==============================================================================
# MAIN
# ==============================================================================
def main():
    print(f"Generating SAR probability maps on {DEVICE}")

    torch.backends.cudnn.enabled = False
    # Load model
    model = deeplabv3_resnet50(weights=DeepLabV3_ResNet50_Weights.DEFAULT)
    model.classifier[4]     = nn.Conv2d(256, NUM_CLASSES, kernel_size=1)
    model.aux_classifier[4] = nn.Conv2d(256, NUM_CLASSES, kernel_size=1)
    model.load_state_dict(torch.load(SAR_SEG_WEIGHTS, map_location=DEVICE))
    model = model.to(DEVICE)
    model.eval()
    print(f"  ✅ Loaded SAR seg model from {SAR_SEG_WEIGHTS}")

    for split in SPLITS:
        sar_dir  = os.path.join(DATA_DIR, split, "sar")
        prob_dir = os.path.join(DATA_DIR, split, "sar_probmaps")

        if not os.path.exists(sar_dir):
            print(f"  ⚠️  Skipping {split} — {sar_dir} not found")
            continue

        os.makedirs(prob_dir, exist_ok=True)
        files = sorted([f for f in os.listdir(sar_dir) if f.endswith('.npy')])
        print(f"\n  Generating {len(files)} prob maps for [{split}] split...")

        with torch.no_grad():
            for fname in tqdm(files):
                sar_path  = os.path.join(sar_dir, fname)
                save_path = os.path.join(prob_dir, fname)  # save as .npy

                # Load SAR
                sar_tensor = load_sar_tensor(sar_path).to(DEVICE)

                # Get probability map — shape [1, 2, H, W]
                logits = model(sar_tensor)['out']
                probs  = torch.softmax(logits, dim=1)  # [1, 2, H, W]

                # Save as float32 numpy array [H, W, 2]
                prob_np = probs.squeeze(0).permute(1,2,0).cpu().numpy()  # [H, W, 2]
                np.save(save_path, prob_np.astype(np.float32))

        print(f"  ✅ Saved {len(files)} probability maps to {prob_dir}")

    print("\nDone! All SAR probability maps generated.")
    print("Next step: Run train_restormer_generator.py")

if __name__ == "__main__":
    main()
