"""
Step 1: Train a SAR-domain segmentation model.
This model learns to detect built-up areas directly from SAR imagery.
Its probability outputs are then used as structural priors for the GAN generator (DEM module from paper).
"""
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

# ==============================================================================
# CONFIGURATION
# ==============================================================================
class Config:
    DATA_DIR    = "dataset_split/train"
    VAL_DIR     = "dataset_split/val"
    SAVE_PATH   = "best_sar_seg.pth"
    BATCH_SIZE  = 4
    EPOCHS      = 0
    LR          = 1e-4
    NUM_CLASSES = 2   # 0 = background, 1 = built-up
    DEVICE      = 'cuda' if torch.cuda.is_available() else 'cpu'
    IMG_SIZE    = 256

# ==============================================================================
# DATASET
# ==============================================================================
class SARSegDataset(Dataset):
    def __init__(self, data_dir, is_train=False):
        self.sar_dir  = os.path.join(data_dir, "sar")
        self.mask_dir = os.path.join(data_dir, "masks")
        self.is_train = is_train
        self.files    = sorted([f for f in os.listdir(self.sar_dir) if f.endswith('.npy')])
        print(f"  SAR seg dataset: {len(self.files)} samples from {data_dir} (is_train={is_train})")

    def __len__(self):
        return len(self.files)

    def _load_sar(self, path):
        arr = np.load(path)
        vv, vh = arr[:,:,0], arr[:,:,1]
        ratio  = vv / (vh + 1e-5)
        arr3   = np.stack([vv, vh, ratio], axis=-1)
        lo, hi = np.percentile(arr3, 2), np.percentile(arr3, 98)
        arr3   = np.clip((arr3 - lo) / (hi - lo + 1e-8), 0.0, 1.0)
        # ImageNet normalization for pretrained backbone
        mean = np.array([0.485, 0.456, 0.406])
        std  = np.array([0.229, 0.224, 0.225])
        arr3 = (arr3 - mean) / std
        return torch.from_numpy(arr3).permute(2,0,1).float()

    def _load_mask(self, path):
        mask = np.array(Image.open(path).convert("L").resize((256,256), Image.NEAREST))
        mask = (mask > 0).astype(np.int64)  # safer threshold
        return torch.from_numpy(mask).long()

    def __getitem__(self, idx):
        fname   = self.files[idx]
        
        
        sar     = self._load_sar(os.path.join(self.sar_dir, fname))
        # Mask has same base name but .png extension
        mname   = fname.replace('.npy', '.png')
        mask    = self._load_mask(os.path.join(self.mask_dir, mname))
        
        if self.is_train:
            import torchvision.transforms.functional as TF
            import random
            if random.random() > 0.5:
                sar = TF.hflip(sar)
                mask = TF.hflip(mask.unsqueeze(0)).squeeze(0)
            if random.random() > 0.5:
                sar = TF.vflip(sar)
                mask = TF.vflip(mask.unsqueeze(0)).squeeze(0)
            # Rotation augmentation
            angle = random.choice([0, 90, 180, 270])
            if angle != 0:
                sar  = TF.rotate(sar, angle)
                mask = TF.rotate(mask.unsqueeze(0), angle, interpolation=TF.InterpolationMode.NEAREST).squeeze(0)
                
        return sar, mask

# ==============================================================================
# LOSS
# ==============================================================================
class DiceCELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.ce = nn.CrossEntropyLoss()

    def forward(self, logits, targets):
        ce   = self.ce(logits, targets)
        prob = torch.softmax(logits, dim=1)[:,1]
        tgt  = targets.float()
        inter = (prob * tgt).sum((1,2))
        union = prob.sum((1,2)) + tgt.sum((1,2))
        dice  = 1.0 - (2*inter + 1e-6) / (union + 1e-6)
        return 0.5*ce + 0.5*dice.mean()

# ==============================================================================
# TRAINING
# ==============================================================================
from torchmetrics.classification import MulticlassJaccardIndex


def main():
    cfg = Config()
    print(f"Training SAR Segmentation Model on {cfg.DEVICE}")
    torch.backends.cudnn.enabled = False
    
    train_ds = SARSegDataset(cfg.DATA_DIR, is_train=True)
    val_ds   = SARSegDataset(cfg.VAL_DIR, is_train=False)
    train_dl = DataLoader(train_ds, batch_size=cfg.BATCH_SIZE, shuffle=True,
                          num_workers=4, pin_memory=True, drop_last=True)
    val_dl   = DataLoader(val_ds,   batch_size=cfg.BATCH_SIZE, shuffle=False,
                          num_workers=4, pin_memory=True)

    # DeepLabV3+ with pretrained backbone
    model = deeplabv3_resnet50(weights=DeepLabV3_ResNet50_Weights.DEFAULT)
    model.classifier[4] = nn.Conv2d(256, cfg.NUM_CLASSES, kernel_size=1)
    model.aux_classifier[4] = nn.Conv2d(256, cfg.NUM_CLASSES, kernel_size=1)
    model = model.to(cfg.DEVICE)

    criterion = DiceCELoss()
    # Stronger regularization
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.LR, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.EPOCHS)
    
    metric_iou = MulticlassJaccardIndex(num_classes=2, average='none').to(cfg.DEVICE)

    best_iou = 0.0
    
    # Early stopping
    patience   = 5
    no_improve = 0

    # ==========================================
    # CHANGE 1: CREATE THE CSV FILE BEFORE THE LOOP
    # ==========================================
    import csv
    csv_path = "metrics_sar_only.csv"
    with open(csv_path, mode='w', newline='') as f:
        csv.writer(f).writerow(['Epoch', 'Train_Loss', 'Val_IoU'])
    # ==========================================

    for epoch in range(1, cfg.EPOCHS + 1):
        # --- Train ---
        model.train()
        total_loss = 0.0
        for sar, mask in tqdm(train_dl, desc=f"Epoch {epoch}/{cfg.EPOCHS} [Train]"):
            sar, mask = sar.to(cfg.DEVICE), mask.to(cfg.DEVICE)
            optimizer.zero_grad()
            out  = model(sar)['out']
            loss = criterion(out, mask)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()

        # --- Validate ---
        model.eval()
        metric_iou.reset()
        
        with torch.no_grad():
            for sar, mask in val_dl:
                sar, mask = sar.to(cfg.DEVICE), mask.to(cfg.DEVICE)
                out = model(sar)['out']
                # Accumulate stats for the whole validation set
                metric_iou.update(out.argmax(dim=1), mask)
                
        # Compute global IoU for class 1 (built-up)
        ious = metric_iou.compute()
        val_iou = ious[1].item()

        print(f"Epoch {epoch:3d} | Loss: {total_loss/len(train_dl):.4f} | Val IoU (Built-Up): {val_iou:.4f}")

        # ==========================================
        # CHANGE 2: APPEND THE METRICS TO THE CSV
        # ==========================================
        with open(csv_path, mode='a', newline='') as f:
            csv.writer(f).writerow([epoch, f"{total_loss/len(train_dl):.4f}", f"{val_iou:.4f}"])
        # ==========================================

        if val_iou > best_iou:
            best_iou   = val_iou
            no_improve = 0
            torch.save(model.state_dict(), cfg.SAVE_PATH)
            print(f"  ✅ Saved best SAR seg model (IoU={best_iou:.4f})")
        else:
            no_improve += 1
            print(f"  No improvement ({no_improve}/{patience})")
            if no_improve >= patience:
                print(f"Early stopping triggered at epoch {epoch}")
                break

    print(f"\nDone. Best SAR Seg IoU: {best_iou:.4f} → {cfg.SAVE_PATH}")

if __name__ == "__main__":
    main()