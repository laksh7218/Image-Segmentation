import os
import random
import csv
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torchvision.transforms.functional as TF
from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights
from PIL import Image
import numpy as np
from tqdm import tqdm

try:
    from torchmetrics.classification import MulticlassJaccardIndex, MulticlassF1Score, MulticlassAccuracy
    HAS_METRICS = True
except ImportError:
    HAS_METRICS = False
    print("⚠️ torchmetrics not installed. Please run: pip install torchmetrics")

# ==============================================================================
# CONFIGURATION
# ==============================================================================
class SegConfig:
    DATA_DIR    = "dataset_split" 
    BATCH_SIZE  = 16
    EPOCHS      = 0
    LR          = 0.0001
    NUM_CLASSES = 2  # Background (0) and Built-up (1)
    
    # 1 = SAR Only (3 channels)
    # 2 = SAR + Fake Optical (6 channels)
    # 3 = SAR + True Optical (6 channels)
    EXPERIMENT_MODE = 1
    RESUME          = False  # Set True ONLY when you want to continue a crashed run
    DEVICE          = 'cuda' if torch.cuda.is_available() else 'cpu'
    EARLY_STOP_PATIENCE = 5

# ==============================================================================
# CUSTOM LOSS FUNCTION (CrossEntropy + Dice)
# ==============================================================================
class DiceCELoss(nn.Module):
    def __init__(self, weight_ce=0.5, weight_dice=0.5):
        super().__init__()
        self.ce = nn.CrossEntropyLoss()
        self.weight_ce = weight_ce
        self.weight_dice = weight_dice

    def forward(self, inputs, targets):
        ce_loss = self.ce(inputs, targets)
        
        # Calculate Dice Loss for the Built-up class (Class 1)
        probs = torch.softmax(inputs, dim=1)[:, 1, :, :]
        targets_float = targets.float()
        
        intersection = (probs * targets_float).sum((1, 2))
        union = probs.sum((1, 2)) + targets_float.sum((1, 2))
        dice_score = (2. * intersection + 1e-6) / (union + 1e-6)
        dice_loss = 1.0 - dice_score.mean()
        
        return self.weight_ce * ce_loss + self.weight_dice * dice_loss

# ==============================================================================
# DATASET LOADER
# ==============================================================================
class BuiltUpDataset(Dataset):
    def __init__(self, root_dir, mode=1, split='train'):
        self.split = split
        self.mode = mode
        
        # Read directly from the newly created train/val folders!
        split_dir = os.path.join(root_dir, split)
        self.sar_dir = os.path.join(split_dir, 'sar')
        self.opt_dir = os.path.join(split_dir, 'optical')
        self.fake_dir = os.path.join(split_dir, 'fake_optical')
        self.mask_dir = os.path.join(split_dir, 'masks')
        
        if not os.path.exists(self.sar_dir):
            self.files = []
        else:
            self.files = [f for f in sorted(os.listdir(self.sar_dir)) if f.endswith('.npy')]

        # ImageNet Normalization for Optical channels
        self.opt_norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.files)

    def _load_sar(self, path):
        arr = np.load(path)
        vv, vh = arr[:, :, 0], arr[:, :, 1]
        ratio = vv / (vh + 1e-5)
        arr3 = np.stack([vv, vh, ratio], axis=-1)
        lo, hi = np.percentile(arr3, 2), np.percentile(arr3, 98)
        arr_norm = np.clip((arr3 - lo) / (hi - lo + 1e-8), 0.0, 1.0)
        return torch.from_numpy(arr_norm).permute(2, 0, 1).float()

    def _load_opt(self, path):
        img = Image.open(path).convert("RGB")
        tensor = transforms.ToTensor()(img)
        # Apply ImageNet normalization!
        return self.opt_norm(tensor)

    def _load_mask(self, path):
        img = Image.open(path).convert("L")
        arr = np.array(img)
        mask = (arr > 0).astype(np.int64)
        return torch.from_numpy(mask)

    def __getitem__(self, idx):
        filename = self.files[idx]
        base_name = filename.replace('.npy', '')
        
        sar_path = os.path.join(self.sar_dir, filename)
        sar_tensor = self._load_sar(sar_path)
        
        mask_path = os.path.join(self.mask_dir, base_name + '.png')
        mask_tensor = self._load_mask(mask_path)
        
        if self.mode == 1:
            input_tensor = sar_tensor
        elif self.mode == 2:
            fake_path = os.path.join(self.fake_dir, base_name + '.png')
            if not os.path.exists(fake_path):
                raise FileNotFoundError(f"Fake optical missing: {fake_path}. Generate them first!")
            fake_tensor = self._load_opt(fake_path)
            input_tensor = torch.cat([sar_tensor, fake_tensor], dim=0)
        elif self.mode == 3:
            opt_path = os.path.join(self.opt_dir, base_name + '.png')
            opt_tensor = self._load_opt(opt_path)
            input_tensor = torch.cat([sar_tensor, opt_tensor], dim=0)
            
        # ==========================================
        # SYNCHRONIZED DATA AUGMENTATION (Train Only)
        # ==========================================
        if self.split == 'train':
            if random.random() > 0.5:
                input_tensor = TF.hflip(input_tensor)
                mask_tensor = TF.hflip(mask_tensor)
            if random.random() > 0.5:
                input_tensor = TF.vflip(input_tensor)
                mask_tensor = TF.vflip(mask_tensor)
            
        return input_tensor, mask_tensor

# ==============================================================================
# MODEL ARCHITECTURE
# ==============================================================================
class FusionDeepLabV3(nn.Module):
    def __init__(self, in_channels=3, num_classes=2):
        super().__init__()
        weights = DeepLabV3_ResNet50_Weights.DEFAULT
        self.model = deeplabv3_resnet50(weights=weights)
        
        if in_channels != 3:
            old_conv = self.model.backbone.conv1
            new_conv = nn.Conv2d(in_channels, old_conv.out_channels, old_conv.kernel_size, 
                                 old_conv.stride, old_conv.padding, bias=False)
            with torch.no_grad():
                new_conv.weight[:, :3, :, :] = old_conv.weight.clone()
                if in_channels > 3:
                    nn.init.kaiming_normal_(new_conv.weight[:, 3:, :, :], mode='fan_out', nonlinearity='relu')
            self.model.backbone.conv1 = new_conv

        self.model.classifier[4] = nn.Conv2d(256, num_classes, kernel_size=(1, 1))
        if self.model.aux_classifier is not None:
            self.model.aux_classifier[4] = nn.Conv2d(256, num_classes, kernel_size=(1, 1))

    def forward(self, x):
        return self.model(x)['out']

# ==============================================================================
# TRAINING PIPELINE
# ==============================================================================
def train_segmentation():
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False
    cfg = SegConfig()
    print(f" Starting Experiment Mode {cfg.EXPERIMENT_MODE}")
    in_channels = 3 if cfg.EXPERIMENT_MODE == 1 else 6
    
    # EXACT SPATIAL SPLIT
    train_ds = BuiltUpDataset(cfg.DATA_DIR, mode=cfg.EXPERIMENT_MODE, split='train')
    val_ds = BuiltUpDataset(cfg.DATA_DIR, mode=cfg.EXPERIMENT_MODE, split='val')
    
    if len(train_ds) == 0:
        print("⚠️ Waiting for dataset to be generated! Exiting...")
        return
        
    # FASTER DATALOADING
    train_loader = DataLoader(train_ds, batch_size=cfg.BATCH_SIZE, shuffle=True, 
                              num_workers=4, pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.BATCH_SIZE, shuffle=False, 
                            num_workers=4, pin_memory=True, persistent_workers=True)
    
    model = FusionDeepLabV3(in_channels=in_channels, num_classes=cfg.NUM_CLASSES).to(cfg.DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.LR, weight_decay=1e-4)
    
    # COSINE ANNEALING LR
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.EPOCHS, eta_min=1e-6)
    
    # CUSTOM LOSS
    criterion = DiceCELoss(weight_ce=0.5, weight_dice=0.5).to(cfg.DEVICE)
    
    if HAS_METRICS:
        metric_iou = MulticlassJaccardIndex(num_classes=2, average='none').to(cfg.DEVICE)

    best_iou = 0.0
    no_improve = 0  # Added early stopping counter
    ckpt_path = f"best_seg_mode1.pth"
    csv_path = f"metrics_seg_mode{cfg.EXPERIMENT_MODE}.csv"
    
    if cfg.RESUME and os.path.exists(ckpt_path):
        print(f"✅ Found previous weights! Resuming from {ckpt_path}...")
        model.load_state_dict(torch.load(ckpt_path))
    else:
        with open(csv_path, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Epoch', 'Train_Loss', 'Val_Loss', 'IoU_BuiltUp'])
            
    for epoch in range(cfg.EPOCHS):
        model.train()
        train_loss = 0
        for inputs, masks in tqdm(train_loader, desc=f"Epoch {epoch+1}/{cfg.EPOCHS} [Train]"):
            inputs, masks = inputs.to(cfg.DEVICE), masks.to(cfg.DEVICE)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
        model.eval()
        val_loss = 0
        if HAS_METRICS:
            metric_iou.reset()
            
        with torch.no_grad():
            for inputs, masks in tqdm(val_loader, desc=f"Epoch {epoch+1}/{cfg.EPOCHS} [Val]"):
                inputs, masks = inputs.to(cfg.DEVICE), masks.to(cfg.DEVICE)
                outputs = model(inputs)
                val_loss += criterion(outputs, masks).item()
                
                if HAS_METRICS:
                    preds = torch.argmax(outputs, dim=1)
                    metric_iou.update(preds, masks)

        n = len(val_loader)
        
        # SAVE VISUALIZATION
        os.makedirs("seg_outputs", exist_ok=True)
        n_vis = min(6, inputs.size(0))
        
        inv_norm = transforms.Normalize(
            mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
            std=[1/0.229, 1/0.224, 1/0.225]
        )
        
        if cfg.EXPERIMENT_MODE == 1:
            v_in = inputs[:n_vis, :3, :, :].cpu() 
        else:
            v_in = inputs[:n_vis, 3:6, :, :].cpu()
            v_in = torch.stack([inv_norm(img) for img in v_in])
            v_in = v_in.clamp(0, 1)
            
        v_mask = masks[:n_vis].unsqueeze(1).float().cpu()
        v_mask = torch.cat([v_mask, v_mask, v_mask], dim=1)
        
        if 'preds' not in locals():
            preds = torch.argmax(outputs, dim=1)
        v_pred = preds[:n_vis].unsqueeze(1).float().cpu()
        v_pred = torch.cat([v_pred, v_pred, v_pred], dim=1)
        
        grid_row = torch.cat([v_in, v_mask, v_pred], dim=3)
        final_img = torch.cat([grid_row[i] for i in range(n_vis)], dim=1)
        TF.to_pil_image(final_img).save(f"seg_outputs/mode{cfg.EXPERIMENT_MODE}_epoch_{epoch+1:03d}.png")

        print(f"Loss: {train_loss/len(train_loader):.4f} | Val Loss: {val_loss/n:.4f}")
        
        if HAS_METRICS:
            # .compute() ensures global mathematically rigorous IoU instead of batch-average
            batch_ious = metric_iou.compute()
            iou_builtup = batch_ious[1].item()
            print(f"metrics -> Built-Up IoU: {iou_builtup:.4f}")
            
            with open(csv_path, mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([epoch+1, f"{train_loss/len(train_loader):.4f}", f"{val_loss/n:.4f}", f"{iou_builtup:.4f}"])
                
            if iou_builtup > best_iou:
                best_iou = iou_builtup
                no_improve = 0
                torch.save(model.state_dict(), ckpt_path)
                print("New Best IoU! Saved model weights.")
            else:
                no_improve += 1
                print(f"No val improvement ({no_improve}/{cfg.EARLY_STOP_PATIENCE})")
                if no_improve >= cfg.EARLY_STOP_PATIENCE:
                    print("Early stopping triggered.")
                    break

        # Step learning rate
        scheduler.step()

    # ==========================================
    # FINAL TESTING (BENGALURU)
    # ==========================================
    print("\n" + "="*50)
    print(" TRAINING COMPLETE! RUNNING FINAL TEST ON BENGALURU...")
    print("="*50)
    
    test_ds = BuiltUpDataset(cfg.DATA_DIR, mode=cfg.EXPERIMENT_MODE, split='test')
    if len(test_ds) == 0:
        print("⚠️ No test data found. Skipping final evaluation.")
        return
        
    test_loader = DataLoader(test_ds, batch_size=cfg.BATCH_SIZE, shuffle=False, 
                             num_workers=4, pin_memory=True, persistent_workers=True)
    
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path))
    model.eval()
    
    if HAS_METRICS:
        metric_iou = MulticlassJaccardIndex(num_classes=2, average='none').to(cfg.DEVICE)
        metric_f1 = MulticlassF1Score(num_classes=2, average='none').to(cfg.DEVICE)
        metric_acc = MulticlassAccuracy(num_classes=2, average='micro').to(cfg.DEVICE)
        
        with torch.no_grad():
            for inputs, masks in tqdm(test_loader, desc="[Final Test]"):
                inputs, masks = inputs.to(cfg.DEVICE), masks.to(cfg.DEVICE)
                outputs = model(inputs)
                preds = torch.argmax(outputs, dim=1)
                
                metric_iou.update(preds, masks)
                metric_f1.update(preds, masks)
                metric_acc.update(preds, masks)
                
        # SAVE FINAL BENGALURU VISUALIZATION
        n_vis = min(6, inputs.size(0))
        inv_norm = transforms.Normalize(
            mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
            std=[1/0.229, 1/0.224, 1/0.225]
        )
        if cfg.EXPERIMENT_MODE == 1:
            v_in = inputs[:n_vis, :3, :, :].cpu() 
        else:
            v_in = inputs[:n_vis, 3:6, :, :].cpu()
            v_in = torch.stack([inv_norm(img) for img in v_in])
            v_in = v_in.clamp(0, 1)
            
        v_mask = masks[:n_vis].unsqueeze(1).float().cpu()
        v_mask = torch.cat([v_mask, v_mask, v_mask], dim=1)
        
        v_pred = preds[:n_vis].unsqueeze(1).float().cpu()
        v_pred = torch.cat([v_pred, v_pred, v_pred], dim=1)
        
        grid_row = torch.cat([v_in, v_mask, v_pred], dim=3)
        final_img = torch.cat([grid_row[i] for i in range(n_vis)], dim=1)
        os.makedirs("seg_outputs", exist_ok=True)
        TF.to_pil_image(final_img).save(f"seg_outputs/final_test_bengaluru_mode{cfg.EXPERIMENT_MODE}.png")
                

        if len(test_loader) > 0:
            iou_per_class = metric_iou.compute()
            final_iou = iou_per_class[1].item()
            final_miou = iou_per_class.mean().item()
            final_f1 = metric_f1.compute()[1].item()
            final_acc = metric_acc.compute().item()
            
            print("\n FINAL BENGALURU TEST RESULTS:")
            print(f"   Built-Up IoU   : {final_iou:.4f}")
            print(f"   Mean IoU       : {final_miou:.4f}")
            print(f"   F1-Score       : {final_f1:.4f}")
            print(f"   Pixel Accuracy : {final_acc:.4f}")
            
            with open(f"final_results_mode{cfg.EXPERIMENT_MODE}.txt", "w") as f:
                f.write("FINAL BENGALURU TEST RESULTS\n")
                f.write(f"Built-Up IoU   : {final_iou:.4f}\n")
                f.write(f"Mean IoU       : {final_miou:.4f}\n")
                f.write(f"F1-Score       : {final_f1:.4f}\n")
                f.write(f"Pixel Accuracy : {final_acc:.4f}\n")

if __name__ == "__main__":
    train_segmentation()