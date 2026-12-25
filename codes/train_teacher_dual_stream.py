import os
import random
import csv
import torch
import torch.nn as nn
import torch.nn.functional as F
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
    print("⚠️ torchmetrics not installed.")

# ==============================================================================
# CONFIGURATION
# ==============================================================================
class Config:
    DATA_DIR    = "dataset_split" 
    BATCH_SIZE  = 4  
    EPOCHS      = 20
    NUM_CLASSES = 2  
    LR          = 1e-4
    
    DEVICE      = 'cuda' if torch.cuda.is_available() else 'cpu'

    TEACHER_WEIGHTS = "best_teacher_dual_stream.pth"  # pretrained teacher
    
    CHECKPOINT_INTERVAL = 5
    EARLY_STOP_PATIENCE = 5
    
    SAR_AUX_WEIGHT = 0.35
    OPT_DROPOUT_P  = 0.0 # Keep at 0.0, we want the Oracle to learn perfectly from True Optical
    
    # True: no training, the released best_teacher_dual_stream.pth is used directly.
    # Set to False only to train again (this overwrites the .pth file).
    EVAL_ONLY = True

# ==============================================================================
# PRETRAINED FILES
# ==============================================================================
CODES_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(CODES_DIR)

def find_path(name):
    """Look for a file or folder here, in weights/, and in the main project folder."""
    for folder in ("", "weights", CODES_DIR, os.path.join(REPO_DIR, "weights"), REPO_DIR):
        for candidate in (name, os.path.basename(name)):
            path = os.path.join(folder, candidate)
            if os.path.exists(path):
                return path
    raise FileNotFoundError(f"{name} not found. Put the .pth files in weights/ and the tiles in dataset_split/ (see README).")

def load_pretrained(model, name, device):
    """Load a trained .pth file. strict=True stops the run if the file does not match the model."""
    path = find_path(name)
    model.load_state_dict(torch.load(path, map_location=device), strict=True)
    model.eval()
    print(f"✅ Loaded pretrained model: {path}")

# ==============================================================================
# DATASET LOADER
# ==============================================================================
class JointKDDataset(Dataset):
    def __init__(self, root_dir, split='train'):
        self.split = split
        split_dir = os.path.join(root_dir, split)
        self.sar_dir = os.path.join(split_dir, 'sar')
        self.opt_dir = os.path.join(split_dir, 'optical')
        self.mask_dir = os.path.join(split_dir, 'masks')
        self.prob_dir = os.path.join(split_dir, 'sar_probmaps')
        
        self.files = [f for f in sorted(os.listdir(self.sar_dir)) if f.endswith('.npy')] if os.path.exists(self.sar_dir) else []

    def __len__(self): return len(self.files)

    def _load_sar(self, path):
        arr = np.load(path)
        vv, vh = arr[:, :, 0], arr[:, :, 1]
        ratio = vv / (vh + 1e-5)
        arr3 = np.stack([vv, vh, ratio], axis=-1)
        lo, hi = np.percentile(arr3, 2), np.percentile(arr3, 98)
        arr_norm = np.clip((arr3 - lo) / (hi - lo + 1e-8), 0.0, 1.0)
        tensor = torch.from_numpy(arr_norm).permute(2, 0, 1).float()
        return (tensor - 0.5) / 0.5  

    def _load_probmap(self, path):
        arr = np.load(path)
        if len(arr.shape) == 3 and arr.shape[0] == 2: return torch.from_numpy(arr).float()
        return torch.from_numpy(arr).permute(2, 0, 1).float()

    def _load_opt(self, path):
        img = Image.open(path).convert("RGB")
        return (transforms.ToTensor()(img) - 0.5) / 0.5 

    def _load_mask(self, path):
        mask = (np.array(Image.open(path).convert("L")) > 0).astype(np.int64)
        return torch.from_numpy(mask)

    def __getitem__(self, idx):
        base_name = self.files[idx].replace('.npy', '')
        sar_tensor = self._load_sar(os.path.join(self.sar_dir, self.files[idx]))
        opt_tensor = self._load_opt(os.path.join(self.opt_dir, base_name + '.png'))
        mask_tensor = self._load_mask(os.path.join(self.mask_dir, base_name + '.png'))
        prob_tensor = self._load_probmap(os.path.join(self.prob_dir, base_name + '.npy'))
        
        sar_dem = torch.cat([sar_tensor, prob_tensor], dim=0)
        
        if self.split == 'train':
            if random.random() > 0.5:
                sar_dem, opt_tensor, mask_tensor = TF.hflip(sar_dem), TF.hflip(opt_tensor), TF.hflip(mask_tensor)
            if random.random() > 0.5:
                sar_dem, opt_tensor, mask_tensor = TF.vflip(sar_dem), TF.vflip(opt_tensor), TF.vflip(mask_tensor)
            
        return sar_dem, opt_tensor, mask_tensor

# ==============================================================================
# MODEL ARCHITECTURES
# ==============================================================================
class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv1(torch.cat([avg_out, max_out], dim=1)))

class DualStreamDeepLabV3(nn.Module):
    def __init__(self, num_classes=2, coco_init=True):
        super().__init__()
        # COCO weights are needed only to start training, not when a trained .pth is loaded
        weights = DeepLabV3_ResNet50_Weights.DEFAULT if coco_init else None
        base_sar = deeplabv3_resnet50(weights=weights, weights_backbone=None)
        self.sar_backbone = base_sar.backbone
        self.opt_backbone = deeplabv3_resnet50(weights=weights, weights_backbone=None).backbone
        
        self.prob_encoder = nn.Sequential(
            nn.Conv2d(2, 64, 4, 2, 1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 4, 2, 1), nn.ReLU(inplace=True)
        )
        
        self.sar_reduce = nn.Sequential(nn.Conv2d(2048, 512, 1, bias=False), nn.BatchNorm2d(512), nn.ReLU(inplace=True))
        self.opt_reduce = nn.Sequential(nn.Conv2d(2048, 512, 1, bias=False), nn.BatchNorm2d(512), nn.ReLU(inplace=True))
        self.prob_reduce = nn.Sequential(nn.Conv2d(256, 128, 1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True))
        
        self.cross_attn = nn.MultiheadAttention(embed_dim=512, num_heads=4, batch_first=True)
        self.attn_norm = nn.LayerNorm(512)
        
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(1664, 2048, kernel_size=1, bias=False), nn.BatchNorm2d(2048), nn.ReLU(inplace=True)
        )
        self.fused_sa = SpatialAttention()
        
        self.sar_aux = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=3, padding=1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, num_classes, kernel_size=1)
        )
        
        self.classifier = base_sar.classifier
        self.classifier[4] = nn.Conv2d(256, num_classes, kernel_size=(1, 1))

    def forward(self, sar, opt, prob, drop_optical=False, return_aux=False, return_features=False):
        sar_feat = self.sar_reduce(self.sar_backbone(sar)['out'])
        prob_feat = self.prob_reduce(self.prob_encoder(prob))
        
        if drop_optical:
            opt_feat = torch.zeros_like(sar_feat)
            attn_out = torch.zeros_like(sar_feat)
        else:
            opt_feat = self.opt_reduce(self.opt_backbone(opt)['out'])
            B, C, H, W = sar_feat.shape
            query, key_val = sar_feat.view(B, C, -1).permute(0, 2, 1), opt_feat.view(B, C, -1).permute(0, 2, 1)
            attn_out, _ = self.cross_attn(query, key_val, key_val)
            attn_out = self.attn_norm(attn_out).permute(0, 2, 1).view(B, C, H, W)
        
        diff_feat = torch.abs(sar_feat - (opt_feat if not drop_optical else 0))
        fused = self.fusion_conv(torch.cat([sar_feat, attn_out, prob_feat, diff_feat], dim=1))
        fused = fused * self.fused_sa(fused)
        
        out = F.interpolate(self.classifier(fused), size=sar.shape[-2:], mode='bilinear', align_corners=False)
        
        if return_aux:
            sar_aux_logits = F.interpolate(self.sar_aux(sar_feat), size=sar.shape[-2:], mode='bilinear', align_corners=False)
            if return_features: return out, sar_aux_logits, fused
            return out, sar_aux_logits
        if return_features: return out, fused
        return out


# ==============================================================================
# LOSS FUNCTIONS & HELPERS
# ==============================================================================
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, reduction='none')
        pt = torch.exp(-ce)
        return (self.alpha * ((1 - pt) ** self.gamma) * ce).mean()

class DiceLoss(nn.Module):
    def forward(self, inputs, targets):
        probs = torch.softmax(inputs, dim=1)[:, 1, :, :]
        intersection = (probs * targets.float()).sum((1, 2))
        union = probs.sum((1, 2)) + targets.float().sum((1, 2))
        return 1.0 - ((2. * intersection + 1e-6) / (union + 1e-6)).mean()

def to_imagenet_norm(tensor_minus1_to_1):
    tensor_0_1 = (tensor_minus1_to_1 + 1.0) / 2.0
    mean = torch.tensor([0.485, 0.456, 0.406], device=tensor_minus1_to_1.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=tensor_minus1_to_1.device).view(1, 3, 1, 1)
    return (tensor_0_1 - mean) / std

def prepare_student_inputs(sar_dem):
    sar_only = sar_dem[:, :3, :, :]
    prob_tensor = sar_dem[:, 3:, :, :]
    return to_imagenet_norm(sar_only), (sar_only + 1.0) / 2.0, prob_tensor

def run_tta_prediction(model, sar_in, true_opt_in, prob_in):
    scales, orig_size, total_probs = [0.75, 1.0, 1.25], sar_in.shape[-2:], 0
    for scale in scales:
        if scale != 1.0:
            new_size = (int(orig_size[0] * scale), int(orig_size[1] * scale))
            s_sar = F.interpolate(sar_in, size=new_size, mode='bilinear', align_corners=False)
            s_opt = F.interpolate(true_opt_in, size=new_size, mode='bilinear', align_corners=False)
            s_prob = F.interpolate(prob_in, size=new_size, mode='nearest')
        else:
            s_sar, s_opt, s_prob = sar_in, true_opt_in, prob_in

        p0 = torch.softmax(model(s_sar, s_opt, s_prob), dim=1)
        p1 = TF.hflip(torch.softmax(model(TF.hflip(s_sar), TF.hflip(s_opt), TF.hflip(s_prob)), dim=1))
        p2 = TF.vflip(torch.softmax(model(TF.vflip(s_sar), TF.vflip(s_opt), TF.vflip(s_prob)), dim=1))
        p3 = TF.hflip(TF.vflip(torch.softmax(model(TF.vflip(TF.hflip(s_sar)), TF.vflip(TF.hflip(s_opt)), TF.vflip(TF.hflip(s_prob))), dim=1)))
        
        avg_scale_prob = (p0 + p1 + p2 + p3) / 4.0
        if scale != 1.0: avg_scale_prob = F.interpolate(avg_scale_prob, size=orig_size, mode='bilinear', align_corners=False)
        total_probs += avg_scale_prob
    return total_probs / len(scales)

# ==============================================================================
# TRAINING PIPELINE (TEACHER ORACLE)
# ==============================================================================
def train_teacher(cfg):
    """Runs only when EVAL_ONLY = False."""
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True
    train_ds = JointKDDataset(cfg.DATA_DIR, split='train')
    val_ds = JointKDDataset(cfg.DATA_DIR, split='val')
    train_loader = DataLoader(train_ds, batch_size=cfg.BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=4)
    
    # 1. Init TEACHER (Dual Stream)
    teacher = DualStreamDeepLabV3(num_classes=cfg.NUM_CLASSES).to(cfg.DEVICE)

    optimizer = torch.optim.AdamW(teacher.parameters(), lr=cfg.LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.EPOCHS, eta_min=1e-6)
    
    criterion_dice = DiceLoss().to(cfg.DEVICE)
    criterion_focal = FocalLoss().to(cfg.DEVICE)
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())
    
    metric_iou_val = MulticlassJaccardIndex(num_classes=2, average='none').to(cfg.DEVICE)
    metric_iou_train = MulticlassJaccardIndex(num_classes=2, average='none').to(cfg.DEVICE)

    best_iou = 0.0
    no_improve = 0
    ckpt_teacher_path = cfg.TEACHER_WEIGHTS
    csv_path = "metrics_teacher_dual_stream.csv"
    
    with open(csv_path, mode='w', newline='') as f:
        csv.writer(f).writerow(['Epoch', 'Loss_Seg', 'Loss_Aux', 'Total_Loss', 'Train_IoU', 'Val_Loss', 'Val_IoU'])
            
    for epoch in range(cfg.EPOCHS):
        teacher.train()
        metric_iou_train.reset()
        
        train_loss_seg = 0
        train_loss_aux = 0
        train_loss_total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{cfg.EPOCHS} [Train]")
        for sar_dem, opt, masks in pbar:
            sar_dem, opt, masks = sar_dem.to(cfg.DEVICE), opt.to(cfg.DEVICE), masks.to(cfg.DEVICE)
            optimizer.zero_grad(set_to_none=True)
            
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                sar_imagenet, sar_01, prob_tensor = prepare_student_inputs(sar_dem)
                true_opt_imagenet = to_imagenet_norm(opt)
                
                # Forward pass with TRUE OPTICAL
                logits, sar_aux_logits = teacher(
                    sar_imagenet, true_opt_imagenet, prob_tensor,
                    drop_optical=(random.random() < cfg.OPT_DROPOUT_P), return_aux=True
                )
                
                # Standard Loss (No KD!)
                loss_seg = criterion_dice(logits, masks) + 0.5 * criterion_focal(logits, masks)
                loss_aux = criterion_dice(sar_aux_logits, masks) + 0.5 * criterion_focal(sar_aux_logits, masks)
                
                total_loss = loss_seg + cfg.SAR_AUX_WEIGHT * loss_aux
                
                metric_iou_train.update(torch.argmax(logits, dim=1), masks)
            
            scaler.scale(total_loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            train_loss_seg += loss_seg.item()
            train_loss_aux += loss_aux.item()
            train_loss_total += total_loss.item()
            
            pbar.set_postfix(Total=f"{total_loss.item():.3f}")
            
        teacher.eval()
        val_loss = 0
        metric_iou_val.reset()
            
        with torch.no_grad():
            for sar_dem, opt, masks in tqdm(val_loader, desc="[Val]"):
                sar_dem, opt, masks = sar_dem.to(cfg.DEVICE), opt.to(cfg.DEVICE), masks.to(cfg.DEVICE)
                sar_imagenet, _, prob_tensor = prepare_student_inputs(sar_dem)
                
                outputs = teacher(sar_imagenet, to_imagenet_norm(opt), prob_tensor)
                val_loss += (criterion_dice(outputs, masks) + 0.5 * criterion_focal(outputs, masks)).item()
                metric_iou_val.update(torch.argmax(outputs, dim=1), masks)

        iou_builtup_val = metric_iou_val.compute()[1].item()
        iou_builtup_train = metric_iou_train.compute()[1].item()
        
        with open(csv_path, mode='a', newline='') as f:
            csv.writer(f).writerow([
                epoch+1, 
                f"{train_loss_seg/len(train_loader):.4f}", 
                f"{train_loss_aux/len(train_loader):.4f}", 
                f"{train_loss_total/len(train_loader):.4f}", 
                f"{iou_builtup_train:.4f}", 
                f"{val_loss/len(val_loader):.4f}", 
                f"{iou_builtup_val:.4f}"
            ])
            
        if iou_builtup_val > best_iou:
            best_iou = iou_builtup_val
            no_improve = 0
            torch.save(teacher.state_dict(), ckpt_teacher_path)
            print(f"New Best IoU: {best_iou:.4f}! Saved model weights.")
        else:
            no_improve += 1
            if no_improve >= cfg.EARLY_STOP_PATIENCE: 
                print("Early stopping triggered.")
                break
        scheduler.step()


# ==============================================================================
# EVALUATION WITH THE PRETRAINED TEACHER (NO TRAINING)
# ==============================================================================
def evaluate_teacher(cfg):
    if not HAS_METRICS:
        raise SystemExit("Please run: pip install torchmetrics")
    teacher = DualStreamDeepLabV3(num_classes=cfg.NUM_CLASSES, coco_init=False).to(cfg.DEVICE)
    load_pretrained(teacher, cfg.TEACHER_WEIGHTS, cfg.DEVICE)

    test_ds = JointKDDataset(find_path(cfg.DATA_DIR), split='test')
    if len(test_ds) == 0:
        raise SystemExit("No test tiles found in dataset_split/test/sar.")
    test_loader = DataLoader(test_ds, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=0)

    metric_iou_test = MulticlassJaccardIndex(num_classes=2, average='none').to(cfg.DEVICE)
    metric_f1_test = MulticlassF1Score(num_classes=2, average='none').to(cfg.DEVICE)
    with torch.no_grad():
        for sar_dem, opt, masks in tqdm(test_loader, desc="[Test]"):
            sar_dem, opt, masks = sar_dem.to(cfg.DEVICE), opt.to(cfg.DEVICE), masks.to(cfg.DEVICE)
            sar_imagenet, _, prob_tensor = prepare_student_inputs(sar_dem)
            avg_probs = run_tta_prediction(teacher, sar_imagenet, to_imagenet_norm(opt), prob_tensor)
            preds = (avg_probs[:, 1, :, :] >= 0.5).long()
            metric_iou_test.update(preds, masks)
            metric_f1_test.update(preds, masks)

    iou_per_class = metric_iou_test.compute()  # [background, built-up]
    print(f"\nTEST RESULTS ON BANGALORE ({len(test_ds)} tiles): SAR + true optical (teacher)")
    print(f"   Built-Up IoU       : {iou_per_class[1].item():.4f}")
    print(f"   Built-Up F1        : {metric_f1_test.compute()[1].item():.4f}")
    print(f"   Mean IoU           : {iou_per_class.mean().item():.4f}")


if __name__ == "__main__":
    cfg = Config()
    if cfg.EVAL_ONLY:
        print("Training is off: using the pretrained .pth file.")
    else:
        train_teacher(cfg)
    evaluate_teacher(cfg)
