import os
import sys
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

# restormer_generator.py is in the main project folder
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from restormer_generator import RestormerGenerator

try:
    from torchmetrics.classification import MulticlassJaccardIndex, MulticlassF1Score, MulticlassAccuracy
    HAS_METRICS = True
except ImportError:
    HAS_METRICS = False
    print("⚠️ torchmetrics not installed. Please run: pip install torchmetrics")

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

    STUDENT_WEIGHTS   = "best_stu_dual_stream_symmetric_kd.pth"  # pretrained student
    # The teacher is used only during training
    TEACHER_WEIGHTS   = "best_teacher_dual_stream.pth"
    
    GENERATOR_WEIGHTS = "outputs_restormer/latest_G_restormer.pth"
    SAR_PRETRAIN      = "best_sar_seg.pth"   # SAR-only model used to warm-start the SAR encoder
    
    KD_WEIGHT = 0.02
    FEATURE_KD_WEIGHT = 0.05
    CHECKPOINT_INTERVAL = 5
    EARLY_STOP_PATIENCE = 5
    
    SAR_AUX_WEIGHT = 0.35
    OPT_DROPOUT_P  = 0.30
    
    # True: no training, the released .pth files are used directly.
    # Set to False only to train again (this overwrites the student .pth file).
    EVAL_ONLY = True
    TEST_THRESHOLD = 0.44  # tuned on the Jaipur validation set
    
    THRESHOLD_TUNING = True
    THRESHOLD_MIN = 0.30
    THRESHOLD_MAX = 0.70
    THRESHOLD_STEP = 0.02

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
        
        if not os.path.exists(self.sar_dir):
            self.files = []
        else:
            self.files = [f for f in sorted(os.listdir(self.sar_dir)) if f.endswith('.npy')]

    def __len__(self):
        return len(self.files)

    def _load_sar(self, path):
        arr = np.load(path)
        vv, vh = arr[:, :, 0], arr[:, :, 1]
        ratio = vv / (vh + 1e-5)
        arr3 = np.stack([vv, vh, ratio], axis=-1)
        lo, hi = np.percentile(arr3, 2), np.percentile(arr3, 98)
        arr_norm = np.clip((arr3 - lo) / (hi - lo + 1e-8), 0.0, 1.0)
        tensor = torch.from_numpy(arr_norm).permute(2, 0, 1).float()
        tensor = (tensor - 0.5) / 0.5  
        return tensor

    def _load_probmap(self, path):
        arr = np.load(path)
        if len(arr.shape) == 3 and arr.shape[0] == 2:
            return torch.from_numpy(arr).float()
        return torch.from_numpy(arr).permute(2, 0, 1).float()

    def _load_opt(self, path):
        img = Image.open(path).convert("RGB")
        tensor = transforms.ToTensor()(img)
        return (tensor - 0.5) / 0.5 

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
        
        # NOTE: This loads TRUE OPTICAL
        opt_path = os.path.join(self.opt_dir, base_name + '.png')
        opt_tensor = self._load_opt(opt_path)
        
        mask_path = os.path.join(self.mask_dir, base_name + '.png')
        mask_tensor = self._load_mask(mask_path)
        
        prob_path = os.path.join(self.prob_dir, base_name + '.npy')
        prob_tensor = self._load_probmap(prob_path)
        
        sar_dem = torch.cat([sar_tensor, prob_tensor], dim=0)
        
        if self.split == 'train':
            if random.random() > 0.5:
                sar_dem = TF.hflip(sar_dem)
                opt_tensor = TF.hflip(opt_tensor)
                mask_tensor = TF.hflip(mask_tensor)
            if random.random() > 0.5:
                sar_dem = TF.vflip(sar_dem)
                opt_tensor = TF.vflip(opt_tensor)
                mask_tensor = TF.vflip(mask_tensor)
            
        return sar_dem, opt_tensor, mask_tensor

# ==============================================================================
# MODEL ARCHITECTURES (BOTH USE DUAL STREAM NOW)
# ==============================================================================
class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        out = self.conv1(x_cat)
        return self.sigmoid(out)


class DualStreamDeepLabV3(nn.Module):
    def __init__(self, num_classes=2, coco_init=True):
        super().__init__()
        # COCO weights are needed only to start training, not when a trained .pth is loaded
        weights = DeepLabV3_ResNet50_Weights.DEFAULT if coco_init else None
        
        base_sar = deeplabv3_resnet50(weights=weights, weights_backbone=None)
        self.sar_backbone = base_sar.backbone
        
        base_opt = deeplabv3_resnet50(weights=weights, weights_backbone=None)
        self.opt_backbone = base_opt.backbone
        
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
        
        fusion_in = 512 + 512 + 128 + 512
        
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(fusion_in, 2048, kernel_size=1, bias=False),
            nn.BatchNorm2d(2048),
            nn.ReLU(inplace=True)
        )
        
        self.fused_sa = SpatialAttention()
        
        self.sar_aux = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, num_classes, kernel_size=1)
        )
        
        self.classifier = base_sar.classifier
        self.classifier[4] = nn.Conv2d(256, num_classes, kernel_size=(1, 1))

    def forward(self, sar, opt, prob, drop_optical=False, return_aux=False, return_features=False):
        sar_feat_raw = self.sar_backbone(sar)['out']
        prob_feat_raw = self.prob_encoder(prob)
        
        sar_feat = self.sar_reduce(sar_feat_raw)
        prob_feat = self.prob_reduce(prob_feat_raw)
        
        if drop_optical:
            opt_feat = torch.zeros_like(sar_feat)
            attn_out = torch.zeros_like(sar_feat)
        else:
            opt_feat_raw = self.opt_backbone(opt)['out']
            opt_feat = self.opt_reduce(opt_feat_raw)
            
            B, C, H, W = sar_feat.shape
            query = sar_feat.view(B, C, -1).permute(0, 2, 1)
            key_val = opt_feat.view(B, C, -1).permute(0, 2, 1)
            
            attn_out, _ = self.cross_attn(query, key_val, key_val)
            attn_out = self.attn_norm(attn_out)
            attn_out = attn_out.permute(0, 2, 1).view(B, C, H, W)
        
        diff_feat = torch.abs(sar_feat - attn_out)
        fused = torch.cat([sar_feat, attn_out, prob_feat, diff_feat], dim=1)
        
        fused = self.fusion_conv(fused)
        fused = fused * self.fused_sa(fused)
        
        out = self.classifier(fused)
        out = F.interpolate(out, size=sar.shape[-2:], mode='bilinear', align_corners=False)
        
        if return_aux:
            sar_aux_logits = self.sar_aux(sar_feat)
            sar_aux_logits = F.interpolate(sar_aux_logits, size=sar.shape[-2:], mode='bilinear', align_corners=False)
            if return_features: return out, sar_aux_logits, fused
            return out, sar_aux_logits
        if return_features: return out, fused
        return out


# ==============================================================================
# CUSTOM LOSS FUNCTIONS
# ==============================================================================
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, reduction='none')
        pt = torch.exp(-ce)
        focal = self.alpha * ((1 - pt) ** self.gamma) * ce
        return focal.mean()

class DiceLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, inputs, targets):
        probs = torch.softmax(inputs, dim=1)[:, 1, :, :]
        targets_float = targets.float()
        
        intersection = (probs * targets_float).sum((1, 2))
        union = probs.sum((1, 2)) + targets_float.sum((1, 2))
        dice_score = (2. * intersection + 1e-6) / (union + 1e-6)
        return 1.0 - dice_score.mean()

def to_imagenet_norm(tensor_minus1_to_1):
    tensor_0_1 = (tensor_minus1_to_1 + 1.0) / 2.0
    mean = torch.tensor([0.485, 0.456, 0.406], device=tensor_minus1_to_1.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=tensor_minus1_to_1.device).view(1, 3, 1, 1)
    return (tensor_0_1 - mean) / std


def prepare_student_inputs(sar_dem):
    sar_only = sar_dem[:, :3, :, :]
    prob_tensor = sar_dem[:, 3:, :, :]
    sar_imagenet = to_imagenet_norm(sar_only)
    sar_01 = (sar_only + 1.0) / 2.0  
    return sar_imagenet, sar_01, prob_tensor


def load_sar_backbone_pretrained(student, weights_path):
    if not os.path.exists(weights_path):
        print(f"⚠️ SAR pretrain not found at {weights_path}; using COCO-pretrained init.")
        return
    state = torch.load(weights_path, map_location='cpu')
    backbone_state = {
        k.replace('backbone.', ''): v for k, v in state.items() if k.startswith('backbone.')
    }
    if not backbone_state:
        raise RuntimeError(f"No SAR backbone weights found in {weights_path}")
    student.sar_backbone.load_state_dict(backbone_state, strict=True)
    print(f"✅ Warm-started SAR backbone from {weights_path}")


def probs_to_preds(probs, threshold=0.5):
    built_up = probs[:, 1, :, :] >= threshold
    return built_up.long()


def compute_builtup_iou(preds, targets):
    pred_b = preds == 1
    tgt_b = targets == 1
    inter = (pred_b & tgt_b).sum().float()
    union = (pred_b | tgt_b).sum().float()
    if union == 0: return 1.0
    return (inter / union).item()


def run_tta_prediction(model, sar_in, fake_opt_in, prob_in):
    scales = [0.75, 1.0, 1.25]
    orig_size = sar_in.shape[-2:]
    total_probs = 0
    for scale in scales:
        if scale != 1.0:
            new_size = (int(orig_size[0] * scale), int(orig_size[1] * scale))
            s_sar = F.interpolate(sar_in, size=new_size, mode='bilinear', align_corners=False)
            s_opt = F.interpolate(fake_opt_in, size=new_size, mode='bilinear', align_corners=False)
            s_prob = F.interpolate(prob_in, size=new_size, mode='nearest')
        else:
            s_sar, s_opt, s_prob = sar_in, fake_opt_in, prob_in

        p0 = torch.softmax(model(s_sar, s_opt, s_prob), dim=1)
        p1 = TF.hflip(torch.softmax(model(TF.hflip(s_sar), TF.hflip(s_opt), TF.hflip(s_prob)), dim=1))
        p2 = TF.vflip(torch.softmax(model(TF.vflip(s_sar), TF.vflip(s_opt), TF.vflip(s_prob)), dim=1))
        p3 = TF.hflip(TF.vflip(torch.softmax(model(TF.vflip(TF.hflip(s_sar)), TF.vflip(TF.hflip(s_opt)), TF.vflip(TF.hflip(s_prob))), dim=1)))
        
        avg_scale_prob = (p0 + p1 + p2 + p3) / 4.0
        if scale != 1.0:
            avg_scale_prob = F.interpolate(avg_scale_prob, size=orig_size, mode='bilinear', align_corners=False)
        total_probs += avg_scale_prob
    return total_probs / len(scales)


def collect_probs(model, generator, loader, device, use_tta=False, use_amp=True):
    all_probs, all_masks = [], []
    model.eval()
    generator.eval()
    with torch.no_grad():
        for sar_dem, _, masks in loader:
            sar_dem = sar_dem.to(device)
            fake_opt = generator(sar_dem)
            sar_imagenet, _, prob_tensor = prepare_student_inputs(sar_dem)
            fake_opt_imagenet = to_imagenet_norm(fake_opt)
            with torch.cuda.amp.autocast(enabled=use_amp and torch.cuda.is_available()):
                if use_tta: probs = run_tta_prediction(model, sar_imagenet, fake_opt_imagenet, prob_tensor)
                else: probs = torch.softmax(model(sar_imagenet, fake_opt_imagenet, prob_tensor), dim=1)
            all_probs.append(probs[:, 1, :, :].cpu())
            all_masks.append(masks)
    return torch.cat(all_probs), torch.cat(all_masks)


def tune_builtup_threshold(all_probs, all_masks, cfg):
    best_t, best_iou = 0.5, 0.0
    thresholds = np.arange(cfg.THRESHOLD_MIN, cfg.THRESHOLD_MAX + 1e-6, cfg.THRESHOLD_STEP)
    for t in thresholds:
        preds = (all_probs >= t).long()
        iou = compute_builtup_iou(preds, all_masks)
        if iou > best_iou: best_iou, best_t = iou, float(t)
    return best_t, best_iou


# ==============================================================================
# TRAINING PIPELINE (SYMMETRIC KNOWLEDGE DISTILLATION)
# ==============================================================================
def train_student(cfg):
    """Runs only when EVAL_ONLY = False. Returns the threshold tuned on the validation set."""
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True
    print("Starting SYMMETRIC Dual Stream Training")
    
    train_ds = JointKDDataset(cfg.DATA_DIR, split='train')
    val_ds = JointKDDataset(cfg.DATA_DIR, split='val')
    
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise SystemExit("Training needs the train and val tiles in dataset_split/.")
        
    train_loader = DataLoader(train_ds, batch_size=cfg.BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=4)
    
    # ==============================================================================
    # 1. Init TEACHER (Dual Stream Oracle)
    # ==============================================================================
    teacher = DualStreamDeepLabV3(num_classes=cfg.NUM_CLASSES).to(cfg.DEVICE)
    load_pretrained(teacher, cfg.TEACHER_WEIGHTS, cfg.DEVICE)
    for p in teacher.parameters(): p.requires_grad = False

    # ==============================================================================
    # 2. Init GENERATOR (Frozen Translator) - Restormer
    # ==============================================================================
    generator = RestormerGenerator(in_c=5, out_c=3).to(cfg.DEVICE)
    load_pretrained(generator, cfg.GENERATOR_WEIGHTS, cfg.DEVICE)
    for p in generator.parameters(): p.requires_grad = False

    # ==============================================================================
    # 3. Init STUDENT (Dual Stream)
    # ==============================================================================
    student = DualStreamDeepLabV3(num_classes=cfg.NUM_CLASSES).to(cfg.DEVICE)
    load_sar_backbone_pretrained(student, find_path(cfg.SAR_PRETRAIN))

    optimizer = torch.optim.AdamW(student.parameters(), lr=cfg.LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.EPOCHS, eta_min=1e-6)
    
    criterion_dice = DiceLoss().to(cfg.DEVICE)
    criterion_focal = FocalLoss().to(cfg.DEVICE)
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    if HAS_METRICS:
        metric_iou_val = MulticlassJaccardIndex(num_classes=2, average='none').to(cfg.DEVICE)
        metric_iou_train = MulticlassJaccardIndex(num_classes=2, average='none').to(cfg.DEVICE)

    best_iou, no_improve = 0.0, 0
    ckpt_stu_path = cfg.STUDENT_WEIGHTS
    csv_path = "metrics_symmetric_kd.csv"
    
    with open(csv_path, mode='w', newline='') as f:
        csv.writer(f).writerow(['Epoch', 'Loss_Seg', 'Loss_Aux', 'Loss_KD', 'Total_Loss', 'Train_IoU', 'Val_Loss', 'Val_IoU'])
            
    for epoch in range(cfg.EPOCHS):
        student.train()
        if HAS_METRICS: metric_iou_train.reset()
        
        train_loss_seg = train_loss_aux = train_loss_kd = train_loss_feat_kd = train_loss_total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{cfg.EPOCHS} [Train]")
        # opt here is TRUE OPTICAL from the dataloader!
        for sar_dem, opt, masks in pbar:
            sar_dem, opt, masks = sar_dem.to(cfg.DEVICE), opt.to(cfg.DEVICE), masks.to(cfg.DEVICE)
            optimizer.zero_grad(set_to_none=True)
            
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                with torch.no_grad():
                    fake_opt = generator(sar_dem)
                    sar_imagenet, sar_01, prob_tensor = prepare_student_inputs(sar_dem)
                    fake_opt_imagenet = to_imagenet_norm(fake_opt)
                    true_opt_imagenet = to_imagenet_norm(opt)
                
                # -------------------------------------------------------------
                # 1. STUDENT FORWARD PASS (SAR + FAKE OPTICAL)
                # -------------------------------------------------------------
                student_logits, sar_aux_logits = student(
                    sar_imagenet, fake_opt_imagenet, prob_tensor,
                    drop_optical=(random.random() < cfg.OPT_DROPOUT_P), return_aux=True
                )
                
                loss_seg = criterion_dice(student_logits, masks) + 0.5 * criterion_focal(student_logits, masks)
                loss_aux = criterion_dice(sar_aux_logits, masks) + 0.5 * criterion_focal(sar_aux_logits, masks)
                
                # -------------------------------------------------------------
                # 2. SYMMETRIC KNOWLEDGE DISTILLATION (TEACHER USES TRUE OPTICAL)
                # -------------------------------------------------------------
                if cfg.KD_WEIGHT > 0 or cfg.FEATURE_KD_WEIGHT > 0:
                    with torch.no_grad():
                        # TEACHER LOOKS AT PRISTINE TRUE OPTICAL
                        teacher_logits, _, teacher_fused = teacher(
                            sar_imagenet, true_opt_imagenet, prob_tensor, 
                            drop_optical=False, return_aux=True, return_features=True
                        )
                    
                    # STUDENT LOOKS AT NOISY FAKE OPTICAL
                    kd_logits, _, student_fused = student(
                        sar_imagenet, fake_opt_imagenet, prob_tensor,
                        drop_optical=False, return_aux=True, return_features=True
                    )
                    
                    loss_kd = F.mse_loss(kd_logits, teacher_logits)
                    loss_feat_kd = F.mse_loss(student_fused, teacher_fused)
                else:
                    loss_kd = loss_feat_kd = torch.tensor(0.0, device=cfg.DEVICE)
                
                total_loss = loss_seg + cfg.SAR_AUX_WEIGHT * loss_aux + cfg.KD_WEIGHT * loss_kd + cfg.FEATURE_KD_WEIGHT * loss_feat_kd
                if HAS_METRICS: metric_iou_train.update(torch.argmax(student_logits, dim=1), masks)
            
            scaler.scale(total_loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            train_loss_seg += loss_seg.item()
            train_loss_aux += loss_aux.item()
            train_loss_kd += loss_kd.item()
            train_loss_feat_kd += loss_feat_kd.item()
            train_loss_total += total_loss.item()
            
            pbar.set_postfix(Seg=f"{loss_seg.item():.3f}", FeatKD=f"{cfg.FEATURE_KD_WEIGHT * loss_feat_kd.item():.3f}")
            
        student.eval()
        val_loss = 0
        if HAS_METRICS: metric_iou_val.reset()
            
        with torch.no_grad():
            for sar_dem, opt, masks in tqdm(val_loader, desc=f"Epoch {epoch+1}/{cfg.EPOCHS} [Val]"):
                sar_dem, opt, masks = sar_dem.to(cfg.DEVICE), opt.to(cfg.DEVICE), masks.to(cfg.DEVICE)
                fake_opt = generator(sar_dem)
                sar_imagenet, _, prob_tensor = prepare_student_inputs(sar_dem)
                
                outputs = student(sar_imagenet, to_imagenet_norm(fake_opt), prob_tensor)
                val_loss += (criterion_dice(outputs, masks) + 0.5 * criterion_focal(outputs, masks)).item()
                if HAS_METRICS: metric_iou_val.update(torch.argmax(outputs, dim=1), masks)

        iou_builtup_val, iou_builtup_train = metric_iou_val.compute()[1].item(), metric_iou_train.compute()[1].item()
        
        with open(csv_path, mode='a', newline='') as f:
            csv.writer(f).writerow([epoch+1, f"{train_loss_seg/len(train_loader):.4f}", f"{train_loss_aux/len(train_loader):.4f}",
                                    f"{train_loss_kd/len(train_loader):.4f}", f"{train_loss_total/len(train_loader):.4f}", 
                                    f"{iou_builtup_train:.4f}", f"{val_loss/len(val_loader):.4f}", f"{iou_builtup_val:.4f}"])
            
        if iou_builtup_val > best_iou:
            best_iou, no_improve = iou_builtup_val, 0
            torch.save(student.state_dict(), ckpt_stu_path)
            print("New Best IoU! Saved Symmetric Dual Stream Student weights.")
        else:
            no_improve += 1
            if no_improve >= cfg.EARLY_STOP_PATIENCE: break
        scheduler.step()

    # Tune the built-up threshold on the validation set
    if not cfg.THRESHOLD_TUNING: return 0.5
    load_pretrained(student, cfg.STUDENT_WEIGHTS, cfg.DEVICE)
    val_probs, val_masks = collect_probs(student, generator, val_loader, cfg.DEVICE, use_tta=False, use_amp=True)
    best_threshold, val_iou_tuned = tune_builtup_threshold(val_probs, val_masks, cfg)
    print(f"   Best threshold: {best_threshold:.2f} | Val Built-Up IoU: {val_iou_tuned:.4f}")
    return best_threshold


# ==============================================================================
# EVALUATION WITH THE PRETRAINED STUDENT (NO TRAINING)
# ==============================================================================
def evaluate_student(cfg, threshold):
    if not HAS_METRICS:
        raise SystemExit("Please run: pip install torchmetrics")
    generator = RestormerGenerator(in_c=5, out_c=3).to(cfg.DEVICE)
    load_pretrained(generator, cfg.GENERATOR_WEIGHTS, cfg.DEVICE)
    student = DualStreamDeepLabV3(num_classes=cfg.NUM_CLASSES, coco_init=False).to(cfg.DEVICE)
    load_pretrained(student, cfg.STUDENT_WEIGHTS, cfg.DEVICE)

    test_ds = JointKDDataset(find_path(cfg.DATA_DIR), split='test')
    if len(test_ds) == 0:
        raise SystemExit("No test tiles found in dataset_split/test/sar.")
    test_loader = DataLoader(test_ds, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=0)

    metric_iou_test = MulticlassJaccardIndex(num_classes=2, average='none').to(cfg.DEVICE)
    metric_f1_test = MulticlassF1Score(num_classes=2, average='none').to(cfg.DEVICE)
    with torch.no_grad():
        # The true optical image from the loader is not used: the student sees only SAR-derived inputs
        for sar_dem, _, masks in tqdm(test_loader, desc="[Test]"):
            sar_dem, masks = sar_dem.to(cfg.DEVICE), masks.to(cfg.DEVICE)
            fake_opt = generator(sar_dem)
            sar_imagenet, _, prob_tensor = prepare_student_inputs(sar_dem)
            avg_probs = run_tta_prediction(student, sar_imagenet, to_imagenet_norm(fake_opt), prob_tensor)
            preds = probs_to_preds(avg_probs, threshold=threshold)
            metric_iou_test.update(preds, masks)
            metric_f1_test.update(preds, masks)

    iou_per_class = metric_iou_test.compute()  # [background, built-up]
    print(f"\nTEST RESULTS ON BANGALORE ({len(test_ds)} tiles): SAR + synthetic optical + KD (student)")
    print(f"   Threshold          : {threshold:.2f}")
    print(f"   Built-Up IoU       : {iou_per_class[1].item():.4f}")
    print(f"   Built-Up F1        : {metric_f1_test.compute()[1].item():.4f}")
    print(f"   Mean IoU           : {iou_per_class.mean().item():.4f}")


if __name__ == "__main__":
    cfg = Config()
    threshold = cfg.TEST_THRESHOLD
    if cfg.EVAL_ONLY:
        print("Training is off: using the pretrained .pth files.")
    else:
        threshold = train_student(cfg)
    evaluate_student(cfg, threshold)
