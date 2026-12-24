"""
Trains RestormerGenerator with the SAME loss stack as your best UNet
translator run: L1 + GAN + Edge + VGG Perceptual.
Input: 5 channels (SAR[3] + prob map[2]) — matches UNetGenerator(5,3) exactly.
"""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from torchvision.models import vgg16, VGG16_Weights
from PIL import Image
from tqdm import tqdm
import pandas as pd

from restormer_generator import RestormerGenerator

# ==============================================================================
# CONFIG
# ==============================================================================
class RestormerCFG:
    DATA_DIR     = "dataset_split/train"
    OUTPUT_DIR   = "outputs_restormer"
    IN_CHANNELS  = 5        # SAR(3) + probmap(2)
    OUT_CHANNELS = 3
    BATCH_SIZE   = 4
    EPOCHS       = 0
    LR           = 2e-4
    B1, B2       = 0.5, 0.999

    LAMBDA_L1    = 100.0
    LAMBDA_GAN   = 1.0
    LAMBDA_EDGE  = 10.0
    LAMBDA_PERC  = 10.0


# ==============================================================================
# DATASET (SAR + prob map, 5ch)
# ==============================================================================
class PairedDataset(Dataset):
    def __init__(self, data_dir):
        self.sar_dir  = os.path.join(data_dir, "sar")
        self.opt_dir  = os.path.join(data_dir, "optical")
        self.mask_dir = os.path.join(data_dir, "masks")
        self.prob_dir = os.path.join(data_dir, "sar_probmaps")

        sar_files = sorted([f for f in os.listdir(self.sar_dir) if f.endswith('.npy')])
        opt_files = sorted([f for f in os.listdir(self.opt_dir) if f.endswith('.png')])
        self.pairs = list(zip(sar_files, opt_files))
        print(f"  Dataset: {len(self.pairs)} pairs from {data_dir}")

    def __len__(self):
        return len(self.pairs)

    def _load_sar(self, path):
        arr = np.load(path)
        vv, vh = arr[:, :, 0], arr[:, :, 1]
        ratio = vv / (vh + 1e-5)
        arr3 = np.stack([vv, vh, ratio], axis=-1)
        lo, hi = np.percentile(arr3, 2), np.percentile(arr3, 98)
        arr3 = np.clip((arr3 - lo) / (hi - lo + 1e-8), 0.0, 1.0)
        arr3 = (arr3 - 0.5) / 0.5
        return torch.from_numpy(arr3).permute(2, 0, 1).float()

    def _load_probmap(self, path):
        arr = np.load(path)
        if len(arr.shape) == 3 and arr.shape[0] == 2:
            return torch.from_numpy(arr).float()
        return torch.from_numpy(arr).permute(2, 0, 1).float()

    def _load_opt(self, path):
        img = Image.open(path).convert("RGB")
        tensor = transforms.ToTensor()(img)
        tensor = transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))(tensor)
        return tensor

    def _load_mask(self, path):
        mask = np.array(Image.open(path).convert("L").resize((256, 256), Image.NEAREST))
        mask = (mask > 0).astype(np.int64)
        return torch.from_numpy(mask).long()

    def __getitem__(self, idx):
        sar_name, opt_name = self.pairs[idx]
        base = sar_name.replace('.npy', '')

        sar = self._load_sar(os.path.join(self.sar_dir, sar_name))
        prob = self._load_probmap(os.path.join(self.prob_dir, base + '.npy'))
        sar_dem = torch.cat([sar, prob], dim=0)   # 5 channels

        opt = self._load_opt(os.path.join(self.opt_dir, opt_name))
        mask = self._load_mask(os.path.join(self.mask_dir, base + '.png'))

        if torch.rand(1) > 0.5:
            sar_dem = TF.hflip(sar_dem)
            opt = TF.hflip(opt)
            mask = TF.hflip(mask.unsqueeze(0)).squeeze(0)
        if torch.rand(1) > 0.5:
            sar_dem = TF.vflip(sar_dem)
            opt = TF.vflip(opt)
            mask = TF.vflip(mask.unsqueeze(0)).squeeze(0)

        return {"sar": sar_dem, "opt": opt, "mask": mask}


# ==============================================================================
# LOSSES
# ==============================================================================
class SobelEdgeLoss(nn.Module):
    def __init__(self):
        super().__init__()
        kx = torch.tensor([[-1.,0.,1.],[-2.,0.,2.],[-1.,0.,1.]]).view(1,1,3,3)
        ky = torch.tensor([[-1.,-2.,-1.],[0.,0.,0.],[1.,2.,1.]]).view(1,1,3,3)
        self.register_buffer('wx', kx)
        self.register_buffer('wy', ky)

    def forward(self, fake, real):
        gr = (0.299*real[:,0:1] + 0.587*real[:,1:2] + 0.114*real[:,2:3])
        gf = (0.299*fake[:,0:1] + 0.587*fake[:,1:2] + 0.114*fake[:,2:3])
        return (F.l1_loss(F.conv2d(gf, self.wx, padding=1), F.conv2d(gr, self.wx, padding=1)) +
                F.l1_loss(F.conv2d(gf, self.wy, padding=1), F.conv2d(gr, self.wy, padding=1)))


class VGGPerceptualLoss(nn.Module):
    def __init__(self, layers=(3, 8, 15, 22)):
        super().__init__()
        vgg = vgg16(weights=VGG16_Weights.DEFAULT).features
        self.slices = nn.ModuleList()
        prev = 0
        for l in layers:
            self.slices.append(nn.Sequential(*list(vgg.children())[prev:l+1]))
            prev = l + 1
        for p in self.parameters():
            p.requires_grad = False
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1))

    def _norm(self, x):
        x = (x + 1.0) / 2.0
        return (x - self.mean) / self.std

    def forward(self, fake, real):
        f, r = self._norm(fake), self._norm(real)
        loss = 0.0
        for slice_ in self.slices:
            f = slice_(f)
            r = slice_(r)
            loss = loss + F.l1_loss(f, r.detach())
        return loss


# ==============================================================================
# DISCRIMINATOR
# ==============================================================================
class PatchDiscriminator(nn.Module):
    def __init__(self, in_c=6):
        super().__init__()
        def block(a, b, norm=True):
            layers = [nn.Conv2d(a, b, 4, 2, 1)]
            if norm: layers.append(nn.BatchNorm2d(b))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers
        self.model = nn.Sequential(
            *block(in_c, 64, norm=False), *block(64,128), *block(128,256),
            nn.Conv2d(256,512,4,1,1), nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2,inplace=True), nn.Conv2d(512,1,4,1,1)
        )

    def forward(self, x):
        return self.model(x)


def weights_init_normal(m):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find("BatchNorm") != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0.0)


def save_images(sar_rgb, fake, real, epoch, folder):
    os.makedirs(folder, exist_ok=True)
    n = min(8, sar_rgb.size(0))
    row1 = torch.cat([sar_rgb[i] for i in range(n)], dim=2)
    row2 = torch.cat([fake[i] for i in range(n)], dim=2)
    row3 = torch.cat([real[i] for i in range(n)], dim=2)
    grid = torch.cat([row1, row2, row3], dim=1)
    grid = (grid * 0.5 + 0.5).clamp(0, 1)
    TF.to_pil_image(grid.cpu()).save(f"{folder}/epoch_{epoch:03d}.png")


# ==============================================================================
# MAIN
# ==============================================================================
def main():
    print("=" * 60)
    print("Restormer Generator Training (5ch input, L1+GAN+Edge+VGG-Perceptual)")
    print("=" * 60)

    torch.backends.cudnn.benchmark = True
    cfg = RestormerCFG()
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    dataset = PairedDataset(cfg.DATA_DIR)
    dataloader = DataLoader(dataset, batch_size=cfg.BATCH_SIZE, shuffle=True,
                             num_workers=4, pin_memory=True, drop_last=True)

    G = RestormerGenerator(in_c=cfg.IN_CHANNELS, out_c=cfg.OUT_CHANNELS).to(DEVICE)
    D = PatchDiscriminator(in_c=6).to(DEVICE)   # 3 (SAR rgb) + 3 (opt/fake) = 6
    D.apply(weights_init_normal)

    crit_GAN  = nn.BCEWithLogitsLoss()
    crit_L1   = nn.L1Loss()
    crit_Edge = SobelEdgeLoss().to(DEVICE)
    crit_Perc = VGGPerceptualLoss().to(DEVICE)

    opt_G = optim.Adam(G.parameters(), lr=cfg.LR, betas=(cfg.B1, cfg.B2))
    opt_D = optim.Adam(D.parameters(), lr=cfg.LR, betas=(cfg.B1, cfg.B2))

    def lr_rule(ep): return 1.0 - max(0, ep - 20) / 20.0
    sched_G = torch.optim.lr_scheduler.LambdaLR(opt_G, lr_lambda=lr_rule)
    sched_D = torch.optim.lr_scheduler.LambdaLR(opt_D, lr_lambda=lr_rule)

    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    log_path = os.path.join(cfg.OUTPUT_DIR, "training_log.csv")
    pd.DataFrame(columns=["Epoch", "Loss_G", "Loss_D", "Loss_Perc"]).to_csv(log_path, index=False)

    for epoch in range(1, cfg.EPOCHS + 1):
        G.train(); D.train()
        tot_G, tot_D, tot_perc = 0.0, 0.0, 0.0

        pbar = tqdm(dataloader, desc=f"[Restormer] Epoch {epoch}/{cfg.EPOCHS}")
        for batch in pbar:
            sar = batch["sar"].to(DEVICE, non_blocking=True)   # 5ch
            opt = batch["opt"].to(DEVICE, non_blocking=True)
            sar_rgb = sar[:, :3, :, :]   # for discriminator / visualization only

            opt_G.zero_grad()
            fake = G(sar)
            pred_fake = D(torch.cat([sar_rgb, fake], 1))

            loss_G_GAN = crit_GAN(pred_fake, torch.ones_like(pred_fake))
            loss_L1    = crit_L1(fake, opt) * cfg.LAMBDA_L1
            loss_Edge  = crit_Edge(fake, opt) * cfg.LAMBDA_EDGE
            loss_Perc  = crit_Perc(fake, opt) * cfg.LAMBDA_PERC

            loss_G = loss_G_GAN + loss_L1 + loss_Edge + loss_Perc
            loss_G.backward()
            opt_G.step()

            opt_D.zero_grad()
            pred_real = D(torch.cat([sar_rgb, opt], 1))
            loss_D_real = crit_GAN(pred_real, torch.ones_like(pred_real))
            pred_fake_detach = D(torch.cat([sar_rgb, fake.detach()], 1))
            loss_D_fake = crit_GAN(pred_fake_detach, torch.zeros_like(pred_fake_detach))
            loss_D = (loss_D_real + loss_D_fake) * 0.5
            loss_D.backward()
            opt_D.step()

            tot_G += loss_G.item(); tot_D += loss_D.item(); tot_perc += loss_Perc.item()
            pbar.set_postfix(D=f"{loss_D.item():.2f}", G=f"{loss_G.item():.2f}", Perc=f"{loss_Perc.item():.2f}")

        n = len(dataloader)
        sched_G.step(); sched_D.step()
        save_images(sar_rgb, fake, opt, epoch, os.path.join(cfg.OUTPUT_DIR, "images"))
        pd.DataFrame([[epoch, tot_G/n, tot_D/n, tot_perc/n]]).to_csv(log_path, mode='a', header=False, index=False)
        torch.save(G.state_dict(), os.path.join(cfg.OUTPUT_DIR, "latest_G_restormer.pth"))

    print("\nDone! Trained Restormer (5ch, L1+GAN+Edge+VGG-Perceptual).")


if __name__ == "__main__":
    main()