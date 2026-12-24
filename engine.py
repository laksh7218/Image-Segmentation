"""Loads the trained .pth files and predicts. There is no training code here."""
import os
import threading

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.segmentation import deeplabv3_resnet50

from restormer_generator import RestormerGenerator

WEIGHTS_DIR = os.environ.get("WEIGHTS_DIR", "weights")
BASELINE = "best_seg_mode1.pth"
TEACHER = "best_teacher_dual_stream.pth"
STUDENT = "best_stu_dual_stream_symmetric_kd.pth"
TRANSLATOR = "latest_G_restormer.pth"
NEEDED = {"1": [BASELINE], "2": [TEACHER], "3": [STUDENT, TRANSLATOR]}
THRESHOLD = {"1": 0.5, "2": 0.5, "3": 0.44}   # as reported in the paper
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class SarOnly(nn.Module):
    """Use case 1. Same layers as sar_only_segmentation.py."""
    def __init__(self):
        super().__init__()
        self.model = deeplabv3_resnet50(weights=None, weights_backbone=None, num_classes=2, aux_loss=True)

    def forward(self, x):
        return self.model(x)["out"]


class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(2, 1, 7, padding=3, bias=False)

    def forward(self, x):
        pooled = torch.cat([x.mean(1, keepdim=True), x.max(1, keepdim=True)[0]], dim=1)
        return torch.sigmoid(self.conv1(pooled))


def reduce_block(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))


class DualStream(nn.Module):
    """Use cases 2 and 3. Same layers as the teacher and student scripts.
    The teacher takes its difference branch before cross-attention, the student after it."""
    def __init__(self, teacher):
        super().__init__()
        self.teacher = teacher
        base = deeplabv3_resnet50(weights=None, weights_backbone=None, num_classes=2, aux_loss=False)
        self.sar_backbone = base.backbone
        self.opt_backbone = deeplabv3_resnet50(weights=None, weights_backbone=None,
                                               num_classes=2, aux_loss=False).backbone
        self.prob_encoder = nn.Sequential(
            nn.Conv2d(2, 64, 4, 2, 1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 4, 2, 1), nn.ReLU(inplace=True))
        self.sar_reduce = reduce_block(2048, 512)
        self.opt_reduce = reduce_block(2048, 512)
        self.prob_reduce = reduce_block(256, 128)
        self.cross_attn = nn.MultiheadAttention(embed_dim=512, num_heads=4, batch_first=True)
        self.attn_norm = nn.LayerNorm(512)
        self.fusion_conv = reduce_block(1664, 2048)
        self.fused_sa = SpatialAttention()
        self.sar_aux = nn.Sequential(   # unused here, kept so the checkpoint loads strictly
            nn.Conv2d(512, 256, 3, padding=1, bias=False), nn.BatchNorm2d(256),
            nn.ReLU(inplace=True), nn.Conv2d(256, 2, 1))
        self.classifier = base.classifier

    def forward(self, sar, opt, prob):
        s = self.sar_reduce(self.sar_backbone(sar)["out"])
        p = self.prob_reduce(self.prob_encoder(prob))
        o = self.opt_reduce(self.opt_backbone(opt)["out"])
        b, c, h, w = s.shape
        q, kv = s.flatten(2).permute(0, 2, 1), o.flatten(2).permute(0, 2, 1)
        a, _ = self.cross_attn(q, kv, kv)
        a = self.attn_norm(a).permute(0, 2, 1).reshape(b, c, h, w)
        diff = torch.abs(s - (o if self.teacher else a))
        fused = self.fusion_conv(torch.cat([s, a, p, diff], dim=1))
        fused = fused * self.fused_sa(fused)
        return F.interpolate(self.classifier(fused), size=sar.shape[-2:], mode="bilinear", align_corners=False)


def predict_tta(model, inputs):
    """Three scales x four flips, averaged. Matches run_tta_prediction in the scripts."""
    size, total = inputs[0].shape[-2:], 0
    for scale in (0.75, 1.0, 1.25):
        x = inputs
        if scale != 1.0:
            new = (int(size[0] * scale), int(size[1] * scale))
            sar, opt, prob = inputs
            x = [F.interpolate(sar, size=new, mode="bilinear", align_corners=False),
                 F.interpolate(opt, size=new, mode="bilinear", align_corners=False),
                 F.interpolate(prob, size=new, mode="nearest")]
        avg = 0
        for dims in ((), (-1,), (-2,), (-2, -1)):
            flip = (lambda t: torch.flip(t, dims)) if dims else (lambda t: t)
            avg = avg + flip(torch.softmax(model(*[flip(t) for t in x]), dim=1)) / 4.0
        if scale != 1.0:
            avg = F.interpolate(avg, size=size, mode="bilinear", align_corners=False)
        total = total + avg
    return total / 3


class Engine:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device_name = torch.cuda.get_device_name(0) if self.device == "cuda" else "CPU (slow)"
        self.lock = threading.Lock()
        self.models = {}

    @staticmethod
    def find(name):
        for root, _, files in os.walk(WEIGHTS_DIR, followlinks=True):
            if name in files:
                return os.path.join(root, name)
        return None

    def missing(self, mode):
        return [n for n in NEEDED[mode] if not self.find(n)]

    def weights_time(self, mode):
        return max(os.path.getmtime(self.find(n)) for n in NEEDED[mode])

    def _load(self, name):
        if name not in self.models:
            p = self.find(name)
            if not p:
                raise FileNotFoundError(f"{name} is not in the weights folder.")
            net = {BASELINE: SarOnly, TRANSLATOR: RestormerGenerator,
                   TEACHER: lambda: DualStream(True), STUDENT: lambda: DualStream(False)}[name]()
            # strict: a wrong or damaged file raises an error instead of giving false results
            net.load_state_dict(torch.load(p, map_location="cpu", weights_only=True), strict=True)
            self.models[name] = net.to(self.device).eval().requires_grad_(False)
            print(f"Loaded {name}", flush=True)
        return self.models[name]

    def _tensor(self, arrays):
        return torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).float().to(self.device)

    def _imagenet(self, x):
        return (x - x.new_tensor(MEAN).view(1, 3, 1, 1)) / x.new_tensor(STD).view(1, 3, 1, 1)

    def _run(self, mode, items):
        sar = self._tensor([i["sar"] for i in items])
        synthetic = None
        if mode == "1":
            p = torch.softmax(self._load(BASELINE)(sar), dim=1)
        else:
            prob = self._tensor([i["prob"] for i in items])
            if mode == "2":
                opt = self._tensor([i["optical"] for i in items]) / 255.0
                net = self._load(TEACHER)
            else:
                net = self._load(STUDENT)
                opt = (self._load(TRANSLATOR)(torch.cat([sar * 2 - 1, prob], dim=1)) + 1) / 2
                synthetic = (opt.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
            p = predict_tta(net, [self._imagenet(sar), self._imagenet(opt), prob])
        return (p[:, 1] >= THRESHOLD[mode]).cpu().numpy(), synthetic

    def predict(self, mode, items):
        """Returns boolean built-up masks and, for use case 3, the synthetic optical images."""
        with self.lock, torch.no_grad():
            try:
                return self._run(mode, items)
            except torch.cuda.OutOfMemoryError:
                if len(items) == 1:
                    raise
            torch.cuda.empty_cache()   # too big for this GPU: go one tile at a time
            parts = [self._run(mode, [i]) for i in items]
            synth = None if parts[0][1] is None else np.concatenate([s for _, s in parts])
            return np.concatenate([m for m, _ in parts]), synth
## build the models, loads the .pth files and predicts only no training is there
