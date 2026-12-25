"""
Restormer-style SAR->Optical generator.
Same interface as UNetGenerator: forward(x) -> [-1,1] output.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MDTA(nn.Module):
    """Multi-DConv Head Transposed Attention — attention across channels
    instead of spatial tokens, so it scales to full 256x256 resolution."""
    def __init__(self, dim, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=False)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, stride=1,
                                     padding=1, groups=dim * 3, bias=False)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=False)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        q = q.reshape(b, self.num_heads, c // self.num_heads, h * w)
        k = k.reshape(b, self.num_heads, c // self.num_heads, h * w)
        v = v.reshape(b, self.num_heads, c // self.num_heads, h * w)

        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        out = attn @ v
        out = out.reshape(b, c, h, w)
        return self.project_out(out)


class GDFN(nn.Module):
    """Gated-Dconv Feed-Forward Network."""
    def __init__(self, dim, ffn_expansion=2.66):
        super().__init__()
        hidden = int(dim * ffn_expansion)
        self.project_in = nn.Conv2d(dim, hidden * 2, kernel_size=1, bias=False)
        self.dwconv = nn.Conv2d(hidden * 2, hidden * 2, kernel_size=3, stride=1,
                                 padding=1, groups=hidden * 2, bias=False)
        self.project_out = nn.Conv2d(hidden, dim, kernel_size=1, bias=False)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        return self.project_out(x)


class RestormerBlock(nn.Module):
    def __init__(self, dim, num_heads=8, ffn_expansion=2.66):
        super().__init__()
        self.norm1 = nn.InstanceNorm2d(dim, affine=True)
        self.attn = MDTA(dim, num_heads)
        self.norm2 = nn.InstanceNorm2d(dim, affine=True)
        self.ffn = GDFN(dim, ffn_expansion)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class DownSample(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.body = nn.Conv2d(in_c, out_c, kernel_size=3, stride=2, padding=1, bias=False)

    def forward(self, x):
        return self.body(x)


class UpSample(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.body = nn.ConvTranspose2d(in_c, out_c, kernel_size=4, stride=2, padding=1, bias=False)

    def forward(self, x):
        return self.body(x)


class RestormerGenerator(nn.Module):
    """
    in_c=5 (SAR[3] + prob map[2]) to match UNetGenerator(5,3) exactly.
    out_c=3 (RGB optical).
    """
    def __init__(self, in_c=5, out_c=3, dim=48, num_blocks=(4, 4, 4, 4), num_heads=(1, 2, 4, 8)):
        super().__init__()
        self.patch_embed = nn.Conv2d(in_c, dim, kernel_size=3, padding=1, bias=False)

        self.enc1 = nn.Sequential(*[RestormerBlock(dim, num_heads[0]) for _ in range(num_blocks[0])])
        self.down1 = DownSample(dim, dim * 2)

        self.enc2 = nn.Sequential(*[RestormerBlock(dim * 2, num_heads[1]) for _ in range(num_blocks[1])])
        self.down2 = DownSample(dim * 2, dim * 4)

        self.enc3 = nn.Sequential(*[RestormerBlock(dim * 4, num_heads[2]) for _ in range(num_blocks[2])])
        self.down3 = DownSample(dim * 4, dim * 8)

        self.bottleneck = nn.Sequential(*[RestormerBlock(dim * 8, num_heads[3]) for _ in range(num_blocks[3])])

        self.up3 = UpSample(dim * 8, dim * 4)
        self.reduce3 = nn.Conv2d(dim * 8, dim * 4, kernel_size=1, bias=False)
        self.dec3 = nn.Sequential(*[RestormerBlock(dim * 4, num_heads[2]) for _ in range(num_blocks[2])])

        self.up2 = UpSample(dim * 4, dim * 2)
        self.reduce2 = nn.Conv2d(dim * 4, dim * 2, kernel_size=1, bias=False)
        self.dec2 = nn.Sequential(*[RestormerBlock(dim * 2, num_heads[1]) for _ in range(num_blocks[1])])

        self.up1 = UpSample(dim * 2, dim)
        self.reduce1 = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=False)
        self.dec1 = nn.Sequential(*[RestormerBlock(dim, num_heads[0]) for _ in range(num_blocks[0])])

        self.output = nn.Sequential(
            nn.Conv2d(dim, out_c, kernel_size=3, padding=1),
            nn.Tanh()
        )

    def forward(self, x):
        x0 = self.patch_embed(x)

        e1 = self.enc1(x0)
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))
        b = self.bottleneck(self.down3(e3))

        d3 = self.up3(b)
        d3 = self.reduce3(torch.cat([d3, e3], dim=1))
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = self.reduce2(torch.cat([d2, e2], dim=1))
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = self.reduce1(torch.cat([d1, e1], dim=1))
        d1 = self.dec1(d1)

        return self.output(d1)