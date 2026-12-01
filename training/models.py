"""Our own CNN models, written from scratch in PyTorch (no pretrained weights).

BoxRegCNN     image -> one box (cx, cy, w, h). Simple, but can only find one plate per photo.
GridDetector  YOLO-style: the image is split into a 52x52 grid (one cell = 8x8 px); every
              cell predicts "is a plate centre here?" + a box. Overlaps removed with NMS.
              Can find any number of plates.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv(cin, cout, k=3, s=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, k // 2, bias=False), nn.BatchNorm2d(cout), nn.LeakyReLU(0.1))


class Res(nn.Module):
    """Residual block: x + conv(conv(x)). Lets gradients flow through deeper nets."""
    def __init__(self, c):
        super().__init__()
        self.a, self.b = conv(c, c // 2, 1), conv(c // 2, c, 3)

    def forward(self, x):
        return x + self.b(self.a(x))


class Backbone(nn.Module):
    """416x416x3 -> features at stride 8 (52x52), 16 (26x26) and 32 (13x13)."""
    def __init__(self, w=16):
        super().__init__()
        self.s2 = nn.Sequential(conv(3, w, 3, 2), conv(w, w))                        # 208
        self.s4 = nn.Sequential(conv(w, 2 * w, 3, 2), Res(2 * w))                    # 104
        self.s8 = nn.Sequential(conv(2 * w, 4 * w, 3, 2), Res(4 * w), Res(4 * w))    # 52
        self.s16 = nn.Sequential(conv(4 * w, 8 * w, 3, 2), Res(8 * w), Res(8 * w))   # 26
        self.s32 = nn.Sequential(conv(8 * w, 16 * w, 3, 2), Res(16 * w))             # 13
        self.ch = (4 * w, 8 * w, 16 * w)

    def forward(self, x):
        x = self.s4(self.s2(x))
        c8 = self.s8(x); c16 = self.s16(c8); c32 = self.s32(c16)
        return c8, c16, c32


class BoxRegCNN(nn.Module):
    def __init__(self, w=16):
        super().__init__()
        self.backbone = Backbone(w)
        c = self.backbone.ch[2]
        self.head = nn.Sequential(conv(c, c, 3, 2), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Linear(c, 128), nn.LeakyReLU(0.1), nn.Dropout(0.2), nn.Linear(128, 4))

    def forward(self, x):
        return torch.sigmoid(self.head(self.backbone(x)[2]))   # cx, cy, w, h in 0..1


class GridDetector(nn.Module):
    STRIDE = 8
    ANCHOR = (64.0, 16.0)   # typical plate size in px at 416 (mean train width is 64)

    def __init__(self, w=16):
        super().__init__()
        self.backbone = Backbone(w)
        c8, c16, c32 = self.backbone.ch
        # small "feature pyramid": bring deep (smart, coarse) features up to the fine 52x52 grid
        self.lat32 = conv(c32, c16, 1)
        self.mix16 = conv(2 * c16, c16)
        self.lat16 = conv(c16, c8, 1)
        self.mix8 = nn.Sequential(conv(2 * c8, c8 * 2), conv(c8 * 2, c8 * 2))
        self.head = nn.Conv2d(c8 * 2, 5, 1)     # objectness, tx, ty, tw, th
        nn.init.constant_(self.head.bias[0], -4.0)   # start by predicting "no plate" everywhere

    def forward(self, x):
        c8, c16, c32 = self.backbone(x)
        p16 = self.mix16(torch.cat([c16, F.interpolate(self.lat32(c32), scale_factor=2)], 1))
        p8 = self.mix8(torch.cat([c8, F.interpolate(self.lat16(p16), scale_factor=2)], 1))
        return self.head(p8)     # B x 5 x 52 x 52

    @classmethod
    def decode(cls, out):
        """Raw output -> objectness score and boxes [x1, y1, x2, y2] in pixels, both B x 52 x 52."""
        B, _, G, _ = out.shape
        gy, gx = torch.meshgrid(torch.arange(G, device=out.device), torch.arange(G, device=out.device), indexing="ij")
        # centre may move up to one cell away from its own cell: offset in [-1, 2]
        cx = (gx + 3 * torch.sigmoid(out[:, 1]) - 1) * cls.STRIDE
        cy = (gy + 3 * torch.sigmoid(out[:, 2]) - 1) * cls.STRIDE
        w = cls.ANCHOR[0] * torch.exp(out[:, 3].clamp(-4, 4))
        h = cls.ANCHOR[1] * torch.exp(out[:, 4].clamp(-4, 4))
        boxes = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)
        return torch.sigmoid(out[:, 0]), boxes
