import timm, torch, torch.nn as nn, torch.nn.functional as F

def conv(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.GELU())
def up(x, size): return F.interpolate(x, size=size, mode="bilinear", align_corners=False)

class RGBDViT(nn.Module):
    TAPS = (2, 5, 8, 11)
    def __init__(self, pretrained=True, dim=128):
        super().__init__()
        self.vit = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=pretrained,
                                     num_classes=0, dynamic_img_size=True)
        c = self.vit.embed_dim
        self.depth_embed = nn.Conv2d(2, c, 14, 14)
        self.proj = nn.ModuleList(nn.Conv2d(c, dim, 1) for _ in self.TAPS)
        self.fuse = nn.ModuleList(conv(dim, dim) for _ in self.TAPS)
        self.stem = nn.Sequential(conv(5, 32), conv(32, 32))
        self.head = nn.Sequential(conv(dim + 32, 64), nn.Conv2d(64, 1, 3, padding=1))
        for l in (self.depth_embed, self.head[-1]):
            nn.init.zeros_(l.weight); nn.init.zeros_(l.bias)

    def forward(self, rgb, depth, valid):
        H, W = rgb.shape[-2:]; h, w = H // 14, W // 14
        z = torch.cat([(depth - 0.65) / 0.35, valid], 1)
        v = self.vit
        x = v._pos_embed(v.patch_embed(rgb) + self.depth_embed(z).permute(0, 2, 3, 1))
        feats = []
        for i, block in enumerate(v.blocks):
            x = block(x)
            if i in self.TAPS:
                f = v.norm(x)[:, v.num_prefix_tokens:]
                feats.append(f.transpose(1, 2).reshape(-1, v.embed_dim, h, w))
        y = None
        for n, f in enumerate(reversed(feats)):
            size = (h * 2 ** n, w * 2 ** n)
            f = up(self.proj[n](f), size)
            y = self.fuse[n](f if y is None else f + up(y, size))
        y = torch.cat([up(y, (H, W)), self.stem(torch.cat([rgb, z], 1))], 1)
        return depth + 0.5 * torch.tanh(self.head(y))
