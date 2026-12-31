import json, sys, time, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dataset import TransCG, MEAN, STD
from model import RGBDViT

out = sys.argv[1]
log = [json.loads(l) for l in open(f"{out}/log.jsonl")]
plt.plot([r["epoch"] for r in log], [r["model"]["rmse_mm"] for r in log], label="ViT")
plt.axhline(log[0]["hole_fill"]["rmse_mm"], ls="--", c="gray", label="Hole filling")
plt.xlabel("Epoch"); plt.ylabel("Validation RMSE (mm)"); plt.legend()
plt.savefig(f"{out}/curve.png", dpi=150); plt.close()

size = tuple(json.load(open(f"{out}/args.json"))["size"])
net = RGBDViT(pretrained=False).cuda().eval(); net.load_state_dict(torch.load(f"{out}/best.pt"))
def run(b):
    with torch.no_grad(), torch.autocast("cuda", torch.float16):
        return net(*(b[k][None].cuda() for k in ("rgb", "depth", "valid"))).float().cpu()[0]

ds = TransCG("data/transcg", "test", size); rows = []
for i in range(0, len(ds), max(1, len(ds) // 200)):
    b = ds[i]; k = (b["gt"] > 0) & (b["mask"] > 0)
    if k.any(): rows.append((1000 * (run(b)[k] - b["gt"][k]).pow(2).mean().sqrt().item(), i))
rows.sort(); mid = len(rows) // 2
for tag, group in (("typical", rows[mid:mid + 5]), ("worst", rows[-5:])):
    for n, (e, i) in enumerate(group):
        b = ds[i]; raw = b["depth"] * b["valid"]
        ims = [b["rgb"].permute(1, 2, 0).numpy() * STD + MEAN, raw[0], run(b)[0], b["gt"][0]]
        lo, hi = b["depth"].min().item(), b["depth"].max().item()
        fig, ax = plt.subplots(1, 4, figsize=(18, 4))
        for x, im, name in zip(ax, ims, ["RGB", "Sensor depth", f"ViT ({e:.1f} mm)", "Ground truth"]):
            x.imshow(im.clip(0, 1)) if name == "RGB" else x.imshow(im, vmin=lo, vmax=hi)
            x.set_title(name); x.axis("off")
        plt.tight_layout(); plt.savefig(f"{out}/{tag}{n}.png", dpi=120); plt.close()

x = [torch.rand(1, c, size[1], size[0]).cuda() for c in (3, 1, 1)]; ts = []
with torch.no_grad(), torch.autocast("cuda", torch.float16):
    for i in range(120):
        torch.cuda.synchronize(); t = time.time(); net(*x); torch.cuda.synchronize()
        if i >= 20: ts.append(1000 * (time.time() - t))
ts.sort(); print(f"speed: median {ts[50]:.1f} ms, p95 {ts[95]:.1f} ms")
