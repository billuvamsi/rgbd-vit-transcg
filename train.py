import argparse, json, math, os, time, torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from dataset import TransCG
from model import RGBDViT

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/transcg"); p.add_argument("--out", default="runs/main")
p.add_argument("--bs", type=int, default=8); p.add_argument("--accum", type=int, default=2)
p.add_argument("--epochs", type=int, default=20); p.add_argument("--stride", type=int, default=1)
p.add_argument("--n-val", type=int, default=10); p.add_argument("--workers", type=int, default=8)
p.add_argument("--size", type=int, nargs=2, default=[644, 476])
p.add_argument("--seed", type=int, default=0)
for f in ("overfit", "test", "scratch", "no-valid"): p.add_argument("--" + f, action="store_true")
a = p.parse_args(); os.makedirs(a.out, exist_ok=True); torch.manual_seed(a.seed)
size = tuple(a.size)

def loader(ds, train):
    return DataLoader(ds, a.bs, shuffle=train, drop_last=train, num_workers=a.workers, pin_memory=True)
def cuda(b): return {k: v.cuda(non_blocking=True) for k, v in b.items()}
def forward(net, b):
    valid = torch.ones_like(b["valid"]) if a.no_valid else b["valid"]
    with torch.autocast("cuda", torch.float16): out = net(b["rgb"], b["depth"], valid)
    return out.float()
def wmean(x, w): return (x * w).sum() / w.sum().clamp(min=1)

def loss_fn(pred, b):
    ok = (b["gt"] > 0).float(); e = pred - b["gt"]
    loss = wmean(e.abs(), ok * b["mask"]) + 0.2 * wmean(e.abs(), ok * (1 - b["mask"]))
    for s in (1, 2, 4):
        d, k = e[..., ::s, ::s], ok[..., ::s, ::s]
        loss = loss + 0.5 / 3 * (
            wmean((d[..., 1:] - d[..., :-1]).abs(), k[..., 1:] * k[..., :-1])
            + wmean((d[..., 1:, :] - d[..., :-1, :]).abs(), k[..., 1:, :] * k[..., :-1, :]))
    return loss

@torch.no_grad()
def evaluate(net, dl):
    net.eval(); rows = {"model": [], "hole_fill": []}
    for b in dl:
        b = cuda(b)
        for name, d in (("model", forward(net, b)), ("hole_fill", b["depth"])):
            d = F.interpolate(d, size=(240, 320), mode="bilinear", align_corners=False)
            for q, g, m in zip(d, b["gt_eval"], b["mask_eval"]):
                k = (g > 0) & (m > 0)
                if k.any():
                    q1, g1 = q[k].clamp(min=1e-6), g[k]; e = (q1 - g1).abs()
                    r = torch.maximum(q1 / g1, g1 / q1)
                    rows[name].append([1000 * e.pow(2).mean().sqrt().item(), 1000 * e.mean().item(),
                                       (e / g1).mean().item()]
                                      + [100 * (r < t).float().mean().item() for t in (1.05, 1.10, 1.25)])
    return {n: dict(zip(["rmse_mm", "mae_mm", "rel", "d1.05", "d1.10", "d1.25"], torch.tensor(r).mean(0).tolist()))
            for n, r in rows.items()}

if __name__ == "__main__":
    net = RGBDViT(pretrained=not (a.test or a.scratch)).cuda()
    if a.test:
        saved = json.load(open(f"{a.out}/args.json"))     # test with the settings used in training
        a.no_valid, size = saved["no_valid"], tuple(saved["size"])
        net.load_state_dict(torch.load(f"{a.out}/best.pt"))
        r = evaluate(net, loader(TransCG(a.data, "test", size), False))
        json.dump(r, open(f"{a.out}/test.json", "w"), indent=1); print(r); raise SystemExit

    vit = [q for n, q in net.named_parameters() if n.startswith("vit.")]
    new = [q for n, q in net.named_parameters() if not n.startswith("vit.")]
    opt = torch.optim.AdamW([dict(params=vit, lr=2e-5), dict(params=new, lr=2e-4)], weight_decay=0.05)
    scaler = torch.amp.GradScaler("cuda")
    ds = TransCG(a.data, "fit", size, a.n_val, a.stride)

    if a.overfit:
        ds.aug = False; b = cuda(next(iter(loader(ds, True))))
        for i in range(500):
            loss = loss_fn(forward(net, b), b); opt.zero_grad()
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            if i % 25 == 0: print(i, round(loss.item(), 5), flush=True)
        print("peak memory GB", torch.cuda.max_memory_allocated() / 1e9); raise SystemExit

    tr, va = loader(ds, True), loader(TransCG(a.data, "val", size, a.n_val, 5), False)
    total = max(1, a.epochs * (len(tr) // a.accum)); warm = max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(
        (s + 1) / warm, 0.5 * (1 + math.cos(math.pi * min(1, s / total)))))
    start, best, bad, ck = 0, 1e9, 0, f"{a.out}/last.pt"
    if os.path.exists(ck):                              # resume after a killed job
        c = torch.load(ck); net.load_state_dict(c["net"]); opt.load_state_dict(c["opt"])
        sched.load_state_dict(c["sched"]); scaler.load_state_dict(c["scaler"])
        start, best = c["epoch"] + 1, c["best"]; print("resuming at epoch", start)
    json.dump(vars(a), open(f"{a.out}/args.json", "w"), indent=1)

    for ep in range(start, a.epochs):
        net.train(); opt.zero_grad(); run, n, t0 = 0, 0, time.time()
        for i, b in enumerate(tr):
            b = cuda(b); loss = loss_fn(forward(net, b), b)
            if not torch.isfinite(loss):                # skip a rare float16 overflow
                bad += 1; opt.zero_grad()
                if bad > 50: raise RuntimeError("too many non-finite losses")
                continue
            scaler.scale(loss / a.accum).backward(); run += loss.item(); n += 1
            if (i + 1) % a.accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad()
            if i % 100 == 0: print(ep, i, len(tr), round(loss.item(), 5), flush=True)
        r = dict(epoch=ep, train_loss=run / max(1, n), **evaluate(net, va))
        r["minutes"] = (time.time() - t0) / 60; print(r, flush=True)
        with open(f"{a.out}/log.jsonl", "a") as f: f.write(json.dumps(r) + "\n")
        if r["model"]["rmse_mm"] < best:
            best = r["model"]["rmse_mm"]; torch.save(net.state_dict(), f"{a.out}/best.pt")
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        scaler=scaler.state_dict(), epoch=ep, best=best), ck)
