import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dataset import TransCG, MEAN, STD

ds = TransCG("data/transcg", "fit", n_val=0); ds.aug = False
for n in range(5):
    b = ds[n * len(ds) // 5]
    d, g, k = b["depth"], b["gt"], (b["gt"] > 0) & (b["mask"] > 0)
    print(n, "depth range", d.min().item(), d.max().item(),
          "error on glass (mm)", 1000 * (d[k] - g[k]).abs().mean().item())
    ims = [b["rgb"].permute(1, 2, 0).numpy() * STD + MEAN, d[0], b["valid"][0], g[0], b["mask"][0]]
    fig, ax = plt.subplots(1, 5, figsize=(20, 4))
    for a, im, name in zip(ax, ims, ["RGB", "filled input", "valid", "ground truth", "mask"]):
        a.imshow(im); a.set_title(name); a.axis("off")
    plt.savefig(f"sample{n}.png"); plt.close()
