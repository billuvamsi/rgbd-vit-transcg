import json, os, random
import cv2, numpy as np, torch
from scipy.ndimage import distance_transform_edt

UNITS = {1: 1000.0, 2: 4000.0}            # 1 = D435, 2 = L515
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

def clean(d, k, stats=None):              # drop out-of-range depth and outliers
    d = np.where((d < 0.3) | (d > 1.0), 0, d)
    if stats is None:
        v = d[d > 0]
        stats = (v.mean(), v.std()) if v.size else (0.0, 1.0)
    return np.where(np.abs(d - stats[0]) > k * stats[1], 0, d), stats

def fill(d):                              # copy the nearest valid depth
    if not (d > 0).any(): return np.full_like(d, 0.65)
    i = distance_transform_edt(d <= 0, return_distances=False, return_indices=True)
    return d[tuple(i)]

class TransCG(torch.utils.data.Dataset):
    def __init__(self, root, split, size=(644, 476), n_val=10, stride=1):
        meta = json.load(open(f"{root}/metadata.json"))
        scenes = list(meta["test" if split == "test" else "train"])
        scenes = [s for s in scenes if os.path.exists(f"{root}/scene{s}/metadata.json")]
        if split != "test":               # validation = whole training scenes
            random.Random(0).shuffle(scenes)
            scenes = scenes[:n_val] if split == "val" else scenes[n_val:]
        self.root, self.size, self.aug, self.items = root, size, split == "fit", []
        for s in scenes:
            m = json.load(open(f"{root}/scene{s}/metadata.json"))
            for cam, name in ((1, "D435"), (2, "L515")):
                self.items += [(s, p, cam) for p in m[f"{name}_valid_perspective_list"]]
        self.items = self.items[::stride]
        print(split, len(scenes), "scenes,", len(self.items), "images", flush=True)

    def __len__(self): return len(self.items)

    def __getitem__(self, i):
        s, p, cam = self.items[i]
        f = f"{self.root}/scene{s}/{p}/"
        read = lambda n: cv2.imread(f + n, cv2.IMREAD_UNCHANGED).astype(np.float32)
        rgb = cv2.cvtColor(cv2.imread(f + f"rgb{cam}.png"), cv2.COLOR_BGR2RGB)
        raw = read(f"depth{cam}.png") / UNITS[cam]
        gt = read(f"depth{cam}-gt.png") / UNITS[cam]
        mask = read(f"depth{cam}-gt-mask.png")
        k = (int(p) // 20) / 12 + 1 if cam == 1 else 1     # same rule as the official code

        def at(size, k):                     # nearest only: never blend depth across edges
            r = lambda x: cv2.resize(x, size, interpolation=cv2.INTER_NEAREST)
            d, st = clean(r(raw), k)
            return d, clean(r(gt), k, st)[0], (r(mask) > 0).astype(np.float32)

        d, g, m = at(self.size, 1e9)         # keep all depth within 0.3-1.0 m
        rgb = cv2.resize(rgb, self.size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        if self.aug:
            rgb = np.clip(rgb * random.uniform(.7, 1.3) + random.uniform(-.1, .1), 0, 1)
            if random.random() < .5: rgb, d, g, m = (x[:, ::-1] for x in (rgb, d, g, m))
            d = d.copy()
            for _ in range(random.randint(0, 3)):          # extra artificial holes
                y, x = random.randint(0, d.shape[0] - 60), random.randint(0, d.shape[1] - 60)
                d[y:y + random.randint(20, 60), x:x + random.randint(20, 60)] = 0
        t = lambda x: torch.from_numpy(np.ascontiguousarray(x, np.float32))[None]
        rgb = np.ascontiguousarray((rgb - MEAN) / STD, np.float32)
        ge, me = at((320, 240), k)[1:]                        # benchmark resolution
        return dict(rgb=torch.from_numpy(rgb).permute(2, 0, 1), depth=t(fill(d)),
                    valid=t(d > 0), gt=t(g), mask=t(m), gt_eval=t(ge), mask_eval=t(me))
