import json

def best(run):
    rows = [json.loads(line) for line in open(f"runs/{run}/log.jsonl")]
    return min(rows, key=lambda r: r["model"]["rmse_mm"])

full, novalid = best("full"), best("novalid")
print("Best epoch: full =", full["epoch"], "| without mask =", novalid["epoch"], "\n")

metrics = [("rmse_mm", "RMSE (mm)", "Lower", 1), ("mae_mm", "MAE (mm)", "Lower", 1),
           ("rel", "REL", "Lower", 4), ("d1.05", r"$\delta<1.05$ (\%)", "Higher", 1),
           ("d1.10", r"$\delta<1.10$ (\%)", "Higher", 1), ("d1.25", r"$\delta<1.25$ (\%)", "Higher", 2)]
for key, name, better, digits in metrics:
    h, n, f = (x[key] for x in (full["hole_fill"], novalid["model"], full["model"]))
    print(f"{name} & {better} & {h:.{digits}f} & {n:.{digits}f} & {f:.{digits}f} \\\\")
