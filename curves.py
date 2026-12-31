import json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = sys.argv[1]
log = [json.loads(line) for line in open(f"{out}/log.jsonl")]
epoch = [r["epoch"] for r in log]
loss = [r["train_loss"] for r in log]
rmse = [r["model"]["rmse_mm"] for r in log]
best = rmse.index(min(rmse))

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(epoch, loss, marker="o", markersize=4)
ax[0].set_ylabel("Training loss")

ax[1].plot(epoch, rmse, marker="o", markersize=4)
ax[1].plot(epoch[best], rmse[best], "o", color="red", markersize=9,
           label=f"Best: {rmse[best]:.1f} mm (epoch {epoch[best]})")
ax[1].set_ylabel("Validation RMSE (mm)")
ax[1].legend()

for a in ax:
    a.set_xlabel("Epoch"); a.set_xticks(epoch[::2]); a.set_ylim(bottom=0); a.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{out}/fig6_training_curves.png", dpi=200)
print(len(log), "epochs | first loss", round(loss[0], 4), "| last loss", round(loss[-1], 4),
      "| best RMSE", round(rmse[best], 2), "at epoch", epoch[best])
