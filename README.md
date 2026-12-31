# RGB-D Depth Completion for Transparent Objects with DINOv2

Depth cameras fail on glass and shiny objects: the depth is missing, or it belongs to the surface behind. This project repairs the depth map from the colour image, the sensor depth and a validity mask, using a pretrained DINOv2-small Vision Transformer.

**On the 52 official TransCG test scenes, RMSE on the target objects is 13.2 mm, against 46.7 mm for nearest-neighbour hole filling.**

![Test example: RGB, sensor depth, prediction, ground truth](figures/typical2.png)

*A typical test image. The sensor sees through three glasses; the model recovers their shapes.*

Full write-up: [project report (PDF)](RGB_D_Depth_Completion_for_Transparent_Objects_with_DINOv2.pdf)

## Results

Official test split: 52 scenes, 23,524 images, evaluated once with the checkpoint chosen on validation scenes.

| Metric | Hole filling | This model |
|---|---:|---:|
| RMSE (mm) ↓ | 46.7 | **13.2** |
| MAE (mm) ↓ | 36.0 | **8.1** |
| REL ↓ | 0.0725 | **0.0166** |
| δ < 1.05 (%) ↑ | 51.6 | **92.9** |
| δ < 1.10 (%) ↑ | 68.7 | **97.7** |
| δ < 1.25 (%) ↑ | 98.1 | **99.9** |

Metrics are computed at 320 × 240 inside the object mask and averaged per image. They are our own implementation of the TransCG protocol.

**Ablation (10 validation scenes, best epoch):** 8.7 mm RMSE with the validity mask and 9.1 mm without it. This is one run each, so the difference is not conclusive.

**Speed:** 19.6 ms per image (median) on a Tesla V100, network only.

![Training loss and validation RMSE](figures/training_curves.png)

## Model

![Architecture](figures/architecture.png)

- DINOv2 ViT-S/14 backbone, fine-tuned end to end
- Depth and validity mask enter through a new patch embedding that starts at zero
- Features from blocks 3, 6, 9 and 12 are fused by a small decoder
- The output is a correction of up to ±0.5 m added to the hole-filled depth
- 23.1 million parameters, of which 1.0 million are new

## Files

| File | Purpose |
|---|---|
| `dataset.py` | Loads TransCG, cleans and fills depth, builds the validity mask |
| `model.py` | RGB-D ViT |
| `train.py` | Training, validation and testing |
| `look.py` | Saves samples for a visual check |
| `report.py` | Prediction images and speed |
| `curves.py`, `table.py` | Training curves and validation table from the logs |
| `get_data.sh` | Downloads the dataset |
| `sensor_failure_colab.ipynb` | Shows how far off the raw cameras are on one view |
| `results/` | Settings, per-epoch logs and test scores |
| `figures/` | Typical and worst predictions, curves, architecture |

## Reproduce

The download script expects the code in `~/rgbd-vit`. The dataset needs about 200 GB while downloading.

```bash
git clone https://github.com/billuvamsi/rgbd-vit-transcg ~/rgbd-vit
cd ~/rgbd-vit
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

mkdir -p data && bash get_data.sh {1..13}

# Train, test, then make the figures
python train.py --out runs/full --stride 1 --n-val 10 --epochs 20 --workers 16
python train.py --out runs/full --test --workers 16
python report.py runs/full
python curves.py runs/full

# Ablation without the validity mask
python train.py --out runs/novalid --stride 1 --n-val 10 --epochs 20 --workers 16 --no-valid
```

Training took 6.8 hours on one V100 (32 GB) and used about 11 GB of GPU memory.

## Limitations and next steps

![Failure case](figures/worst4.png)

*The worst of about 200 sampled test images. Part of a large transparent bowl keeps the depth of the objects behind it.*

- Large transparent objects in clutter fail when the sensor returns a plausible but wrong depth.
- The same checkpoint scores 8.7 mm on validation and 13.2 mm on test. The next step is to split the test error into seen and unseen objects.
- Each configuration was trained once, with one seed.
- The model has not been tested on a live camera or in grasping.

## Credits

- Dataset: [TransCG](https://graspnet.net/transcg), Fang et al., 2022, licensed CC BY-NC-SA 4.0. The dataset is not included here. Example images are shown for non-commercial research.
- Backbone: [DINOv2](https://arxiv.org/abs/2304.07193), Oquab et al., 2024, loaded through [timm](https://github.com/huggingface/pytorch-image-models).

**Author:** Billu Vamsi Yadav, MTech (Research), NITK Surathkal
