# RGG-Net · Grasp prediction from noisy depth

RGG-Net predicts where to grasp an object, how to orient a parallel gripper and how wide to open it. It uses a depth image and a validity mask to estimate height above the table. An extra output estimates uncertainty in the prediction.

**Clean test result — 154 of 177 images matched a labelled grasp (87.01%).** This is the Cornell rectangle metric for a single model with eight test-time views. The reported 95% bootstrap interval is 81.36%–92.09%. The evaluation measures geometric agreement with human annotations. Physical grasp success would require separate robot trials.

## Results

The [evaluation CSV](results_F.csv) contains the clean condition and five corruption types at five severity levels each. Each cell below uses the same 177 test images.

| Corruption | Level 1 | Level 2 | Level 3 | Level 4 | Level 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Noise | 87.01% | 87.01% | 87.01% | 87.01% | 87.01% |
| Dropout | 85.31% | 87.01% | 83.05% | 83.62% | 85.31% |
| Blobs | 85.88% | 85.88% | 85.31% | 83.62% | **80.23%** |
| Edges | 85.31% | 85.88% | 85.31% | 85.88% | 86.44% |
| Shadow | 85.31% | 85.31% | 86.44% | 87.57% | 88.70% |

The largest observed drop was 6.78 percentage points for level 5 blobs. The noise score stayed constant across severities. Use `probe_noise_width.py` to inspect the perturbations before drawing conclusions about noise robustness.

### Reading the predictions

Each row shows the height input with annotations, the grasp quality map, the selected rectangle and the uncertainty map. Green rectangles mark human labels. Blue predictions pass the metric and red predictions fail it. These examples deliberately include failures, so the ratio in the panels does not estimate accuracy.

| Mixed examples | Eight-view test-time augmentation |
| :---: | :---: |
| [![Height, quality, grasp and uncertainty panels](overview_mix.svg)](overview_mix.svg) | [![Grasp predictions with augmentation](overview_tta.svg)](overview_tta.svg) |

Both SVG files contain the original WebP images at full resolution.

## Method

1. **Depth preparation** · Fit a plane to inverse z-depth, subtract the table and fill missing heights. Keep the validity mask alongside mean and edge-aware fills.
2. **Prediction** · A residual encoder–decoder with GroupNorm predicts quality, double-angle sine and cosine, gripper width and uncertainty. The training loss balances positive and negative quality pixels and masks angle and width losses to annotated regions.
3. **Test-time augmentation** · Rotate and reflect the input, map all eight predictions back into the original frame and average the maps. Compare view disagreement with the learned uncertainty head.
4. **Scoring** · The selected point needs smoothed quality of at least 0.2 and width over one pixel. The predicted rectangle must overlap a label with IoU greater than 0.25 and an angle difference of at most 30°.

## Run locally

Use Python 3.10+ in a virtual environment. Install a compatible PyTorch build for your CPU or GPU.

```bash
python -m pip install -r requirements.txt
python test_v3.py
```

The tests generate synthetic scenes. To train on Cornell, point `--root` at a local dataset folder or use `kaggle` for KaggleHub. Keep the cache and dataset paths consistent across runs.

```bash
python prepare_cornell.py --root kaggle --cache cornell_cache
python audit_cornell.py --root kaggle --cache cornell_cache
python train.py --root kaggle --cache cornell_cache --name F --arch rgg --unc equiv
python evaluate.py --method single --ckpt runs/F/final.pt --tta 8 --out results.csv
python visualize.py --ckpt runs/F/final.pt --tta 8 --n 12 --out viz.png
```

These commands start a new experiment. The source and recorded results are included. The original checkpoint and dataset are external.

## Experiment guide

| Question | Scripts and options |
| --- | --- |
| Does height preparation help? | Compare `--prep legacy --depth-mode euclid` with `--prep h --depth-mode z`. Inspect the maps with `inspect_heights.py`. |
| Does uncertainty help select a grasp? | Compare `--unc none` and `--unc equiv` with the same split and schedule. Review AUROC, area under the risk-coverage curve and success at 80% coverage in the CSV. |
| Where does the model fail? | Run `diagnose.py`, `step0_checks.py` and `probe_noise_width.py` with `--ckpt runs/F/final.pt`. |
| How should selection be tuned? | Run `python tune_select.py --ckpt runs/F/final.pt --tta 8 --out select_cfg.json` on validation data. Use `--select-cfg select_cfg.json` for final evaluation. |

The recorded run uses a contiguous split and a label-centred crop. It does not establish performance on unseen object identities or in uncropped scenes. Use object groups and multiple seeds for those comparisons. The data loader documents conventions from [GG-CNN](https://github.com/dougsm/ggcnn).
