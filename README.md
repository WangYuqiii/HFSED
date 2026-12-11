# HFSED: High-Fidelity SAR Image Enhancement Guided by Detection

This is a curated code and model-adapter release for the HFSED paper. It does
not contain raw SAR datasets, third-party baseline repositories, or a copy of
the Stable Diffusion v1.5 backbone. The compact checkpoint contains the LoRA
and SSAM weights of the reported four-epoch HFSED model.

## Quick inference

Install a CUDA-capable PyTorch build and then `pip install -r requirements.txt`.
Cache the public
[`stable-diffusion-v1-5/stable-diffusion-v1-5`](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5)
mirror before running; the loader uses `local_files_only=True`. For example:

```bash
hf download stable-diffusion-v1-5/stable-diffusion-v1-5 \
  vae/config.json vae/diffusion_pytorch_model.safetensors \
  unet/config.json unet/diffusion_pytorch_model.safetensors \
  scheduler/scheduler_config.json
```

The original `runwayml/stable-diffusion-v1-5` address used during training
is no longer anonymously accessible. We verified that the public mirror has
identical UNet and VAE weight-file SHA-256 hashes and the same UNet, VAE,
and scheduler configuration Git-blob hashes as the locally cached original. Inference
resizes inputs to 512 × 512, uses the deterministic VAE mode and the fixed
noise protocol implemented in `eval_checkpoint_curve.py`.

```bash
python infer_hfsed.py path/to/image.jpg --output-dir outputs
```

The published adapter is `checkpoints/hfsed_hybrid_e04_compact.pt`. The
detector is used for training guidance and certain evaluation metrics, not
for enhancing an image with this inference command.

The compact and original full checkpoints were both run on SIVED `FARAD_2`
with the same CPU inference command. Their 8-bit PNG outputs were byte-identical
(SHA-256 `3d7882678a376e4176df562fb723dd3d26bc25a10879efad6bcbdc00ea081cea`).

## Reproducing the data split

The four-source collection combines SIVED, SSDD, SAR-Ship-Dataset, and HRSID.
Download the original datasets from their owners and place them under `data/`.
The selected source-image IDs and exact train/validation/test image IDs are
preserved in `data/selection_lists/` and `data/split_manifests/`. The builder is
`tools/build_mt_sar_ship_hrsid_enhance.py`; run `--help` for its dataset-root
options. It creates symlinks to source images and COCO-style annotations.

| Split | Images | COCO annotation SHA-256 in the paper run |
| --- | ---: | --- |
| train | 5,345 | `1b3f83b236302bfac21b340051ff7922df3e66ace1ddb174cfb594ef8b729069` |
| validation | 535 | `d1b9728c927c89f5f493535d144332560cba48c69b9ad10f4f4519d3bd62ad33` |
| test | 1,324 | `0ee28941808afe01a823eb6e9ba51bd9b05cc6a138d02b1ddbc0821a3c394ee6` |

## Training and evaluation code

`train_casr_mtsar_saraware.py` implements HFSED adaptation and its ablations;
`train_v8_mt_hallu_peak_continue.py` contains the shared backbone and loss
functions. `train_densecpn_multisource.py` trains a detector from scratch on
the four-source training split. The reported historical run used a separately
trained detector checkpoint whose SHA-256 is
`c107a305c1eaaf1247bd8f8375292f50e8d11c7830781cf9c77a15e034646ef4`.
That 154 MB detector file is available as a separate
[Release artifact](https://github.com/WangYuqiii/HFSED/releases/tag/v0.1.0-rc1)
and is needed for exact training and detector-dependent metrics. Do not substitute a
different detector and call the result an exact reproduction.

The final adapter was extracted without changing tensor values from
`hybrid_e04_old_detector_repro_seed2026_epoch_04.pt` (SHA-256
`9063058bcf6b8f8ec2017756a67365fd59c4bee7eb4d01c3801011bb92f71ad1`).
The compact checkpoint SHA-256 is
`084bb94e5a472461c23b0aebe239d105f07665f06040d6c4e994ebd153ae5ad2`.
`tools/export_hfsed_compact.py` documents the conversion. The two-epoch parent
adapter is also provided as `checkpoints/hfsed_parent_e02_compact.pt` (SHA-256
`237ebde62ab77b60903f6f935f5bdf7acf0d28619420c02abde57ce62881c84b`).
The compact form
loads the public frozen backbone first, then the released adapter and SSAM
weights; it is not a full Stable Diffusion checkpoint.

After obtaining the original detector checkpoint, the historical Stage II
continuation can be run with:

```bash
python train_casr_mtsar_saraware.py \
  --data-root data/MT-SAR-Ship-HRSID2K-Enhance \
  --detector-path path/to/dense_cpn_best.pth \
  --start-ckpt checkpoints/hfsed_parent_e02_compact.pt \
  --start-epoch 2 --epochs 2 --batch-size 1 --num-workers 2 \
  --seed 2026 --sd-t 300 --lr 2e-5 \
  --lambda-casr 0.08 --eta-cv 0.25 \
  --compact-checkpoint --save-final-only \
  --run-name hfsed_stage2
```

For full quality metrics, use `eval_mtsar_checkpoint_curve.py` with the
four-source COCO data root and the original detector checkpoint. The paper's
reported model uses timestep 300, rank-8 LoRA, scaling factor 16, and seed
2026. The historical training lineage includes the earlier two-epoch parent
adapter. The final adapter is sufficient for inference; the parent adapter and
original detector weights are needed to rerun the exact continuation path.

## Release boundaries

This repository intentionally excludes third-party datasets, third-party
baseline code and weights, raw experiment outputs, local virtual environments,
and the full 3.3 GB historical checkpoint. Original HFSED code is released
under the MIT license. See `MODEL_WEIGHTS_NOTICE.md` for the separate model
and third-party terms.
