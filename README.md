# Mover360: Controllable Object Manipulation in 360° Panoramic Images

[Project page](https://zhonghaoyi.github.io/Mover360/) · [Model weights](https://huggingface.co/HaoyiZhong/Mover360) · [Test benchmark](https://huggingface.co/datasets/HaoyiZhong/Mover360-benchmark)

Mover360 performs controllable object manipulation natively on equirectangular (ERP) 360° panoramas — point-, bbox-, and mask-guided object **translation**, **insertion**, and **removal**. It centers on object Translation (relocating a specified object with a single click), with Insert and Remove supported as auxiliary tasks in the same model: a LoRA adaptation of Flux2-Klein-4B-Base conditioned on a three-channel ERP-aligned instruction map and an auxiliary DA² depth map.

Paper link will be added upon release.

## Environment

Python 3.10. For CUDA 12.6 (stable PyTorch wheels):

```bash
python -m pip install -U pip setuptools wheel
python -m pip install -r requirements.txt
```

For CUDA 12.8 / NVIDIA Blackwell GPUs use `requirements_cuda128.txt` instead.

Set `WANDB_MODE=offline` to run without a Weights & Biases account.

## Checkpoints

Download [`mover360.ckpt`](https://huggingface.co/HaoyiZhong/Mover360/resolve/main/mover360.ckpt) (143 MiB) from [Hugging Face](https://huggingface.co/HaoyiZhong/Mover360) into `checkpoints/`. The same checkpoint supports translation, insertion, and removal.

```bash
hf download HaoyiZhong/Mover360 mover360.ckpt --local-dir checkpoints
```

The checkpoint contains the trained LoRA and conditioning projections. Use it with `--ckpt` for the [interactive demo](#interactive-demo) or as the second argument to `predict.sh`. It omits optimizer state, so training with `--resume` requires a full training checkpoint.

- The model and depth scripts download [FLUX.2 Klein Base 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) and [DA²](https://huggingface.co/haodongli/DA-2) as needed.
- The included `checkpoints/faed.ckpt` is the panorama autoencoder for the FAED evaluation metric.

SHA-256 for `mover360.ckpt` is `a40f2685efba46fa225b3e0c3a5be6baba42dae25e11fffa75a322f35272846d`.

## Data

Training and evaluation expect the UE5 data root at `data/UE5_data` by default; every script accepts a custom path (see `dataset/Mover360_Base.py` for the layout).

The dual test benchmark is available at [HaoyiZhong/Mover360-benchmark](https://huggingface.co/datasets/HaoyiZhong/Mover360-benchmark): `Test_all_new.zip` (210 held-out UE5 synthetic editing tuples) and `Test_real_all.zip` (50 real captured editing tuples). Unzip them under `data/UE5_data/`, e.g.:

```bash
hf download HaoyiZhong/Mover360-benchmark --repo-type dataset --local-dir data/benchmark
unzip data/benchmark/Test_all_new.zip -d data/UE5_data/
unzip data/benchmark/Test_real_all.zip -d data/UE5_data/
```

### Depth conditioning maps

Mover360 conditions on DA² depth maps stored as a `MovieRenders_PredictDepth`
directory next to `MovieRenders_Normal` inside each data folder. If a data
folder does not contain them yet, precompute them once (the DA² weights are
downloaded automatically from the Hugging Face Hub):

```bash
python depth/DA-2/infer_npy_batch.py --input_root data/UE5_data/Test_all_new/Saved
python depth/DA-2/infer_npy_batch.py --input_root data/UE5_data/Test_real_all/Saved
```

## Training

```bash
./train.sh [run_name] [data_dir]
```

Checkpoints and logs are written to `logs/<run_name>/`.

## Prediction

After preparing the benchmark and depth maps, run translation on the synthetic test set with the released weights.

```bash
./predict.sh move checkpoints/mover360.ckpt
```

The full command accepts a custom data directory, run name, and repeat count.

```bash
./predict.sh <move|add|remove> <ckpt> [predict_data_dir] [run_name] [repeat]
```

Results are written to `logs/<run_name>/predict/`.

## Evaluation

```bash
./test.sh <move|add|remove> <result_dir> [test_data_dir] [run_name]
```

Reports FAED, PSNR, SSIM, LPIPS, DINOv3 similarity, and FID.

## Interactive demo

```bash
python interactive.py --ckpt checkpoints/mover360.ckpt --host 127.0.0.1 --port 7860
```

Open [http://127.0.0.1:7860](http://127.0.0.1:7860) in your browser. The demo computes depth for uploaded panoramas automatically.

<sub>360° viewer: [Pannellum](https://pannellum.org/) (MIT)</sub>
