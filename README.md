# Image Dehazing: U-Net and Dilated-Residual CNN

Two deep-learning models that remove haze from a single photo, both trained on paired hazy / clear images.

| | Model | Framework | Script |
|---|---|---|---|
| 1 | U-Net, MSE loss | PyTorch | `dehaze_unet.py` |
| 2 | Dilated-residual CNN, MSE + dark-channel-prior loss | TensorFlow / Keras | `can_dcp_dehazing.py` |

![Hazy, ground truth and dehazed samples from the U-Net](dehazing_samples.jpg)

*Model 1: hazy input, clear ground truth, U-Net output. These samples come from my original Colab run and are drawn from the training images.*

## Model 1: U-Net

- 4-level encoder-decoder (64 to 512 channels, 1024-channel bottleneck) with skip connections, 256 x 256 RGB in and out
- MSE loss, Adam (lr 1e-3), 20 epochs
- Original run: training MSE 0.0089 at epoch 20 (training images only, so it shows fit rather than generalisation)
- `dehaze_unet.py` holds out 10% of the pairs as a test set and prints a held-out test MSE. I rewrote it after the Colab run and have not yet run it end to end, so its held-out number is not in this README.

## Model 2: Dilated-residual CNN with dark-channel loss

- Seven residual blocks with dilation rates 1, 2, 4, 8, 16, 32 and 64: a large receptive field with no downsampling
- Loss = MSE + 0.5 x dark-channel-prior term, which pushes the output's dark channel towards the clear image's
- 50 epochs, Adam, batch size 16, 80/20 train/test split

**Held-out result (original run):** average PSNR **21.63 dB** across the 100 test images, test loss 0.0103.

![PSNR for each test image](psnr_per_image.png)

Per-image PSNR ranges from about 14 dB to about 26 dB. PSNR is measured on the raw network output; the over-sharpened preview images in my notebook add a brightness boost and a sharpening filter afterwards, so they are not what the number refers to. `can_dcp_dehazing.py` is a cleaned-up rewrite of the notebook code (it computes PSNR with a fixed data range of 1.0), so a fresh run may differ slightly.

## Dataset

[Hazy Clear Dataset](https://www.kaggle.com/datasets/pulavendranselvaraj/hazy-clear-dataset) on Kaggle (not included here). Arrange it like this:

```
dataset/
  input/
    hazy/    numbered hazy images, e.g. hazy (113).png
    clear/   the matching clear images
```

Hazy and clear images are paired by the number in their file names.

## Run it

```bash
pip install -r requirements.txt
kaggle datasets download -d pulavendranselvaraj/hazy-clear-dataset -p dataset --unzip

python dehaze_unet.py --data_dir dataset --epochs 20          # Model 1
python can_dcp_dehazing.py --data_dir dataset --epochs 50     # Model 2
```

A GPU is strongly recommended. Outputs go to `results/`.

## What I tried that did not work

I also trained unconditional DDPM-style diffusion models on this data. They did not learn to dehaze in my runs (loss stayed near 1.0 or the outputs were noise), so they are not included. Conditioning a diffusion model properly on the hazy image is a natural next step.

## Author

Dhanush Padayana Jayant · [LinkedIn](https://www.linkedin.com/in/dhanush-padayana-jayant)
