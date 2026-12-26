# Single-Image Dehazing with a U-Net

A PyTorch U-Net that takes a hazy photo and predicts the haze-free version, trained end to end with an MSE loss on paired hazy / clear images.

![Hazy, ground truth and dehazed samples](dehazing_samples.jpg)

*Left to right: hazy input, clear ground truth, U-Net output. These samples come from my original Colab run, where the figure was drawn from the training images.*

## Model

- 4-level encoder-decoder U-Net (64, 128, 256, 512 channels, 1024-channel bottleneck) with skip connections
- Input and output: 3-channel RGB at 256 x 256
- Loss: mean squared error; optimiser: Adam, learning rate 1e-3, 20 epochs

## Results (original Colab run)

| Metric | Value |
|---|---|
| Training MSE, epoch 20 | 0.0089 |
| Reconstruction MSE after training | 0.0078 |

Both numbers come from the training images, so they show that the model fits the data, not how well it generalises. `dehaze_unet.py` now holds out 10% of the pairs as a test set and prints a held-out test MSE, so a fresh run gives an honest figure.

## Dataset

[Hazy Clear Dataset](https://www.kaggle.com/datasets/pulavendranselvaraj/hazy-clear-dataset) on Kaggle (not included here). Download it and arrange it like this:

```
dataset/
  input/
    hazy/   numbered hazy images, e.g. hazy (113).png
    clear/  the matching clear images
```

Hazy and clear images are paired by the number in their file names.

## Run it

```bash
pip install -r requirements.txt
kaggle datasets download -d pulavendranselvaraj/hazy-clear-dataset -p dataset --unzip
python dehaze_unet.py --data_dir dataset --epochs 20
```

Outputs go to `results/`: the trained weights (`dehazing_unet.pth`) and a figure of test-set samples. A GPU is strongly recommended.

## Notes

- The refactor from the Colab notebook into a script (train/val/test split, command-line options) was done after the Colab run, so the held-out numbers are not in this README yet.
- Possible next steps: add perceptual and SSIM losses, report PSNR and SSIM on the test set, and try a conditional diffusion model that takes the hazy image as input.

## Author

Dhanush Padayana Jayant · [LinkedIn](https://www.linkedin.com/in/dhanush-padayana-jayant)
