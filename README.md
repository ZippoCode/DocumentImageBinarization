# Document Image Binarization with Fast Fourier Convolution

Master's thesis in Computer Engineering, University of Modena and Reggio Emilia (UNIMORE), 2023.

A fully convolutional network that turns degraded historical document images into clean black-and-white text,
built on the Fast Fourier Convolution (FFC) operator introduced by LaMa.

## Problem

Historical documents reach us damaged: stains, ink bleed-through from the other side of the page, ink oxidation,
uneven lighting during digitization and compression artifacts. Binarization labels every pixel as **ink** or
**paper**, which is the first step for OCR, handwriting recognition and archival analysis. Local methods (global or
adaptive thresholds, standard CNNs with small receptive fields) struggle when the degradation looks locally like
text, e.g. a bleed-through stroke next to a real one.

## Approach

The network ([modules/FFC.py](modules/FFC.py)) follows the LaMa generator:

1. **Encoder**: a 7×7 convolution followed by three stride-2 convolutions (RGB input, 512 channels at 1/8 resolution).
2. **Bottleneck**: 9 residual blocks built from Fast Fourier Convolutions
   ([configs/network/network_blocks_9.yaml](configs/network/network_blocks_9.yaml); 6- and 18-block variants are also
   provided).
3. **Decoder**: three transposed convolutions back to full resolution and a single-channel output, thresholded at 0.5.

Each FFC splits its channels into two branches (75% global, 25% local in the residual blocks):

- the **local branch** is a regular 3×3 convolution;
- the **global branch** applies a real 2D FFT, a 1×1 convolution in the frequency domain and an inverse FFT
  (plus a Local Fourier Unit on sub-regions of the feature map).

Since a point-wise operation in the frequency domain mixes information from every spatial position, each output
pixel of the global branch depends on the **whole input patch**. The network therefore gets an image-wide receptive
field already in the bottleneck, after only four convolutional layers, instead of growing it slowly layer by layer as a
standard CNN does. This lets it use page-level context (background texture, stroke regularity) to decide whether a
dark pixel is ink or noise.

Training uses binary cross-entropy and Adam on 256×256 (or 512×512) patches. At inference the image is padded,
split into non-overlapping 512×512 tiles, binarized and stitched back together.

## Results

Evaluated on the DIBCO / H-DIBCO benchmarks with a **leave-one-year-out** protocol: for each year, the model is
trained on all the other years and tested on the held-out one.

| Benchmark | FM ↑ | pseudo-FM ↑ | PSNR (dB) ↑ | DRD ↓ |
|---|---:|---:|---:|---:|
| DIBCO 2009 | 91.71 | 96.29 | 19.36 | 3.80 |
| H-DIBCO 2010 | 93.97 | 96.71 | 21.06 | 1.57 |
| DIBCO 2011 | 93.63 | 96.48 | 20.09 | 1.95 |
| H-DIBCO 2012 | 93.89 | 96.42 | 21.10 | 2.11 |
| DIBCO 2013 | 94.62 | 96.88 | 21.50 | 1.63 |
| H-DIBCO 2014 | 95.96 | 97.46 | 21.38 | 1.17 |
| H-DIBCO 2016 | 90.92 | 96.15 | 19.30 | 3.28 |
| DIBCO 2017 | 91.41 | 95.32 | 18.40 | 3.21 |
| H-DIBCO 2018 (256×256 patches) | 91.03 | 97.04 | 19.78 | 3.02 |
| H-DIBCO 2018 (512×512 patches) | 92.13 | 96.34 | 20.38 | 2.51 |

FM = F-measure, pseudo-FM = pseudo F-measure, DRD = Distance Reciprocal Distortion. Numbers are taken from the
thesis (Tables 6.2 and 6.6). On H-DIBCO 2018, larger patches improve FM, PSNR and DRD, consistent with the model
benefiting from more global context.

### Examples

Left: degraded input. Right: binarized output.

<p align="center">
  <img src="images/1.png" alt="Degraded handwritten letter with stains and bleed-through" width="45%"/>
  <img src="images/1_bin.png" alt="Binarized output of the handwritten letter" width="45%"/>
</p>
<p align="center"><em>Handwritten letter with a stain and text bleeding through from the back of the page.</em></p>

<p align="center">
  <img src="images/9.png" alt="Degraded handwritten ledger page with water damage" width="45%"/>
  <img src="images/9_bin.png" alt="Binarized output of the ledger page" width="45%"/>
</p>
<p align="center"><em>Handwritten page with water damage and uneven background.</em></p>

## How to run

### Setup

```bash
git clone https://github.com/ZippoCode/DocumentImageBinarization.git
cd DocumentImageBinarization

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For GPU support, install the `torch`/`torchvision` build matching your CUDA version from
[pytorch.org](https://pytorch.org/get-started/locally/) before installing the requirements.

### Download the pre-trained model

The weights are hosted on [Hugging Face](https://huggingface.co/zetahug/document_image_binarization). Both models use
the 9-block configuration and were trained with H-DIBCO 2018 held out (see the last two rows of the results table):

| File | Training patches | Size |
|---|---|---|
| [`ffc9_hdibco2018_patch512.pth`](https://huggingface.co/zetahug/document_image_binarization/resolve/main/ffc9_hdibco2018_patch512.pth) (recommended) | 512×512 | ~119 MB |
| [`ffc9_hdibco2018_patch256.pth`](https://huggingface.co/zetahug/document_image_binarization/resolve/main/ffc9_hdibco2018_patch256.pth) | 256×256 | ~119 MB |

```bash
mkdir -p checkpoints
wget -P checkpoints https://huggingface.co/zetahug/document_image_binarization/resolve/main/ffc9_hdibco2018_patch512.pth
# or, without wget (e.g. on macOS):
# curl -L -o checkpoints/ffc9_hdibco2018_patch512.pth https://huggingface.co/zetahug/document_image_binarization/resolve/main/ffc9_hdibco2018_patch512.pth
```

### Binarize an image

```bash
python main.py --image images/1.png --path_checkpoints checkpoints/ffc9_hdibco2018_patch512.pth
```

Expected output:

```
[YYYY-MM-DD HH:MM:SS] Using cpu device
[YYYY-MM-DD HH:MM:SS] Loaded pretrained checkpoint model from "checkpoints/ffc9_hdibco2018_patch512.pth"
[YYYY-MM-DD HH:MM:SS] Created patches
[YYYY-MM-DD HH:MM:SS] Predicted image
[YYYY-MM-DD HH:MM:SS] The folder "results/" has been created.
[YYYY-MM-DD HH:MM:SS] Image saved
[YYYY-MM-DD HH:MM:SS] End
```

The binarized image is written to `results/1_bin.png` (the folder-creation line appears only on the first run; the device is `cuda` when a GPU is available).

Options:

| Flag | Default | Description |
|---|---|---|
| `--image` | – | Input image (any format readable by Pillow) |
| `--path_checkpoints` | `lama_checkpoints.pth` | Model weights |
| `--configuration_network` | `configs/network/network_blocks_9.yaml` | Network configuration |
| `--path_destination` | `results/` | Output folder |

### Training and evaluation

[train.py](train.py) and [validator.py](validator.py) take the YAML files in [configs/training](configs/training) and
[configs/evaluation](configs/evaluation). They expect the DIBCO datasets under `dataset/` (see the paths in the
configs) and training patches created with [create_training_patches.py](create_training_patches.py).

## References

- R. Suvorov et al., *Resolution-robust Large Mask Inpainting with Fourier Convolutions* (LaMa), WACV 2022.
  [Code](https://github.com/advimman/lama)
- L. Chi, B. Jiang, Y. Mu, *Fast Fourier Convolution*, NeurIPS 2020.
- S. Prochilo, *Document Image Binarization with Fast Fourier Convolution*, Master's thesis, University of Modena and
  Reggio Emilia, 2023.

## License

[MIT](LICENSE.md)
