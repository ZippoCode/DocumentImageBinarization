# Document Image Binarization with Fast Fourier Convolution

[![CI](https://github.com/ZippoCode/DocumentImageBinarization/actions/workflows/ci.yml/badge.svg)](https://github.com/ZippoCode/DocumentImageBinarization/actions/workflows/ci.yml)

Master's thesis in Computer Engineering, University of Modena and Reggio Emilia (UNIMORE), 2023.

A fully convolutional network that turns degraded historical document images into clean black-and-white text,
built on the Fast Fourier Convolution (FFC) operator introduced by LaMa. Packaged as `docbin`: a Python library and a
command line tool for inference, evaluation with the DIBCO metrics, and training.

<p align="center">
  <img src="images/9.png" alt="Degraded handwritten ledger page with water damage" width="45%"/>
  <img src="images/9_bin.png" alt="Binarized output of the ledger page" width="45%"/>
</p>
<p align="center"><em>Handwritten page with water damage and uneven background (left) and the binarized output of the
released model (right).</em></p>

## Problem

Historical documents reach us damaged: stains, ink bleed-through from the other side of the page, ink oxidation,
uneven lighting during digitization and compression artifacts. Binarization labels every pixel as **ink** or
**paper**, which is the first step for OCR, handwriting recognition and archival analysis. Local methods (global or
adaptive thresholds, standard CNNs with small receptive fields) struggle when the degradation looks locally like
text, e.g. a bleed-through stroke next to a real one.

## Approach

The network ([src/docbin/models/ffc.py](src/docbin/models/ffc.py)) follows the LaMa generator:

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

Training uses binary cross-entropy and AdamW on 256×256 (or 512×512) patches, with a "patch merging" augmentation
that overlays two random patches to create new combinations of text and degradation. At inference the image is
padded, split into non-overlapping square tiles, binarized and stitched back together.

## Results

### Thesis: leave-one-year-out on DIBCO / H-DIBCO

For each year, the model is trained on all the other years and tested on the held-out one.

| Benchmark | FM ↑ | PSNR (dB) ↑ | DRD ↓ |
|---|---:|---:|---:|
| DIBCO 2009 | 91.71 | 19.36 | 3.80 |
| H-DIBCO 2010 | 93.97 | 21.06 | 1.57 |
| DIBCO 2011 | 93.63 | 20.09 | 1.95 |
| H-DIBCO 2012 | 93.89 | 21.10 | 2.11 |
| DIBCO 2013 | 94.62 | 21.50 | 1.63 |
| H-DIBCO 2014 | 95.96 | 21.38 | 1.17 |
| H-DIBCO 2016 | 90.92 | 19.30 | 3.28 |
| DIBCO 2017 | 91.41 | 18.40 | 3.21 |
| H-DIBCO 2018 (256×256 patches) | 91.03 | 19.78 | 3.02 |
| H-DIBCO 2018 (512×512 patches) | 92.13 | 20.38 | 2.51 |

FM = F-measure, DRD = Distance Reciprocal Distortion. Numbers from the thesis (Tables 6.2 and 6.6). The thesis also
reported a pseudo F-measure; re-checking the evaluation showed that it had been computed with the pseudo-recall
fixed at 100%, so those values are not reported here. The correctly computed pseudo F-measure of the released models
is in the next table.

### Released models on H-DIBCO 2018

Measured with `docbin evaluate` (see [Evaluate](#evaluate)), pseudo F-measure computed with the official DIBCO weights:

| Model | FM ↑ | pseudo-FM ↑ | PSNR (dB) ↑ | DRD ↓ |
|---|---:|---:|---:|---:|
| `ffc9-hdibco2018-patch256` | 91.03 | 93.73 | 19.78 | 3.02 |
| `ffc9-hdibco2018-patch512` (default) | 91.27 | 94.93 | 20.35 | 2.46 |

The 256×256 model reproduces the thesis row exactly (FM, PSNR, DRD). The released 512×512 checkpoint comes from a
different training run than the one in the thesis table, hence the slightly different numbers.

### Limitations

<p align="center">
  <img src="images/1.png" alt="Handwritten letter with a stain and strong bleed-through" width="45%"/>
  <img src="images/1_bin.png" alt="Binarized letter where part of the bleed-through is kept as ink" width="45%"/>
</p>
<p align="center"><em>Strong bleed-through: part of the text from the back of the page and the stain are kept as
ink.</em></p>

Training on patches also produces errors along tile borders; post-processing (e.g. morphological operations) or
overlapping tiles are natural next steps.

## How to run

### Install

```bash
git clone https://github.com/ZippoCode/DocumentImageBinarization.git
cd DocumentImageBinarization

python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Python 3.10 or newer. For GPU support, install the `torch`/`torchvision` build matching your CUDA version from
[pytorch.org](https://pytorch.org/get-started/locally/) first.

### Binarize an image

```bash
docbin binarize images/9.png
```

On the first run the default model is downloaded from
[Hugging Face](https://huggingface.co/zetahug/document_image_binarization) (~119 MB, checked against its SHA-256) into
`~/.cache/torch/hub/docbin/` (override with `DOCBIN_CACHE`). Expected output:

```
[YYYY-MM-DD HH:MM:SS] Downloading https://huggingface.co/zetahug/document_image_binarization/resolve/main/ffc9_hdibco2018_patch512.pth to ...
[YYYY-MM-DD HH:MM:SS] Loaded checkpoint .../ffc9_hdibco2018_patch512.pth
[YYYY-MM-DD HH:MM:SS] Using cpu device, 512x512 tiles
[YYYY-MM-DD HH:MM:SS] Saved results/9_bin.png
```

Useful options (`docbin binarize --help` for all of them):

| Option | Default | Description |
|---|---|---|
| `-o`, `--output` | `results` | Output folder; each input `name.ext` becomes `name_bin.png` |
| `-w`, `--weights` | `ffc9-hdibco2018-patch512` | A released model name (`ffc9-hdibco2018-patch256`, `ffc9-hdibco2018-patch512`) or a checkpoint file |
| `--patch-size` | training patch size | Tile size, a multiple of 16 |
| `--device` | `auto` | `auto` (CUDA if available, else CPU), `cpu`, `cuda` or `mps` |

### Python API

```python
from docbin import Binarizer

binarizer = Binarizer.from_pretrained()  # or Binarizer.from_checkpoint("my_model.pth")
binarizer.binarize("images/9.png").save("9_bin.png")
```

### Evaluate

Reproduce the H-DIBCO 2018 numbers above:

```bash
curl -LO http://vc.ee.duth.gr/h-dibco2018/benchmark/dibco2018_Dataset.zip
curl -LO http://vc.ee.duth.gr/h-dibco2018/benchmark/dibco2018-GT.zip
unzip -q dibco2018_Dataset.zip -d hdibco2018 && unzip -q dibco2018-GT.zip -d hdibco2018

docbin evaluate --images hdibco2018/dataset --ground-truth hdibco2018/gt --pseudo-weights hdibco2018/weights
```

The pseudo F-measure is computed only when `--pseudo-weights` points to the `*_RWeights.dat` / `*_PWeights.dat`
files distributed with the DIBCO ground truth.

### Train

```bash
pip install -e ".[train]"   # adds Weights & Biases logging (optional)

# DIBCO images in dataset/training/original/<year>/, ground truth with the same names in
# dataset/training/ground_truth/<year>/
docbin make-patches --images dataset/training/original --ground-truth dataset/training/ground_truth \
    --output dataset/patches/256/2018 --held-out 2018 --patch-size 384 --stride 192
docbin train configs/training/holdout_2018_patch256.yaml          # add --wandb to log the run
docbin evaluate --images dataset/training/original/2018 --ground-truth dataset/training/ground_truth/2018 \
    -w weights/holdout_2018_patch256_best.pth --patch-size 256
```

[configs/training](configs/training) has one configuration per held-out year. The best checkpoint (by validation
PSNR) is saved as `weights/<experiment>_best.pth`; `--resume` restarts from `weights/<experiment>_last.pth`.

### Development

```bash
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
```

The scripts that produce the thesis figures are in [scripts](scripts) (`pip install -e ".[figures]"`).

## Repository structure

```
src/docbin/
├── models/       FFC layers and the generator network
├── data/         datasets, paired augmentation, patch extraction
├── training/     trainer, losses, optimizers, configuration
├── inference.py  Binarizer: tiling, prediction, thresholding
├── metrics.py    F-measure, pseudo F-measure, PSNR, DRD
├── evaluation.py evaluation on a folder with ground truth
├── checkpoints.py checkpoint I/O and pre-trained weights download
└── cli.py        the `docbin` command
configs/          network and training configurations
scripts/          thesis figures
tests/            unit tests (pytest)
```

## References

- R. Suvorov et al., *Resolution-robust Large Mask Inpainting with Fourier Convolutions* (LaMa), WACV 2022.
  [Code](https://github.com/advimman/lama) (Apache License 2.0); the FFC layers in this repository are adapted from it.
- L. Chi, B. Jiang, Y. Mu, *Fast Fourier Convolution*, NeurIPS 2020.
- K. Ntirogiannis, B. Gatos, I. Pratikakis, *Performance evaluation methodology for historical document image
  binarization*, IEEE Transactions on Image Processing, 2013 (pseudo F-measure).
- H. Lu, A. C. Kot, Y. Q. Shi, *Distance-reciprocal distortion measure for binary document images*, IEEE Signal
  Processing Letters, 2004 (DRD).
- S. Prochilo, *Document Image Binarization with Fast Fourier Convolution*, Master's thesis, University of Modena and
  Reggio Emilia, 2023.

## License

[MIT](LICENSE.md). The FFC layers are adapted from LaMa, released under the Apache License 2.0.
