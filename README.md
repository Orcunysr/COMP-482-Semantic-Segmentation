# Semantic Segmentation on Oxford-IIIT Pet

COMP482 Computer Vision, Project 2 (Term Project), Topic T3. MEF University, Fall 2026.

## Research question

How do skip connections, pretrained encoders and the choice of loss function affect
the quality of segmentation masks, especially at object boundaries?

## Status

Training, evaluation and analysis code is written and checked on synthetic data.
No models have been trained yet, so there are no results to report.

## Dataset

[Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/), loaded with
`torchvision.datasets.OxfordIIITPet(target_types="segmentation")`.

- 3,680 trainval images and 3,669 test images
- 3-class trimaps: pet, background, boundary
- A validation set is held out from trainval. The test set is used once, at the end.

## Planned experiments

| Model | Loss | Runs |
|---|---|---|
| U-Net, written from scratch | CE + Dice | 3 seeds |
| U-Net, ImageNet-pretrained ResNet-34 encoder | CE + Dice | 3 seeds |
| U-Net without skip connections | CE + Dice | 1 |
| DeepLabV3-ResNet50 | CE + Dice | 1 |
| U-Net, written from scratch | CE only, Dice only | 2 |
| U-Net, randomly initialized ResNet-34 encoder | CE + Dice | 1 |
| U-Net, written from scratch | boundary-weighted CE + Dice | 3 seeds |
| U-Net, ImageNet-pretrained ResNet-34 encoder | boundary-weighted CE + Dice | 3 seeds |

Also planned:

- one classical method (GrabCut) on the same test images
- one extension: flip test-time augmentation and a CRF, written by us (`src/crf.py`),
  with its settings chosen on the validation set
- our own hypothesis: a boundary-weighted loss (cross-entropy of pixels within 3 px
  of the pet edge counts 5x) improves boundary IoU more for the U-Net trained from
  scratch than for the U-Net with a pretrained encoder

## Metrics

- Mean IoU, per-class IoU, Dice coefficient and pixel accuracy
- Boundary IoU (Cheng et al., 2021) in a 3-pixel band inside the pet outline, also
  plotted against the band width
- Foreground IoU with and without the trimap boundary band. GrabCut has no boundary
  class, so the version without the band is the fairer comparison
- Failure cases: scores by species, pet size, thin parts and image border
  (`src/failures.py`), plus examples picked by hand
- Number of parameters, training time and inference time per image

## Setup

Final training runs use Google Colab with a GPU. The local environment is for
development and debugging.

```bash
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## References

- Ronneberger et al., *U-Net: Convolutional Networks for Biomedical Image Segmentation*, 2015
- Chen et al., *Rethinking Atrous Convolution for Semantic Image Segmentation* (DeepLabV3), 2017
- He et al., *Deep Residual Learning for Image Recognition*, 2016
- Parkhi et al., *Cats and Dogs*, 2012 (Oxford-IIIT Pet)
- Cheng et al., *Boundary IoU: Improving Object-Centric Image Segmentation Evaluation*, 2021
- Rother et al., *GrabCut: Interactive Foreground Extraction using Iterated Graph Cuts*, 2004
- Krähenbühl and Koltun, *Efficient Inference in Fully Connected CRFs with Gaussian Edge Potentials*, 2011
- Teichmann and Cipolla, *Convolutional CRFs for Semantic Segmentation*, 2018
- [segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models.pytorch)
