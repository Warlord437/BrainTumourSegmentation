<p align="center">
  <img src="assets/banner.svg" alt="Brain Tumour Segmentation" width="100%">
</p>

<p align="center">
  <a href="https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation"><img alt="Dataset" src="https://img.shields.io/badge/dataset-LGG%20MRI%20(Kaggle)-20BEFF?logo=kaggle&logoColor=white"></a>
  <img alt="TensorFlow" src="https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white">
  <img alt="Model" src="https://img.shields.io/badge/model-U--Net-8B5CF6">
  <img alt="Test Dice" src="https://img.shields.io/badge/test%20Dice-0.790-22C55E">
  <img alt="Test IoU" src="https://img.shields.io/badge/test%20IoU-0.660-22C55E">
</p>

<p align="center">
  <b>Give it a brain MRI slice, get back a pixel mask of the tumour.</b><br>
  A from-scratch U-Net in TensorFlow, trained on 3,929 MRI slices from 110 patients.
</p>

---

## What it does

Low-grade gliomas are brain tumours that radiologists outline by hand, slice by slice. This notebook trains a U-Net to do that outline automatically: for every pixel of a 256×256 MRI slice it predicts the chance that the pixel is tumour, and anything above 0.5 becomes part of the mask.

<p align="center">
  <img src="assets/predictions.png" alt="Test slices: original image, radiologist mask and U-Net prediction" width="85%">
  <br><sub>Unseen test slices. Left: MRI. Middle: the expert's mask. Right: the U-Net's prediction.</sub>
</p>

## Results

Measured on 590 test slices the model never saw during training (numbers saved in the notebook output).

| Metric | Test score | What it means |
|---|---|---|
| Dice coefficient | **0.790** | Overlap between predicted and true tumour area, 1.0 is perfect |
| IoU (Jaccard) | **0.660** | Intersection over union of the two masks |
| Tumour present or not | **89.8%** (530 of 590) | Whether the predicted mask and the true mask agree on any tumour at all |

Validation Dice settled around 0.82. Training stopped early at epoch 35 of 50, when validation loss stopped improving.

<p align="center">
  <img src="assets/training-curves.png" alt="Loss, IoU and Dice curves for train and validation" width="45%">
</p>

## The data

The [LGG MRI Segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) dataset (Buda et al.) has brain MRI slices from 110 patients in The Cancer Imaging Archive, each with a hand-drawn mask of the abnormal region. Each slice is a 3-channel image (pre-contrast, FLAIR, post-contrast), which is why the scans look tinted.

<p align="center">
  <img src="assets/data-samples.png" alt="Five MRI slices, their masks, and the masks overlaid" width="85%">
</p>

| | Slices |
|---|---|
| With tumour | 1,373 |
| Without tumour | 2,556 |
| **Total** | **3,929** |
| Train / validation / test | 2,838 / 501 / 590 |

<p align="center">
  <img src="assets/data-distribution.png" alt="Bar chart of slices without tumour (2,556) and with tumour (1,373)" width="60%">
</p>

A slice is labelled "tumour" if its mask has any non-zero pixel. The split is random: 15% held out for test, then 15% of the rest for validation.

## How it works

```mermaid
flowchart LR
    A[MRI slice<br/>256x256x3] --> B[Normalise to 0..1]
    B --> C[Augment<br/>flip, shift, zoom, shear]
    C --> D[U-Net encoder<br/>64 to 1024 filters]
    D --> E[U-Net decoder<br/>with skip connections]
    E --> F[Sigmoid map<br/>per-pixel probability]
    F --> G[Threshold 0.5<br/>tumour mask]
```

**1. Building the table.** Every `*_mask.tif` file is paired with its MRI slice, and the slice gets a 0/1 diagnosis label from whether the mask has any white pixel.

**2. Feeding the model.** A custom generator streams matching image and mask batches from disk with Keras `ImageDataGenerator`, using the same random seed for both so the augmentation lines up. Images are scaled to 0..1 and masks are snapped to exactly 0 or 1.

**3. The U-Net.** Four down-sampling blocks (64, 128, 256, 512 filters) shrink the image while learning what tumour tissue looks like, a 1024-filter bottleneck sits in the middle, and four up-sampling blocks rebuild the full-size mask. Skip connections carry fine detail from each encoder block straight to its matching decoder block, which is what lets U-Net draw sharp boundaries. Each block is two 3×3 convolutions with batch normalisation and ReLU. A final 1×1 convolution with a sigmoid gives one probability per pixel.

**4. The loss.** Tumours cover a small part of each slice, so plain pixel accuracy would reward predicting "no tumour" everywhere. The loss adds Dice loss (1 − Dice) to binary cross-entropy, so the model is pushed to get the overlap right, not just the background.

**5. Training.** Adam at 1e-4, batch size 32, up to 50 epochs. Three callbacks: save the best model (`unet_brainMRI_seg.hdf5`), cut the learning rate by 10× after 5 flat epochs, and stop after 15 flat epochs keeping the best weights.

**6. Evaluation.** `model.evaluate` on the test split for Dice and IoU, a visual check on 30 random test slices, and a slice-level check of whether the model finds a tumour when there is one.

## Run it yourself

The easiest way is Kaggle, where the dataset path in the notebook (`../input/lgg-mri-segmentation/kaggle_3m/`) already works:

1. Create a new Kaggle notebook, add the [LGG MRI Segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) dataset, and turn on a GPU.
2. Upload `brain-tumour-segmentation.ipynb` and run all cells.

Locally:

```bash
git clone https://github.com/Warlord437/BrainTumourSegmentation.git
cd BrainTumourSegmentation
pip install -r requirements.txt
jupyter notebook brain-tumour-segmentation.ipynb
```

Download the dataset from Kaggle and change the `glob(...)` path in the "Create DataFrame" cell to where you unzipped it.

## Notes for anyone extending it

- On TensorFlow 2.11 and newer, change `Adam(lr=learning_rate, ...)` to `Adam(learning_rate=learning_rate)`, since `lr` was removed.
- `bce_dice_loss` uses `BinaryCrossentropy(from_logits=True)`, but the model already ends in a sigmoid. Setting `from_logits=False` is the textbook pairing and may train a little better.
- The split is by slice, not by patient, so slices from the same patient can land in both train and test. A patient-level split would give a stricter test score.

## Roadmap

- [ ] Patient-level train and test split
- [ ] Save the trained weights as a release so others can skip training
- [ ] Small Gradio demo: upload a slice, see the mask
- [ ] Try a pretrained encoder (ResNet or EfficientNet U-Net)

## Credits

- Dataset: Mateusz Buda, Ashirbani Saha, Maciej A. Mazurowski, "Association of genomic subtypes of lower-grade gliomas with shape features automatically extracted by a deep learning algorithm", *Computers in Biology and Medicine*, 2019.
- U-Net: Ronneberger, Fischer and Brox, [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597), MICCAI 2015.

---

Maintained by **Tathagata Saha**, independent AI researcher. [Website](https://personal-website-omega-nine-33.vercel.app) · [GitHub](https://github.com/Warlord437)
