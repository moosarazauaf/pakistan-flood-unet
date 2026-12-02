# Does a flood-mapping U-Net work in a country it has never seen? A test on Pakistan

A U-Net was trained to map water in Sentinel-1 radar images on hand-labelled floods from ten countries, and then tested on the 28 hand-labelled Pakistan chips of Sen1Floods11, which it never saw. The same test was repeated with each of the 11 countries held out in turn. Simple thresholds, tuned on exactly the same training data, are scored beside the network.

## Summary

- **On Pakistan the U-Net reaches an IoU of 0.31 to 0.33 over three seeds**, against 0.24 for the best threshold tuned on the same training data. Its lead over that VV threshold is not certain: the 95 % interval of the difference includes zero in two of three seeds.
- **Pakistan is one of the two hardest countries.** With each of the 11 countries held out in turn, Pakistan (0.30) and Somalia (0.27) score lowest, and both lose 0.34 in IoU between validation chips and the unseen country, the largest drop of all. In four countries the unseen country scores higher than validation, so a drop is not automatic.
- **Across all 11 countries the U-Net scores above both tuned thresholds every time** (median IoU 0.52 against 0.43 for VV and 0.49 for VH), and the lead is clear of zero against both in 7 of 11.
- **One chip carries 43 % of Pakistan's labelled water** and the U-Net finds only 15 to 27 % of it. Results are given with and without it.
- **A defect in Sen1Floods11:** 161,510 labelled pixels have no radar value, one chip entirely. They are excluded here and counted per country.

## Data

[Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11) (Bonafilia et al. 2020, CC BY 4.0), hand-labelled part: 446 chips of 512 x 512 pixels from 11 countries, Sentinel-1 VV and VH in dB, labels 1 water, 0 dry, -1 no label. The Pakistan part is one Sentinel-1 scene date, 28 June 2017 (descending, relative orbit 5). Its 28 chips fall in Mianwali (7), Muzaffargarh (6), Dera Ghazi Khan (6), Attock (3), Rajanpur (2), Bhakkar (2), Nowshera (1) and Chakwal (1).

### A defect in the data, found and handled

161,510 labelled pixels (0.16 % of all labels) in 32 chips have no radar value behind them. They are in nine countries, and 60,812 of them are labelled water. The chip Paraguay_34417 has no radar data at all, yet 50,026 of its pixels are labelled water. A pixel without radar cannot be classified from radar, so these pixels are set to "no label" in training and in scoring. Only 733 are in Pakistan. `scripts/05_labels_without_radar.py` reproduces the count, per country, in `outputs/labels_without_radar.json`.

## Method

- **Network.** U-Net (Ronneberger et al. 2015) with two input bands, base width 32, binary cross-entropy plus Dice loss, AdamW, cosine schedule, random 256 x 256 crops with flips and 90 degree rotations. The epoch is chosen by IoU on one eighth of the chips from the training countries. Pakistan is not used for any choice.
- **Main test.** Trained on ten countries (366 training chips, 52 validation chips), tested on Pakistan. Three seeds, 60 epochs each.
- **Leave one country out.** The same for each of the 11 countries, 30 epochs and one seed to keep the GPU time reasonable. These runs are shorter, so their Pakistan row is not the same as the main test.
- **Baselines.** (1) A fixed VV threshold of -18 dB. (2) Otsu's threshold on each chip. (3) One VV threshold and (4) one VH threshold, each chosen on the training chips of the same split by the best IoU. Baselines 3 and 4 use the same labelled data as the network, so they are the fair comparison.
- **Scores.** IoU of the water class, pooled over all labelled pixels of the test chips. The 95 % intervals come from 2,000 bootstrap resamples of chips. Differences between methods are paired: the same resampled chips for both.

## Results

### 1. Pakistan (`outputs/results.json`, `outputs/dominant_chip.json`)

| Method | IoU (95 % interval) | Precision | Recall | IoU without chip 849790 |
|---|---|---|---|---|
| Otsu per chip | 0.113 (0.048 to 0.188) | 0.12 | 0.64 | 0.091 |
| Tuned VH, -23.0 dB | 0.195 (0.099 to 0.302) | 0.24 | 0.50 | 0.195 |
| Fixed VV, -18 dB | 0.209 (0.103 to 0.353) | 0.46 | 0.28 | 0.285 |
| Tuned VV, -16.5 dB | 0.240 (0.124 to 0.391) | 0.38 | 0.39 | 0.291 |
| U-Net, seed 0 | 0.309 (0.170 to 0.467) | 0.40 | 0.57 | 0.320 |
| U-Net, seed 1 | 0.305 (0.169 to 0.465) | 0.41 | 0.55 | 0.327 |
| U-Net, seed 2 | 0.327 (0.170 to 0.557) | 0.50 | 0.48 | 0.399 |

![Water IoU on the held-out Pakistan chips](figures/fig_a_pakistan_iou.png)

- The validation IoU on chips from the training countries is 0.646 to 0.650. On Pakistan it is 0.305 to 0.327, about half. Section 3 shows this is not true of every country. Those validation chips come from the same scenes as the training chips and were used to choose the epoch, so they show the optimistic number that a random split would report.
- The U-Net is better than Otsu and than the tuned VH threshold in all three seeds (the interval of the paired difference is above zero).
- Against the tuned VV threshold the evidence is weaker. The interval of the difference is -0.010 to 0.134, -0.002 to 0.119 and 0.028 to 0.195 for the three seeds. Two of three include zero.
- Accuracy is not reported in the table because it misleads here: most pixels are dry, so even the fixed threshold has 92 %.

### 2. One chip dominates Pakistan

Chip 849790 (Mianwali) holds 42.6 % of all labelled water in Pakistan, and the U-Net finds only 15 to 27 % of it. The label marks water over ground that is bright in VV. The labels were drawn with a same-day Sentinel-2 image, so a likely reason is flooded vegetation, which an optical image can show and C-band radar often cannot. This was not tested. Without that chip the U-Net scores 0.320, 0.327 and 0.399, and the tuned VV threshold 0.291. Seven of the 28 chips contain no labelled water at all.

![Four Pakistan chips](figures/fig_b_pakistan_chips.png)

### 3. Leave one country out (`outputs/loco_summary.json`)

The U-Net and both thresholds, retrained with each country held out in turn (30 epochs, one seed). Validation IoU is on chips from the ten training countries. The last column asks whether the paired 95 % interval of the U-Net's lead is above zero against both tuned thresholds.

| Country held out | Chips | Validation IoU | U-Net IoU (95 % interval) | Tuned VV | Tuned VH | Otsu | Clear lead over both |
|---|---|---|---|---|---|---|---|
| Mekong | 30 | 0.650 | **0.855** (0.78 to 0.90) | 0.756 | 0.761 | 0.509 | yes |
| Nigeria | 18 | 0.744 | **0.762** (0.60 to 0.84) | 0.552 | 0.554 | 0.302 | yes |
| Spain | 30 | 0.621 | **0.724** (0.60 to 0.82) | 0.634 | 0.597 | 0.228 | yes |
| Bolivia | 15 | 0.462 | **0.642** (0.41 to 0.77) | 0.441 | 0.563 | 0.341 | no, VH within range |
| Sri Lanka | 42 | 0.663 | **0.590** (0.29 to 0.74) | 0.162 | 0.568 | 0.165 | no, VH within range |
| India | 68 | 0.753 | **0.525** (0.39 to 0.63) | 0.475 | 0.453 | 0.220 | yes |
| Paraguay | 67 | 0.659 | **0.516** (0.37 to 0.65) | 0.434 | 0.489 | 0.139 | no, VH within range |
| USA | 69 | 0.745 | **0.505** (0.37 to 0.62) | 0.295 | 0.376 | 0.097 | yes |
| Ghana | 53 | 0.684 | **0.487** (0.34 to 0.60) | 0.347 | 0.388 | 0.090 | yes |
| Pakistan | 28 | 0.631 | **0.295** (0.16 to 0.44) | 0.240 | 0.195 | 0.113 | no, VV within range |
| Somalia | 26 | 0.602 | **0.266** (0.17 to 0.38) | 0.149 | 0.139 | 0.092 | yes |
| **Median** | | | **0.525** | 0.434 | 0.489 | 0.165 | 7 of 11 |

- The network is never worse than the better tuned threshold, but the size of its lead varies a lot, from 0.02 (Sri Lanka) to 0.21 (Nigeria).
- Pakistan and Somalia are also among the three hardest countries for both tuned thresholds, so the difficulty lies in the scenes, not only in the network.
- The gap between validation and the unseen country ranges from a gain of 0.21 (Mekong) to a loss of 0.34 (Pakistan, Somalia). A random split hides this spread, and it cannot be known in advance for a new country.
- Otsu per chip is the weakest method in 10 of 11 countries; in Sri Lanka the tuned VV threshold is as poor (0.162 against 0.165). Otsu assumes each chip holds both water and land, and many chips are almost all land.
- The Pakistan row here (0.295, 30 epochs, one seed) is a little below the main test (0.305 to 0.327, 60 epochs, three seeds).

![IoU on each held-out country](figures/fig_c_loco_iou.png)

## Limits

- Pakistan is one date and 28 chips. The intervals are wide, and nothing here speaks about other floods, such as 2010 or 2022.
- Chips of one scene are not independent, so the bootstrap intervals are probably too narrow.
- The label is all water, with rivers and reservoirs included. It is not flood extent alone.
- The network sees two radar bands only: no elevation, no pre-flood image, no permanent water map. Adding them may help and was not tried.
- The threshold baselines have no speckle filter. A filtered threshold might do better.
- The leave-one-country-out runs use one seed. In the main test the seeds differ by about 0.02 in IoU, so small differences between countries mean little.

## How to run

```
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt   # for a GPU, install torch from the matching CUDA index
python scripts/00_download.py                   # about 700 MB
python scripts/01_train_eval.py                 # main test, about 70 min on an RTX 4050 laptop GPU
python scripts/02_loco.py                       # 11 countries, about 2 hours, resumable
python scripts/04_dominant_chip.py
python scripts/05_labels_without_radar.py
python scripts/03_figures.py
```

Model weights are not stored here (31 MB each). Scripts 01 and 02 recreate them, with small differences because GPU training is not fully deterministic.

## References

- Bonafilia, D., Tellman, B., Anderson, T., Issenberg, E. (2020). Sen1Floods11: a georeferenced dataset to train and test deep learning flood algorithms for Sentinel-1. CVPR Workshops, 835-845. https://doi.org/10.1109/CVPRW50498.2020.00113
- Ronneberger, O., Fischer, P., Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI 2015, 234-241. https://doi.org/10.1007/978-3-319-24574-4_28
- Otsu, N. (1979). A Threshold Selection Method from Gray-Level Histograms. IEEE Transactions on Systems, Man, and Cybernetics, 9(1), 62-66. https://doi.org/10.1109/TSMC.1979.4310076

## Licence

Code under the MIT licence. Sen1Floods11 is CC BY 4.0 and belongs to its authors.
