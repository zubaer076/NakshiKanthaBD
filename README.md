# NakshiKanthaDB

NakshiKanthaDB is a collection of photographs of seven categories of Bangladeshi Nakshi Kantha embroidery motifs. This repository provides the original four-model image classification benchmark, dataset preparation code, quality checks, reproducible split assignments, and recorded evaluation outputs. The intended publication is a dataset article in *Data in Brief*; publication status and DOI are not yet confirmed here.

## Dataset

| Class | Cleaned originals |
|---|---:|
| Animal | 258 |
| Border | 293 |
| Floral | 343 |
| Geometric | 132 |
| Human_Object | 169 |
| Leaf | 49 |
| Paisley | 94 |
| Total | **1338** |

Individual motifs were photographed and manually cropped. Of 1,343 readable corrected images, three redundant exact duplicates and two conflicting-label exact copies were excluded. The retained photographs form 1,331 perceptual-hash similarity groups. The planned Mendeley Data release contains 1,338 cleaned original images and 1,338 deterministic 384 × 384 preprocessed copies. Preprocessed copies are derivatives, not additional observations. Offline augmented image archives and their mapping are not part of the public release and were not used in the reported benchmark.

The original input used in Kaggle is `tafhimulazwad/nakshikanthafinalised`. Use the same dataset version as the completed benchmark. Access and redistribution permissions must be confirmed. A permanent dataset archive URL/DOI should be added after publication. Large image collections and model checkpoints are not included here.

## Benchmark

Five-fold stratified group cross-validation uses 64-bit pHash groups (Hamming distance ≤5, connected components). Within each outer development set, group-disjoint training and validation partitions are created, with validation targeting 15% of development. All four models share identical splits. Exact duplicates are excluded before splitting. Each held-out original is evaluated once per model.

The four ImageNet-1K V1 pretrained torchvision models are fine-tuned using 384 × 384 aspect-preserving padded RGB inputs, ImageNet normalization, inverse-frequency weighted cross-entropy, AdamW (learning rate 0.0001, weight decay 0.0001), cosine annealing (minimum LR 0.000001), batch size 16, at most 30 epochs, and early stopping with patience 5 based on validation macro F1. Training alone uses random rotation ±15°, horizontal flip (p=0.5), translation ±5%, scale 0.9–1.1, and brightness/contrast ±15%. Validation/test transformations are deterministic. See `methodology/protocol.json` for the recorded configuration.

| Model | Accuracy (%) | Macro precision (%) | Macro recall (%) | Macro F1 (%) |
|---|---:|---:|---:|---:|
| ResNet50 | 86.55 ± 3.32 | 82.33 ± 5.54 | 80.82 ± 4.69 | 80.37 ± 4.25 |
| EfficientNet-B0 | 84.67 ± 4.75 | 80.42 ± 6.34 | 80.46 ± 5.07 | 79.60 ± 5.79 |
| ConvNeXt-Tiny | 89.76 ± 3.65 | 86.26 ± 5.02 | 85.65 ± 4.57 | 85.54 ± 4.78 |
| Swin-Tiny | 86.77 ± 4.00 | 82.61 ± 6.43 | 81.78 ± 4.78 | 81.60 ± 5.68 |

Values are mean ± sample standard deviation over five held-out folds. All 20 planned runs completed. ConvNeXt-Tiny has the highest observed mean macro F1; no statistically established superiority is claimed.

![Pooled held-out confusion matrix](figures/best_model_confusion_matrix.svg)

![Class distribution](figures/class_distribution.svg)

## Verify the recorded results

From the repository root, install pandas, NumPy and scikit-learn, then run `python verify_results.py`. No GPU or image files are needed for these checks.

## Reproduce on Kaggle

1. Import `notebooks/Benchmark_Training.ipynb` into Kaggle Code and attach the original input dataset above, using the original version.
2. Select GPU T4 and enable internet for pretrained weights. Keep default protocol settings, including seed 42. Offline export is disabled by default. If folder auto-detection fails, set `DATA_ROOT` to the actual corrected input root.
3. Save & Run All. The notebook audits images, computes hashes and groups, reconstructs partitions and trains all four models. Compare the generated protocol fingerprint and per-image partition assignments with the supplied files before interpreting results. The notebook recreates the splits rather than directly loading the CSVs.
4. If the safe session cutoff is reached, attach the previous successful notebook output in a new session and rerun the same notebook. Keep software and dataset unchanged. The saved continuation archive restores matching progress.
5. Download `NakshiKanthaDB_Paper_Results.zip` from the completed run. To recover the 1,338 exact retained original files and deterministic 384-pixel copies without training, run `notebooks/Dataset_Preprocessing.ipynb` with the original input dataset; GPU is not required.

Recorded environment: PyTorch 2.11.0+cu130, torchvision 0.26.0+cu130, scikit-learn 1.6.1 and SciPy 1.16.3. `requirements.txt` lists these recorded public package versions and other imported dependencies whose exact versions were not captured. Use compatible CUDA builds of torch/torchvision, as in the recorded Kaggle environment. Exact reproducibility across hardware and software versions is not guaranteed.

## Repository guide

- `notebooks/`: original benchmark code and cleaned image exporter.
- `metadata/Metadata.csv`: original supplied cleaned metadata, including filenames, image IDs, relative paths, class labels, dimensions, aspect ratios, SHA-256, pHash and group information. All 1,338 records match the archived benchmark manifest on shared fields.
- `splits/`: original train/validation/test assignments reconstructed from the frozen manifest and verified against the complete original protocol fingerprint and recorded test predictions. These are not byte-for-byte copies of the original full CSV exports.
- `methodology/`: recorded settings and fold summary.
- `quality_checks/`: duplicate exclusions and pHash group analysis.
- `statistics/`: original dataset characterization.
- `results/`: recorded metrics and held-out predictions.
- `results/fold_results.csv`: all 20 run-level metrics, selected epochs, best validation macro F1, epoch counts and elapsed times. Full per-epoch histories are not included in this compact repository.
- `figures/`: compact charts regenerated from the recorded CSV results (not copies of the archived publication PNGs).
- `verify_results.py`: checks split integrity and recomputes the published metrics from held-out predictions.

Protocol fingerprint: `4735b6b79e206017ce2f12e2fc85169f7d06f2118c53d8b16f909012a0ac9a85`.

## Augmentation and public release

The benchmark uses online random augmentation exclusively during training. The public notebook defaults to `EXPORT_AUGMENTED = False`, leaving the training transforms unchanged. A legacy optional offline-export implementation and the historical offline-export settings in `methodology/protocol.json` are retained for provenance; these are not a description of the released dataset. The protocol fingerprint and recorded metrics are unchanged. No offline augmented image collection or mapping is included. No example-image figures or raw images are included here.

## Limitations

Class imbalance, particularly the small Leaf class, can affect performance. Perceptual-hash grouping reduces visually near-duplicate leakage but does not prove that photographs of the same physical Kantha are in one group. The benchmark is intended to illustrate dataset usability rather than establish state-of-the-art recognition.

## Citation and rights

Author names, article citation and dataset DOI must be supplied by the authors. No code or data license has been selected here. Public release of images requires confirmation of publication and redistribution rights. Do not interpret this repository draft as a grant of reuse rights.
