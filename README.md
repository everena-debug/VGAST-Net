# VGAST-Net

Code, data manifest and results for the paper

**VGAST-Net: Clip-Level Audio Spectrogram Transformer Reasoning for Indian Classical Music Instrument and Emotion Recognition with an Evaluation of Conditional VAE-GAN Augmentation**

VGAST-Net recognises the instrument (Flute, Tabla, Veena, Violin) and the conveyed emotion (Calm, Happy, Relax, Sad) of Indian classical instrumental recordings. Each recording is resampled to 16 kHz, normalised, trimmed and represented by five overlapping 10 s log-Mel windows. An Audio Spectrogram Transformer (AST) encodes every window, a BiLSTM, an inter-window Transformer and attention pooling model the window sequence, and two heads predict instrument and emotion. A fold-wise conditional VAE-GAN, filtered by an AST teacher, supplies synthetic windows for scarce classes, followed by temperature calibration and a five-fold ensemble.

## Repository layout

```
notebooks/
  01_vgast_net_main_pipeline.ipynb                 full VGAST-Net pipeline and the paper's main results
  02_baselines_ablation_complexity_robustness.ipynb baselines, ablation, complexity, synthetic-data diversity,
                                                   robustness, tempo analysis, statistical tests
  03_length_control_pitch_movement.ipynb           length-controlled evaluation (fixed 2 s segments) and
                                                   pitch-movement descriptors (transitions, shapes, hats, valleys)
data/
  file_manifest.csv        753 recordings: relative path, format, original sampling rate, channels,
                           duration, instrument and emotion label
  split_distribution.csv   clips per class in the locked hold-out set and the cross-validation pool
  *_counts.csv, duration_by_cell.csv   corpus statistics reported in Section 4.2
results/
  main_revision/           outputs of notebook 02 (CSV tables, PNG figures, predictions.zip)
  length_control_pitch/    outputs of notebook 03
```

## Data

The audio corpus is available at **[dataset link]**. It is organised as
`<Instrument>/<Emotion>/<file>` (for example `Flute/Calm/Morning Flute calm Music _1.mp3`), and
`data/file_manifest.csv` lists every file with its labels. The notebooks discover the files under `/kaggle/input`
automatically, so the folder only has to be attached as a Kaggle dataset.

## Reproducing the experiments

All experiments were run on Kaggle with two NVIDIA Tesla T4 GPUs.

1. Create a Kaggle notebook from the `.ipynb` file, set **Accelerator: GPU T4 x2** and **Internet: On**
   (the pretrained AST `MIT/ast-finetuned-audioset-10-10-0.4593` is downloaded from Hugging Face).
2. Attach the dataset (**Add Input > Datasets**).
3. Run with **Save Version > Save & Run All (Commit)** and download the results archive from the Output tab.

| Notebook | Approximate time (2 x T4) | Main outputs |
|---|---|---|
| 01 | about 4 to 4.5 h | VGAST-Net fold models, hold-out and cross-validation results, calibration, figures |
| 02 | about 3 to 3.5 h (about 2.5 h less if the output of notebook 01 is attached) | baseline and ablation tables, complexity, diversity, robustness, tempo |
| 03 | about 45 to 60 min | length-controlled results, pitch-movement descriptors and tests |

The locked hold-out set (20%, 151 clips) and the five stratified folds are generated from the file list with the fixed seed 42 in
every notebook, so all experiments use the same partitions. The hold-out set is never used for training, teacher fitting,
generation, calibration or threshold selection.

## Where the paper's results come from

| Paper | File |
|---|---|
| Table 4 (model size and inference cost) | `results/main_revision/complexity/` |
| Table 6 and Section 4.2 (corpus) | `data/` |
| Section 4.5 (synthetic-data diversity) | `results/main_revision/diversity/` |
| Tables 13 and 14 (baselines, ablation) | `results/main_revision/statistics/comparison_and_ablation_table.csv` |
| Table 15 and Figure 12 (robustness) | `results/main_revision/robustness/` |
| Table 16 (length control) | `results/length_control_pitch/length_control/`, `.../statistics/` |
| Table 19 (tempo) | `results/main_revision/tempo/` |
| Table 20, Figures 14 and 15 (pitch movement) | `results/length_control_pitch/pitch_contour/` |

Each `predictions.zip` contains one `.npz` file per model and fold. These files hold, for every model and fold, the validation indices, the out-of-fold and hold-out logits of both tasks
(`li`, `le`, `hli`, `hle`), the fitted temperatures (`Ti`, `Te`), the training time and the parameter count, from which the
McNemar, Wilcoxon and bootstrap analyses can be recomputed.

## Citation

If you use this code, please cite:

```
[Authors]. VGAST-Net: Clip-Level Audio Spectrogram Transformer Reasoning for Indian Classical Music Instrument
and Emotion Recognition with an Evaluation of Conditional VAE-GAN Augmentation. [Journal], [Year]. DOI: [DOI]
```

## License

The code is released under the MIT License (see `LICENSE`). The audio recordings are not part of this repository and
remain subject to the terms of their sources.
