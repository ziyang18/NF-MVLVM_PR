# NF-MVLVM Code Package

This is the cleaned upload package for **Unified Latent Representations for Multi-View Data**.

The package keeps only the authors' NF-MVLVM model family and representative experiment entry points aligned with the manuscript:

- `experiments/run_4_1_synthetic.py`: Section 4.1 S-curve synthetic data, including NF-MVLVM and ablations.
- `experiments/run_4_2_real_multiview.py`: Section 4.2 CORA, MOVIES, and MULTILINGUAL representation evaluation.
- `models/`: NF-MVLVM full model, NF-only ablation, SVP-only ablation, and NG-MVLVM base model.
- `data/`: synthetic S-curve generator and real multi-view `.npz` loaders.
- `utils/`: KNN, SVM-supporting metrics, and latent alignment metrics.

Baselines and historical experiment scripts are intentionally not included in this upload package.

## Install

```bash
pip install -r requirements.txt
```

## Section 4.1 Representative Run

```bash
python experiments/run_4_1_synthetic.py --models full nf_only svp_only ng_mvlvm --q_values 10
```

For the efficiency curve in Figure 1(b), use:

```bash
python experiments/run_4_1_synthetic.py --models full nf_only svp_only ng_mvlvm --q_values 2 4 6 8 10
```

Defaults follow the appendix: `N=500`, latent dimension `D=2`, `L/2=100`, `Q=10`, Adam, `20000` iterations, and evaluation every `500` iterations.

## Section 4.2 Representative Run

Prepare `.npz` data files in one directory:

- `cora.npz`: `content`, `cites`, `labels`
- `movie_data.npz`: `keywords`, `actors`, `labels`
- `Multilingual.npz`: `EN`, `FR`, `GR`, `IT`, `SP`, `labels`

Then run:

```bash
export NEW_MV_DATA=/path/to/npz_dir
python experiments/run_4_2_real_multiview.py --dataset cora --models full
python experiments/run_4_2_real_multiview.py --dataset movies --models full
python experiments/run_4_2_real_multiview.py --dataset multilingual --models full
```

Defaults follow the appendix: latent dimension `D=5`, `L/2=100`, `Q=10`, objective-noise scale `0.05`, full-model learning rate `1e-4`, and five-fold KNN/SVM evaluation.

## Notes

- Outputs are written under `outputs/` by default and are ignored by `.gitignore`.
- The package does not include local datasets, trained checkpoints, generated figures, or result files.
- The scripts are intended as representative reproduction code for the paper logic, not as a dump of every exploratory script used during development.

