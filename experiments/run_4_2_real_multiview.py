"""Representative Section 4.2 real multi-view classification experiment.

The loader covers CORA, MOVIES, and MULTILINGUAL. By default the script runs
the full NF-MVLVM model; ablation variants can be enabled with --models.
"""

import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.settings import MODEL_ALIASES, REAL_DEFAULTS


def parse_args():
    p = argparse.ArgumentParser(description="Section 4.2 real multi-view experiment")
    p.add_argument("--dataset", choices=["cora", "movies", "multilingual"], default="cora")
    p.add_argument("--data_dir", default=None, help="Directory containing cora.npz, movie_data.npz, or Multilingual.npz")
    p.add_argument("--models", nargs="+", default=["full"], choices=MODEL_ALIASES)
    p.add_argument("--iterations", type=int, default=REAL_DEFAULTS["iterations"])
    p.add_argument("--variant_iterations", type=int, default=REAL_DEFAULTS["variant_iterations"])
    p.add_argument("--log_every", type=int, default=REAL_DEFAULTS["log_every"])
    p.add_argument("--latent_dim", type=int, default=REAL_DEFAULTS["latent_dim"])
    p.add_argument("--num_sample_pt", type=int, default=REAL_DEFAULTS["num_sample_pt"])
    p.add_argument("--num_m", type=int, default=REAL_DEFAULTS["num_m"])
    p.add_argument("--noise_err", type=float, default=REAL_DEFAULTS["noise_err"])
    p.add_argument("--lr", type=float, default=REAL_DEFAULTS["lr"])
    p.add_argument("--full_lr", type=float, default=REAL_DEFAULTS["full_lr"])
    p.add_argument("--seed", type=int, default=REAL_DEFAULTS["seed"])
    p.add_argument("--out_dir", default="outputs/section_4_2_real_multiview")
    p.add_argument("--device", default="cpu")
    return p.parse_args()


def main():
    args = parse_args()
    from experiments.common import ensure_output_dir, make_model, reset_seed, train_model

    reset_seed(args.seed)

    from data.real_multiview import load_dataset

    Y, labels = load_dataset(args.dataset, data_dir=args.data_dir)
    out_dir = ensure_output_dir(args.out_dir)
    for model_key in args.models:
        lr = args.full_lr if model_key == "full" else args.lr
        iterations = args.iterations if model_key == "full" else args.variant_iterations
        model, settings = make_model(model_key, Y, args, iterations=iterations, lr=lr)
        log_df, latent = train_model(model, model_key, Y, settings, args, labels=labels)
        stem = f"{args.dataset}_{model_key}"
        log_df.to_csv(os.path.join(out_dir, f"{stem}_log.csv"), index=False)
        import numpy as np

        np.savez(os.path.join(out_dir, f"{stem}_latent.npz"), latent=latent, labels=labels)


if __name__ == "__main__":
    main()
