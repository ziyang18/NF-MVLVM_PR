"""Representative Section 4.1 synthetic S-curve experiment.

This script runs the paper's own model family only:
NF-MVLVM, NG-MVLVM+NF, NG-MVLVM+SVP, and NG-MVLVM.
"""

import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.settings import MODEL_ALIASES, SYNTHETIC_DEFAULTS


def parse_args():
    p = argparse.ArgumentParser(description="Section 4.1 synthetic S-curve experiment")
    p.add_argument("--models", nargs="+", default=["full", "nf_only", "svp_only", "ng_mvlvm"], choices=MODEL_ALIASES)
    p.add_argument("--q_values", nargs="+", type=int, default=[10], help="Mixture-component settings to evaluate")
    p.add_argument("--iterations", type=int, default=SYNTHETIC_DEFAULTS["iterations"])
    p.add_argument("--log_every", type=int, default=SYNTHETIC_DEFAULTS["log_every"])
    p.add_argument("--latent_dim", type=int, default=SYNTHETIC_DEFAULTS["latent_dim"])
    p.add_argument("--num_sample_pt", type=int, default=SYNTHETIC_DEFAULTS["num_sample_pt"])
    p.add_argument("--noise_err", type=float, default=SYNTHETIC_DEFAULTS["noise_err"])
    p.add_argument("--lr", type=float, default=SYNTHETIC_DEFAULTS["lr"])
    p.add_argument("--poe_lr", type=float, default=SYNTHETIC_DEFAULTS["poe_lr"])
    p.add_argument("--seed", type=int, default=SYNTHETIC_DEFAULTS["seed"])
    p.add_argument("--out_dir", default="outputs/section_4_1_synthetic")
    p.add_argument("--device", default="cpu")
    return p.parse_args()


def main():
    args = parse_args()
    from experiments.common import ensure_output_dir, make_model, reset_seed, train_model

    reset_seed(args.seed)

    from data.synthetic import make_two_view_s_curve

    ds = make_two_view_s_curve(seed=args.seed)
    out_dir = ensure_output_dir(args.out_dir)
    for q in args.q_values:
        args.num_m = q
        for model_key in args.models:
            lr = args.poe_lr if model_key in {"full", "svp_only"} else args.lr
            model, settings = make_model(model_key, ds.Y, args, iterations=args.iterations, lr=lr)
            log_df, latent = train_model(model, model_key, ds.Y, settings, args, true_x=ds.X)
            stem = f"q{q}_{model_key}"
            log_df.to_csv(os.path.join(out_dir, f"{stem}_log.csv"), index=False)
            import numpy as np

            np.savez(os.path.join(out_dir, f"{stem}_latent.npz"), latent=latent, true_x=ds.X)


if __name__ == "__main__":
    main()
