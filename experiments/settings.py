"""Shared settings matching the manuscript experiments."""

MODEL_ALIASES = {
    "full": "NF-MVLVM",
    "nf_only": "NG-MVLVM+NF",
    "svp_only": "NG-MVLVM+SVP",
    "ng_mvlvm": "NG-MVLVM",
}

SYNTHETIC_DEFAULTS = {
    "latent_dim": 2,
    "num_sample_pt": 100,
    "num_batch": 1,
    "num_m": 10,
    "iterations": 20000,
    "log_every": 500,
    "noise_err": 100.0,
    "seed": 8,
    "lr": 3e-3,
    "poe_lr": 1e-3,
}

REAL_DEFAULTS = {
    "latent_dim": 5,
    "num_sample_pt": 100,
    "num_batch": 1,
    "num_m": 10,
    "iterations": 3000,
    "variant_iterations": 1000,
    "log_every": 500,
    "noise_err": 0.05,
    "seed": 8,
    "lr": 1e-3,
    "full_lr": 1e-4,
}


def build_setting_dict(Y, latent_dim, num_sample_pt, num_m, iterations, noise_err, lr, nf_sampling):
    n_views = len(Y)
    num_m_list = [num_m] * n_views
    if nf_sampling:
        num_total_pt = [num_sample_pt] * n_views
    else:
        num_total_pt = [num_m * num_sample_pt] * n_views
    return {
        "num_m": num_m_list,
        "num_sample_pt": num_sample_pt,
        "num_total_pt": num_total_pt,
        "num_batch": 1,
        "lr_hyp": lr,
        "iter": iterations,
        "kl_option": True,
        "noise_err": noise_err,
        "latent_dim": latent_dim,
        "N": Y[0].shape[0],
    }
