"""Shared training/evaluation helpers for representative experiments."""

import importlib
import os
import random

import numpy as np

from experiments.settings import MODEL_ALIASES, build_setting_dict


MODEL_SPECS = {
    "full": {
        "module": "models.MVgp_nsrff_NFVI_poe",
        "class": "VINF_MVLVM_poe",
        "nf_sampling": True,
        "poe_latent": True,
    },
    "nf_only": {
        "module": "models.MVgp_nsrff_NFVI",
        "class": "VINF_MVLVM",
        "nf_sampling": True,
        "poe_latent": False,
    },
    "svp_only": {
        "module": "models.MVgp_nsrff_poe",
        "class": "MVLVM_poe",
        "nf_sampling": False,
        "poe_latent": True,
    },
    "ng_mvlvm": {
        "module": "models.MVgp_nsrff2",
        "class": "MV_NGLVM",
        "nf_sampling": False,
        "poe_latent": False,
    },
}


def ensure_output_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def reset_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def make_model(model_key, Y, args, iterations, lr):
    spec = MODEL_SPECS[model_key]
    settings = build_setting_dict(
        Y,
        latent_dim=args.latent_dim,
        num_sample_pt=args.num_sample_pt,
        num_m=args.num_m,
        iterations=iterations,
        noise_err=args.noise_err,
        lr=lr,
        nf_sampling=spec["nf_sampling"],
    )
    module = importlib.import_module(spec["module"])
    model_cls = getattr(module, spec["class"])
    model = model_cls(
        settings["num_batch"],
        settings["num_sample_pt"],
        settings,
        Y,
        device=args.device,
        ifPCA=True,
    ).to(args.device)
    return model, settings


def latent_from_model(model, model_key):
    if MODEL_SPECS[model_key]["poe_latent"]:
        model.Get_latent_varible()
    return model.mu_x.detach().cpu().numpy()


def evaluate_latent(latent, labels=None, true_x=None, seed=8):
    result = {}
    if true_x is not None:
        from utils.metrics import r_squared

        result["R2"] = float(r_squared(latent, true_x))
    if labels is not None:
        from sklearn.model_selection import KFold, cross_val_score
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC
        from utils.metrics import knn_classify

        rng = np.random.RandomState(seed)
        result["KNN_acc"] = float(knn_classify(latent, labels, rng, n_splits=5))
        kf = KFold(n_splits=5, shuffle=True, random_state=seed)
        svm = Pipeline([
            ("scale", StandardScaler()),
            ("svm", SVC(kernel="linear", max_iter=20000)),
        ])
        result["SVM_acc"] = float(cross_val_score(svm, latent, labels, cv=kf, n_jobs=1).mean())
    return result


def train_model(model, model_key, Y, settings, args, labels=None, true_x=None):
    import pandas as pd
    import torch
    from tqdm import tqdm

    optimizer = torch.optim.Adam(model.parameters(), lr=settings["lr_hyp"])
    Y_t = [torch.tensor(y, dtype=torch.float64, device=args.device) for y in Y]
    rows = []
    for step in tqdm(range(settings["iter"] + 1), desc=MODEL_ALIASES[model_key]):
        model.train()
        optimizer.zero_grad()
        loss = model.compute_loss(batch_y=Y_t, kl_option=settings["kl_option"])
        loss.backward()
        optimizer.step()
        if step % args.log_every == 0 or step == settings["iter"]:
            latent = latent_from_model(model, model_key)
            metrics = evaluate_latent(latent, labels=labels, true_x=true_x, seed=args.seed)
            row = {
                "model": MODEL_ALIASES[model_key],
                "iter": step,
                "loss": float(loss.detach().cpu()),
            }
            row.update(metrics)
            rows.append(row)
    return pd.DataFrame(rows), latent_from_model(model, model_key)

