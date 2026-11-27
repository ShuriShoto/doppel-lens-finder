"""
Train a GLASS v2 model.

    python -m src.glass.train --seed 1234 --out models/glass/glass_s1234.pt

Loss = weighted BCE (detection) + masked Gaussian NLLs (theta_E, q, snr),
isotropic Gaussian NLLs for the spin-2 vectors (ellipticity, shear) and
cross-entropy for the image configuration. Physical heads only see simulated
lenses -- the only stamps with known parameters; real lenses train the
detection head alone, weighted by their catalogue grade.

Model selection uses data the network never trains on and that resembles the
sky: the validation split's *real* lenses (catalogue lenses disjoint from all
evaluation sets) ranked against its real negatives, plus completeness at 1%
FPR over the whole validation split. v1 selected on simulated-validation AUC
alone, which rewards whatever separates simulations best.

The weights evaluated and saved are an exponential moving average (decay
0.998), which smooths the epoch-to-epoch noise the draft paper saw in
completeness at 1% FPR.
"""

import argparse
import copy
import json
import os
import platform
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src import config
from src.glass import model as M
from src.glass import preprocess
from src.glass.data import GROUP_SHARES, BankDataset, load_bank
from src.glass.metrics import detection_report, safe_auc, tpr_at_fpr
from src.glass.surveys import get_profile

MODEL_DIR = os.path.join(config.MODEL_DIR, "glass")
REPORT_DIR = os.path.join(config.REPORT_DIR, "glass")

LOSS_WEIGHTS = {"theta": 0.5, "q": 0.25, "ell": 0.25, "shear": 0.15, "snr": 0.25,
                "config": 0.2}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def gaussian_nll(mu, logvar, target, mask):
    nll = 0.5 * (torch.exp(-logvar) * (mu - target) ** 2 + logvar)
    return (nll * mask).sum() / mask.sum().clamp(min=1.0)


def vector_nll(pred, target, mask):
    """Isotropic 2-D Gaussian NLL for a spin-2 vector with one log-variance."""
    mu, logvar = pred[:, :2], pred[:, 2]
    sq = ((mu - target) ** 2).sum(1)
    nll = 0.5 * (torch.exp(-logvar) * sq + 2 * logvar)
    return (nll * mask).sum() / mask.sum().clamp(min=1.0)


def compute_loss(out, y, w, t, m, weights=LOSS_WEIGHTS):
    d = M.split_outputs(out)
    bce = F.binary_cross_entropy_with_logits(d["detect"][:, 0], y, reduction="none")
    loss_det = (bce * w).sum() / w.sum().clamp(min=1e-6)
    parts = {"det": loss_det}
    parts["theta"] = gaussian_nll(d["theta"][:, 0], d["theta"][:, 1], t[:, 0], m[:, 0])
    parts["q"] = gaussian_nll(d["q"][:, 0], d["q"][:, 1], t[:, 1], m[:, 1])
    parts["ell"] = vector_nll(d["ell"], t[:, 2:4], m[:, 2])
    parts["shear"] = vector_nll(d["shear"], t[:, 4:6], m[:, 3])
    parts["snr"] = gaussian_nll(d["snr"][:, 0], d["snr"][:, 1], t[:, 6], m[:, 4])
    cfg_t = t[:, 7].long()
    cm = (m[:, 5] > 0) & (cfg_t >= 0)
    parts["config"] = (F.cross_entropy(d["config"][cm], cfg_t[cm]) if cm.any()
                       else torch.zeros((), device=out.device))
    total = loss_det + sum(weights[k] * parts[k] for k in weights)
    return total, {k: float(v.detach()) for k, v in parts.items()}


class EMA:
    """
    Exponential moving average of the weights, with warm-up.

    Without warm-up the average starts at the random initialisation and, at
    decay 0.998, still holds 77% of it after the first epoch's 128 steps, so
    early validation scores the initialisation rather than the training (the
    first launch showed AUC 0.39 after one epoch for exactly this reason). The
    effective decay min(decay, (1 + t) / (10 + t)) follows the live weights
    closely at first and settles to ``decay``.
    """

    def __init__(self, model, decay=0.998):
        self.decay = decay
        self.steps = 0
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.steps += 1
        d = min(self.decay, (1 + self.steps) / (10 + self.steps))
        msd = model.state_dict()
        for k, v in self.model.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else:
                v.copy_(msd[k])


@torch.no_grad()
def score_dataset(model, ds, batch_size=256, device="cpu"):
    model.eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    logits, th, th_true, mask = [], [], [], []
    for x, y, w, t, m in loader:
        d = {k: v.cpu() for k, v in M.split_outputs(model(x.to(device))).items()}
        logits.append(d["detect"][:, 0].numpy())
        th.append(M.denorm(d["theta"][:, 0].numpy(), M.THETA_RANGE))
        th_true.append(M.denorm(t[:, 0].numpy(), M.THETA_RANGE))
        mask.append(m[:, 0].numpy())
    return (np.concatenate(logits), np.concatenate(th), np.concatenate(th_true),
            np.concatenate(mask) > 0)


def matched_val_weights(val):
    """Weights on validation plain galaxies matching the real validation lenses' deflectors."""
    if hasattr(val, "_matched_w"):
        return val._matched_w
    from src.glass.evaluate import matching_weights
    cols = ["core_mag", "core_col_rb", "core_col_rm", "central_sigma"]
    g = val.meta["group"].to_numpy()
    if not all(c in val.meta for c in cols) or (g == "real_lens").sum() < 30:
        val._matched_w = None
        return None
    import pandas as pd
    D = np.array(val.meta[cols].apply(pd.to_numeric, errors="coerce"), dtype=float)
    D[:, 3] = np.log10(np.clip(D[:, 3], 1.0, None))
    D = np.nan_to_num(D, nan=0.0)
    w, ess = matching_weights(D[g == "real_lens"], D[g == "plain"])
    val._matched_w = w
    print(f"validation deflector matching: effective n {ess:.0f} of {(g == 'plain').sum()}",
          flush=True)
    return w


def validation_metrics(model, val, sim_only=False, select="auto", device="cpu"):
    """``select``: "auto" keeps the historical rule (simulated-only selection when
    ``sim_only``, real-lens-assisted otherwise); "sim" or "real" forces one."""
    logit, th, th_true, has_th = score_dataset(model, val, device=device)
    y = val.labels
    g = val.meta["group"].to_numpy()
    real_neg = np.isin(g, ["plain", "real_contaminant", "real_artefact"])
    all_neg = y == 0
    out = {"auc_all": safe_auc(y, logit),
           "tpr@0.01_all": tpr_at_fpr(y, logit, 0.01)[0],
           "tpr@0.1_all": tpr_at_fpr(y, logit, 0.1)[0]}
    real = g == "real_lens"
    if real.any():
        sel = real | real_neg
        out["auc_real"] = safe_auc(y[sel], logit[sel])
        # v2.1: select on lens-finding, not on host-galaxy population. The real
        # validation lenses sit on different galaxies from the plain ones, so
        # the unmatched AUC partly rewards recognising a lens-host galaxy.
        w = matched_val_weights(val)
        if w is not None:
            plain = g == "plain"
            yy = np.r_[np.ones(real.sum()), np.zeros(plain.sum())]
            ss = np.r_[logit[real], logit[plain]]
            ww = np.r_[np.ones(real.sum()), w * plain.sum() / w.sum()]
            from sklearn.metrics import roc_auc_score
            out["auc_real_matched"] = float(roc_auc_score(yy, ss, sample_weight=ww))
        sel2 = real | all_neg
        out["auc_real_vs_all_neg"] = safe_auc(y[sel2], logit[sel2])
        out["tpr@0.01_real"] = tpr_at_fpr(y[sel2], logit[sel2], 0.01)[0]
    sim = g == "sim"
    out["auc_sim_vs_all_neg"] = safe_auc(y[sim | all_neg], logit[sim | all_neg])
    out["tpr@0.01_sim"] = tpr_at_fpr(y[sim | all_neg], logit[sim | all_neg], 0.01)[0]
    if has_th.any():
        r = th[has_th] - th_true[has_th]
        out["theta_rmse"] = float(np.sqrt(np.mean(r ** 2)))
        out["theta_bias"] = float(np.mean(r))
    # Monitoring only (not used for selection): the hardest look-alike classes,
    # as the fraction scoring above the plain-galaxy 1% threshold.
    plain = g == "plain"
    if plain.any():
        from src.glass.metrics import threshold_at_fpr
        t1 = threshold_at_fpr(logit[plain], 0.01)
        kind = val.meta["kind"].astype(str).to_numpy()
        for c in ("pointsource", "companion"):
            if (kind == c).any():
                out[f"fp_{c}@plain1%"] = float((logit[kind == c] > t1).mean())
    # Both rules are always logged, so any stopping rule can be applied afterwards.
    sel_sim = float(np.nanmean([out["auc_sim_vs_all_neg"], out["tpr@0.01_sim"]]))
    sel_real = float(np.nanmean([out.get("auc_real_matched", out.get("auc_real", out["auc_all"])),
                                 out["tpr@0.01_all"],
                                 out.get("tpr@0.01_real", out["tpr@0.01_all"])]))
    out["selection_sim"], out["selection_real"] = sel_sim, sel_real
    use_sim = select == "sim" or (select == "auto" and sim_only)
    # Simulation-only selection looks at no real lens: the real-lens metrics
    # above are then logged for monitoring only.
    out["selection"] = sel_sim if use_sim else sel_real
    return out


def state_path_for(out_path):
    """The resumable training state lives beside the checkpoint: glass_s1234.state.pt."""
    return os.path.splitext(out_path)[0] + ".state.pt"


def _atomic_save(obj, path, attempts=5):
    """Write to a temporary file, then rename, so an interruption never leaves half a file.
    The rename is retried because a sync client (OneDrive) can hold the target briefly."""
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    for i in range(attempts):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(2.0)


# Settings that must agree between an interrupted run and its resumption.
RESUME_KEYS = ("seed", "epochs", "epoch_size", "batch_size", "lr", "weight_decay", "warmup",
               "patience", "survey", "sim_only", "model_cfg", "val_cap", "shares",
               "kind_weights")
# Added 25 Nov 2026 for the controlled experiments; checked only when the saved state has them.
RESUME_KEYS_NEW = ("no_real", "no_match", "select")


def train(seed=1234, epochs=40, epoch_size=8192, batch_size=64, lr=1e-3, weight_decay=5e-4,
          warmup=2, patience=12, out_path=None, survey="legacy_dr9", threads=None,
          model_cfg=None, val_cap=7000, shares=None, sim_only=False, resume=False,
          stop_after=None, kind_weights=None, no_real=None, no_match=None, select="auto",
          device="cpu", save_every_epoch=False, bank_dir=None):
    """
    ``sim_only``: train without any real lens -- the real catalogue lenses are
    removed from the training set and the sampler, deflector matching (which
    is defined by the real lenses' host galaxies) is switched off, and the
    checkpoint is selected on simulated validation lenses only. This is the
    model that answers "can corrected simulations alone find real lenses?".

    ``resume``: after every epoch the full training state (live and averaged
    weights, optimiser, schedule, early-stopping counters, history and every
    random-number stream) is written to ``<out>.state.pt``. With ``resume``
    the run continues from it and reproduces the uninterrupted run exactly;
    without a state file it starts from epoch 1. ``stop_after`` ends this
    invocation after that many epochs (the run can be resumed later).

    ``kind_weights``: {kind: multiplier} for sampling within a group (see
    ``BankDataset.group_sampler``), e.g. {"pointsource": 3}.

    The three things ``sim_only`` switches together can be set one at a time
    (controlled experiments, docs/paper_rev5/PROTOCOL_controlled.md):
    ``no_real`` removes the real lenses from training, ``no_match`` turns off
    deflector re-weighting, ``select`` ("sim", "real" or "auto") picks the
    checkpoint rule. Unset, they follow ``sim_only`` exactly as before.
    ``save_every_epoch`` keeps the averaged weights of every epoch, so that
    stopping rules can be compared afterwards. ``device`` "cuda" trains on a GPU.
    """
    kind_weights = dict(kind_weights) if kind_weights else None
    no_real = bool(sim_only) if no_real is None else bool(no_real)
    no_match = bool(sim_only) if no_match is None else bool(no_match)
    run_settings = {"seed": seed, "epochs": epochs, "epoch_size": epoch_size,
                    "batch_size": batch_size, "lr": lr, "weight_decay": weight_decay,
                    "warmup": warmup, "patience": patience, "survey": survey,
                    "sim_only": bool(sim_only), "model_cfg": dict(model_cfg or {}),
                    "val_cap": val_cap, "shares": dict(shares) if shares else None,
                    "kind_weights": kind_weights, "no_real": no_real, "no_match": no_match,
                    "select": select}
    set_seed(seed)
    if threads:
        torch.set_num_threads(threads)
    profile = get_profile(survey)
    out_path = out_path or os.path.join(MODEL_DIR, f"glass_s{seed}.pt")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)
    tag = os.path.splitext(os.path.basename(out_path))[0]

    bank = load_bank(bank_dir) if bank_dir else load_bank()
    from src.glass.data import GROUP_SHARES as _GS
    groups = [k for k in _GS if k != "real_lens"] if no_real else None
    tr = BankDataset("train", bank=bank, input_size=profile.input_size, seed=seed, groups=groups)
    if no_real:
        shares = {k: v for k, v in (shares or _GS).items() if k != "real_lens"}
        if not no_match:
            # Re-weighting without real lenses in the sampler: the weights are still
            # defined by the real training lenses' deflectors (their photometry, not
            # their images), so fit them on the full training split and carry them over.
            full = BankDataset("train", bank=bank, input_size=profile.input_size, seed=seed)
            w_full, info = full.deflector_matching_weights()
            by_row = dict(zip(full.rows.tolist(), w_full.tolist()))
            tr._match_w = np.array([by_row[r] for r in tr.rows.tolist()])
            tr.match_info = {**info, "reference": "real training lenses (photometry only; "
                                                  "not sampled)"}
            del full
    if sim_only:
        print("SIMULATION-ONLY: no real lenses in training, matching or selection", flush=True)
    print(f"real lenses in training: {not no_real} | deflector matching: {not no_match} | "
          f"selection: {select}{' (sim)' if select == 'auto' and sim_only else ''} | device: {device}",
          flush=True)
    va = BankDataset("val", train_mode=False, bank=bank, input_size=profile.input_size)
    if len(va) > val_cap:
        # Fixed, stratified subset: every group kept, larger groups thinned.
        rng = np.random.default_rng(0)
        keep = []
        for _, idx in va.meta.groupby("group").groups.items():
            idx = np.asarray(idx)
            n = min(len(idx), max(400, int(val_cap * len(idx) / len(va))))
            keep.append(rng.choice(idx, n, replace=False))
        keep = np.sort(np.concatenate(keep))
        va.meta = va.meta.iloc[keep].reset_index(drop=True)
        va.rows, va.labels, va.weights = va.rows[keep], va.labels[keep], va.weights[keep]
        va.targets, va.masks = va.targets[keep], va.masks[keep]
    print(f"train {len(tr)} stamps {tr.describe()}", flush=True)
    print(f"val   {len(va)} stamps {va.describe()}", flush=True)

    model = M.build_model({**(model_cfg or {}), "in_channels": profile.n_channels}).to(device)
    ema = EMA(model)
    print(f"GLASSNet {M.count_parameters(model):,} parameters, seed {seed}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = epoch_size // batch_size
    total = epochs * steps_per_epoch

    def lr_at(step):
        if step < warmup * steps_per_epoch:
            return (step + 1) / (warmup * steps_per_epoch)
        p = (step - warmup * steps_per_epoch) / max(total - warmup * steps_per_epoch, 1)
        return 0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    history, best, since = [], {"selection": -np.inf}, 0
    step = 0
    start_epoch = 1
    state_path = state_path_for(out_path)
    if resume and os.path.exists(state_path):
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        keys = RESUME_KEYS + tuple(k for k in RESUME_KEYS_NEW if k in st["settings"])
        diff = {k: (st["settings"].get(k), run_settings[k]) for k in keys
                if st["settings"].get(k) != run_settings[k]}
        if diff:
            raise SystemExit(f"cannot resume {state_path}: settings differ (saved, now): {diff}")
        if st.get("finished"):
            print(f"{state_path}: run already finished at epoch {st['epoch']}", flush=True)
            return st["best"]
        model.load_state_dict(st["model"])
        ema.model.load_state_dict(st["ema"])
        ema.steps = st["ema_steps"]
        opt.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["scheduler"])
        history, best, since, step = st["history"], st["best"], st["since"], st["step"]
        random.setstate(st["rng"]["python"])
        np.random.set_state(st["rng"]["numpy"])
        torch.set_rng_state(st["rng"]["torch"])
        tr._rng.bit_generator.state = st["rng"]["augment"]
        start_epoch = st["epoch"] + 1
        print(f"resumed from {state_path} after epoch {st['epoch']} "
              f"(best so far: epoch {best.get('epoch')})", flush=True)
    elif resume:
        print(f"no saved state at {state_path}; starting from epoch 1", flush=True)
    run_here = 0
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        t0 = time.time()
        loader = DataLoader(tr, batch_size=batch_size, sampler=tr.group_sampler(
            epoch_size, shares or GROUP_SHARES, seed=seed * 1000 + epoch, match=not no_match,
            kind_weights=kind_weights),
            num_workers=0, drop_last=True)
        if epoch == start_epoch:
            print(f"deflector matching: {getattr(tr, 'match_info', {})}", flush=True)
        run = {}
        for x, y, w, t, m in loader:
            if device != "cpu":
                x, y, w, t, m = (a.to(device, non_blocking=True) for a in (x, y, w, t, m))
            out = model(x)
            loss, parts = compute_loss(out, y, w, t, m)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            ema.update(model)
            step += 1
            for k, v in {"loss": loss.item(), **parts}.items():
                run[k] = run.get(k, 0.0) + v
        n_b = max(steps_per_epoch, 1)
        rec = {"epoch": epoch, "lr": opt.param_groups[0]["lr"],
               **{f"train_{k}": v / n_b for k, v in run.items()},
               "train_seconds": round(time.time() - t0, 1)}
        t1 = time.time()
        rec.update(validation_metrics(ema.model, va, sim_only, select=select, device=device))
        rec["val_seconds"] = round(time.time() - t1, 1)
        history.append(rec)
        improved = rec["selection"] > best["selection"]
        train_cfg = {
            "epochs": epochs, "epoch_size": epoch_size, "batch_size": batch_size,
            "lr": lr, "weight_decay": weight_decay, "warmup": warmup,
            "loss_weights": LOSS_WEIGHTS, "group_shares": shares or GROUP_SHARES,
            "deflector_matching": getattr(tr, "match_info", {}),
            "sim_only": bool(sim_only), "kind_weights": kind_weights,
            "no_real": no_real, "no_match": no_match, "select": select, "device": device,
            "bank": bank_dir or "data/glass/bank"}
        if improved:
            best, since = dict(rec), 0
            save_checkpoint(ema.model, out_path, profile, rec, seed, train_cfg)
        if save_every_epoch:
            snap_dir = os.path.splitext(out_path)[0] + "_epochs"
            os.makedirs(snap_dir, exist_ok=True)
            save_checkpoint(ema.model, os.path.join(snap_dir, f"ep{epoch:03d}.pt"), profile, rec,
                            seed, train_cfg)
        else:
            since += 1
        print(f"ep {epoch:3d} loss {rec['train_loss']:7.3f} det {rec['train_det']:.3f} | "
              f"AUC all {rec['auc_all']:.4f} real {rec.get('auc_real', float('nan')):.4f} "
              f"matched {rec.get('auc_real_matched', float('nan')):.4f} | "
              f"TPR@1% all {rec['tpr@0.01_all']:.3f} real {rec.get('tpr@0.01_real', float('nan')):.3f} | "
              f"thetaRMSE {rec.get('theta_rmse', float('nan')):.3f} | sel {rec['selection']:.4f}"
              f"{' *' if improved else ''} | {rec['train_seconds']:.0f}+{rec['val_seconds']:.0f}s",
              flush=True)
        with open(os.path.join(REPORT_DIR, f"history_{tag}.json"), "w") as f:
            json.dump(history, f, indent=1)
        finished = since >= patience or epoch == epochs
        _atomic_save({
            "settings": run_settings, "epoch": epoch, "step": step, "finished": finished,
            "model": model.state_dict(), "ema": ema.model.state_dict(), "ema_steps": ema.steps,
            "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
            "history": history, "best": best, "since": since,
            "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                    "torch": torch.get_rng_state(), "augment": tr._rng.bit_generator.state},
        }, state_path)
        if since >= patience:
            print(f"no improvement for {patience} epochs; stopping", flush=True)
            break
        run_here += 1
        if stop_after and run_here >= stop_after and epoch < epochs:
            print(f"stopping after {run_here} epochs as asked; resume with --resume", flush=True)
            return best
    print(f"best epoch {best.get('epoch')}: {json.dumps({k: round(v, 4) for k, v in best.items() if isinstance(v, float)})}")
    return best


def save_checkpoint(model, path, profile, val_metrics, seed, train_cfg):
    import sys
    torch.save({
        "format": "glass-v2",
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "model_config": model.config,
        "survey": profile.to_dict(),
        "preprocess": {"softening": preprocess.SOFTENING, "max_sigma": preprocess.MAX_SIGMA,
                       "clip": list(preprocess.CLIP), "input_size": profile.input_size,
                       "stamp_size": profile.stamp_size, "sigma_floor": None},
        "ranges": {"theta": M.THETA_RANGE, "q": M.Q_RANGE, "snr": M.SNR_RANGE,
                   "ell_scale": M.ELL_SCALE, "shear_scale": M.SHEAR_SCALE,
                   "config_names": M.CONFIG_NAMES},
        "val_metrics": val_metrics,
        "epoch": val_metrics.get("epoch"),
        "seed": seed,
        "train_config": train_cfg,
        "environment": {"python": sys.version.split()[0], "torch": torch.__version__,
                        "platform": platform.platform(), "machine": platform.processor()},
    }, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--epoch-size", type=int, default=8192)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--survey", default="legacy_dr9")
    ap.add_argument("--out", default=None)
    ap.add_argument("--widths", type=int, nargs=4, default=None)
    ap.add_argument("--blocks", type=int, nargs=4, default=None)
    ap.add_argument("--sim-only", action="store_true",
                    help="train, match and select without any real lens")
    ap.add_argument("--resume", action="store_true",
                    help="continue from <out>.state.pt if it exists (saved after every epoch)")
    ap.add_argument("--stop-after", type=int, default=None,
                    help="end this invocation after N epochs; continue later with --resume")
    ap.add_argument("--kind-weight", action="append", default=[], metavar="KIND=W",
                    help="sample KIND W times as often within its group (repeatable), "
                         "e.g. --kind-weight pointsource=3")
    ap.add_argument("--no-real-lenses", action="store_true", default=None,
                    help="leave real lenses out of training (default: as --sim-only)")
    ap.add_argument("--real-lenses", dest="no_real_lenses", action="store_false",
                    help="keep real lenses in training even with --sim-only")
    ap.add_argument("--no-match", action="store_true", default=None,
                    help="turn off deflector re-weighting (default: as --sim-only)")
    ap.add_argument("--match", dest="no_match", action="store_false",
                    help="keep deflector re-weighting even with --sim-only")
    ap.add_argument("--select", choices=["auto", "sim", "real"], default="auto",
                    help="checkpoint rule; auto = sim with --sim-only, real otherwise")
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    ap.add_argument("--bank", default=None, help="stamp bank directory (default data/glass/bank)")
    ap.add_argument("--save-every-epoch", action="store_true",
                    help="also keep each epoch's averaged weights in <out>_epochs/")
    args = ap.parse_args()
    kw = {}
    for item in args.kind_weight:
        k, _, v = item.partition("=")
        kw[k.strip()] = float(v)
    cfg = {}
    if args.widths:
        cfg["widths"] = tuple(args.widths)
    if args.blocks:
        cfg["blocks"] = tuple(args.blocks)
    train(seed=args.seed, epochs=args.epochs, epoch_size=args.epoch_size,
          batch_size=args.batch_size, lr=args.lr, patience=args.patience,
          out_path=args.out, survey=args.survey, threads=args.threads, model_cfg=cfg,
          sim_only=args.sim_only, resume=args.resume, stop_after=args.stop_after,
          kind_weights=kw or None, no_real=args.no_real_lenses, no_match=args.no_match,
          select=args.select, device=args.device, save_every_epoch=args.save_every_epoch,
          bank_dir=args.bank)


if __name__ == "__main__":
    main()
