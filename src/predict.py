"""
The single entry point for getting results out of a trained model.

Everything else in the project is machinery for building and validating the
network. This is the part you actually use.

    from src.predict import LensPredictor

    p = LensPredictor()
    r = p.from_coords(146.73608, 10.11375)
    print(r)
    # P(lens)=0.94  theta_E=1.42 +/- 0.19"  M_E=(2.8 +/- 0.7)e11 Msun

Or from the command line::

    python -m src.predict --ra 146.73608 --dec 10.11375
    python -m src.predict stamp.npy
    python -m src.predict --catalog targets.csv --out results.csv

Every number comes with an uncertainty. Predictions use test-time augmentation
over the eight dihedral views by default: lensing has no preferred orientation,
so all eight carry identical information, and averaging removes the
inconsistency between them at no cost in accuracy. The spread across views is
folded into the reported error bar alongside the network's own per-object
estimate.
"""

import argparse
import os
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
import torch

from src import config
from src.analysis.cosmology import einstein_mass
from src.dataset.stamps import load_stamp
from src.dataset.transforms import prepare_eval
from src.model.lens_cnn import LensCNN, predict_tta


@dataclass
class LensResult:
    """One prediction, with uncertainties."""

    probability: float          # P(this is a lens)
    theta_e: float              # Einstein radius, arcsec
    theta_e_err: float          # 1-sigma uncertainty, arcsec
    mass: float = float("nan")          # M_E within theta_E, solar masses
    mass_err: float = float("nan")      # 1-sigma, solar masses
    z_lens: float = float("nan")
    z_source: float = float("nan")
    name: str = ""

    def __str__(self):
        text = (f"P(lens)={self.probability:.3f}  "
                f"theta_E={self.theta_e:.2f} +/- {self.theta_e_err:.2f}\"")
        if np.isfinite(self.mass):
            text += (f"  M_E=({self.mass / 1e11:.2f} +/- "
                     f"{self.mass_err / 1e11:.2f})e11 Msun")
        return (f"{self.name}: {text}" if self.name else text)

    def to_dict(self):
        return asdict(self)


class LensPredictor:
    """
    A trained model, ready to use.

    Parameters
    ----------
    checkpoint : path to a .pt file; defaults to the configured location.
    device     : "cpu" or "cuda".
    tta        : average over the eight dihedral views. Costs 8x inference
                 (still milliseconds per stamp) and both improves the estimate
                 and sharpens the error bar. Turn off only for bulk scans where
                 throughput matters more than precision.
    """

    def __init__(self, checkpoint=config.CHECKPOINT_PATH, device="cpu", tta=True,
                 detection_checkpoint=config.DETECTION_CHECKPOINT_PATH):
        if not os.path.exists(checkpoint):
            raise FileNotFoundError(
                f"no model at {checkpoint} -- train one with "
                f"`python -m src.training.train`")

        ckpt = torch.load(checkpoint, map_location=device, weights_only=False)

        geom = ckpt.get("geometry", {})
        if geom.get("image_size") not in (None, config.IMAGE_SIZE):
            raise RuntimeError(
                f"checkpoint was trained at image_size={geom['image_size']} "
                f"but config says {config.IMAGE_SIZE}; preprocessing would "
                f"not match, so the predictions would be silently wrong")

        self.device = torch.device(device)
        self.tta = tta
        self.model = LensCNN().to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

        self.epoch = ckpt.get("epoch")
        self.val_metrics = ckpt.get("val_metrics", {})

        # Optional second model for the lens/not-lens probability. The two
        # tasks pull the shared trunk in different directions -- the regression
        # model is selected on Einstein-radius error with the classification
        # loss heavily out-weighted, so its probabilities are poorly ranked.
        # When a detection checkpoint exists, take theta_E from the regression
        # model and P(lens) from the detection one.
        self.detector = None
        self.detector_metrics = {}
        if detection_checkpoint and os.path.exists(detection_checkpoint):
            dckpt = torch.load(detection_checkpoint, map_location=device,
                               weights_only=False)
            self.detector = LensCNN().to(self.device)
            self.detector.load_state_dict(dckpt["state_dict"])
            self.detector.eval()
            self.detector_metrics = dckpt.get("val_metrics", {})
            self.detector_epoch = dckpt.get("epoch")

    # -- core ---------------------------------------------------------------

    @torch.no_grad()
    def _run(self, stamps):
        """Score a list of (H, W, 3) stamps."""
        batch = torch.stack([prepare_eval(s) for s in stamps]).to(self.device)

        if self.tta:
            prob, theta, sigma = predict_tta(self.model, batch)
        else:
            logits, mu, logvar = self.model.forward_all(batch)
            prob = torch.sigmoid(logits.squeeze(-1))
            from src.model.lens_cnn import denormalise_scale, denormalise_theta
            theta = denormalise_theta(mu.squeeze(-1))
            sigma = denormalise_scale(torch.exp(0.5 * logvar.squeeze(-1)))

        # Einstein radius stays with the regression model; the probability comes
        # from the detection model when one is available.
        if self.detector is not None:
            if self.tta:
                prob, _, _ = predict_tta(self.detector, batch)
            else:
                prob = torch.sigmoid(self.detector(batch).squeeze(-1))

        return (prob.cpu().numpy(),
                theta.cpu().numpy(),
                sigma.cpu().numpy())

    def _assemble(self, probs, thetas, sigmas, names, z_lens=None, z_source=None):
        results = []
        for i in range(len(probs)):
            r = LensResult(
                probability=float(probs[i]),
                theta_e=float(thetas[i]),
                theta_e_err=float(sigmas[i]),
                name=names[i] if names is not None else "",
            )
            if z_lens is not None and np.isfinite(z_lens[i]):
                r.z_lens = float(z_lens[i])
                r.z_source = float(z_source[i])
                r.mass = float(einstein_mass(r.theta_e, r.z_lens, r.z_source))
                # M goes as theta^2, so dM/M = 2 dtheta/theta to first order.
                r.mass_err = 2.0 * r.mass * r.theta_e_err / max(r.theta_e, 1e-6)
            results.append(r)
        return results

    # -- entry points --------------------------------------------------------

    def from_stamps(self, stamps, names=None, z_lens=None, z_source=None):
        """Predict for a list of (H, W, 3) float arrays."""
        probs, thetas, sigmas = self._run(stamps)
        return self._assemble(probs, thetas, sigmas, names, z_lens, z_source)

    def from_files(self, paths, z_lens=None, z_source=None, batch_size=64):
        """Predict for stamp files on disk (.npy, or any image format)."""
        paths = list(paths)
        out = []
        for i in range(0, len(paths), batch_size):
            chunk = paths[i:i + batch_size]
            stamps = [load_stamp(p) for p in chunk]
            zl = None if z_lens is None else z_lens[i:i + batch_size]
            zs = None if z_source is None else z_source[i:i + batch_size]
            out.extend(self.from_stamps(
                stamps, [os.path.basename(str(p)) for p in chunk], zl, zs))
        return out

    def from_coords(self, ra, dec, z_lens=None, z_source=None, name=""):
        """
        Fetch a cutout at (ra, dec) from the survey and predict.

        Supply redshifts to get a mass; without them only the Einstein radius
        is returned, since the angle-to-mass conversion needs distances.
        """
        from src.dataset.download_cutouts import fetch_one

        stamp = fetch_one(float(ra), float(dec))
        if stamp is None:
            raise RuntimeError(
                f"no usable cutout at ({ra}, {dec}) -- outside the survey "
                f"footprint, or the service is unavailable")

        zl = None if z_lens is None else np.array([z_lens])
        zs = None if z_source is None else np.array([z_source])
        return self.from_stamps([stamp], [name or f"{ra:.5f}{dec:+.5f}"], zl, zs)[0]

    def from_catalog(self, path, out_path=None):
        """
        Predict for every row of a CSV.

        Needs either a ``path`` column (stamps on disk) or ``ra``/``dec``
        (fetched on the fly). Optional ``z_lens``/``z_source`` columns add
        masses. Returns a DataFrame and optionally writes it.
        """
        cat = pd.read_csv(path)

        zl = cat["z_lens"].to_numpy() if "z_lens" in cat else None
        zs = cat["z_source"].to_numpy() if "z_source" in cat else None
        if zl is None or zs is None:
            zl = zs = None

        if "path" in cat.columns:
            results = self.from_files(cat["path"].tolist(), zl, zs)
        elif {"ra", "dec"}.issubset(cat.columns):
            results = [
                self.from_coords(row["ra"], row["dec"],
                                 None if zl is None else zl[i],
                                 None if zs is None else zs[i],
                                 name=str(row.get("name", i)))
                for i, row in cat.iterrows()
            ]
        else:
            raise ValueError(
                f"{path} needs a 'path' column, or 'ra' and 'dec' columns")

        frame = pd.DataFrame([r.to_dict() for r in results])
        if "name" in cat.columns:
            frame["name"] = cat["name"].to_numpy()

        frame = frame.sort_values("probability", ascending=False).reset_index(drop=True)
        if out_path:
            frame.to_csv(out_path, index=False)
            print(f"-> {out_path}")
        return frame

    def describe(self):
        m = self.val_metrics
        parts = [f"regression: epoch {self.epoch}"]
        if m:
            parts.append(f"theta_E RMSE {m.get('theta_rmse', float('nan')):.3f}\"")
            if "theta_z_std" in m:
                parts.append(f"calibration z-std {m['theta_z_std']:.2f}")

        if self.detector is not None:
            parts.append(f"detection: epoch {self.detector_epoch} "
                         f"AUC {self.detector_metrics.get('auc', float('nan')):.3f}")
        else:
            parts.append("detection: none (P(lens) from the regression model)")

        parts.append(f"TTA {'on' if self.tta else 'off'}")
        return "  |  ".join(parts)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", nargs="?", help="stamp file to score")
    ap.add_argument("--ra", type=float)
    ap.add_argument("--dec", type=float)
    ap.add_argument("--z-lens", type=float)
    ap.add_argument("--z-source", type=float)
    ap.add_argument("--catalog", help="CSV with path, or ra/dec, columns")
    ap.add_argument("--out", help="where to write catalog results")
    ap.add_argument("--checkpoint", default=config.CHECKPOINT_PATH)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-tta", action="store_true",
                    help="skip test-time augmentation (faster, less accurate)")
    args = ap.parse_args()

    predictor = LensPredictor(args.checkpoint, args.device, tta=not args.no_tta)
    print(predictor.describe())
    print()

    if args.catalog:
        frame = predictor.from_catalog(args.catalog, args.out)
        cols = [c for c in ("name", "probability", "theta_e", "theta_e_err",
                            "mass", "mass_err") if c in frame.columns]
        print(frame[cols].head(20).to_string(index=False))
    elif args.ra is not None and args.dec is not None:
        print(predictor.from_coords(args.ra, args.dec, args.z_lens, args.z_source))
    elif args.target:
        zl = None if args.z_lens is None else np.array([args.z_lens])
        zs = None if args.z_source is None else np.array([args.z_source])
        print(predictor.from_files([args.target], zl, zs)[0])
    else:
        ap.error("give a stamp file, --ra/--dec, or --catalog")


if __name__ == "__main__":
    main()
