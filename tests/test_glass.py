"""
Tests for GLASS v2 (src/glass).

The ones that matter most check conventions that would otherwise fail
silently: the D4 transformation of spin-2 targets (a sign error would train
the ellipticity and shear heads on scrambled labels), the absence of the v1
stretch floor, and the physics anchors of the simulator.
"""

import glob
import os

import numpy as np
import pandas as pd
import pytest
import torch

from src.glass import model as M
from src.glass import preprocess as P
from src.glass.metrics import threshold_at_fpr, tpr_at_fpr, wilson
from src.glass.surveys import PROFILES, SurveyProfile, get_profile
from src.glass.tables import crossmatch, read_targets

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def moments_pa(img):
    """Position angle (rad, from +x=column towards +y=row) of a 2-D image."""
    yy, xx = np.indices(img.shape)
    w = np.clip(img, 0, None)
    mx, my = (w * xx).sum() / w.sum(), (w * yy).sum() / w.sum()
    cxx = (w * (xx - mx) ** 2).sum()
    cyy = (w * (yy - my) ** 2).sum()
    cxy = (w * (xx - mx) * (yy - my)).sum()
    return 0.5 * np.arctan2(2 * cxy, cxx - cyy)


def elongated_blob(pa, n=41, q=0.4):
    yy, xx = np.indices((n, n)) - (n - 1) / 2
    c, s = np.cos(pa), np.sin(pa)
    xr = xx * c + yy * s
    yr = -xx * s + yy * c
    return np.exp(-0.5 * ((xr / 6) ** 2 + (yr / (6 * q)) ** 2))


# ----------------------------------------------------------- spin-2 / D4
@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_spin2_rule_matches_pixels(flip, k):
    """Transforming the image and transforming (e1, e2) by the rule must agree."""
    pa = np.radians(27.0)
    img = elongated_blob(pa)
    view = P.d4(img[..., None], flip, k)[..., 0]
    measured = moments_pa(view)
    e1, e2 = np.cos(2 * pa), np.sin(2 * pa)
    v1, v2 = M.spin2_to_view(e1, e2, flip, k)
    predicted = 0.5 * np.arctan2(v2, v1)
    diff = np.angle(np.exp(2j * (measured - predicted))) / 2
    assert abs(np.degrees(diff)) < 1.0


def test_spin2_inverse():
    for flip in (False, True):
        for k in range(4):
            a, b = M.spin2_from_view(*M.spin2_to_view(0.3, -0.2, flip, k), flip, k)
            assert a == pytest.approx(0.3) and b == pytest.approx(-0.2)


def test_numpy_and_torch_views_agree():
    """Training (numpy, HWC) and TTA (torch, CHW) must apply the same D4 element."""
    rng = np.random.default_rng(0)
    a = rng.normal(size=(8, 8, 3)).astype(np.float32)
    for flip, k in M.D4_VIEWS:
        npv = P.d4(a, flip, k).transpose(2, 0, 1)
        tv = M.apply_view(torch.from_numpy(a.transpose(2, 0, 1).copy()), flip, k).numpy()
        assert np.allclose(npv, tv)


def test_transform_targets_only_touches_spin2():
    t = np.arange(8, dtype=np.float32) / 10
    out = P.transform_targets(t, True, 1)
    assert np.allclose(out[[0, 1, 6, 7]], t[[0, 1, 6, 7]])
    assert np.allclose(out[2:4], [-t[2], t[3]])     # rot90: -1; flip: e2 -> -e2
    assert np.allclose(out[4:6], [-t[4], t[5]])


# ------------------------------------------------------------- stretch
def test_stretch_has_no_absolute_floor():
    """The v1 defect: a 0.5 floor swamped nanomaggie noise (~0.003-0.03)."""
    rng = np.random.default_rng(1)
    stamp = rng.normal(0, 0.004, (64, 64, 3)).astype(np.float32)
    stamp[30:34, 30:34] += 0.04                   # a 10-sigma feature
    x = P.stretch(stamp)
    ten_sigma = np.arcsinh(10 / P.SOFTENING) / np.arcsinh(P.MAX_SIGMA / P.SOFTENING)
    assert np.median(x[:, 31:33, 31:33]) == pytest.approx(ten_sigma, rel=0.25)


def test_stretch_invariant_to_per_band_flux_scale():
    """Zero-point / colour-balance changes cannot change what the network sees."""
    rng = np.random.default_rng(2)
    stamp = rng.normal(0.001, 0.01, (64, 64, 3)).astype(np.float32)
    stamp[28:36, 28:36] += np.array([1.0, 0.5, 0.2], np.float32)
    a = P.stretch(stamp)
    b = P.stretch(stamp * np.array([2.0, 0.5, 1.7], np.float32))
    assert np.allclose(a, b, atol=1e-5)


def test_stretch_handles_constant_band():
    stamp = np.random.default_rng(3).normal(0, 0.01, (32, 32, 3)).astype(np.float32)
    stamp[..., 1] = 0.0
    assert np.isfinite(P.stretch(stamp)).all()


# -------------------------------------------------------------- model
def test_model_heads_and_tta_shapes():
    m = M.GLASSNet()
    out = m(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, M.N_OUT)
    d = M.split_outputs(out)
    assert d["config"].shape == (2, 4) and d["ell"].shape == (2, 3)
    r = M.predict_tta(m, torch.randn(3, 3, 64, 64), return_features=True)
    assert r["theta"].shape == (3,) and r["config_prob"].shape == (3, 4)
    assert torch.allclose(r["config_prob"].sum(1), torch.ones(3), atol=1e-5)
    assert (r["theta_sigma"] > 0).all()


def test_tta_logit_is_invariant_for_an_invariant_input():
    """A D4-symmetric image gives identical logits in every view."""
    m = M.GLASSNet().eval()
    yy, xx = np.indices((64, 64)) - 31.5
    img = np.exp(-(xx ** 2 + yy ** 2) / 40.0)[None].repeat(3, 0).astype(np.float32)
    r = M.predict_tta(m, torch.from_numpy(img)[None])
    assert float(r["logit_view_std"]) < 1e-4


def test_any_input_size_and_channel_count():
    m = M.GLASSNet(in_channels=4)
    assert m(torch.randn(1, 4, 42, 42)).shape == (1, M.N_OUT)


# ------------------------------------------------------------ surveys
def test_profiles_roundtrip_and_channel_order():
    for p in PROFILES.values():
        q = SurveyProfile.from_dict(p.to_dict())
        assert q == p
        assert sorted(p.channel_index()) == list(range(len(p.fits_band_order)))
        assert f"layer={p.layer}" in p.url(1.0, 2.0)
    dr9 = get_profile("legacy_dr9")
    assert dr9.channels == ("z", "r", "g")            # v1 convention, reddest first
    assert dr9.compatible_with(get_profile("legacy_dr10"))
    assert not dr9.compatible_with(get_profile("sdss"))
    assert not dr9.compatible_with(get_profile("legacy_dr10_griz"))


def test_fits_cube_reordering():
    from src.glass.download import fits_cube_to_stamp
    cube = np.stack([np.full((4, 4), v, np.float32) for v in (1, 2, 3)])   # g r z
    st = fits_cube_to_stamp(cube, get_profile("legacy_dr9"))
    assert st[0, 0].tolist() == [3, 2, 1]                                 # z r g


# ------------------------------------------------------------- tables
def test_read_targets_detects_columns_and_sexagesimal():
    df = pd.DataFrame({"RAJ2000": [10.5, 200.25], "DEJ2000": [-5.0, 30.0],
                       "objname": ["a", "b"], "z": [0.3, 0.4]})
    t = read_targets(df)
    assert list(t.columns[:3]) == ["name", "ra", "dec"] and "z" in t
    sx = read_targets(pd.DataFrame({"RA": ["00:42:00", "13:21:00"],
                                    "Dec": ["+41:00:00", "-30:30:00"]}))
    assert sx["ra"].iloc[0] == pytest.approx(10.5) and sx["dec"].iloc[1] == pytest.approx(-30.5)
    assert sx["name"].str.startswith("J").all()


def test_read_targets_drops_bad_rows_and_dedupes_names():
    t = read_targets(pd.DataFrame({"ra": [1.0, np.nan, 3.0], "dec": [0, 0, 95],
                                   "name": ["x", "x", "y"]}))
    assert len(t) == 1 and t.attrs["dropped_rows"] == 2


def test_crossmatch():
    idx, sep = crossmatch([10.0, 50.0], [0.0, 0.0], [10.0005, 80.0], [0.0, 0.0], 5.0)
    assert idx.tolist() == [0, -1] and sep[0] == pytest.approx(1.8, abs=0.1)


# --------------------------------------------------------------- physics
def test_theta_e_sis_matches_ia_fiducial():
    """sigma = 250 km/s, z_l = 0.20, z_s = 0.60 -> 1.135" (controlled_run.py fiducial)."""
    from src.glass.simulate import theta_e_sis
    assert theta_e_sis(250.0, 0.2, 0.6) == pytest.approx(1.135, rel=0.01)


def test_theta_e_sis_agrees_with_astropy():
    from astropy import units as u
    from astropy.cosmology import FlatLambdaCDM
    from src.glass.simulate import theta_e_sis
    cos = FlatLambdaCDM(H0=70, Om0=0.3)
    zl, zs = 0.35, 1.4
    ratio = (cos.angular_diameter_distance_z1z2(zl, zs) / cos.angular_diameter_distance(zs)).value
    expect = np.degrees(4 * np.pi * (240 / 299792.458) ** 2 * ratio) * 3600
    assert theta_e_sis(240.0, zl, zs) == pytest.approx(expect, rel=2e-3)


def test_colour_weights_reproduce_ab_colours():
    from src.glass.simulate import colour_weights
    w = colour_weights(0.6, 0.4, ("z", "r", "g"))
    assert -2.5 * np.log10(w[2] / w[1]) == pytest.approx(0.6)
    assert -2.5 * np.log10(w[1] / w[0]) == pytest.approx(0.4)


def test_sampled_lens_is_consistent():
    from src.glass.simulate import sample_lens
    rng = np.random.default_rng(4)
    for _ in range(200):
        p = sample_lens(rng, {"z": 0.3, "r_mag": 18.5}, (0.8, 0.3))
        assert 0.5 <= p.theta_e <= 3.5
        assert p.theta_e_minor == pytest.approx(p.theta_e * np.sqrt(p.lens_q))
        assert np.hypot(p.e1, p.e2) == pytest.approx((1 - p.lens_q) / (1 + p.lens_q), abs=1e-9)
        assert p.z_source > p.z_lens
        assert p.config in (0, 1, 2, 3)


def test_injection_respects_snr_floor_and_adds_flux():
    from src.glass.simulate import inject, sample_lens
    rng = np.random.default_rng(5)
    stamp = rng.normal(0.002, 0.005, (96, 96, 3)).astype(np.float32)
    yy, xx = np.indices((96, 96)) - 47.5
    stamp += (np.exp(-(xx ** 2 + yy ** 2) / 8.0)[..., None] * np.array([2.0, 1.0, 0.3])).astype(np.float32)
    p = sample_lens(rng)
    out, snr, psf = inject(stamp, p, rng)
    assert out is not None and np.isfinite(out).all()
    assert snr >= p.snr_floor * 0.999
    assert (out - stamp).min() > -1e-4 and (out - stamp).sum() > 0


def test_light_shape_recovers_orientation():
    from src.glass.simulate import light_shape
    rng = np.random.default_rng(6)
    pa = np.radians(-35)
    blob = elongated_blob(pa, n=96, q=0.5)
    stamp = (rng.normal(0, 0.01, (96, 96, 3)) + blob[..., None]).astype(np.float32)
    q, pam = light_shape(stamp, 0.262)
    assert abs(np.degrees(np.angle(np.exp(2j * (pam - pa))) / 2)) < 5
    assert 0.35 < q < 0.65


@pytest.mark.parametrize("kind", ["companion", "spiral", "ring", "tidal", "edgeon",
                                  "merger", "artefact", "pointsource"])
def test_contaminants_render(kind):
    from src.glass.contaminants import make_negative
    rng = np.random.default_rng(7)
    yy, xx = np.indices((96, 96)) - 47.5
    base = (rng.normal(0.002, 0.005, (96, 96, 3)) +
            np.exp(-(xx ** 2 + yy ** 2) / 10.0)[..., None] * np.array([2.0, 1.0, 0.3])).astype(np.float32)
    out, rec = make_negative(base, rng, kind, other=base[::-1].copy())
    assert out is not None and np.isfinite(out).all()
    assert (out - base).sum() > 0 and rec["neg_kind"] == kind


# ------------------------------------------------------------- quality
def test_saturation_plateau_is_flagged_synthetic():
    from src.glass.quality import artefact_flags
    rng = np.random.default_rng(8)
    s = rng.normal(0, 0.01, (96, 96, 3)).astype(np.float32)
    s[10:30, 60:90] = 20.0                          # flat-topped saturated region
    f = artefact_flags(s, 0.262)
    assert f["artefact"] and "saturation" in f["artefact_reason"]
    clean = rng.normal(0, 0.01, (96, 96, 3)).astype(np.float32)
    assert not artefact_flags(clean, 0.262)["artefact"]


@pytest.mark.skipif(not glob.glob(os.path.join(ROOT, "data/cutouts/slacs/A_J0808+4706.npy")),
                    reason="SLACS stamps not on disk")
def test_j0808_bleed_artefact_is_flagged():
    """The draft paper's rank-8 contaminant (section 7.5.2)."""
    from src.glass.quality import artefact_flags
    s = np.load(os.path.join(ROOT, "data/cutouts/slacs/A_J0808+4706.npy"))
    assert artefact_flags(s, 0.262)["artefact"]


# ------------------------------------------------------------- metrics
def test_threshold_and_tpr_at_fpr():
    neg = np.arange(1000) / 1000.0
    assert threshold_at_fpr(neg, 0.01) == pytest.approx(0.989)
    y = np.r_[np.ones(10), np.zeros(1000)]
    s = np.r_[np.full(10, 0.995), neg]
    tpr, thr = tpr_at_fpr(y, s, 0.01)
    assert tpr == 1.0


def test_wilson_never_collapses():
    p, lo, hi = wilson(18, 18)
    assert p == 1.0 and hi == pytest.approx(1.0) and lo < 0.96


def test_pointsource_is_compact_and_companion_colours_can_differ():
    """v2.1 negatives: a point source is unresolved; companion blobs may differ in colour."""
    from src.glass.contaminants import companion, pointsource
    from src.glass.simulate import draw_psf
    from src.glass.surveys import get_profile
    prof = get_profile("legacy_dr9")
    rng = np.random.default_rng(11)
    base = rng.normal(0.0, 1e-3, (96, 96, 3)).astype(np.float32)
    psf = {b: (1.2, 3.5) for b in prof.channels}
    yy, xx = np.indices((96, 96))
    conc = []
    for seed in range(30):
        r = np.random.default_rng(100 + seed)
        out, _ = pointsource(base, r, prof, psf)
        add = np.clip((out - base)[..., 0], 0, None)
        i, j = np.unravel_index(np.argmax(add), add.shape)
        near = np.hypot(yy - i, xx - j) * prof.pixel_scale < 1.0
        conc.append(add[near].sum() / add.sum())
    # Unresolved: most flux sits within 1" of the brightest pixel (a 1.2" Moffat
    # encloses ~0.7 of a single source; projected pairs split it between two).
    assert np.median(conc) > 0.5
    colours = set()
    for seed in range(40):
        r = np.random.default_rng(seed)
        o, _ = companion(base, r, prof, draw_psf(r, prof))
        diff = (o - base).reshape(-1, 3).sum(0)
        colours.add(round(float(diff[2] / max(diff[1], 1e-9)), 2))
    assert len(colours) > 5


def test_rejected_cache_skips_known_bad(tmp_path, monkeypatch):
    """A resumed download must not re-fetch stamps that already failed QC."""
    from src.glass import download as D
    (tmp_path / "rejected_cache.txt").write_text("bad_one\n", encoding="utf-8")
    calls = []
    monkeypatch.setattr(D, "fetch_stamp", lambda ra, dec, prof: calls.append((ra, dec)) or None)
    targets = pd.DataFrame({"name": ["bad_one", "new_one"], "ra": [1.0, 2.0], "dec": [0.0, 0.0]})
    D.download_set(targets, str(tmp_path), max_workers=1, progress_every=10)
    assert calls == [(2.0, 0.0)]
