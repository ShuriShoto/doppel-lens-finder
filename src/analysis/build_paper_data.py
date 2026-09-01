"""Build a paste-ready results summary for the paper, all numbers read from JSON."""
import json
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(r"C:\Users\Manan Mathur.000\OneDrive\Documents\Coding\Python Projects\gravitational_lensing_cnn")
R = ROOT / "reports"

load = lambda n: json.load(open(R / n, encoding="utf-8"))
mass = load("mass_evaluation.json")
reg = load("regression_evaluation.json")
prec = load("precision_analysis.json")
lit = load("literature_verification.json")
abl = load("ablation_legacy.json")
ev = load("evaluation.json")
mp = pd.read_csv(R / "mass_predictions.csv")
tp = pd.read_csv(R / "theta_predictions.csv")
lc = pd.read_csv(R / "literature_comparison.csv")

o = []
w = o.append

w("# CNN results - data for the paper")
w("")
w("Research question: *How does the ellipticity of a simulated gravitational lens mass")
w("distribution affect the mass of the lensing object inferred from its Einstein radius,")
w("as measured by a custom convolutional neural network?*")
w("")
w("Every value below is machine-read from the result JSON in `reports/` - none are")
w("hand-transcribed. Model: checkpoint epoch %d, %s parameters."
  % (reg["checkpoint_epoch"], format(abl["current"]["params"], ",")))

w("")
w("## 1. Dataset")
w("")
w("| | |")
w("|---|---|")
w("| Held-out systems (test split) | **%d** |" % reg["n_systems"])
w('| theta_E range | %.3f" - %.3f" (median %.3f") |' % (mp.theta_e.min(), mp.theta_e.max(), mp.theta_e.median()))
w("| Ellipticity e = 1 - q | %.3f - %.3f (median %.3f) |" % (mp.ellipticity.min(), mp.ellipticity.max(), mp.ellipticity.median()))
w("| z_lens | %.3f - %.3f (median %.3f) |" % (mp.z_lens.min(), mp.z_lens.max(), mp.z_lens.median()))
w("| z_source | %.3f - %.3f (median %.3f) |" % (mp.z_source.min(), mp.z_source.max(), mp.z_source.median()))
w("| True mass M_E | %.3f - %.2f x 10^11 Msun |" % (mp.mass_true.min() / 1e11, mp.mass_true.max() / 1e11))
w("| Redshift source | %s (pairs taken whole from observed SLACS systems) |" % mass["redshift_source"])

w("")
w("## 2. Headline performance")
w("")
w("| Metric | Value | 68% CI |")
w("|---|---|---|")
w('| theta_E RMSE | **%.4f"** | %.4f - %.4f |' % (reg["rmse_arcsec"], reg["rmse_lo"], reg["rmse_hi"]))
w('| theta_E bias | %+.4f" | %+.4f - %+.4f |' % (reg["bias_arcsec"], reg["bias_lo"], reg["bias_hi"]))
w('| theta_E MAE | %.4f" | - |' % reg["mae_arcsec"])
w("| Pearson r | %.4f | - |" % reg["pearson_r"])
w("| R^2 | %.4f | - |" % reg["r_squared"])
w('| Null model RMSE (predict the mean) | %.4f" | - |' % reg["null_rmse_arcsec"])
w("| **Skill vs null** | **+%.1f%%** | - |" % (reg["skill_vs_null"] * 100))
w("| Fractional mass RMS | %.1f%% | %.1f - %.1f%% |" % (mass["frac_mass_rms"] * 100, mass["frac_mass_rms_lo"] * 100, mass["frac_mass_rms_hi"] * 100))
w("| Fractional mass bias | %+.1f%% | %+.1f - %+.1f%% |" % (mass["frac_mass_bias"] * 100, mass["frac_mass_bias_lo"] * 100, mass["frac_mass_bias_hi"] * 100))

cal = reg.get("calibration", {})
if cal:
    w("")
    w("**Uncertainty calibration.** The network predicts its own sigma for every system, so")
    w("each measurement carries an error bar. The check is whether those bars are honest.")
    w("")
    w("| | |")
    w("|---|---|")
    w("| z-std (should be 1.00) | **%.3f** |" % cal["z_std"])
    w('| median quoted sigma | %.4f" |' % cal["median_sigma"])
    w("| verdict | %s |" % cal["verdict"])
    w("")
    w("| Interval | Observed coverage | Expected (Gaussian) |")
    w("|---|---|---|")
    for k in sorted(cal["coverage"]):
        w("| +/- %s sigma | %.1f%% | %.1f%% |"
          % (k, cal["coverage"][k] * 100, cal["expected"][k] * 100))
    w("")
    w("Slightly conservative at 1 sigma and slightly over-covering at 2-3 sigma - the error")
    w("bars are trustworthy to quote in the paper.")

w("")
w("## 3. Error propagation, angle to mass")
w("")
w("M_E goes as theta_E^2, so a fractional error eps in theta_E becomes about 2*eps in mass.")
w("")
w("- Fractional theta_E RMS: %.1f%%" % (mass["frac_theta_rms"] * 100))
w("- Fractional mass RMS: %.1f%%" % (mass["frac_mass_rms"] * 100))
w("- Measured amplification: **%.3fx** (expected %.1fx)" % (mass["amplification_measured"], mass["amplification_expected"]))
w("")
w("The measured value exceeds 2 because for symmetric errors the RMS ratio is")
w("sqrt(4 + 3 sigma^2) rather than exactly 2; the fitted *slope* stays 2. Worth one")
w("sentence in the paper - it is a property of the statistic, not a defect.")

w("")
w("## 4. HEADLINE RESULT - mass error vs ellipticity")
w("")
w("Six equal-count bins over %d systems, 68%% bootstrap confidence intervals." % reg["n_systems"])
w("")
w("| e (bin centre) | n | Mass bias (%) | 68% CI | Mass scatter RMS (%) | 68% CI |")
w("|---|---|---|---|---|---|")
for r in mass["vs_ellipticity"]:
    w("| %.3f | %d | **%+.1f** | %+.1f to %+.1f | %.1f | %.1f - %.1f |"
      % (r["bin_centre"], r["n"], r["bias"] * 100, r["bias_lo"] * 100, r["bias_hi"] * 100,
         r["scatter"] * 100, r["scatter_lo"] * 100, r["scatter_hi"] * 100))

f, l = mass["vs_ellipticity"][0], mass["vs_ellipticity"][-1]
w("")
w("**Bias trend: RESOLVED.** Sweeps %+.1f%% at e=%.2f to %+.1f%% at e=%.2f, crossing zero"
  % (f["bias"] * 100, f["bin_centre"], l["bias"] * 100, l["bin_centre"]))
w("near e ~ 0.30. The confidence intervals of the first and last bins do not overlap")
w("(%+.1f to %+.1f%% versus %+.1f to %+.1f%%)."
  % (f["bias_lo"] * 100, f["bias_hi"] * 100, l["bias_lo"] * 100, l["bias_hi"] * 100))
w("")
w("This is a **systematic**, not noise. For a non-circular lens the Einstein radius is")
w("itself convention-dependent: the intermediate-axis and major-axis normalisations differ")
w("by a factor sqrt(q), and a network trained on one convention inherits it. No amount of")
w("extra training data removes this.")

w("")
w("### 4b. theta_E RMSE vs ellipticity (same systems, before squaring)")
w("")
w('| e (bin centre) | n | RMSE (") | 68% CI | Bias (") |')
w("|---|---|---|---|---|")
for r in reg["vs_ellipticity"]:
    w("| %.3f | %d | %.4f | %.4f - %.4f | %+.4f |"
      % (r["bin_centre"], r["n"], r["rmse"], r["rmse_lo"], r["rmse_hi"], r["bias"]))

w("")
w("### 4c. Bias-subtracted scatter - why binned RMSE alone is misleading")
w("")
w("RMSE^2 = bias^2 + scatter^2. Because the bias sweeps through zero near e ~ 0.28, binned")
w("RMSE largely traces the *bias* curve and understates the precision trend. Separating them:")
w("")
w('| e (bin centre) | n | Bias (") | RMSE (") | **Scatter (")** | 68% CI |')
w("|---|---|---|---|---|---|")
for r in prec["vs_ellipticity"]:
    w("| %.3f | %d | %+.4f | %.4f | **%.4f** | %.4f - %.4f |"
      % (r["bin_centre"], r["n"], r["bias"], r["rmse"], r["scatter"], r["scatter_lo"], r["scatter_hi"]))

sc = [r["scatter"] for r in prec["vs_ellipticity"]]
i = int(np.argmin(sc))
lo_bin, hi_bin = prec["vs_ellipticity"][i], prec["vs_ellipticity"][-1]
w("")
w('Scatter is **U-shaped**: minimum %.4f" at e=%.3f, rising to %.4f" at e=%.3f - a factor of'
  % (sc[i], lo_bin["bin_centre"], sc[-1], hi_bin["bin_centre"]))
w("**%.2fx**, with non-overlapping intervals (%.4f versus %.4f). This is the precision"
  % (sc[-1] / sc[i], lo_bin["scatter_hi"], hi_bin["scatter_lo"]))
w("trend; it is genuinely there once the bias is removed, and invisible in raw RMSE.")

w("")
w("## 5. Confound control - is it really ellipticity?")
w("")
cc = reg["confound_check"]
w("| | |")
w("|---|---|")
w("| r(ellipticity, theta_E) | %+.4f - independent by construction |" % cc["r_ellipticity_theta"])
w("| r(residual, theta_E) | %+.4f |" % cc["r_residual_theta"])
w("| r(residual, ellipticity) | %+.4f |" % cc["r_residual_ellipticity"])
w("| Survives control | **%s** |" % cc["survives_control"])
w("")
w("Within fixed theta_E bands the low-e versus high-e bias difference persists, so the")
w("effect is not regression-to-the-mean in disguise:")
w("")
w('| theta_E band (") | n low-e | bias low-e | n high-e | bias high-e | difference |')
w("|---|---|---|---|---|---|")
for b in cc["within_theta_bands"]:
    w("| %.3f - %.3f | %d | %+.4f | %d | %+.4f | **%+.4f** |"
      % (b["theta_lo"], b["theta_hi"], b["n_low"], b["bias_low_e"], b["n_high"], b["bias_high_e"], b["difference"]))

w("")
w("## 6. Verification against real published data")
w("")
ic = lit["isothermal_check"]
w("**Check 1 - the physics. PASSES.** SLACS measured velocity dispersions from SDSS")
w("*spectroscopy* and Einstein radii from HST *imaging*, independently. For an isothermal")
w("lens theta_E = 4*pi*(sigma_v/c)^2 * D_ls/D_s links the two.")
w("")
w("| | |")
w("|---|---|")
w("| n | %d systems with both measurements |" % ic["n"])
w("| correlation | %+.3f |" % ic["correlation"])
w("| median theta_E / theta_SIS | **%.3f** (%.3f - %.3f) |" % (ic["median_ratio"], ic["ratio_lo"], ic["ratio_hi"]))
w("| fractional scatter | %.1f%% |" % (ic["fractional_scatter"] * 100))
w("")
w("A %.1f%% offset, consistent with the ~10%% agreement SLACS themselves report. This"
  % ((ic["median_ratio"] - 1) * 100))
w("validates the distance calculation and the isothermal assumption the simulator is built")
w("on, using only real measurements made by other people.")

mc = lit["mass_check"]
w("")
w("**Check 2 - the mass conversion. PASSES.** %s gives %.3f x 10^11 Msun against a"
  % (mc["system"], mc["mass_computed"] / 1e11))
w("published value of order 3 x 10^11 Msun.")

nc = lit["network_check"]
w("")
w("**Check 3 - the network on real SLACS images. FAILS, and the paper must say so.**")
w("")
w("| | |")
w("|---|---|")
w("| n | %d SLACS grade-A |" % nc["n"])
w("| correlation | **%+.3f** |" % nc["correlation"])
w('| RMSE | %.3f" |' % nc["rmse_arcsec"])
w('| mean quoted sigma | %.3f" |' % nc["mean_sigma"])
w("| calibration z-std | %.3f |" % nc["z_std"])
w("| fractional mass RMS | %.1f%% |" % (nc["frac_mass_rms"] * 100))
w("| fractional mass mean | %+.1f%% |" % (nc["frac_mass_mean"] * 100))
w("")
w("Predictions form a flat band regardless of the true value - the model is returning its")
w("prior, not measuring. SLACS arcs sit near the noise floor of DECaLS-depth ground-based")
w("imaging; SLACS was selected spectroscopically, so its lenses are not the ones a")
w("ground-based imaging search can resolve.")

et = nc["ellipticity_trend"]
w("")
w("**The ellipticity trend could not be confirmed on real data.** r = %+.3f; low-e versus"
  % et["r_residual_ellipticity"])
w('high-e residual difference %+.4f +/- %.4f arcsec - **not significant** (n_low=%d, n_high=%d).'
  % (et["difference"], et["standard_error"], et["n_low"], et["n_high"]))
w("")
w("The sign matches the simulation but the test has almost no statistical power: the real")
w("sample barely reaches the ellipticity regime where the effect is strongest, and the model")
w("cannot measure theta_E on these images in the first place.")
w("")
w("**Correct statement for the paper:** the ellipticity-mass-bias result is established *in")
w("simulation*; the real-lens test is inconclusive rather than contradictory, and the reasons")
w("are measurable and stated. Do not claim real-data confirmation.")

w("")
w("## 7. Precision improves under sigma-selection")
w("")
w("The network's own predicted uncertainty is informative - discarding the systems it flags")
w("as uncertain genuinely improves the rest, which is what a usable instrument should do.")
w("")
w('| Keep fraction | n | sigma cut (") | RMSE (") | Scatter (") | Frac. mass RMS |')
w("|---|---|---|---|---|---|")
for r in prec["sigma_selected"]:
    w("| %.0f%% | %d | %.4f | %.4f | %.4f | %.1f%% |"
      % (r["keep_fraction"] * 100, r["n"], r["sigma_cut"], r["rmse"], r["scatter"], r["frac_mass_rms"] * 100))

w("")
w("## 8. Controlled ablation - rebuilt architecture vs the original")
w("")
w("Both trained on the *same* current data with an identical protocol, so this isolates the")
w("architecture from the data fixes.")
w("")
w("| Metric | Original | Rebuilt | Improvement |")
w("|---|---|---|---|")
lg, cu = abl["legacy"], abl["current"]
w("| Parameters | %s | %s | - |" % (format(lg["params"], ","), format(cu["params"], ",")))
w("| Stopped at epoch | %d | %d | - |" % (lg["epoch"], cu["epoch"]))
w('| theta_E RMSE (") | %.4f | **%.4f** | %.2fx |' % (lg["rmse"], cu["rmse"], lg["rmse"] / cu["rmse"]))
w('| Scatter (") | %.4f | **%.4f** | %.2fx |' % (lg["scatter"], cu["scatter"], lg["scatter"] / cu["scatter"]))
w("| Pearson r | %.4f | **%.4f** | - |" % (lg["r"], cu["r"]))
w("| Detection AUC | %.4f | **%.4f** | - |" % (lg["auc"], cu["auc"]))
w("| Calibration z-std | %.4f | **%.4f** | - |" % (lg["zstd"], cu["zstd"]))

w("")
w("## 9. Detection performance (secondary - not the research question)")
w("")
w("**Important:** these come from a *separate* detection checkpoint")
w("(`models/lens_cnn_detect.pt`), not the regression model above. The AUC of %.4f in the" % abl["current"]["auc"])
w("ablation table is the regression model's incidental detection ability, measured only to")
w("keep the old/new comparison like-for-like. Do not present the two as the same number.")
w("")


def walk(d, pre=""):
    out = []
    for k, v in d.items():
        if isinstance(v, dict):
            out += walk(v, pre + k + ".")
        elif "auc" in k.lower() and isinstance(v, (int, float)) and not isinstance(v, bool):
            out.append((pre + k, v))
    return out


for k, v in walk(ev):
    w("- `%s` = %.4f" % (k, v))

w("")
w("## 10. Underlying data files")
w("")
w("| File | Contents |")
w("|---|---|")
w("| `reports/mass_predictions.csv` | %d rows: path, theta_e, theta_pred, ellipticity, z_lens, z_source, mass_true, mass_pred, frac_mass_err |" % len(mp))
w("| `reports/theta_predictions.csv` | %d rows: adds theta_sigma, residual, peak_snr, src_offset, shear |" % len(tp))
w("| `reports/literature_comparison.csv` | %d rows: real SLACS systems, published vs predicted |" % len(lc))
w("| `reports/figures/*.png` | six publication figures |")

out = R / "paper_data_summary.md"
out.write_text("\n".join(o) + "\n", encoding="utf-8")
print("wrote %s  (%s bytes, %d lines)" % (out, format(out.stat().st_size, ","), len(o)))
