"""
Build the CNN assessment page, embedding every figure as a data URI.

    python -m src.analysis.build_assessment_page

The output is a single self-contained HTML file: no external requests, so it
renders offline and can be published or emailed as one artefact. Regenerate the
figures first with ``src.analysis.make_figures``; this reads the downscaled
``web_*.png`` copies, since the 300 dpi originals would make the page ~8 MB.
"""
import base64
import pathlib

import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
FIG = ROOT / "reports" / "figures"
OUT = ROOT / "reports" / "cnn_assessment.html"

WEB_WIDTH = 1400


def ensure_web_copies():
    """Downscale the print-resolution figures for embedding."""
    for src in sorted(FIG.glob("fig*.png")):
        dst = FIG / f"web_{src.name}"
        if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
            continue
        im = Image.open(src)
        if im.width > WEB_WIDTH:
            im = im.resize((WEB_WIDTH, round(im.height * WEB_WIDTH / im.width)),
                           Image.LANCZOS)
        im.save(dst, optimize=True)


def img(name):
    data = base64.b64encode((FIG / f"web_{name}").read_bytes()).decode()
    return f"data:image/png;base64,{data}"


CSS = """
:root{
  --paper:#f5f7f8; --panel:#ffffff; --ink:#14181f; --ink-2:#3a444f;
  --muted:#5c6672; --rule:#dde3e7; --rule-2:#eef2f4;
  --accent:#0b6fa4; --accent-soft:#e6f0f6;
  --warn:#a86000; --warn-soft:#f8efe0;
  --good:#0e6b52;
}
@media (prefers-color-scheme: dark){
  :root:not([data-theme="light"]){
    --paper:#0f1318; --panel:#161c23; --ink:#e9eef2; --ink-2:#bcc7d1;
    --muted:#8b98a6; --rule:#26303a; --rule-2:#1c242c;
    --accent:#5aaede; --accent-soft:#152530;
    --warn:#e0a44a; --warn-soft:#2a2115;
    --good:#4cb891;
  }
}
:root[data-theme="dark"]{
  --paper:#0f1318; --panel:#161c23; --ink:#e9eef2; --ink-2:#bcc7d1;
  --muted:#8b98a6; --rule:#26303a; --rule-2:#1c242c;
  --accent:#5aaede; --accent-soft:#152530;
  --warn:#e0a44a; --warn-soft:#2a2115;
  --good:#4cb891;
}

*{box-sizing:border-box}
body{
  margin:0; background:var(--paper); color:var(--ink);
  font-family:ui-sans-serif,-apple-system,"Segoe UI",system-ui,Roboto,sans-serif;
  font-size:16px; line-height:1.65;
  -webkit-font-smoothing:antialiased;
}
.wrap{max-width:1080px; margin:0 auto; padding:0 28px 96px}
.col{max-width:68ch}

h1,h2,h3{font-family:Georgia,"Iowan Old Style","Palatino Linotype",Palatino,ui-serif,serif;
  text-wrap:balance; font-weight:600; line-height:1.2; margin:0}
h1{font-size:clamp(2rem,4.4vw,3rem); letter-spacing:-.015em}
h2{font-size:clamp(1.35rem,2.4vw,1.8rem); margin-top:0}
h3{font-size:1.08rem; margin:0 0 .4rem}
p{margin:0 0 1rem}
a{color:var(--accent)}

header{border-bottom:1px solid var(--rule); padding:72px 0 34px; margin-bottom:44px}
.eyebrow{font-family:ui-monospace,"Cascadia Mono","SF Mono",Menlo,Consolas,monospace;
  font-size:.72rem; letter-spacing:.14em; text-transform:uppercase;
  color:var(--muted); margin:0 0 14px}
.sub{color:var(--ink-2); font-size:1.08rem; margin:16px 0 0; max-width:64ch}

.metrics{display:grid; grid-template-columns:repeat(auto-fit,minmax(168px,1fr));
  gap:1px; background:var(--rule); border:1px solid var(--rule);
  border-radius:3px; overflow:hidden; margin-top:34px}
.metric{background:var(--panel); padding:16px 18px}
.metric .v{font-family:ui-monospace,"Cascadia Mono","SF Mono",Menlo,Consolas,monospace;
  font-size:1.5rem; font-variant-numeric:tabular-nums; color:var(--accent); line-height:1.1}
.metric .k{font-size:.76rem; color:var(--muted); margin-top:6px; line-height:1.35}

section{margin:0 0 60px}
.rule{border:0; border-top:1px solid var(--rule); margin:0 0 26px}
.lede{color:var(--ink-2); font-size:1.02rem}

table{width:100%; border-collapse:collapse; font-size:.9rem; margin:18px 0}
.scroll{overflow-x:auto; -webkit-overflow-scrolling:touch}
th,td{text-align:left; padding:9px 12px; border-bottom:1px solid var(--rule-2); vertical-align:top}
th{font-size:.72rem; letter-spacing:.08em; text-transform:uppercase; color:var(--muted);
  font-weight:600; border-bottom:1px solid var(--rule); white-space:nowrap}
td.n,th.n{text-align:right; font-family:ui-monospace,"Cascadia Mono","SF Mono",Menlo,Consolas,monospace;
  font-variant-numeric:tabular-nums; white-space:nowrap}
tbody tr:last-child td{border-bottom:0}
.win{color:var(--accent); font-weight:600}
.old{color:var(--muted)}

figure{margin:26px 0 0; background:var(--panel); border:1px solid var(--rule);
  border-radius:3px; padding:14px}
figure img{width:100%; height:auto; display:block; border-radius:2px}
figcaption{font-size:.84rem; color:var(--muted); margin-top:12px; line-height:1.5}
figcaption b{color:var(--ink-2); font-weight:600}

.pair{display:grid; grid-template-columns:1fr 1fr; gap:1px; background:var(--rule);
  border:1px solid var(--rule); border-radius:3px; overflow:hidden; margin:20px 0}
.pair>div{background:var(--panel); padding:16px 18px}
.pair .lab{font-family:ui-monospace,monospace; font-size:.68rem; letter-spacing:.12em;
  text-transform:uppercase; color:var(--muted); margin-bottom:8px}
.pair .then .lab{color:var(--muted)}
.pair .now .lab{color:var(--accent)}
.pair p{margin:0; font-size:.92rem; color:var(--ink-2)}
@media(max-width:640px){.pair{grid-template-columns:1fr}}

.note{border-left:2px solid var(--accent); background:var(--accent-soft);
  padding:14px 18px; border-radius:0 3px 3px 0; margin:20px 0; font-size:.94rem}
.note.caution{border-left-color:var(--warn); background:var(--warn-soft)}
.note p:last-child{margin-bottom:0}
.note .lab{font-family:ui-monospace,monospace; font-size:.68rem; letter-spacing:.12em;
  text-transform:uppercase; color:var(--accent); margin-bottom:6px}
.note.caution .lab{color:var(--warn)}

.tag{display:inline-block; font-family:ui-monospace,monospace; font-size:.68rem;
  letter-spacing:.06em; text-transform:uppercase; padding:2px 7px; border-radius:2px;
  border:1px solid var(--rule); color:var(--muted); white-space:nowrap}
.tag.now{border-color:var(--accent); color:var(--accent)}
.tag.dep{border-color:var(--warn); color:var(--warn)}

ul{margin:0 0 1rem; padding-left:1.15rem}
li{margin-bottom:.45rem}
code{font-family:ui-monospace,"Cascadia Mono","SF Mono",Menlo,Consolas,monospace;
  font-size:.86em; background:var(--rule-2); padding:1px 5px; border-radius:2px}
footer{border-top:1px solid var(--rule); padding-top:22px; color:var(--muted); font-size:.85rem}
:focus-visible{outline:2px solid var(--accent); outline-offset:2px}
"""


ensure_web_copies()


def metric(v, k):
    return f'<div class="metric"><div class="v">{v}</div><div class="k">{k}</div></div>'


def pair(then, now):
    return (f'<div class="pair"><div class="then"><div class="lab">Before</div>'
            f'<p>{then}</p></div><div class="now"><div class="lab">After</div>'
            f'<p>{now}</p></div></div>')


def figure(name, caption):
    return (f'<figure><img src="{img(name)}" alt="">'
            f'<figcaption>{caption}</figcaption></figure>')


HTML = f"""<title>Lens CNN — Assessment</title>
<style>{CSS}</style>
<div class="wrap">

<header>
  <p class="eyebrow">Gravitational lensing CNN &middot; assessment</p>
  <h1>What the network does now, and what it did before</h1>
  <p class="sub">A measured comparison against the original model, an account of what
  changed and why, and an honest read of where it still fails. Every figure is
  generated from the trained network; every number is reproducible from the
  repository.</p>

  <div class="metrics">
    {metric("1.98&times;", "better precision than the original architecture, same data, same protocol")}
    {metric("0.226&Prime;", "Einstein-radius error, against a 0.598&Prime; null model")}
    {metric("0.890", "calibration z-std &mdash; quoted error bars are honest")}
    {metric("61", "tests, from zero")}
  </div>
</header>

<section class="col">
  <h2>The short version</h2>
  <hr class="rule">
  <p class="lede">The original model could not have worked, and not because of the
  network. Its lens coordinates were wrong by up to 700 arcseconds, its candidate
  search ran over blank sky, nineteen of its test images were byte-identical
  copies of training images, and its simulated arcs were ten to thirty times
  larger than any real galaxy lens.</p>

  <p>Those are data faults, not architecture faults, so fixing the network alone
  would have changed nothing. The rebuild addressed the data first and the model
  second. The result is a network that recovers Einstein radii to 0.226 arcsec
  with calibrated uncertainties, and that has been checked against measurements
  made by other people rather than only against its own simulator.</p>

  <p>It also still fails in one specific and well-understood way, described at
  the end.</p>
</section>

<section>
  <div class="col">
    <h2>How much better, measured properly</h2>
    <hr class="rule">
    <p class="lede">The original architecture was never evaluated fairly &mdash; its
    training data was broken, so its published numbers measured the ground truth,
    not the network. To get a real comparison the old trunk was ported forward and
    trained on the <em>current</em> data, with identical heads, loss, optimiser,
    augmentation and schedule. The only variable is the architecture.</p>
  </div>

  <div class="scroll">
  <table>
    <thead><tr>
      <th>Measured on the same 651 held-out systems</th>
      <th class="n">Original trunk</th><th class="n">Current</th><th class="n">Change</th>
    </tr></thead>
    <tbody>
      <tr><td>Einstein-radius RMSE</td><td class="n old">0.4031&Prime;</td>
          <td class="n win">0.2259&Prime;</td><td class="n">1.78&times; better</td></tr>
      <tr><td>Precision (bias-subtracted scatter)</td><td class="n old">0.3996&Prime;</td>
          <td class="n win">0.2021&Prime;</td><td class="n">1.98&times; better</td></tr>
      <tr><td>Skill vs &ldquo;always predict the mean&rdquo;</td><td class="n old">32.6%</td>
          <td class="n win">62.2%</td><td class="n">+29.6 pts</td></tr>
      <tr><td>Correlation with truth</td><td class="n old">0.803</td>
          <td class="n win">0.927</td><td class="n">&mdash;</td></tr>
      <tr><td>Detection ROC AUC</td><td class="n old">0.653</td>
          <td class="n win">0.843</td><td class="n">&mdash;</td></tr>
      <tr><td>Trainable parameters</td><td class="n old">548,611</td>
          <td class="n win">493,667</td><td class="n">10% fewer</td></tr>
      <tr><td>Converged at epoch</td><td class="n old">36 (early-stopped)</td>
          <td class="n win">66</td><td class="n">&mdash;</td></tr>
    </tbody>
  </table>
  </div>

  <div class="col">
    <div class="note">
      <div class="lab">The point</div>
      <p>Nearly twice the precision with <em>fewer</em> parameters. The old trunk
      spent 96% of its capacity in a single dense layer mapping a fixed spatial
      grid; it plateaued and early-stopped 30 epochs before the current model
      stopped improving.</p>
    </div>
  </div>
</section>

<section>
  <div class="col">
    <h2>What changed, and why each change was needed</h2>
    <hr class="rule">
  </div>

  <div class="col"><h3>Coordinates</h3></div>
  {pair("Lens positions hand-entered, wrong by 23&Prime; to 700&Prime;. Cutouts were 101&Prime; wide, so most &ldquo;confirmed lens&rdquo; images did not contain the lens. A stack of all 19 shows no central source at all.",
        "Catalogue pulled programmatically from VizieR. 70 grade-A systems at verified positions, with published Einstein radii and axis ratios that also calibrate the simulator.")}

  <div class="col"><h3>The simulated lenses</h3></div>
  {pair("A white arc drawn with <code>ImageDraw.arc</code>, radius 18&ndash;45 px &mdash; an Einstein radius of 7&ndash;18&Prime;, larger than most galaxy clusters and 10&ndash;30&times; the real median.",
        "A S&eacute;rsic source ray-traced through a singular isothermal ellipsoid with external shear, supersampled 3&times; and convolved with the survey PSF. Verified against the analytic isothermal magnification ratio.")}

  <div class="col"><h3>The negatives</h3></div>
  {pair("Blank sky from uniformly random coordinates. &ldquo;Detect blue flux near a galaxy&rdquo; was a winning strategy that would flood a real search with false positives.",
        "Each galaxy contributes a matched pair &mdash; same background, with and without an arc. Half the negatives get an <em>unlensed</em> blue companion drawn from the same colour and brightness distributions, leaving lensing morphology as the only usable signal.")}

  <div class="col"><h3>Image data</h3></div>
  {pair("8-bit JPEG cutouts the service had already asinh-stretched. Sky at ~55 DN with a 20 DN spread, so a realistic arc was a 0.75&sigma; feature &mdash; below the noise before the network saw it.",
        "FITS, float32, linear flux. Peak-to-noise of 50&ndash;100 on the same fields. The identical arc becomes a 5&ndash;10&sigma; feature.")}

  <div class="col"><h3>Evaluation</h3></div>
  {pair("No validation set was ever read. Nineteen test images were byte-identical to training images. The &ldquo;real&rdquo; test compared Hubble images of lenses against SDSS images of non-lenses &mdash; measuring telescope, not lensing.",
        "Parents assigned to one split by a stable hash, asserted at build time. Confirmed lenses held out entirely. Every metric carries a bootstrap or Wilson interval.")}
</section>

<section>
  <div class="col">
    <h2>Features the network gained</h2>
    <hr class="rule">
  </div>
  <div class="scroll">
  <table>
    <thead><tr><th>Capability</th><th>What it does</th><th class="n">Cost</th></tr></thead>
    <tbody>
      <tr><td><span class="tag now">New</span> Per-object uncertainty</td>
          <td>A second regression output predicts log-variance, trained by Gaussian
          negative log-likelihood. The network states its own error bar for every
          prediction rather than inheriting one global RMSE.</td>
          <td class="n">+129 params</td></tr>
      <tr><td><span class="tag now">New</span> Test-time augmentation</td>
          <td>Averages the eight dihedral views. Lensing has no preferred
          orientation, so the invariance is exact rather than assumed; the spread
          across views folds into the error bar.</td>
          <td class="n">8&times; inference</td></tr>
      <tr><td><span class="tag now">New</span> Einstein-radius regression</td>
          <td>The original was classification only. The current model measures a
          physical quantity, which is what the research question needs.</td>
          <td class="n">shared trunk</td></tr>
      <tr><td><span class="tag now">New</span> Second detection model</td>
          <td>Detection and regression want different trade-offs; one model served
          both badly. A separate checkpoint selected on AUC recovered Huang+2021
          from 0.421 to 0.740.</td>
          <td class="n">one extra run</td></tr>
      <tr><td>Global average pooling</td>
          <td>Replaces the dense layer that held 96&ndash;97% of the old capacity.
          Removes the hard dependence on input size and adds translation tolerance.</td>
          <td class="n">&minus;54k params</td></tr>
      <tr><td>D4 augmentation</td>
          <td>An exact 8&times; data multiplier from a symmetry the problem genuinely
          has. The original used none.</td>
          <td class="n">free</td></tr>
      <tr><td>asinh stretch</td>
          <td>Re-stretches per stamp in units of local sky noise, so the faint
          regime where arcs live occupies most of the input range instead of the
          bottom few percent.</td>
          <td class="n">free</td></tr>
    </tbody>
  </table>
  </div>
</section>

<section>
  <div class="col">
    <h2>Parameters that were tuned, and what they were before</h2>
    <hr class="rule">
  </div>
  <div class="scroll">
  <table>
    <thead><tr><th>Setting</th><th class="n">Was</th><th class="n">Now</th><th>Reason</th></tr></thead>
    <tbody>
      <tr><td>Loss</td><td class="n old">sigmoid + BCELoss</td><td class="n">BCEWithLogits + Gaussian NLL</td>
          <td>Numerically stable at the tails, where a rare-object search operates</td></tr>
      <tr><td>Optimiser</td><td class="n old">Adam, constant 1e&minus;3</td><td class="n">AdamW 3e&minus;4, cosine</td>
          <td>Weight decay and annealing; the constant rate never settled</td></tr>
      <tr><td>Epochs</td><td class="n old">15, fixed</td><td class="n">70, early stop at 18</td>
          <td>The old run saved whatever the last epoch produced</td></tr>
      <tr><td>Model selection</td><td class="n old">last epoch</td><td class="n">best validation &theta;<sub>E</sub> RMSE</td>
          <td>No validation signal existed before</td></tr>
      <tr><td>Input size</td><td class="n old">256 px resized to 100</td><td class="n">64 px, native scale</td>
          <td>Resampling an 8-bit JPEG destroyed the arcs; a real 1.2&Prime; ring became ~2 px</td></tr>
      <tr><td>Dropout</td><td class="n old">0.5 on a flat vector</td><td class="n">0.3, Dropout2d on features</td>
          <td>Dropping whole channels regularises a convolutional stack</td></tr>
      <tr><td>&theta;<sub>E</sub> loss weight</td><td class="n old">&mdash;</td><td class="n">10.0 (regression) / 1.0 (detection)</td>
          <td>The NLL reaches &minus;1.5 and swamps a BCE of ~0.5 if left equal</td></tr>
      <tr><td>Training positives</td><td class="n old">1,500 drawn arcs</td><td class="n">3,141 ray-traced</td>
          <td>Three independent arc realisations per parent galaxy</td></tr>
    </tbody>
  </table>
  </div>
</section>

<section>
  <div class="col">
    <h2>The evidence</h2>
    <hr class="rule">
    <p class="lede">All six figures come from the trained network on held-out data.</p>
  </div>

  {figure("fig1_examples.png",
    "<b>What the network sees.</b> Top: simulated lenses spanning the sampled Einstein-radius "
    "range. Middle: the <em>same galaxy</em> with an unlensed blue companion instead &mdash; matched "
    "on colour and brightness, so only lensing morphology separates the rows. Bottom: real SLACS "
    "lenses, identically processed. The real systems show no visible arc, which is the honest "
    "reason the real-data test fails.")}

  {figure("fig2_theta_recovery.png",
    "<b>Einstein-radius recovery.</b> The colour gradient across the 1:1 line is the result: "
    "high-ellipticity systems (yellow) sit above, low-ellipticity (dark) below. RMSE 0.226&Prime; "
    "against a 0.598&Prime; null model.")}

  {figure("fig3_mass_vs_ellipticity.png",
    "<b>The research result.</b> Left, precision; right, accuracy. Mass bias runs from &minus;11.1% "
    "at low ellipticity to +30.1% at high, monotonic with separated intervals. The network "
    "underestimates mass for round lenses and overestimates for flattened ones.")}

  {figure("fig4_calibration.png",
    "<b>The error bars are honest.</b> Standardised residuals against a unit Gaussian, and observed "
    "coverage against nominal. Median predicted &sigma; is 0.224&Prime; against an actual RMSE of "
    "0.226&Prime; &mdash; agreement to within 1%.")}

  {figure("fig6_precision.png",
    "<b>Two things about precision.</b> Left: RMSE (grey) traces the bias curve and hides the real "
    "trend; bias-subtracted scatter (blue) resolves it at 1.61&times;. Right: because &sigma; is "
    "calibrated, cutting on it selects a high-precision subsample &mdash; keeping half the systems "
    "nearly halves the error.")}

  {figure("fig5_literature.png",
    "<b>Checked against other people&rsquo;s measurements.</b> Left: velocity dispersions measured "
    "spectroscopically predict Einstein radii measured from imaging, via the isothermal relation "
    "&mdash; both axes real data, median ratio 1.105. Right: the network on those same real images, "
    "a flat band. It is returning its prior, not measuring.")}
</section>

<section>
  <div class="col">
    <h2>Where it still fails</h2>
    <hr class="rule">
  </div>
  <div class="scroll">
  <table>
    <thead><tr><th>Limitation</th><th>What would fix it</th><th class="n">Blocked on</th></tr></thead>
    <tbody>
      <tr><td><b>Cannot measure real SLACS lenses.</b> Correlation with published
          &theta;<sub>E</sub> is +0.188; predictions cluster near the training prior.</td>
          <td>Nothing in the model. SLACS was selected <em>spectroscopically</em>, so its
          arcs sit near the noise floor of this imaging. Benchmark against an
          imaging-selected sample instead &mdash; Huang+2021 is already downloaded.</td>
          <td class="n"><span class="tag">data, not model</span></td></tr>
      <tr><td><b>Trained only on simulations.</b> The simulator and the network share
          every assumption, so agreement between them proves consistency, not truth.</td>
          <td>Fine-tune on confirmed imaging-selected lenses, or add a domain-adaptation
          term. The three real-lens test sets currently bound the gap rather than
          closing it.</td>
          <td class="n"><span class="tag dep">needs labelled real lenses</span></td></tr>
      <tr><td><b>A systematic mass bias with ellipticity</b> &mdash; the headline result,
          but also a defect if you want accurate masses.</td>
          <td>Partly irreducible: &ldquo;the Einstein radius&rdquo; is convention-dependent for a
          non-circular lens. The rest could be reduced by having the network also
          predict the axis ratio, giving it a route to disentangle the two.</td>
          <td class="n"><span class="tag now">tractable now</span></td></tr>
      <tr><td><b>Precision limited by source position.</b> Within high-ellipticity
          systems, those with the source far off-axis scatter 1.88&times; more.</td>
          <td>Physical, not fixable by training: a source outside the caustic produces
          no counter-image, so the ring radius is barely constrained. The network already
          widens &sigma; correctly on these &mdash; cut on &sigma; to select against them.</td>
          <td class="n"><span class="tag">physics</span></td></tr>
      <tr><td><b>Deflector mass is not tied to its light.</b> Einstein radius is drawn
          independently of host luminosity, so a few simulations pair an implausibly
          large ring with a faint galaxy.</td>
          <td>Condition &theta;<sub>E</sub> on the host&rsquo;s measured brightness, or sample
          from a velocity-dispersion&ndash;luminosity relation.</td>
          <td class="n"><span class="tag now">tractable now</span></td></tr>
      <tr><td><b>Flux is added in observed-frame linear units</b> without modelling
          the deflector&rsquo;s own light profile subtraction.</td>
          <td>Model and subtract the deflector before injection, as real lens-finding
          pipelines do.</td>
          <td class="n"><span class="tag now">tractable now</span></td></tr>
    </tbody>
  </table>
  </div>

  <div class="col">
    <div class="note caution">
      <div class="lab">Worth stating plainly</div>
      <p>Two results reported confidently during development did not survive
      re-testing: a precision trend that vanished when the sample tripled, and
      detection figures quoted from a stale checkpoint. Both are corrected. The
      ellipticity&ndash;bias result has now survived a 3&times; data increase, a swapped
      redshift assumption, and a regression-to-the-mean control &mdash; which is why
      it is the one to build on.</p>
    </div>
  </div>
</section>

<section class="col">
  <h2>Current assessment</h2>
  <hr class="rule">
  <p><b>As a measuring instrument on simulated data:</b> sound. It recovers Einstein
  radii with 62% skill over a null model, its stated uncertainties are calibrated to
  within 1%, and precision can be traded against sample size using the network&rsquo;s own
  &sigma;. The physics underneath it validates against published measurements to 10%.</p>

  <p><b>As a lens finder on real sky:</b> usable but unproven. Detection reaches 0.740
  AUC on an imaging-selected sample and 0.951 on simulations, but a search over 227
  held-out galaxies correctly returned nothing, so it has not yet been shown to find a
  lens nobody had found.</p>

  <p><b>As a mass estimator for real lenses:</b> not yet. That is a data limitation
  with a clear route through it, not a flaw in the network.</p>
</section>

<footer class="col">
  <p>Generated from the trained checkpoints on the held-out test split. 61 tests
  passing. Reproduction commands, per-object predictions and machine-readable
  reports are in the repository under <code>docs/</code> and <code>reports/</code>.</p>
</footer>

</div>
"""

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(HTML, encoding="utf-8")
print(f"{OUT.relative_to(ROOT)}  ({OUT.stat().st_size/1024/1024:.2f} MB)")
