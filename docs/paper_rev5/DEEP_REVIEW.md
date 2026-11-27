GLASS v2.3 Deep Review and Improvement Plan
Nov 24, 2026 · @Manan Mathur
v2.3 is sound on resolved arcs but loses lenses that are faint, small or behind a bright galaxy, and re-averaging the models we have does not help. The next gains have to come from new information: a pretrained backbone, realistic sources, a deflector-subtracted view, and the SDSS spectra every candidate already has.
Where v2.3 stands
v2.3 finds 69.5% of the 407 imaging-selected Huang+21 lenses at a 1% false-positive rate on ordinary galaxies (matched AUC 0.922), and its probabilities are well calibrated (error 0.015 on validation, 0.022 on test). Its misses and false alarms are not random: they concentrate where the imaging carries the least lensing signal.
Weak spot
Evidence (v2.3 test results)
Likely cause
Faint arcs
Huang lenses in the faintest quarter of arc S/N: 48% found, against 77-83% in the other quarters. Simulated arcs below S/N 5: 6% found.
Ground-based depth: the arc sits at the noise level
Small Einstein radius
Smallest quarter of Huang lenses (about 1.35"): 50% found, against 95% for the largest (about 2.8"). SLACS (median 1.17"): 10.3%.
1.2" seeing blends the arc into the galaxy
Bright deflectors
Brightest quarter of deflector cores: 57% found, against 90% for the faintest (Spearman -0.40).
The galaxy's own light swamps the arc; the network never sees a galaxy-subtracted view
Look-alikes
Of the negatives above the 1% threshold: 29% unlensed companions, 28% spirals, 16% point sources. Spirals: 6.2% flagged.
Compact blue blobs and spiral arms resemble small arcs at this resolution
Lensed quasars
CASTLES matched AUC 0.781, below simple hand-made features (0.846)
Training against point sources (the v2.3 change) also suppresses quasar images
One-image configurations
Huang lenses the network itself classes as a single image: 32% found
A lone blue blob is ambiguous without a counter-image
The physical outputs are useful only for the Einstein radius on simulations (RMS 0.37", r = 0.86). On real SLACS lenses it has no skill (r = 0.20), and axis ratio, ellipticity and shear are not measured (r of 0.34 or below).
The evaluation has its own limits. The test stamps have been reused across releases, CASTLES has only 12 quasars, and the real training lenses and the Huang test lenses both come from earlier CNN searches of the same imaging.
Trade-offs in the current design
Most choices in v2.3 bought a measured gain at a known cost; the two that cost the most are the real training lenses (they bias the Huang test) and the point-source sampling (it costs quasars).
Choice
What it bought
What it costs
Real catalogue lenses in training
+0.25 matched AUC on Huang lenses over the simulation-only model (0.922 vs 0.675)
Learns the selection of earlier CNN searches, so the Huang test is not fully independent
Point-source look-alikes sampled 3x
Point sources flagged 8.4% to 3.5%
Lensed quasars worse (CASTLES AUC vs plain galaxies down 0.076)
90 epochs
+5.8 points of real lenses found (validation)
1.5x training time
Three-member ensemble with 8-view averaging
Stable scores (seed SD 0.004)
24 forward passes per stamp: 103 ms on CPU, 6.5 ms on GPU
Floor-free input stretch
Scores exactly unchanged under flux and colour scaling
None found
Deflector-matched evaluation
Removes the free AUC a deflector-only model gets (0.83 on plain galaxies)
Fewer effective negatives (about 300)
64 x 64 pixel input (16.8")
Fast; covers Einstein radii up to 3.5"
No wider context (groups, clusters, environment)
g, r, z bands from DR9
Whole DR9 footprint
No i band (DR10 south only), no infrared
Single Sérsic source per lens
Simple and controllable
Real sources are clumpy; part of the simulation-to-real gap
What the field does now (2024-2026)
The two largest gains reported recently come from committees of networks that saw different data, and from fine-tuning models pretrained on large galaxy-image collections; both fit GLASS. Exotic architectures matter less than either.
Approach
Where
Reported result
Fit for GLASS
Committee of networks trained on different data
HOLISMOKES XI (Cañameras et al. 2024); Euclid Q1 Bayesian ensemble
The strongest single gain in HOLISMOKES XI; the Euclid ensemble is purer and more complete than any member (52% purity at 50% completeness)
High, but the members must differ in data or architecture. Averaging v2.2 with v2.3 did not help (same data)
Pretrained galaxy model, fine-tuned (Zoobot ConvNeXt)
Euclid Q1 lens finding
Best of the networks tested: 143 likely lenses in the top 1,000 of a million galaxies
High: weights are pretrained on Galaxy Zoo images including DECaLS, our imaging; ConvNeXt-Nano trains on one gaming GPU
Vision transformer from DINOv2
AstroVink (Euclid Q1)
AUC 0.994 after retraining; 109 of 110 lenses in its top 300
Medium: heavier, needs more GPU time and data
ResNet + EfficientNet ensemble on Legacy Surveys
Storfer et al. 2024, Inchausti et al. 2025
3,868 new candidates over the series; all 51 imaged with HST were lenses (Huang et al. 2025)
The benchmark for our imaging and target population
Realistic sources and PSFs in the simulations
HOLISMOKES: real HSC deflectors with Hubble Ultra Deep Field sources
Near-perfect invariance to image quality with realistic PSFs
High: aims straight at our simulation-to-real gap (simulation-only AUC 0.675)
Simulation-to-real domain adaptation
Domain adaptation for lens finding
Recovers much of the loss when moving from simulated to real data
Medium: most relevant to the simulation-only research question
Rotation-equivariant CNNs
HOLISMOKES XI; Schaefer et al. 2018
Mixed: lower completeness at zero contamination than ResNets in HOLISMOKES XI
Low: our 8-view averaging already gives the symmetry
Spectroscopic lens search in fibre spectra
GaSNets (BOSS/eBOSS); DESI Single Fiber Lens Search
4,110 candidates from background [O II] in DESI galaxy spectra
High: finds small lenses that imaging cannot resolve, from public spectra
Neural lens modelling with uncertainties
HOLISMOKES IX; HSC study
Einstein radius to 10-20%, with systematic errors beyond the quoted ones
Medium: our radius works on simulations, not yet on real lenses
Conformal calibration of thresholds
Gravitational-wave searches
A guaranteed false-positive rate
Low effort, modest value: our thresholds already transfer well
Three inexpensive tricks from HOLISMOKES XI also helped there: random shifts of the stamp (GLASS has them), a square-root stretch that brightens faint arcs (GLASS uses asinh), and adding bands.
From image to confirmed lens
A system becomes a lens in the catalogues only after independent evidence beyond the discovery image, usually two redshifts on one line of sight or high-resolution imaging; GLASS covers the first four steps and can add steps 5 and 6 without a telescope.
1.  Imaging. Legacy Surveys cutouts of SDSS-selected massive galaxies. Have.
2.  Ranking. GLASS gives each galaxy a calibrated probability and the false-positive rate at that score. Have.
3.  Automatic vetting. Artefact and out-of-distribution flags. Have. Cross-matching with known lenses (SLED, Huang, Storfer, Euclid catalogues) so known systems are not claimed as new. To add.
4.  Visual grading. Two or more independent graders, A/B/C/X, with hidden known lenses and galaxies to measure each grader. Pilot done: your grades separate lenses from galaxies with AUC 0.88 and 0.83 (0.93 together). An expert grader would strengthen any claim.
5.  Lens modelling. Fit a lens model (for example with lenstronomy) to the image: a real lens predicts the positions and brightness of its counter-images. To add: strong supporting evidence, not proof.
6.  Spectroscopy. Two redshifts on one line of sight are close to conclusive. Every galaxy in our search has an SDSS spectrum, and part of the sky has DESI spectra. To build (next section).
7.  Follow-up observations. Hubble, Euclid or deep ground imaging resolves the arc; a spectrum of the arc itself gives the source redshift. Needs telescope time, through a professor or a team.
8.  Publication. Candidates and their grades go in the paper; once confirmed, a system enters the lens catalogues as a confirmed lens.
Can GLASS emulate spectroscopy?
No network can emulate a spectrum from our images, but GLASS can do what the spectroscopic searches do with spectra that already exist, at no telescope cost.
Why emulation fails. A spectrum confirms a lens by showing light from two different redshifts on one line of sight: the deflector's absorption lines, and emission lines such as [O II] 3727 Å, Hβ or [O III] 5007 Å from a galaxy behind it. Three broad bands (g, r, z) give at best a photometric redshift, and for a faint arc blended with a bright deflector that estimate is unreliable. A network trained to output “spectroscopically confirmed” would only learn which images resemble confirmed lenses, which is what GLASS already does. It would add no independent evidence.
What we can do instead. SLACS (Bolton et al. 2006, 2008) found most of its lenses this way, and BELLS repeated it with BOSS. Every galaxy in our parent catalogue has an SDSS redshift, so each has an archived spectrum taken through a fibre 3″ across (2″ for BOSS). A background galaxy within about 1.5″ of the centre puts some of its light into that fibre. Those are the small-Einstein-radius lenses that our imaging cannot resolve and that SLACS is full of. The method:
1.  Download the spectrum and SDSS's own best-fit galaxy model for each candidate.
2.  Subtract the model and search the residual for emission lines.
3.  Accept a background galaxy only if two or more lines (or the resolved [O II] doublet) agree on one redshift greater than the deflector's.
4.  Check the method on known lenses before trusting it: it should recover SLACS grade-A lenses, and should fire rarely on plain galaxies from our training set (the false-alarm rate).
DESI's first data release adds spectra through 1.5″ fibres for part of the sky. The DESI Single Fiber Lens Search used this route to find 4,110 candidates.
What it would give the paper. A ranked list in which some candidates carry two redshifts. That is the strongest evidence possible without new observations, and it would let the mass estimate use a measured source redshift. It also widens the population GLASS covers: the imaging network handles large separations, and the spectra handle small ones. A residual line alone is still only a candidate, until high-resolution imaging shows that the second galaxy is lensed rather than merely behind.
Experiments already run
The cheap ideas have mostly been tested. What remains needs new data or a different kind of model, not more of the same network. All numbers below are differences on the validation set, paired, with 95% bootstrap intervals; “pts” means percentage points at the 1% false-positive threshold.
Change
Effect
Decision
Train 90 epochs instead of 40
Real lenses found +5.8 pts (1.1 to 9.9); simulated lenses +3.4 pts
Adopted in v2.3
Three times more point-source negatives
Point sources flagged −3.1 pts (−6.4 to −0.9)
Adopted in v2.3
Both together (v2.3)
Real lenses found +7.7 pts (3.3 to 12.4); matched AUC +0.009
Adopted as default
Wider network
At epoch 51: selection score 0.567 vs 0.603 for the standard network, Einstein-radius error 1.2″ vs 0.42″, about 35% slower per epoch
Dropped (stopped by the crashes; no lead to justify finishing)
Average v2.2 and v2.3 (six members)
Simulated galaxy lenses −2.5 pts (−4.1 to −0.4); point sources flagged +2.0 pts; quasars +3.8 pts (not significant)
Rejected
Five shifted crops per view
Matched AUC +0.001; nothing else moves
Rejected: five times the compute for nothing
Model G (normalisation fix), re-run
Matched AUC on real lenses 0.50 → 0.66; simulated AUC 0.943 → 0.988
Reproduced; in the paper
The six-member result is the important negative. The literature's committees help because their members learned from different data or with different architectures. Two GLASS releases trained on the same stamps make the same mistakes, so averaging them only dilutes the better one.
Ranked plan
Work in this order. The first three steps give the paper its first candidates and its first independent evidence, and they need no new training. The model changes come after, because each needs hours of GPU time and has to win the same paired validation test as v2.3 before it is adopted.
#
Step
Weakness it targets
Cost
Needs
1
Search the ~11,200 parent galaxies never used in training, then a second grading round on the top ~50 with hidden controls
No candidate yet; the title depends on one
Download 3-8 h; scoring minutes
Your approval of ~1.2 GB of cutouts; about 30 minutes of grading each
2
Spectroscopic residual search on SDSS spectra, validated on SLACS and plain galaxies
Small Einstein radii (50% found); no second redshift
1-2 days of coding; CPU only
Approval of ~0.2 GB of spectra
3
Cross-match candidates with known-lens catalogues (SLED, Storfer, Euclid Q1)
Claiming a known lens as new
Under an hour
Small public tables
4
Conformal threshold: a guaranteed false-positive rate on plain galaxies
Thresholds tested on only 227 held-out galaxies
Under an hour
Nothing
5
Fine-tune Zoobot ConvNeXt-Nano as a fourth, different member
The committee gain needs a member that learned differently
~1 day; several GPU hours
pip install zoobot and its weights
6
Add a deflector-subtracted channel (smooth model of the galaxy removed)
Bright deflectors (57% found) and faint arcs (48%)
Fitting code plus a retrain
Nothing new
7
Realistic background sources from Hubble images instead of single Sérsic profiles
Simulation-to-real gap (simulation-only AUC 0.675)
Several days; retrain
A real-galaxy image library (size confirmed before asking)
8
Quasar specialist: a member, or a gated branch, for point-like images
v2.3 lost ground on lensed quasars to suppress point sources
Retrain
Nothing new
9
Lens models of the graded candidates (lenstronomy)
Grading is subjective
Hours per candidate
pip install lenstronomy
Not recommended. Rotation-equivariant layers (the 8-view averaging already supplies the symmetry, and the evidence is mixed), a bigger CNN (the wide run had no lead), more epochs beyond 90 (unproven, and every hour of training risks another crash), and averaging GLASS releases (tested; it hurts).
What success looks like. At least one candidate graded A or B by both of you, not in any known-lens catalogue, with a lens model that reproduces its counter-image. A second redshift in its SDSS spectrum would make it a strong candidate worth a telescope proposal.
What I need from you
One word starts steps 1 to 4: reply start and I will download, search, build the spectroscopy check and report back with a grading set.
• Downloads covered by “start”: Legacy Surveys cutouts for ~11,200 galaxies (~1.2 GB, 3-8 hours, from the Legacy Surveys cutout service), and SDSS spectra for the SLACS lenses, ~500 control galaxies and the top ~300 candidates (~0.2 GB, from SDSS's public archive). Nothing else is installed or downloaded until you approve it.
• Later, separately: pip install zoobot with its pretrained weights (step 5), and a real-galaxy image library (step 7). I will give exact sizes when we get there.
• Machine: keep the laptop plugged in and awake during the download and any training. I will run at most one training job at a time and watch memory, given the two earlier crashes.
• Grading round 2: both of you, about 50 stamps with hidden controls, about 30 minutes each. An expert grader (a professor or a lensing researcher) would make any claim much stronger. That person would also be the route to telescope time and to an arXiv endorsement.
• From Vihaan: the ablation record files (run_ablation.py, run_statistics.json, gradcam.py, plot_gradcam.py, gradcam_selection.csv, gradcam_scores.json), so that the repository holds them.
• Still open, your decision: the licence, and whether the title stays as it is once the search is done.
Sources
Found by web search in November 2026. Check each one before citing it in the paper.
Imaging lens searches
• Euclid Q1 Strong Lensing Discovery Engine A: system overview and lens catalogue
• Euclid Q1 Discovery Engine C: finding lenses with machine learning
• Euclid Q1 Discovery Engine E: ensemble classification
• Euclid Q1 AstroVink: a vision transformer lens finder
• HOLISMOKES XI: evaluation of supervised networks for ground-based lens searches
• Storfer et al.: new strong lenses from DESI Legacy Imaging Surveys DR9
• Inchausti et al. 2025: Legacy Surveys DR10 lens search
• Huang et al. 2025: Hubble imaging of DESI Legacy Surveys candidates
• Schaefer et al.: deep CNNs as strong lens detectors
• Stein et al.: mining for strong lenses with self-supervised learning
• Domain adaptation in gravitational lens finding
Spectroscopic lens searches
• GaSNets I: lens candidates in eBOSS spectra with deep learning
• DESI Single Fiber Lens Search I: four thousand spectroscopically selected candidates
• Pair-wise spectroscopic lens search in DESI DR1
Modelling, simulation and calibration
• HOLISMOKES IX: neural network lens modelling
• Neural network lens parameters for Hyper Suprime-Cam lenses
• SLSim: a strong-lensing population simulation package
• Conformal prediction for calibrating gravitational-wave searches
Data and tools
• Zoobot pretrained models
• DESI public data access