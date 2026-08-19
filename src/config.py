"""
Single source of truth for image geometry, paths and survey parameters.

Every module imports from here. Previously the image size was hard-coded in
four places with three different values (100 in preprocess.py, 128 in
resize_castles_to_test.py, 12*12 baked into the CNN's fc1 layer), which meant
changing it silently broke the model.
"""

import os

# ----------------------------------------------------------------------------
# Imaging source
# ----------------------------------------------------------------------------
# The project originally pulled SDSS DR16 JPEG cutouts from SkyServer. Two
# reasons to move to the DESI Legacy Imaging Surveys viewer:
#
#   1. SDSS seeing is ~1.4" FWHM. The SLACS lenses have a median Einstein
#      radius of 1.17", so the entire lensed image sits inside one seeing disc
#      and is unresolvable in principle, not just in practice. Legacy DR9 is
#      ~1.1-1.2" seeing at 0.262"/px and roughly 2 magnitudes deeper, which is
#      the difference between "arc is a marginal bump" and "arc is resolved".
#   2. skyserver.sdss.org has been unreachable (read timeouts on DR16/17/18).
#      The Legacy viewer also serves SDSS imagery via layer="sdss" if a
#      like-for-like SDSS comparison is ever wanted.
#
# Set CUTOUT_LAYER to "sdss" to reproduce the original data source.
#
# We pull FITS, not JPEG. The jpeg-cutout endpoint returns 8-bit RGB that the
# service has already asinh-stretched: sky lands near 55 DN with a ~20 DN MAD,
# so a deflector peaks at only ~7.5 sigma above sky and a realistic arc at 10%
# of that is 0.75 sigma -- under the noise before the network sees it. The same
# field in FITS gives peak/noise of 50-100. See docs/REVIEW finding F2.
CUTOUT_BASE_URL = "https://www.legacysurvey.org/viewer/fits-cutout"
CUTOUT_LAYER = "ls-dr9"

# ----------------------------------------------------------------------------
# Survey geometry
# ----------------------------------------------------------------------------

# Legacy Survey pixel scale, arcsec/pixel. Cutouts MUST be requested at the
# native scale so that stamps are never resampled: interpolating an 8-bit JPEG
# destroys the low-surface-brightness arcs we are trying to detect. The old
# pipeline resized 256 px stamps down to 100 px, which shrank a real 1.2"
# Einstein ring to about two pixels.
PIXEL_SCALE = 0.262

# Typical Legacy Survey delivered image quality, arcsec FWHM. Used to
# PSF-convolve simulated arcs so they are blurred exactly as much as a real
# one would be.
PSF_FWHM_ARCSEC = 1.2

# Stamp size fed to the network, in native pixels.
#   64 px x 0.262"/px = 16.8" field of view.
# A SLACS-like lens (Einstein radius ~1.2") spans ~9 px across the ring, and
# the rest of the stamp is context: neighbouring objects the network needs in
# order to reject blends, mergers and star/galaxy pairs that mimic arcs.
IMAGE_SIZE = 64

# Size of the cutouts stored on disk, 25.2". Larger than IMAGE_SIZE so that
# random translation augmentation can crop without padding.
CUTOUT_SIZE = 96

# ----------------------------------------------------------------------------
# Einstein radius distribution
# ----------------------------------------------------------------------------
# SLACS SIE fits (Bolton et al. 2008, VizieR J/ApJ/682/964, table 5, column
# bSIE): N=63, mean 1.20", median 1.17", sigma 0.26", range 0.69"-1.78".
#
# We train on a lognormal that covers that range but extends further out, to
# 2.8". SLACS was selected spectroscopically -- from residual emission lines in
# fibre spectra -- so it is biased toward small Einstein radii that an imaging
# search cannot resolve in the first place. An imaging search over Legacy-depth
# data recovers systems out to several arcsec, and training only on the SLACS
# range would leave the network with no examples of the systems it is most
# likely to actually find. Completeness is reported as a function of theta_E so
# the two regimes stay distinguishable.
THETA_E_MEDIAN = 1.35
THETA_E_LOGSIGMA = 0.35
THETA_E_MIN = 0.70
THETA_E_MAX = 2.80

# Lens axis ratio, same source (qSIE): median 0.79, sigma 0.11.
LENS_Q_MEAN = 0.78
LENS_Q_STD = 0.11
LENS_Q_MIN = 0.40
LENS_Q_MAX = 0.95

# ----------------------------------------------------------------------------
# Sampling mode
# ----------------------------------------------------------------------------
# "survey"  -- draw theta_E and q from the observed SLACS distributions. Right
#              when the question is "what would this find on the sky", because
#              the training set then matches the population being searched.
#
# "uniform" -- draw both uniformly across their full ranges. Right when the
#              question is "how does performance depend on theta_E and q",
#              because a controlled experiment needs even coverage of its
#              independent variables. Under "survey" sampling the extreme
#              ellipticity bins would hold a handful of systems each and their
#              error bars would swamp any trend.
#
# This is an experimental-design choice, not a realism claim: the uniform
# dataset is deliberately unrepresentative of the sky so that the dependence
# being measured is resolvable.
SAMPLING = "uniform"

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _p(*parts):
    return os.path.join(PROJECT_ROOT, *parts)


# Raw sky cutouts, one directory per provenance.
GALAXY_CUTOUT_DIR = _p("data", "cutouts", "galaxies")      # SpecObj galaxies
LENS_CUTOUT_DIR = _p("data", "cutouts", "slacs")           # confirmed lenses
SEARCH_CUTOUT_DIR = _p("data", "cutouts", "search")        # held-out search set

# Generated training data.
SIM_DIR = _p("data", "simulated")
MANIFEST_PATH = _p("data", "manifest.csv")

# Catalogues.
CATALOG_DIR = _p("data", "catalogs")
SLACS_CATALOG = os.path.join(CATALOG_DIR, "slacs_bolton2008.csv")
GALAXY_CATALOG = os.path.join(CATALOG_DIR, "sdss_specobj_galaxies.csv")

# Outputs.
MODEL_DIR = _p("models")

# Two checkpoints, because the two tasks want different trade-offs and trying
# to serve both from one model degrades whichever is not being selected on.
#   lens_cnn.pt        -- Einstein-radius regression (the research question).
#                         Selected on validation theta_E RMSE, with the
#                         Gaussian NLL weighted heavily.
#   lens_cnn_detect.pt -- lens/not-lens detection. Selected on validation ROC
#                         AUC, with the regression term down-weighted so the
#                         classification loss is not swamped by it.
CHECKPOINT_PATH = os.path.join(MODEL_DIR, "lens_cnn.pt")
DETECTION_CHECKPOINT_PATH = os.path.join(MODEL_DIR, "lens_cnn_detect.pt")
REPORT_DIR = _p("reports")

# ----------------------------------------------------------------------------
# Image stretch
# ----------------------------------------------------------------------------
# SDSS JPEG cutouts are already asinh-stretched by SkyServer, and the result is
# brutally compressed at the faint end: typical sky is 2-3 DN with a ~1 DN MAD,
# and a lensed arc sits only a few DN above it. Feeding raw [0,1] pixels to the
# network (what preprocess.py used to do) puts the entire signal of interest in
# the bottom 4% of the input range. We re-stretch per image in units of the
# local sky noise so that the 0-60 sigma range is spread across [0,1].
STRETCH_SOFTENING = 3.0    # sigma at which the asinh turns over
STRETCH_MAX_SIGMA = 60.0   # sigma mapped to 1.0

# ----------------------------------------------------------------------------
# Reproducibility
# ----------------------------------------------------------------------------
RANDOM_SEED = 1234
