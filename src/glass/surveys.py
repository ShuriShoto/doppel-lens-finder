"""
Survey profiles: everything that ties the pipeline to one imaging survey.

v1 hard-coded the Legacy Surveys DR9 pixel scale, PSF and band order in
``src/config.py``. Deploying on another survey meant editing constants that
four modules import, and nothing stopped a checkpoint trained on one survey
from silently scoring another. Here every survey-specific number lives in one
``SurveyProfile``; checkpoints store the profile they were trained on and the
predictor refuses a mismatch.

Adding a survey is one entry in ``PROFILES`` (or a JSON file passed with
``--survey path/to/profile.json``). A model must still be *trained* per survey:
pixel scale, seeing and noise all change what an arc looks like, and
resampling one survey's images to another's grid destroys exactly the faint,
arcsecond-scale structure the network relies on.

Channel convention: channels are ordered reddest band first, matching v1 (so
for g, r, z the network sees z, r, g). ``fits_band_order`` says how the
cutout service orders the planes of the FITS cube it returns.
"""

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Dict, Tuple

LEGACY_FITS = "https://www.legacysurvey.org/viewer/fits-cutout"


@dataclass(frozen=True)
class SurveyProfile:
    name: str
    description: str
    layer: str
    pixel_scale: float                   # arcsec / pixel, native
    request_bands: str                   # value of the service's bands= parameter
    fits_band_order: Tuple[str, ...]     # plane order of the returned cube
    channels: Tuple[str, ...]            # network channel order, reddest first
    # Typical delivered seeing per band, arcsec FWHM: (low, median, high).
    # Training draws a fresh seeing per stamp from this range so the network
    # is not tied to one value; v1 used a single 1.2" Gaussian for all bands.
    psf_fwhm: Dict[str, Tuple[float, float, float]] = field(default_factory=dict)
    zeropoint: float = 22.5              # AB magnitude of one flux unit
    units: str = "nanomaggies"
    stamp_size: int = 96                 # stored stamps, px
    input_size: int = 64                 # network input, px
    cutout_url: str = LEGACY_FITS
    verified: bool = True                # FITS endpoint checked to return data

    @property
    def n_channels(self):
        return len(self.channels)

    @property
    def field_of_view(self):
        return self.input_size * self.pixel_scale

    def url(self, ra, dec, size=None):
        size = self.stamp_size if size is None else size
        return (f"{self.cutout_url}?ra={ra:.6f}&dec={dec:.6f}&layer={self.layer}"
                f"&pixscale={self.pixel_scale}&size={size}"
                f"&bands={self.request_bands}")

    def channel_index(self):
        """Indices that reorder FITS planes into network channel order."""
        return [self.fits_band_order.index(b) for b in self.channels]

    def to_dict(self):
        d = asdict(self)
        d["psf_fwhm"] = {k: list(v) for k, v in self.psf_fwhm.items()}
        return d

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        d["fits_band_order"] = tuple(d["fits_band_order"])
        d["channels"] = tuple(d["channels"])
        d["psf_fwhm"] = {k: tuple(v) for k, v in d.get("psf_fwhm", {}).items()}
        return cls(**d)

    def compatible_with(self, other):
        """
        Can a model trained on ``self`` score stamps from ``other``?

        Name is deliberately not compared, so a renamed copy still works; the
        quantities that change what the network sees are.
        """
        return (abs(self.pixel_scale - other.pixel_scale) < 1e-6
                and tuple(self.channels) == tuple(other.channels)
                and self.input_size == other.input_size
                and self.units == other.units)


# Seeing ranges: DR9 north (BASS g/r, MzLS z) and south (DECaLS) differ, so the
# range spans both. Median values follow the DR9 documentation (DECaLS r ~1.2",
# z ~1.1", g ~1.3"); the extremes cover the bulk of the distribution, not the
# tails. Seeing scales roughly as lambda^-0.2, so z is sharpest and g softest.
_LEGACY_PSF = {"g": (1.00, 1.30, 1.75), "r": (0.90, 1.20, 1.60),
               "i": (0.85, 1.15, 1.55), "z": (0.80, 1.10, 1.50)}

PROFILES = {
    "legacy_dr9": SurveyProfile(
        name="legacy_dr9",
        description="DESI Legacy Imaging Surveys DR9, g r z (DECaLS + BASS/MzLS)",
        layer="ls-dr9", pixel_scale=0.262, request_bands="grz",
        fits_band_order=("g", "r", "z"), channels=("z", "r", "g"),
        psf_fwhm={b: _LEGACY_PSF[b] for b in "grz"},
    ),
    "legacy_dr10": SurveyProfile(
        name="legacy_dr10",
        description="DESI Legacy Imaging Surveys DR10, g r z (adds DECam data south)",
        layer="ls-dr10", pixel_scale=0.262, request_bands="grz",
        fits_band_order=("g", "r", "z"), channels=("z", "r", "g"),
        psf_fwhm={b: _LEGACY_PSF[b] for b in "grz"},
    ),
    "legacy_dr10_griz": SurveyProfile(
        name="legacy_dr10_griz",
        description="Legacy Surveys DR10 south with the i band: four channels",
        layer="ls-dr10", pixel_scale=0.262, request_bands="griz",
        fits_band_order=("g", "r", "i", "z"), channels=("z", "i", "r", "g"),
        psf_fwhm={b: _LEGACY_PSF[b] for b in "griz"},
    ),
    "des_dr1": SurveyProfile(
        name="des_dr1",
        description="Dark Energy Survey DR1 coadds, g r z, via the Legacy viewer",
        layer="des-dr1", pixel_scale=0.263, request_bands="grz",
        fits_band_order=("g", "r", "z"), channels=("z", "r", "g"),
        psf_fwhm={"g": (0.85, 1.12, 1.50), "r": (0.80, 0.96, 1.30),
                  "z": (0.75, 0.88, 1.20)},
    ),
    "sdss": SurveyProfile(
        name="sdss",
        description="SDSS imaging, g r i at 0.396\"/px (native); seeing ~1.3-1.4\"",
        layer="sdss", pixel_scale=0.396, request_bands="gri",
        fits_band_order=("g", "r", "i"), channels=("i", "r", "g"),
        psf_fwhm={"g": (1.10, 1.45, 1.90), "r": (1.00, 1.32, 1.80),
                  "i": (0.95, 1.25, 1.70)},
        stamp_size=64, input_size=42,
    ),
}

DEFAULT_SURVEY = "legacy_dr9"


def get_profile(name_or_path=DEFAULT_SURVEY):
    """Look a profile up by name, or load one from a JSON file."""
    if isinstance(name_or_path, SurveyProfile):
        return name_or_path
    if isinstance(name_or_path, dict):
        return SurveyProfile.from_dict(name_or_path)
    if name_or_path in PROFILES:
        return PROFILES[name_or_path]
    if os.path.exists(str(name_or_path)):
        with open(name_or_path, encoding="utf-8") as f:
            return SurveyProfile.from_dict(json.load(f))
    raise KeyError(f"unknown survey {name_or_path!r}; known: {sorted(PROFILES)} "
                   f"or a path to a profile JSON")


def describe_profiles():
    lines = []
    for p in PROFILES.values():
        lines.append(f"  {p.name:18s} {p.pixel_scale:.3f}\"/px  "
                     f"bands={p.request_bands:5s} input={p.input_size}px "
                     f"({p.field_of_view:.1f}\")  {p.description}")
    return "\n".join(lines)
