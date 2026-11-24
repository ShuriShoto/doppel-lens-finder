"""
GLASS v2 -- strong-lens candidate finder, scorer and ranker.

A second-generation pipeline that sits beside the original one rather than
replacing it. The original (``src.model.lens_cnn``, ``models/lens_cnn*.pt``)
is what the Physics IA and the draft paper's shipped-model results were
produced with, so it is left exactly as it was; everything here lives under
``src/glass`` and writes to ``models/glass/`` and ``reports/glass/``.

What v2 changes, and the evidence for each change, is recorded in
``docs/GLASS_V2.md``. The short version:

* preprocessing measured in units of the real sky noise (the v1 stretch had a
  constant 0.5 floor that, in nanomaggies, swamped the noise in every stamp);
* simulated arcs with the colours real lensed sources actually have (v1 arcs
  were ~1.3 mag too blue in g-r, measured against the Huang et al. lenses);
* deflectors drawn from the whole sky and the right population (v1 parents
  were 70% from RA 0-30 deg and ~1.5 mag brighter than real lens deflectors);
* real negatives (plain galaxies, Galaxy Zoo spirals / mergers / artefacts)
  and real positives from catalogues disjoint from every evaluation set;
* one network predicting a calibrated lens score plus the Einstein radius,
  axis ratio, ellipticity and shear vectors, arc significance and image
  configuration, each with an uncertainty where that makes sense;
* survey profiles, so the same code targets Legacy DR9/DR10, DES or SDSS
  imaging by changing one name.

Entry point: ``python -m src.glass --help``.
"""

__version__ = "2.0.0"
