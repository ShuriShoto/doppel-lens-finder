from astroquery.sdss import SDSS
from astropy import coordinates as coords
import astropy.units as u
import os

def download_sdss_fits(ra, dec, radius=0.1):
    pos = coords.SkyCoord(ra=ra*u.deg, dec=dec*u.deg, frame='icrs')

    images = SDSS.get_images(
        coordinates=pos,
        radius=radius*u.arcmin,
        band='r'
    )

    if not images:
        print("No SDSS image found at these coordinates.")
        return

    os.makedirs("data/raw", exist_ok=True)
    images[0].writeto("data/raw/example_sdss.fits", overwrite=True)
    print("Saved: data/raw/example_sdss.fits")


if __name__ == "__main__":
    # Known SDSS galaxy (inside footprint)
    download_sdss_fits(
        ra=180.7903,
        dec=0.6336,
        radius=0.2
    )
