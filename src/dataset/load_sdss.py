from astropy.io import fits
import numpy as np
import matplotlib.pyplot as plt

def load_fits_image(path):
    """
    Load a FITS image and return a normalized numpy array
    """
    with fits.open(path) as hdul:
        image = hdul[0].data

    image = np.nan_to_num(image)
    image = (image - np.min(image)) / (np.max(image) - np.min(image))
    return image


if __name__ == "__main__":
    print("SDSS FITS loader ready")
