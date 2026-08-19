"""
SDSS photometry utilities
Used for quasar contamination veto
"""

def quasar_color_veto(u, g, r):
    """
    Returns True if colours are quasar-like.

    Typical SDSS quasar colours:
    u-g < ~0.6
    g-r < ~0.4

    Inputs:
        u, g, r : magnitudes (floats)

    Output:
        True  -> quasar-like (contaminant)
        False -> not quasar-like
    """
    if u is None or g is None or r is None:
        return False  # missing data → do not veto

    ug = u - g
    gr = g - r

    if ug < 0.6 and gr < 0.4:
        return True

    return False
