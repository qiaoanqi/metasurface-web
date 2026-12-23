import numpy as np
import pytest

from paper2_colorimetry import spectrum_to_labels_d65
from ui_forward_routes import normalize_forward_result


def test_preview_uses_d65_and_checks_wavelength_order():
    wl = np.arange(380, 781, 5)
    r = np.linspace(0.05, 0.9, 81)
    result = normalize_forward_result(wl, r, {})
    np.testing.assert_allclose(result.rgb, spectrum_to_labels_d65(r)["srgb_display"])
    assert not normalize_forward_result(wl[::-1], r, {}).spectrum_available


def test_incidence_angle_is_in_radians_at_every_wavelength():
    from rcwa_batch import rcwa_spectrum

    wavelengths = np.array([430., 550., 670.])
    reflection, transmission = rcwa_spectrum(
        140, 281, 407, wavelengths, nG_req=25, Nxy=64, angle_deg=20.
    )
    np.testing.assert_allclose(reflection, [0.02675565, 0.01958771, 0.03171386], atol=1e-7)
    np.testing.assert_allclose(reflection + transmission, 1., atol=1e-9)
    with pytest.raises(ValueError):
        rcwa_spectrum(140, 281, 407, wavelengths, background="unknown")
