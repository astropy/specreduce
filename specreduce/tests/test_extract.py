import numpy as np
import pytest
from astropy import units as u
from astropy.modeling import models
from astropy.nddata import (
    NDData,
    VarianceUncertainty,
    StdDevUncertainty,
    InverseVariance,
    UnknownUncertainty,
)
from astropy.tests.helper import assert_quantity_allclose

from specreduce.background import Background
from specutils import Spectrum
from specreduce.extract import BoxcarExtract, HorneExtract, OptimalExtract, _align_along_trace
from specreduce.tracing import FitTrace, FlatTrace, ArrayTrace


def add_gaussian_source(image, amps=2, stddevs=2, means=None):
    """Modify `image.data` to add a horizontal spectrum across the image.
    Each column can have a different amplitude, stddev or mean position
    if these are arrays (otherwise, constant across image).
    """

    nrows, ncols = image.shape

    if means is None:
        means = nrows // 2

    if not isinstance(means, np.ndarray):
        means = np.ones(ncols) * means
    if not isinstance(amps, np.ndarray):
        amps = np.ones(ncols) * amps
    if not isinstance(stddevs, np.ndarray):
        stddevs = np.ones(ncols) * stddevs

    for i, col in enumerate(range(ncols)):
        mod = models.Gaussian1D(amplitude=amps[i], mean=means[i], stddev=stddevs[i])
        image.data[:, i] = mod(np.arange(nrows))


def test_boxcar_extraction(mk_test_img):

    # Try combinations of extraction center, and even/odd extraction aperture sizes.
    image = mk_test_img

    trace = FlatTrace(image, 15.0)
    boxcar = BoxcarExtract(image, trace)

    spectrum = boxcar.spectrum
    assert np.allclose(spectrum.flux.value, np.full_like(spectrum.flux.value, 75.0))
    assert spectrum.unit is not None and spectrum.unit == u.Jy

    trace.set_position(14.5)
    spectrum = boxcar()
    assert np.allclose(spectrum.flux.value, np.full_like(spectrum.flux.value, 72.5))

    trace.set_position(14.7)
    spectrum = boxcar()
    assert np.allclose(spectrum.flux.value, np.full_like(spectrum.flux.value, 73.5))

    trace.set_position(15.0)
    boxcar.width = 6
    spectrum = boxcar()
    assert np.allclose(spectrum.flux.value, np.full_like(spectrum.flux.value, 90.0))

    trace.set_position(14.5)
    spectrum = boxcar(width=6)
    assert np.allclose(spectrum.flux.value, np.full_like(spectrum.flux.value, 87.0))

    trace.set_position(15.0)
    spectrum = boxcar(width=4.5)
    assert np.allclose(spectrum.flux.value, np.full_like(spectrum.flux.value, 67.5))

    trace.set_position(15.0)
    spectrum = boxcar(width=4.7)
    assert np.allclose(spectrum.flux.value, np.full_like(spectrum.flux.value, 70.5))

    trace.set_position(14.3)
    spectrum = boxcar(width=4.7)
    assert np.allclose(spectrum.flux.value, np.full_like(spectrum.flux.value, 67.15))


def test_boxcar_nonfinite_handling(mk_test_img):
    image = mk_test_img
    image.data[14, 2] = np.nan
    image.data[14, 4] = np.inf

    trace = FlatTrace(image, 15.0)
    spectrum = BoxcarExtract(image, trace, width=6, mask_treatment="ignore")()
    target = np.full_like(spectrum.flux.value, 90.0)
    target[2] = np.nan
    target[4] = np.inf
    np.testing.assert_equal(spectrum.flux.value, target)

    spectrum = BoxcarExtract(image, trace, width=6, mask_treatment="apply")()
    target[[2, 4]] = 91.2
    np.testing.assert_allclose(spectrum.flux.value, target, rtol=1e-8)


def test_boxcar_outside_image_condition(mk_test_img):

    # Trace is such that extraction aperture lays partially outside the image
    image = mk_test_img

    trace = FlatTrace(image, 3.0)
    boxcar = BoxcarExtract(image, trace, mask_treatment="apply")
    spectrum = boxcar(width=10.0)
    assert np.allclose(spectrum.flux.value, np.full_like(spectrum.flux.value, 32.0))

    boxcar = BoxcarExtract(image, trace, mask_treatment="ignore")
    spectrum = boxcar(width=10.0)
    assert np.allclose(spectrum.flux.value, np.full_like(spectrum.flux.value, 32.0))


def test_boxcar_array_trace(mk_test_img):
    image = mk_test_img

    trace_array = np.ones_like(image[1]) * 15.0
    trace = ArrayTrace(image, trace_array)

    boxcar = BoxcarExtract(image, trace)
    spectrum = boxcar()
    assert np.allclose(spectrum.flux.value, np.full_like(spectrum.flux.value, 75.0))


def test_boxcar_uncertainty_propagation():
    """Test that BoxcarExtract propagates uncertainties correctly."""
    # Create an image with known uniform flux and uncertainty
    nrows, ncols = 10, 20
    flux = np.full((nrows, ncols), 100.0)
    variance = np.full((nrows, ncols), 4.0)

    img = Spectrum(
        flux * u.DN,
        uncertainty=VarianceUncertainty(variance),
        spectral_axis=np.arange(ncols) * u.pix,
    )

    trace = FlatTrace(img, nrows // 2)
    width = 3
    extracted = BoxcarExtract(img, trace, width=width)()

    # Check uncertainty exists and is the correct type
    assert extracted.uncertainty is not None
    assert isinstance(extracted.uncertainty, VarianceUncertainty)

    # For width=3, summing 3 pixels each with variance=4 gives variance=12
    # (weights are 1.0 for full pixels in aperture)
    expected_variance = width * 4.0
    np.testing.assert_allclose(extracted.uncertainty.array, expected_variance, rtol=0.01)

    # Check units are correct (flux_unit^2)
    assert extracted.uncertainty.unit == u.DN**2


def test_boxcar_uncertainty_stddev_type():
    """Test that StdDevUncertainty type is preserved."""
    nrows, ncols = 10, 20
    flux = np.full((nrows, ncols), 100.0)
    stddev = np.full((nrows, ncols), 2.0)

    img = Spectrum(
        flux * u.DN, uncertainty=StdDevUncertainty(stddev), spectral_axis=np.arange(ncols) * u.pix
    )

    trace = FlatTrace(img, nrows // 2)
    extracted = BoxcarExtract(img, trace, width=3)()

    assert isinstance(extracted.uncertainty, StdDevUncertainty)
    expected_stddev = np.sqrt(3 * 4.0)
    np.testing.assert_allclose(extracted.uncertainty.array, expected_stddev, rtol=0.01)
    assert extracted.uncertainty.unit == u.DN


def test_boxcar_uncertainty_inverse_variance_type():
    """Test that InverseVariance type is preserved."""
    nrows, ncols = 10, 20
    flux = np.full((nrows, ncols), 100.0)
    ivar = np.full((nrows, ncols), 0.25)

    img = Spectrum(
        flux * u.DN, uncertainty=InverseVariance(ivar), spectral_axis=np.arange(ncols) * u.pix
    )

    trace = FlatTrace(img, nrows // 2)
    extracted = BoxcarExtract(img, trace, width=3)()

    assert isinstance(extracted.uncertainty, InverseVariance)
    expected_ivar = 1.0 / (3 * 4.0)
    np.testing.assert_allclose(extracted.uncertainty.array, expected_ivar, rtol=0.01)
    assert extracted.uncertainty.unit == 1 / u.DN**2


def test_boxcar_uncertainty_with_nonfinite():
    """Test uncertainty propagation with nonfinite values in data."""
    nrows, ncols = 10, 20
    flux = np.full((nrows, ncols), 100.0)
    variance = np.full((nrows, ncols), 4.0)
    flux[5, 5] = np.nan

    img = Spectrum(
        flux * u.DN,
        uncertainty=VarianceUncertainty(variance),
        spectral_axis=np.arange(ncols) * u.pix,
    )

    trace = FlatTrace(img, 5)

    # With mask_treatment="apply", NaN pixels excluded from both flux and variance
    extracted = BoxcarExtract(img, trace, width=3, mask_treatment="apply")()
    assert extracted.uncertainty is not None
    # Column 5 has only 2 valid pixels instead of 3
    # Variance formula: (sum w^2 sigma^2) / (sum w)^2 * W^2 = (2*4) / 4 * 9 = 18
    np.testing.assert_allclose(extracted.uncertainty.array[5], 18.0, rtol=0.01)
    # Other columns should have normal variance=12
    np.testing.assert_allclose(extracted.uncertainty.array[0], 12.0, rtol=0.01)

    # With mask_treatment="ignore", NaN in flux propagates to flux but variance
    # is computed from the variance array which is finite
    extracted_ignore = BoxcarExtract(img, trace, width=3, mask_treatment="ignore")()
    assert np.isnan(extracted_ignore.flux.value[5])
    # Variance is still computed from a finite variance array
    np.testing.assert_allclose(extracted_ignore.uncertainty.array[5], 12.0, rtol=0.01)

    # Test that NaN in a variance array does propagate
    variance_with_nan = variance.copy()
    variance_with_nan[5, 5] = np.nan
    img_var_nan = Spectrum(
        np.full((nrows, ncols), 100.0) * u.DN,
        uncertainty=VarianceUncertainty(variance_with_nan),
        spectral_axis=np.arange(ncols) * u.pix,
    )
    extracted_var_nan = BoxcarExtract(img_var_nan, trace, width=3, mask_treatment="ignore")()
    assert np.isnan(extracted_var_nan.uncertainty.array[5])


def test_boxcar_uncertainty_with_mask():
    """Test uncertainty propagation with masked pixels."""
    nrows, ncols = 10, 20
    flux = np.full((nrows, ncols), 100.0)
    variance = np.full((nrows, ncols), 4.0)
    mask = np.zeros((nrows, ncols), dtype=bool)

    # Mask one pixel in the extraction aperture at column 3
    mask[5, 3] = True

    img = Spectrum(
        flux * u.DN,
        uncertainty=VarianceUncertainty(variance),
        mask=mask,
        spectral_axis=np.arange(ncols) * u.pix,
    )

    trace = FlatTrace(img, 5)
    extracted = BoxcarExtract(img, trace, width=3, mask_treatment="apply")()
    assert extracted.uncertainty is not None
    np.testing.assert_allclose(extracted.uncertainty.array[3], 18.0, rtol=0.01)
    np.testing.assert_allclose(extracted.uncertainty.array[0], 12.0, rtol=0.01)


def test_boxcar_no_input_uncertainty():
    """Test that no uncertainty is returned when input has none."""
    from astropy.nddata import CCDData

    nrows, ncols = 10, 20
    flux = np.full((nrows, ncols), 100.0)

    img = CCDData(flux, unit=u.DN)
    trace = FlatTrace(img, nrows // 2)
    extracted = BoxcarExtract(img, trace, width=3)()
    assert extracted.uncertainty is None


def test_horne_image_validation(mk_test_img):
    #
    # Test HorneExtract scenarios specific to its use with an image of
    # type `~numpy.ndarray` (instead of the default `~astropy.nddata.NDData`).
    #
    image = mk_test_img

    trace = FlatTrace(image, 15.0)
    extract = OptimalExtract(image.data, trace)  # equivalent to HorneExtract

    # an array-type image must come with a variance argument
    with pytest.raises(ValueError, match=r".*variance must be specified.*"):
        ext = extract()

    # an NDData-type image can't have an empty uncertainty attribute
    with pytest.raises(ValueError, match=r".*NDData object lacks uncertainty"):
        ext = extract(image=image)

    # an NDData-type image's uncertainty must be of type VarianceUncertainty
    # or type StdDevUncertainty
    with pytest.raises(ValueError, match=r".*unexpected uncertainty type.*"):
        err = UnknownUncertainty(np.ones_like(image))
        image.uncertainty = err
        ext = extract(image=image)

    # an array-type image must have the same dimensions as its variance argument
    with pytest.raises(ValueError, match=r".*shapes must match.*"):
        # remember variance, mask, and unit args are only checked if image
        # object doesn't have those attributes (e.g., numpy and Quantity arrays)
        err = np.ones_like(image[0])
        ext = extract(image=image.data, variance=err)

    # an array-type image must have the same dimensions as its mask argument
    with pytest.raises(ValueError, match=r".*shapes must match.*"):
        err = np.ones_like(image)
        mask = np.zeros_like(image[0])
        ext = extract(image=image.data, variance=err, mask=mask)

    # an array-type image given without mask and unit arguments is fine
    # and produces an extraction with flux in DN and spectral axis in pixels
    err = np.ones_like(image)
    ext = extract(image=image.data, variance=err, mask=None, unit=None)
    assert ext.unit == u.Unit("DN")
    assert np.all(ext.spectral_axis == np.arange(image.shape[extract.disp_axis]) * u.pix)


# ignore Astropy warning for extractions that aren't best fit with a Gaussian:
@pytest.mark.filterwarnings("ignore:The fit may be unsuccessful")
def test_horne_variance_errors(mk_test_img):
    image = mk_test_img

    trace = FlatTrace(image, 3.0)

    # all zeros are treated as non-weighted (i.e., as non-zero fluxes)
    image.uncertainty = VarianceUncertainty(np.zeros_like(image))
    image.mask = np.zeros_like(image)
    extract = HorneExtract(image, trace)
    ext = extract.spectrum
    assert not np.all(ext == 0)

    # single zero value adjusts mask and does not raise error
    err = np.ones_like(image)
    err[0][0] = 0
    image.uncertainty = VarianceUncertainty(err)
    ext = extract(image)
    assert not np.all(ext == 1)

    # single negative value raises error
    err = image.uncertainty.array
    err[0][0] = -1
    with pytest.raises(ValueError, match="variance must be fully positive"):
        # remember variance, mask, and unit args are only checked if image
        # object doesn't have those attributes (e.g., numpy and Quantity arrays)
        ext = extract(image=image.data, variance=err, mask=image.mask, unit=u.Jy)


@pytest.mark.filterwarnings("ignore:The fit may be unsuccessful")
def test_horne_non_flat_trace():
    # create a synthetic "2D spectrum" and its non-flat trace

    # the image is tall enough that the Gaussian tails wrapped around by the roll
    # below are negligible, so the rolled and unrolled images are equivalent
    n_rows, n_cols = (30, 50)
    original = np.exp(-0.5 * ((np.arange(n_rows)[:, None] - n_rows // 2) / 1.0) ** 2) * np.ones(
        (1, n_cols)
    )

    # create small offsets along each column to specify a non-flat trace
    trace_offset = np.polyval([2e-3, -0.01, 0], np.arange(n_cols)).astype(int)
    exact_trace = n_rows // 2 - trace_offset

    # re-index the array with the offsets applied to the trace (make it non-flat):
    rows = np.broadcast_to(np.arange(n_rows)[:, None], original.shape)
    cols = np.broadcast_to(np.arange(n_cols), original.shape)
    roll_rows = np.mod(rows + trace_offset[None, :], n_rows)
    rolled = original[roll_rows, cols]

    # all zeros are treated as non-weighted (give non-zero fluxes)
    err = 0.1 * np.ones_like(rolled)
    mask = np.zeros_like(rolled).astype(bool)

    # unroll the trace using the Horne extract utility function for alignment:
    unrolled = _align_along_trace(rolled, n_rows // 2 - trace_offset)

    # ensure that mask is correctly unrolled back to its original alignment:
    np.testing.assert_allclose(unrolled, original)

    # Extract the spectrum from the non-flat image+trace
    extract_non_flat = HorneExtract(
        rolled, ArrayTrace(rolled, exact_trace), variance=err, mask=mask, unit=u.Jy
    )()

    # Also extract the spectrum from the image after alignment with a flat trace
    extract_flat = HorneExtract(
        unrolled, FlatTrace(unrolled, n_rows // 2), variance=err, mask=mask, unit=u.Jy
    )()

    # ensure both extractions are equivalent:
    assert_quantity_allclose(extract_non_flat.flux, extract_flat.flux, rtol=1e-6)


def test_horne_non_flat_trace_aligns_variance_and_mask():
    """
    Regression test: the mask and variance arrays must be rolled along the
    trace together with the flux, otherwise the extraction weights come
    from the wrong pixels for non-flat traces.
    """
    n_rows, n_cols = 40, 60
    x = np.arange(n_cols)
    # tilted trace from row 15 to row 24 in whole-pixel steps, so that the
    # integer-aligned reference image is exactly equivalent
    trace = np.round(15 + 9 * x / (n_cols - 1))
    rows = np.arange(n_rows)[:, None]
    flux = 100 * np.exp(-0.5 * ((rows - trace[None, :]) / 1.5) ** 2) + 10.0

    # spatially varying variance: large far from the trace, small on it
    variance = 1.0 + 20.0 * (np.abs(rows - trace[None, :]) > 2)
    # mask the peak pixel in one column
    mask = np.zeros_like(flux, dtype=bool)
    mask[int(trace[20]), 20] = True

    extract_non_flat = HorneExtract(
        flux, ArrayTrace(flux, trace), variance=variance, mask=mask, unit=u.DN
    )()

    # reference: align flux, variance, and mask consistently, then use a flat trace
    aligned_flux = _align_along_trace(flux, trace)
    aligned_variance = _align_along_trace(variance, trace)
    aligned_mask = _align_along_trace(mask, trace)
    extract_flat = HorneExtract(
        aligned_flux,
        FlatTrace(aligned_flux, n_rows // 2),
        variance=aligned_variance,
        mask=aligned_mask,
        unit=u.DN,
    )()

    assert_quantity_allclose(extract_non_flat.flux, extract_flat.flux, rtol=1e-6)
    np.testing.assert_allclose(
        extract_non_flat.uncertainty.array, extract_flat.uncertainty.array, rtol=1e-6
    )


def _gaussian_column_image(nrows, ncols, amp, mean, stddev, bg=0.0):
    rows = np.arange(nrows)[:, None]
    return amp * np.exp(-0.5 * ((rows - mean) / stddev) ** 2) * np.ones((1, ncols)) + bg


def test_horne_model_variance_removes_data_variance_bias():
    """
    Regression test: weighting by a variance derived from the noisy data itself
    biases the Horne estimate low (Horne 1986, Sect. 3). Re-estimating the
    variance from the model must remove the bias.
    """
    nrows, ncols, amp, stddev = 60, 2000, 40.0, 3.0
    model = _gaussian_column_image(nrows, ncols, amp, 30, stddev, bg=20.0)
    rng = np.random.default_rng(3)
    noisy = rng.poisson(model).astype(float)
    variance = np.clip(noisy, 1.0, None)  # Poisson variance estimated from the data
    true_flux = amp * stddev * np.sqrt(2 * np.pi)
    trace = FlatTrace(noisy, 30)

    biased = HorneExtract(noisy - 20.0, trace, variance=variance, unit=u.DN, model_variance=False)()
    fixed = HorneExtract(noisy - 20.0, trace, variance=variance, unit=u.DN)()

    assert np.mean(biased.flux.value) / true_flux < 0.98
    assert np.isclose(np.mean(fixed.flux.value) / true_flux, 1.0, atol=5e-3)


def test_horne_kernel_excludes_background_model():
    """
    The fitted background polynomial must not be part of the extraction kernel.
    With a variance that vanishes far from the source, a spurious constant in the
    kernel makes P**2 / V blow up and drives the extracted flux to zero.
    """
    nrows, ncols, amp, stddev = 60, 5, 100.0, 3.0
    source = _gaussian_column_image(nrows, ncols, amp, 30, stddev)
    img = source + 0.01  # small residual background picked up by the polynomial
    true_flux = amp * stddev * np.sqrt(2 * np.pi)
    extracted = HorneExtract(
        img, FlatTrace(img, 30), variance=source, unit=u.DN, model_variance=False
    )()
    np.testing.assert_allclose(extracted.flux.value, true_flux, rtol=1e-2)


def test_horne_bkgrd_prof_none_disables_background_model():
    """``bkgrd_prof=None`` must fit the profile without a background component."""
    nrows, ncols = 40, 5
    img = _gaussian_column_image(nrows, ncols, 100.0, 20, 2.0, bg=30.0)
    trace = FlatTrace(img, 20)
    variance = np.ones_like(img)
    with_bkg = HorneExtract(img, trace, variance=variance, unit=u.DN, model_variance=False)()
    without_bkg = HorneExtract(
        img, trace, variance=variance, unit=u.DN, model_variance=False, bkgrd_prof=None
    )()
    # a pure Gaussian fit to Gaussian + constant lands on a different profile
    assert not np.allclose(with_bkg.flux.value, without_bkg.flux.value, rtol=1e-3)


def test_horne_non_flat_trace_subpixel_centering():
    """
    Regression test: the extraction kernel must follow the trace at sub-pixel
    level. Integer alignment left the kernel up to a pixel off the source,
    losing exp(-d**2 / (4 sigma**2)) of the flux.
    """
    nrows, ncols, amp, stddev = 40, 30, 100.0, 1.0
    x = np.arange(ncols)
    trace = 20.3 + 0.6 * x / (ncols - 1)  # fractional positions from 20.3 to 20.9
    rows = np.arange(nrows)[:, None]
    img = amp * np.exp(-0.5 * ((rows - trace[None, :]) / stddev) ** 2)
    true_flux = amp * stddev * np.sqrt(2 * np.pi)

    extracted = HorneExtract(img, ArrayTrace(img, trace), variance=np.ones_like(img), unit=u.DN)()
    np.testing.assert_allclose(extracted.flux.value, true_flux, rtol=1e-3)


def test_horne_window_excludes_neighbouring_source():
    """A ``window`` around the trace keeps a second source on the slit out of the profile fit."""
    nrows, ncols = 60, 20
    rows = np.arange(nrows)[:, None]
    target = 100.0 * np.exp(-0.5 * ((rows - 20) / 2.0) ** 2) * np.ones((1, ncols))
    neighbour = 300.0 * np.exp(-0.5 * ((rows - 32) / 2.0) ** 2) * np.ones((1, ncols))
    img = target + neighbour
    true_flux = 100.0 * 2.0 * np.sqrt(2 * np.pi)
    trace = FlatTrace(img, 20)
    variance = np.ones_like(img)

    windowed = HorneExtract(img, trace, variance=variance, unit=u.DN, window=6)()
    np.testing.assert_allclose(windowed.flux.value, true_flux, rtol=1e-2)

    unwindowed = HorneExtract(img, trace, variance=variance, unit=u.DN)()
    assert not np.allclose(unwindowed.flux.value, true_flux, rtol=1e-2)


def test_horne_bad_profile(mk_test_img):
    image = mk_test_img
    trace = FlatTrace(image, 3.0)
    extract = HorneExtract(
        image.data, trace, spatial_profile="bad_profile_name", variance=np.ones(image.data.shape)
    )
    with pytest.raises(ValueError, match="spatial_profile must be one of"):
        extract.spectrum

    extract = HorneExtract(
        image.data,
        trace,
        spatial_profile=models.Polynomial1D(2),
        variance=np.ones(image.data.shape),
    )
    with pytest.raises(ValueError, match="spatial_profile must be a"):
        extract.spectrum


def test_horne_nonfinite_column(mk_test_img):
    image = mk_test_img
    image.data[:, 4] = np.nan
    trace = FlatTrace(image, 3.0)
    extract = HorneExtract(
        image.data, trace, spatial_profile="gaussian", variance=np.ones(image.data.shape)
    )
    sp = extract.spectrum
    assert np.isnan(sp.flux.value[4])
    assert np.all(np.isfinite(sp.flux.value[:4]))
    assert np.all(np.isfinite(sp.flux.value[5:]))


def test_horne_no_bkgrnd(mk_test_img):
    # Test HorneExtract when using bkgrd_prof=None

    image = mk_test_img
    trace = FlatTrace(image, 3.0)
    extract = HorneExtract(image.data, trace, bkgrd_prof=None, variance=np.ones(image.data.shape))
    assert len(extract.spectrum.flux) == 10


def test_horne_interpolated_profile(mk_test_img):
    # basic test for HorneExtract using the spatial_profile == `interpolated_profile`
    # option add a perfectly gaussian source and make sure gaussian extraction
    # and self-profile extraction agree (since self=gaussian in this case)

    image = mk_test_img
    add_gaussian_source(image)  # add source across image, flat trace

    trace = FlatTrace(image, image.shape[0] // 2)

    # horne extraction using spatial_profile=='Gaussian'
    horne_extract_gauss = HorneExtract(
        image.data,
        trace,
        spatial_profile="gaussian",
        bkgrd_prof=None,
        variance=np.ones(image.data.shape),
    )

    # horne extraction with spatial_profile=='interpolated_profile'
    horne_extract_self = HorneExtract(
        image.data,
        trace,
        spatial_profile={"name": "interpolated_profile", "n_bins_interpolated_profile": 3},
        bkgrd_prof=None,
        variance=np.ones(image.data.shape),
    )

    assert_quantity_allclose(horne_extract_gauss.spectrum.flux, horne_extract_self.spectrum.flux)

    horne_extract_self = HorneExtract(
        image.data,
        trace,
        spatial_profile={"name": "interpolated_profile", "n_bins_interpolated_profile": 3},
        variance=np.ones(image.data.shape),
    )


def test_horne_interpolated_profile_norm(mk_test_img):
    # ensure that when using spatial_profile == `interpolated_profile`, the fit profile
    # represents the shape as a funciton of wavelength, and correctly accounts
    # for variations in trace position and flux.

    image = mk_test_img
    nrows, ncols = image.shape

    # create sawtooth pattern trace. the interpolated profile is sampled in
    # trace-relative offsets rounded to the integer-pixel level, so in this test
    # case the spectrum will be totally straightened out.
    trace_shape = np.ones(ncols) * nrows // 2
    trace_shape[::2] += 4
    trace = ArrayTrace(image, trace_shape)

    # add gaussian source to image with increasing amplitude and that follows
    # along the trace. looks like a sawtooth pattern of increasing brightness
    add_gaussian_source(image, amps=np.linspace(1, 5, image.shape[1]), means=trace_shape)

    # horne extraction with spatial_profile=='interpolated_profile'
    # also tests that non-default parameters in the input dictionary format work
    ex = HorneExtract(
        image.data,
        trace,
        spatial_profile={
            "name": "interpolated_profile",
            "n_bins_interpolated_profile": 3,
            "interp_degree_interpolated_profile": (1, 1),
        },
        bkgrd_prof=None,
        variance=np.ones(image.data.shape),
    )

    # need to run produce extract.spectrum to access _interp_spatial_prof
    ex.spectrum

    # evaluate interpolated profile on a grid of trace-relative offsets covering
    # every offset present in the image
    offsets = np.arange(-nrows, nrows + 1)
    interp_prof = ex._interp_spatial_prof(np.arange(ncols), offsets).T

    # the shifting position and amplitude should be accounted for, so the fit
    # spatial profile should just represent the shape as a function of
    # wavelength in this case, that is a gaussian with the area normalized at
    # each wavelength and a constant mean position

    # make sure that the fit spatial prof is normalized correctly
    assert_quantity_allclose(np.sum(interp_prof, axis=0), 1.0)

    # and that shifts in trace position are accounted for (to integer level):
    # the profile peaks at zero offset from the trace
    assert np.all(offsets[np.argmax(interp_prof, axis=0)] == 0)


def test_horne_interpolated_nbins_fails(mk_test_img):
    # make sure that HorneProfile spatial_profile='interpolated_profile' correctly
    # fails when the number of samples is greater than the size of the image
    image = mk_test_img
    trace = FlatTrace(image, 5)

    with pytest.raises(ValueError):
        ex = HorneExtract(
            image.data,
            trace,
            spatial_profile={"name": "interpolated_profile", "n_bins_interpolated_profile": 100},
        )
        ex.spectrum


def test_horne_uncertainty_propagation():
    """Test that HorneExtract propagates uncertainties correctly."""
    # Create an image with a Gaussian source and uniform variance
    nrows, ncols = 20, 30
    input_variance = 4.0
    img = Spectrum(
        np.zeros((nrows, ncols)) * u.DN,
        uncertainty=VarianceUncertainty(np.full((nrows, ncols), input_variance) * u.DN**2),
        spectral_axis=np.arange(ncols) * u.pix
    )
    add_gaussian_source(img, amps=100.0, stddevs=2.0, means=10)

    trace = FlatTrace(img, 10)
    extracted = HorneExtract(img, trace)()

    # Check uncertainty exists and is the correct type
    assert extracted.uncertainty is not None
    assert isinstance(extracted.uncertainty, VarianceUncertainty)

    # Verify uncertainty values are finite and positive
    assert np.all(np.isfinite(extracted.uncertainty.array))
    assert np.all(extracted.uncertainty.array > 0)

    # Check units are correct (flux_unit^2)
    assert extracted.uncertainty.unit == u.DN**2

    # Calculate expected variance analytically.
    # For optimal extraction: var_out = norms^2 / sum(kernel^2 / var_in)
    # With uniform variance: var_out = var_in * norms^2 / sum(kernel^2)
    # where kernel is the normalized spatial profile and norms = sum(kernel) = 1
    gauss = models.Gaussian1D(amplitude=100.0, mean=10.0, stddev=2.0)
    kernel = gauss(np.arange(nrows))
    kernel_normalized = kernel / kernel.sum()
    expected_variance = input_variance / np.sum(kernel_normalized**2)

    # All columns should have the same uncertainty (uniform source and variance)
    assert np.allclose(extracted.uncertainty.array, expected_variance, rtol=1e-5)


def test_horne_uncertainty_stddev_type():
    """Test that StdDevUncertainty type is preserved in HorneExtract."""
    nrows, ncols = 20, 30
    img = Spectrum(
        np.zeros((nrows, ncols)) * u.DN,
        uncertainty=StdDevUncertainty(np.full((nrows, ncols), 2.0) * u.DN),
        spectral_axis=np.arange(ncols) * u.pix
    )
    add_gaussian_source(img, amps=100.0, stddevs=2.0, means=10)

    trace = FlatTrace(img, 10)
    extracted = HorneExtract(img, trace)()

    assert isinstance(extracted.uncertainty, StdDevUncertainty)
    assert np.all(np.isfinite(extracted.uncertainty.array))
    assert np.all(extracted.uncertainty.array > 0)
    assert extracted.uncertainty.unit == u.DN


def test_horne_uncertainty_inverse_variance_type():
    """Test that InverseVariance type is preserved in HorneExtract."""
    nrows, ncols = 20, 30
    img = Spectrum(
        np.zeros((nrows, ncols)) * u.DN,
        uncertainty=InverseVariance(np.full((nrows, ncols), 0.25) / u.DN**2),
        spectral_axis=np.arange(ncols) * u.pix
    )
    add_gaussian_source(img, amps=100.0, stddevs=2.0, means=10)

    trace = FlatTrace(img, 10)
    extracted = HorneExtract(img, trace)()

    assert isinstance(extracted.uncertainty, InverseVariance)
    assert np.all(np.isfinite(extracted.uncertainty.array))
    assert np.all(extracted.uncertainty.array > 0)
    assert extracted.uncertainty.unit == 1 / u.DN**2


def test_horne_uncertainty_with_mask():
    """Test uncertainty propagation with masked pixels in HorneExtract."""
    nrows, ncols = 20, 30
    mask = np.zeros((nrows, ncols), dtype=bool)
    # Mask some pixels at column 5
    mask[8:12, 5] = True

    img = Spectrum(
        np.zeros((nrows, ncols)) * u.DN,
        uncertainty=VarianceUncertainty(np.full((nrows, ncols), 4.0) * u.DN**2),
        mask=mask,
        spectral_axis=np.arange(ncols) * u.pix
    )
    add_gaussian_source(img, amps=100.0, stddevs=2.0, means=10)

    trace = FlatTrace(img, 10)
    extracted = HorneExtract(img, trace)()

    assert extracted.uncertainty is not None
    # Uncertainty at masked column should be larger (fewer valid pixels)
    # compared to unmasked columns
    assert extracted.uncertainty.array[5] > extracted.uncertainty.array[0]


class TestMasksExtract:

    def mk_flat_gauss_img(self, nrows=200, ncols=160, nan_slices=None, add_noise=True):
        """
        Makes a flat gaussian image for testing, with optional added gaussian
        nosie and optional data values set to NaN. Variance is included, which
        is required by HorneExtract. Returns a Spectrum with flux, spectral
        axis, and uncertainty.
        """

        sigma_pix = 4
        col_model = models.Gaussian1D(amplitude=1, mean=nrows / 2, stddev=sigma_pix)
        spec2dvar = np.ones((nrows, ncols))
        noise = 0
        if add_noise:
            rng = np.random.default_rng(7)
            sigma_noise = 1
            noise = rng.normal(scale=sigma_noise, size=(nrows, ncols))

        index_arr = np.tile(np.arange(nrows), (ncols, 1))
        img = col_model(index_arr.T) + noise

        if nan_slices:  # add nans in data
            for s in nan_slices:
                img[s] = np.nan

        wave = np.arange(0, img.shape[1], 1)
        objectspec = Spectrum(
            spectral_axis=wave * u.m,
            flux=img * u.Jy,
            uncertainty=VarianceUncertainty(spec2dvar * u.Jy * u.Jy),
        )

        return objectspec

    def test_boxcar_fully_masked(self):
        """
        Test that the appropriate error is raised by `BoxcarExtract` when image
        is fully masked/NaN.
        """
        return

        img = self.mk_flat_gauss_img()
        trace = FitTrace(img)

        with pytest.raises(ValueError, match="Image is fully masked."):
            # fully NaN image
            img = np.zeros((4, 5)) * np.nan
            Background(img, traces=trace, width=2)

        with pytest.raises(ValueError, match="Image is fully masked."):
            # fully masked image (should be equivalent)
            img = NDData(np.ones((4, 5)), mask=np.ones((4, 5)))
            Background(img, traces=trace, width=2)

        # Now test that an image that isn't fully masked, but is fully masked
        # within the window determined by `width`, produces the correct result
        msg = "Image is fully masked within background window determined by `width`."
        with pytest.raises(ValueError, match=msg):
            img = self.mk_img(nrows=12, ncols=12, nan_slices=[np.s_[3:10, :]])
            Background(img, traces=FlatTrace(img, 6), width=7)
