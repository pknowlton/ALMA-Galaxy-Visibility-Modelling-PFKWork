r"""
Dynesty Visualization, Residual Imaging, and Post-Processing
=============================================================
This script post-processes the results of a Dynesty nested sampling run:
1. Restores the sampling state from the checkpoint file (`<run_name>_checkpoint.save`).
2. Extracts parameter posteriors and selects the maximum-likelihood joint sample
   as the best-fit model ($\hat{\theta}_{\text{ML}}$).
3. Generates Dynesty diagnostic figures (run progression summary and corner plot).
4. Evaluates best-fit synthetic visibilities and subtracts them from the observed data
   to produce residual visibilities: $V_{\text{resid}} = V_{\text{obs}} - V_{\text{mod}}$.
5. Implants residual visibilities into CASA Measurement Sets (`.ms`) and performs
   synthesis imaging (`tclean` with `niter=0` for dirty residuals) and primary beam correction.
6. Convolves the intrinsic sky model with the synthesized restoring beam for like-for-like
   image-plane comparison against the restored CLEAN data image.
7. Generates multi-panel comparison figures showing:
   [Observed CLEAN Image | Model Sky Intensity (Beam Convolved) | Residual Visibilities]
   with and without contour overlays, saving all figures to a multipage PDF.

Requirements:
    - Python environment with Dynesty, CASA (casatools, casatasks), Astropy, and Matplotlib.
"""

import os
os.environ["CASACORE_MEASURES_AUTO_UPDATE"] = "false"

from matplotlib import pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.patches import Polygon
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy import units as u
from astropy.nddata.utils import Cutout2D
from astropy.coordinates import SkyCoord
from astropy.convolution import Gaussian2DKernel, convolve_fft
try:
    from astropy.visualization.wcsaxes import add_beam
except ImportError:
    try:
        from astropy.visualization.wcsaxes.patches import add_beam
    except ImportError:
        add_beam = None
from matplotlib import rc
from galario.double import get_image_size
from casatools import table
from casatasks import exportfits, tclean, impbcor

import argparse
from dynesty import DynamicNestedSampler
from dynesty import utils as dyfunc
from dynesty import plotting as dyplot
from model_prof import model_prof, model_addon, IMAGE_NXY
from model_defs import get_spec
from radec_calc import dynest_radec, make_model_wcs, PHASE_CENTER_RA, PHASE_CENTER_DEC
import prior_tform as pt_stream
from uvplot import UVTable
from matplotlib.backends.backend_pdf import PdfPages
import logging
import corner

import shutil
# Enable LaTeX typesetting if latex is available on the host system
if shutil.which('latex'):
    rc('text', usetex=True)
else:
    rc('text', usetex=False)
font = {'family': 'serif',
        'weight': 'bold',
        'size': '14'}
rc('font', **font)

# Panel labels
COLUMN_TITLES = ["Data", "Conv. Model", "Resid."]                               # 3-column overview figures
BLOB_ROW_TITLES = ["Data", "Conv. Model", "Resid.", "Non-Conv. Model"]          # rows of the per-blob zoom figures

def jybm_to_jysr(infile):
    r"""
    Computes the beam solid angle factor to convert Jy/beam into Jy/steradian.

    Radio interferometric images produced by CLEAN deconvolution are calibrated in
    flux density per synthesised beam ($\text{Jy}/\text{beam}$). To obtain physical
    surface brightness ($\text{Jy}/\text{sr}$), the pixel values are divided by the
    beam solid angle:
        $\Omega_{\text{beam}} = \frac{\pi}{4 \ln 2} \cdot \theta_{\text{maj}} \cdot \theta_{\text{min}}$
    where $\theta_{\text{maj}}$ (`BMAJ`) and $\theta_{\text{min}}$ (`BMIN`) are the
    restoring beam major and minor full-width at half-maximum (FWHM) axes.

    Parameters
    ----------
    infile : str
        Path to the FITS image file containing `BMAJ` and `BMIN` in its primary header.

    Returns
    -------
    omega_bm_sr : float
        Synthesised beam solid angle in steradians.
    """
    hdr = fits.open(infile)[0].header
    bmaj = hdr['BMAJ']  # Major axis FWHM in degrees
    bmin = hdr['BMIN']  # Minor axis FWHM in degrees

    # Gaussian beam solid angle in square degrees: pi / (4 * ln(2)) * FWHM_maj * FWHM_min
    omega_bm_deg2 = (np.pi / (4 * np.log(2))) * bmaj * bmin
    # Convert square degrees to steradians: 1 sr = (180 / pi)^2 deg^2
    omega_bm_sr = omega_bm_deg2 / (180 / np.pi)**2
    return omega_bm_sr

def img_prepper(fitsimg):
    """
    Loads a FITS image, extracts WCS coordinates, converts units, and crops a 2D cutout.

    Extracts a field of view centered on the galactic nucleus of NGC 3351.

    Parameters
    ----------
    fitsimg : str
        Path to the input FITS image file.

    Returns
    -------
    im_wcs : astropy.wcs.WCS
        2D celestial World Coordinate System extracted from the FITS header.
    data : numpy.ndarray
        2D image cutout array in surface brightness units ($\text{Jy}/\text{sr}$).
    """
    center = SkyCoord(PHASE_CENTER_RA, PHASE_CENTER_DEC, frame='icrs')
    box_bkg = [36 * u.arcsecond, 36 * u.arcsecond]

    im = fits.open(fitsimg)[0]
    im_wcs = WCS(im.header, naxis=2)
    logging.info(im_wcs)
    conv = jybm_to_jysr(infile=fitsimg)
    # Convert image from Jy/beam to Jy/sr and crop around galaxy center
    im_plot = Cutout2D(im.data / conv, center, box_bkg, wcs=im_wcs)

    return im_plot.wcs, im_plot.data

def convolve_model_with_beam(model_2d, bmaj_deg, bmin_deg, bpa_deg, pixarcsec):
    """
    Convolves an intrinsic 2D sky brightness model with the synthesis restoring beam.

    Parameters
    ----------
    model_2d : numpy.ndarray
        2D intrinsic model image in surface brightness units.
    bmaj_deg : float
        Clean beam major axis FWHM in degrees.
    bmin_deg : float
        Clean beam minor axis FWHM in degrees.
    bpa_deg : float
        Clean beam position angle in degrees East of North.
    pixarcsec : float
        Pixel scale in arcseconds per pixel.

    Returns
    -------
    numpy.ndarray
        Beam-convolved model image matching the resolution of the restored CLEAN image.
    """
    if bmaj_deg <= 0 or bmin_deg <= 0:
        return model_2d

    fwhm_to_sigma = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    sigma_maj_pix = (bmaj_deg * 3600.0 * fwhm_to_sigma) / pixarcsec
    sigma_min_pix = (bmin_deg * 3600.0 * fwhm_to_sigma) / pixarcsec

    # Astropy Gaussian2DKernel theta is measured counter-clockwise from X-axis.
    # At theta = 0, y_stddev (sigma_maj) is aligned with Y-axis (North).
    # Since BPA is measured East of North (counter-clockwise on the sky), theta = bpa_deg.
    theta_rad = np.radians(bpa_deg)
    beam_kernel = Gaussian2DKernel(
        x_stddev=sigma_min_pix,
        y_stddev=sigma_maj_pix,
        theta=theta_rad
    )
    convolved = convolve_fft(model_2d, beam_kernel, normalize_kernel=True)
    return convolved

def safe_add_beam(ax, header=None, frame=False, color='white', corner='bottom left', fill=True, linestyle='-', linewidth=1.5):
    """
    Safely adds a synthesised restoring beam patch to a celestial WCSAxes subplot.
    Supports filled or outlined (e.g. dotted) ellipses.
    """
    if header is None or 'BMAJ' not in header:
        return
    if add_beam is not None:
        try:
            if fill:
                add_beam(ax, header=header, frame=frame, color=color, corner=corner)
            else:
                add_beam(ax, header=header, frame=frame, corner=corner, fill=False, edgecolor=color, linestyle=linestyle, linewidth=linewidth)
            return
        except Exception as e:
            logging.warning(f"Could not add beam to axis: {e}")
    # Fallback for environments with astropy < 5.3 lacking add_beam
    try:
        from matplotlib.patches import Ellipse
        bmaj_deg = header.get('BMAJ', 0.0)
        bmin_deg = header.get('BMIN', 0.0)
        bpa_deg = header.get('BPA', 0.0)
        cdelt = abs(header.get('CDELT2', header.get('CD2_2', 1.0 / 3600.0)))
        bmaj_pix = bmaj_deg / cdelt
        bmin_pix = bmin_deg / cdelt
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        x0 = min(xlim) + 0.1 * abs(xlim[1] - xlim[0])
        y0 = min(ylim) + 0.1 * abs(ylim[1] - ylim[0])
        if fill:
            beam_patch = Ellipse((x0, y0), width=bmin_pix, height=bmaj_pix, angle=bpa_deg,
                                 edgecolor=color, facecolor=color, alpha=0.8, linestyle=linestyle, linewidth=linewidth)
        else:
            beam_patch = Ellipse((x0, y0), width=bmin_pix, height=bmaj_pix, angle=bpa_deg,
                                 edgecolor=color, facecolor='none', fill=False, linestyle=linestyle, linewidth=linewidth)
        ax.add_patch(beam_patch)
    except Exception as e:
        logging.warning(f"Could not add fallback beam patch: {e}")

def build_summary_rows(res, pars_bf, weights, fittype, user, ranges):
    """
    Builds the rows of the final summary table. `user` and `ranges` are the prior
    card table and its compiled Dynesty ranges (from prior_tform.load_priors). Each row is
    [Parameter (unit), Prior Low, Prior High, ML Estimate, Median (+84% / -16%)] and the table contains:
    - Free parameters fitted by Dynesty with integrated units: "Parameter (unit)"
    - Physical conversions:
        - Ring Flux (Jy) [after Ring LogFlux]
        - Ring LogPeak (log(Jy/sr)) [after Ring Flux]
        - Ring LogSigma (log(arcsec)) [after Ring LogPeak]
        - Ring Sigma (arcsec) [after Ring LogSigma]
        - Ring FWHM (arcsec) [after Ring Sigma]
        - Equivalent Flux, LogPeak, Sigma, and FWHM for every modeled blob/clump component.
    - Two-tiered table header:
        - (Prior information) spanning Prior Low & Prior High
        - (Results) spanning ML Estimate & Median (+84% / -16%)
    """
    ARCSEC_TO_RAD = np.pi / (180.0 * 3600.0)
    FWHM_FACTOR = 2.354820045
    spec = get_spec(fittype)

    def get_quantiles(arr):
        return dyfunc.quantile(np.asarray(arr), [0.159, 0.50, 0.841], weights=weights)

    def fmt_val(v):
        if v is None or np.isnan(v):
            return "-"
        abs_v = abs(v)
        if abs_v == 0.0:
            return "0.0"
        if abs_v >= 1e4 or (abs_v < 1e-3 and abs_v > 0):
            return f"{v:.3e}"
        elif abs_v >= 100.0:
            return f"{v:.2f}"
        else:
            return f"{v:.4f}"

    def fmt_quantiles(q_vals):
        median = q_vals[1]
        p1 = max(0.0, q_vals[2] - median)
        m1 = max(0.0, median - q_vals[0])
        return f"{fmt_val(median)} (+{fmt_val(p1)} / -{fmt_val(m1)})"

    # List of table rows: [Parameter (unit), Prior Low, Prior High, ML, Quantile String]
    table_rows = []

    def add_table_row(name, unit, p_low, p_high, ml_val, q_vals):
        param_label = f"{name} ({unit})" if unit else name
        table_rows.append([
            param_label,
            fmt_val(p_low),
            fmt_val(p_high),
            fmt_val(ml_val),
            fmt_quantiles(q_vals)
        ])

    # 1. Ring Component (if present in model)
    if spec.has_ring:
        # Row 1: Ring LogFlux
        q_lf = get_quantiles(res.samples[:, 0])
        add_table_row("Ring LogFlux", "log(Jy)", ranges[0, 0], ranges[0, 1],
                      pars_bf[0], q_lf)

        # Row 2: Ring Flux (Jy)
        flux_samples = 10.0**res.samples[:, 0]
        q_flux = get_quantiles(flux_samples)
        add_table_row("Ring Flux", "Jy", 10.0**ranges[0, 0], 10.0**ranges[0, 1],
                      10.0**pars_bf[0], q_flux)

        # Row 3: Ring LogPeak (log(Jy/sr))
        cos_inc_samples = np.maximum(np.cos(np.radians(res.samples[:, 3])), 0.05)
        area_ring_samples = ((2.0 * np.pi)**1.5) * (res.samples[:, 2] * ARCSEC_TO_RAD) * (10.0**res.samples[:, 1] * ARCSEC_TO_RAD) * cos_inc_samples
        ring_peak_samples = flux_samples / np.maximum(area_ring_samples, 1e-30)
        ring_logpeak_samples = np.log10(np.maximum(ring_peak_samples, 1e-30))
        q_rpeak = get_quantiles(ring_logpeak_samples)

        cos_inc_ml = max(float(np.cos(np.radians(pars_bf[3]))), 0.05)
        area_ring_ml = ((2.0 * np.pi)**1.5) * (pars_bf[2] * ARCSEC_TO_RAD) * (10.0**pars_bf[1] * ARCSEC_TO_RAD) * cos_inc_ml
        ring_peak_ml = (10.0**pars_bf[0]) / max(area_ring_ml, 1e-30)
        ring_logpeak_ml = np.log10(max(ring_peak_ml, 1e-30))

        add_table_row("Ring LogPeak", "log(Jy/sr)", user[0, 0], user[0, 1],
                      ring_logpeak_ml, q_rpeak)

        # Row 4: Ring LogSigma
        q_ls = get_quantiles(res.samples[:, 1])
        add_table_row("Ring LogSigma", "log(arcsec)", ranges[1, 0], ranges[1, 1],
                      pars_bf[1], q_ls)

        # Row 5: Ring Sigma (arcsec)
        sigma_samples = 10.0**res.samples[:, 1]
        q_sigma = get_quantiles(sigma_samples)
        add_table_row("Ring Sigma", "arcsec", user[1, 0], user[1, 1],
                      10.0**pars_bf[1], q_sigma)

        # Row 6: Ring FWHM (arcsec)
        fwhm_samples = FWHM_FACTOR * sigma_samples
        q_fwhm = get_quantiles(fwhm_samples)
        add_table_row("Ring FWHM", "arcsec", FWHM_FACTOR * user[1, 0], FWHM_FACTOR * user[1, 1],
                      FWHM_FACTOR * 10.0**pars_bf[1], q_fwhm)

        # Rows 7-11: Remaining ring parameters
        ring_param_names = ["Ring Rad", "Inc", "PA", "Offset RA", "Offset Dec"]
        ring_param_units = ["arcsec", "degrees", "degrees", "arcsec", "arcsec"]
        for p_idx, (p_name, p_unit) in enumerate(zip(ring_param_names, ring_param_units), start=2):
            q_p = get_quantiles(res.samples[:, p_idx])
            add_table_row(p_name, p_unit, user[p_idx, 0], user[p_idx, 1],
                          pars_bf[p_idx], q_p)

    # Helper function for adding a blob component
    def add_blob_component(blob_label, idx_flux, idx_sigma, prior_logflux_range, prior_peak_log_range, prior_sigma_range):
        # 1. LogFlux
        q_lf = get_quantiles(res.samples[:, idx_flux])
        add_table_row(f"{blob_label} LogFlux", "log(Jy)", prior_logflux_range[0], prior_logflux_range[1],
                      pars_bf[idx_flux], q_lf)

        # 2. Flux (Jy)
        b_flux_samples = 10.0**res.samples[:, idx_flux]
        q_bflux = get_quantiles(b_flux_samples)
        add_table_row(f"{blob_label} Flux", "Jy", 10.0**prior_logflux_range[0], 10.0**prior_logflux_range[1],
                      10.0**pars_bf[idx_flux], q_bflux)

        # 3. LogPeak (log(Jy/sr))
        b_area_samples = 2.0 * np.pi * ((10.0**res.samples[:, idx_sigma] * ARCSEC_TO_RAD)**2)
        b_peak_samples = b_flux_samples / np.maximum(b_area_samples, 1e-30)
        b_logpeak_samples = np.log10(np.maximum(b_peak_samples, 1e-30))
        q_bpeak = get_quantiles(b_logpeak_samples)

        b_area_ml = 2.0 * np.pi * ((10.0**pars_bf[idx_sigma] * ARCSEC_TO_RAD)**2)
        b_peak_ml = (10.0**pars_bf[idx_flux]) / max(b_area_ml, 1e-30)
        b_logpeak_ml = np.log10(max(b_peak_ml, 1e-30))
        add_table_row(f"{blob_label} LogPeak", "log(Jy/sr)", prior_peak_log_range[0], prior_peak_log_range[1],
                      b_logpeak_ml, q_bpeak)

        # 4. LogSigma
        prior_logsigma_min = np.log10(prior_sigma_range[0])
        prior_logsigma_max = np.log10(prior_sigma_range[1])
        q_ls = get_quantiles(res.samples[:, idx_sigma])
        add_table_row(f"{blob_label} LogSigma", "log(arcsec)", prior_logsigma_min, prior_logsigma_max,
                      pars_bf[idx_sigma], q_ls)

        # 5. Sigma (arcsec)
        b_sigma_samples = 10.0**res.samples[:, idx_sigma]
        q_bsigma = get_quantiles(b_sigma_samples)
        add_table_row(f"{blob_label} Sigma", "arcsec", prior_sigma_range[0], prior_sigma_range[1],
                      10.0**pars_bf[idx_sigma], q_bsigma)

        # 6. FWHM (arcsec)
        b_fwhm_samples = FWHM_FACTOR * b_sigma_samples
        q_bfwhm = get_quantiles(b_fwhm_samples)
        add_table_row(f"{blob_label} FWHM", "arcsec", FWHM_FACTOR * prior_sigma_range[0], FWHM_FACTOR * prior_sigma_range[1],
                      FWHM_FACTOR * 10.0**pars_bf[idx_sigma], q_bfwhm)

    # 2. Model-Specific Blob / Profile Components (layout comes from model_defs.py)
    if spec.is_nonuni:
        q_off = get_quantiles(res.samples[:, 7])
        add_table_row("Prof. Offset", "degrees", ranges[7, 0], ranges[7, 1],
                      pars_bf[7], q_off)
        q_amp = get_quantiles(res.samples[:, 8])
        add_table_row("Amp Frac", "", ranges[8, 0], ranges[8, 1],
                      pars_bf[8], q_amp)

    if spec.geometry == 'free':
        # simgauss: one blob followed by its free geometry (Dist, Angle, PA, Offset RA, Offset Dec)
        add_blob_component(spec.blob_name(0), 0, 1,
                           ranges[0],
                           user[0],
                           user[1])
        sim_names = ["Dist", "Angle", "PA", "Offset RA", "Offset Dec"]
        sim_units = ["arcsec", "degrees", "degrees", "arcsec", "arcsec"]
        for s_idx, (s_name, s_unit) in enumerate(zip(sim_names, sim_units), start=2):
            q_s = get_quantiles(res.samples[:, s_idx])
            add_table_row(s_name, s_unit, user[s_idx, 0], user[s_idx, 1],
                          pars_bf[s_idx], q_s)
    else:
        for k in range(spec.n_blobs):
            name = spec.blob_name(k)
            idx_base = spec.blob_index(k)
            add_blob_component(name, idx_base, idx_base + 1,
                               ranges[idx_base],
                               user[idx_base],
                               user[idx_base + 1])
            q_dist = get_quantiles(res.samples[:, idx_base + 2])
            add_table_row(f"{name} Dist", "arcsec", user[idx_base + 2, 0], user[idx_base + 2, 1],
                          pars_bf[idx_base + 2], q_dist)
            q_ang = get_quantiles(res.samples[:, idx_base + 3])
            add_table_row(f"{name} Angle", "degrees", user[idx_base + 3, 0], user[idx_base + 3, 1],
                          pars_bf[idx_base + 3], q_ang)

    return table_rows


def render_summary_table_page(res, pars_bf, weights, fittype, user, ranges, pp):
    """
    Constructs and saves the final summary table PDF page (rows from `build_summary_rows`).
    - Two-tiered table header:
        - (Prior information) spanning Prior Low & Prior High
        - (Results) spanning ML Estimate & Median (+84% / -16%)
    """
    table_rows = build_summary_rows(res, pars_bf, weights, fittype, user, ranges)

    # Render Multi-Level Table onto Matplotlib Figure
    col_labels = ["Parameter", "Low", "High", "ML Estimate", "Median Estimate"]
    col_widths = [0.32, 0.15, 0.15, 0.16, 0.22]
    top_widths = [0.32, 0.30, 0.38]

    fig_height = max(8.5, 0.38 * len(table_rows) + 2.0)
    fig_tab, ax_tab = plt.subplots(figsize=(14, fig_height))
    ax_tab.axis('off')

    n_rows = len(table_rows) + 1  # data rows + 1 subheader
    h_row = 0.85 / (n_rows + 1)
    main_h = n_rows * h_row
    top_h = h_row
    bottom_main = 0.05
    left = 0.05
    width = 0.90

    # Top Super-Header Table: spans (Prior information) and (Results)
    tab_top = ax_tab.table(
        cellText=[['', 'Prior - U(Low, High)', 'Results']],
        colWidths=top_widths,
        bbox=[left, bottom_main + main_h, width, top_h],
        cellLoc='center'
    )

    # Main Data Table
    tab_main = ax_tab.table(
        cellText=table_rows,
        colLabels=col_labels,
        colWidths=col_widths,
        bbox=[left, bottom_main, width, main_h],
        cellLoc='center'
    )

    # Style top super-header
    tab_top[(0, 0)].set_visible(False)
    tab_top[(0, 1)].set_facecolor('#c0c0c0')
    tab_top[(0, 1)].set_text_props(weight='bold', size=11)
    tab_top[(0, 2)].set_facecolor('#c0c0c0')
    tab_top[(0, 2)].set_text_props(weight='bold', size=11)

    # Style main subheader
    for c in range(5):
        tab_main[(0, c)].set_facecolor('#d9d9d9')
        tab_main[(0, c)].set_text_props(weight='bold', size=10)

    # Alternate row colors for enhanced readability
    for row_idx in range(1, len(table_rows) + 1):
        bg_color = '#f5f5f5' if row_idx % 2 == 0 else '#ffffff'
        for col_idx in range(5):
            tab_main[(row_idx, col_idx)].set_facecolor(bg_color)
            tab_main[(row_idx, col_idx)].set_text_props(size=10)

    clean_fittype = fittype.replace('_', r'\_')
    fig_tab.suptitle(f"Dynesty Posterior Summary and Derived Parameters: {clean_fittype}", fontsize=16, y=0.98)
    pp.savefig(fig_tab, bbox_inches='tight')
    plt.close(fig_tab)
    logging.info('Successfully saved final summary table page to PDF...')

def prior_sector_outlines(pars_bf, fittype, ranges, n_arc=60):
    """
    Outlines (in RA/Dec degrees) of the region each blob's position prior allows.

    A blob's position is described by polar coordinates around the disk centre:
    a distance [arcsec] and an angle [deg, East of North, added to the disk position angle].
    The prior on those two numbers is a range each, which traces out an annular sector:
    between an inner and outer radius, and between a start and end angle.

    The sectors use the same disk centre and position angle as the fitted blob positions
    (see `dynest_radec` in radec_calc.py), so they line up with the fitted blobs.

    Parameters
    ----------
    pars_bf : array_like
        Best-fit parameters (supplies the disk position angle and centre offsets).
    fittype : str
        Model name registered in model_defs.py.
    ranges : numpy.ndarray
        Compiled prior ranges from the prior card (prior_tform.load_priors).
    n_arc : int
        Points used to draw each curved edge.

    Returns
    -------
    outlines : list of numpy.ndarray
        One (N, 2) array of (RA, Dec) degrees per blob (empty list for models without blobs).
    """
    spec = get_spec(fittype)
    if spec.n_blobs == 0:
        return []

    posangle, dRA, dDec = spec.geometry_params(pars_bf)
    phase_center = SkyCoord(PHASE_CENTER_RA, PHASE_CENTER_DEC, frame='icrs')
    center = phase_center.spherical_offsets_by(dRA * u.arcsec, dDec * u.arcsec)

    outlines = []
    for k in range(spec.n_blobs):
        i = spec.blob_index(k)
        r_in, r_out = ranges[i + 2]            # Dist prior [arcsec]
        ang_lo, ang_hi = ranges[i + 3]         # Angle prior [deg]
        if ang_hi < ang_lo:
            ang_hi += 360.0
        sky_ang = np.linspace(ang_lo, ang_hi, n_arc) + posangle   # same convention as dynest_radec

        outer = center.directional_offset_by(sky_ang * u.deg, r_out * u.arcsec)
        inner = center.directional_offset_by(sky_ang[::-1] * u.deg, r_in * u.arcsec)
        # Outer arc one way, inner arc back the other way; the two straight ends close the sector
        ra = np.concatenate([outer.ra.deg, inner.ra.deg])
        dec = np.concatenate([outer.dec.deg, inner.dec.deg])
        outlines.append(np.column_stack([ra, dec]))
    return outlines


def render_prior_sector_page(pp, data_plot, model_plot, resid_plot, data_wcs, mod_wcs, hdr_data,
                             outlines, vmin, vmax):
    """
    One-row figure (Data | Conv. Model | Resid.) with each blob's position prior drawn on
    every panel as a dotted teal annular sector. Same layout and colour scale as the
    first row of the overview figure.
    """
    fig = plt.figure(figsize=(24, 8.5))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 0.04], wspace=0.08,
                          left=0.08, right=0.91, bottom=0.17, top=0.86)

    axes = [
        fig.add_subplot(gs[0, 0], projection=data_wcs),
        fig.add_subplot(gs[0, 1], projection=mod_wcs),
        fig.add_subplot(gs[0, 2], projection=data_wcs),
    ]
    images = [data_plot, model_plot, resid_plot]

    for ax, img, col_title in zip(axes, images, COLUMN_TITLES):
        im = ax.imshow(img, vmin=vmin, vmax=vmax, origin='lower', cmap='inferno', rasterized=True)
        ax.set_title(col_title, size=24)
        ax.set_xlabel(r'', size=0)
        ax.set_ylabel(r'', size=0)
        safe_add_beam(ax, header=hdr_data, frame=False, color='white', corner='bottom left')

        ax.set_autoscale_on(False)   # keep the image limits; do not zoom out to fit the sectors
        for outline in outlines:
            ax.add_patch(Polygon(outline, closed=True, fill=False, edgecolor='cyan', linestyle=':',
                                 linewidth=2.5, transform=ax.get_transform('world'), zorder=12))

    # Hide y tick labels on columns 1 and 2
    for ax in axes[1:]:
        ax.coords[1].set_ticklabel_visible(False)

    cax = fig.add_subplot(gs[0, 3])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label(r'Specific Intensity (MJy/sr)', size=22)

    fig.canvas.draw()
    bbox = axes[0].get_position()
    fig.text(0.025, (bbox.y0 + bbox.y1) / 2, r"Declination (J2000)", va='center', ha='center', rotation='vertical', size=22)
    x_mid = (axes[0].get_position().x0 + axes[2].get_position().x1) / 2
    fig.text(x_mid, 0.05, r"Right Ascension (J2000)", ha='center', va='center', size=22)

    pp.savefig(fig)
    plt.close(fig)


def circular_mean_and_dispersion(samples, weights, period=360.0):
    """
    Computes circular mean and angular dispersion for periodic parameters.
    period = 180.0 for axial parameters (e.g. disk PA); period = 360.0 for directional angles.
    """
    scale = 2.0 * np.pi / period
    s = np.sum(weights * np.sin(scale * samples))
    c = np.sum(weights * np.cos(scale * samples))
    w_sum = np.sum(weights)
    mean_angle = (np.arctan2(s, c) / scale) % period
    R = np.clip(np.hypot(s, c) / w_sum, 1e-12, 1.0)
    circ_std = np.sqrt(-2.0 * np.log(R)) / scale
    return mean_angle, circ_std

def main():
    """
    Main visualization and post-processing routine.
    """
    parser = argparse.ArgumentParser(
        description="Visualize Dynesty results, compute visibility residuals, and generate CASA images."
    )
    parser.add_argument("fittype", type=str, help="Model configuration identifier (e.g. 'twod_gaussring').")
    parser.add_argument(
        "--casa-dir", required=True,
        help="Folder holding the CASA measurement sets for the dataset that was fitted, "
             "e.g. 'casa_dir_freq' or 'casa_dir_freq_residiii'. The launch scripts derive this from the data table name."
    )
    parser.add_argument(
        "--output-dir", default="./output/",
        help="Folder holding the run_dynesty.py checkpoint (read) and receiving the log, PDF and FITS products "
             "(written). Created if missing. Default: ./output/"
    )
    parser.add_argument(
        "--run-name", default=None,
        help="Run name used to name the checkpoint, log and PDF (default: the fittype)."
    )
    parser.add_argument(
        "--prior-card", default="prior_card.pc",
        help="Prior card used for the fit (see prior_tform.py). Default: prior_card.pc"
    )
    pargs = parser.parse_args()

    fittype = pargs.fittype
    run_name = pargs.run_name or fittype
    casa_dir = pargs.casa_dir
    output_dir = pargs.output_dir
    os.makedirs(output_dir, exist_ok=True)

    logfile = os.path.join(output_dir, run_name + '_dynesty.log')
    logging.basicConfig(
        filename=logfile,
        filemode='a',
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        force=True
    )
    logging.info("==========Visualization Output==========")
    logging.info('Run name: %s', run_name)
    logging.info('Fittype: %s', fittype)
    logging.info(f"CASA folder: {casa_dir}")
    logging.info(f"Output folder: {output_dir}")

    prior_user, prior_ranges = pt_stream.load_priors(pargs.prior_card, fittype)
    logging.info(f"Prior card: {pargs.prior_card}")

    # --------------------------------------------------------------------------
    # 1. Restore Dynesty Checkpoint & Coherent Best-Fit Parameter Selection
    # --------------------------------------------------------------------------
    check_file = os.path.join(output_dir, run_name + '_checkpoint.save')
    sampler = DynamicNestedSampler.restore(check_file)
    res = sampler.results

    logging.info(f"Read in the results from the saved checkpoint file {check_file}")

    labels, units, ndim = model_addon(fittype)

    logging.info(f"Dimensions for {fittype}: {ndim}")
    logging.info(f"Parameters for {fittype}: {labels}")

    logz = res.logz[-1]
    weights = np.exp(res.logwt - logz)

    # Use the maximum-likelihood posterior sample as the coherent joint best fit
    best_idx = np.argmax(res.logl)
    pars_bf = res.samples[best_idx].copy()
    logging.info(f"Coherent Joint Best-Fit (Maximum Likelihood) Parameters: {pars_bf}")

    # Also log marginal medians, credible intervals, and circular statistics for reporting
    logging.info("Marginal posterior medians and 68% credible intervals:")
    for i in range(ndim):
        label_lower = labels[i].lower()
        # Disk position angle is identified by its label (not by index: in resid models index 4 is a blob LogFlux)
        if 'posangle' in label_lower or label_lower.strip() == 'pa':
            c_mean, c_std = circular_mean_and_dispersion(res.samples[:, i], weights, period=180.0)
            logging.info(f"  {labels[i]:<25} : Circular Axial Mean = {c_mean:.4f} deg (circ std = {c_std:.4f} deg) [180-deg axial]")
        elif 'ang' in label_lower:
            c_mean, c_std = circular_mean_and_dispersion(res.samples[:, i], weights, period=360.0)
            logging.info(f"  {labels[i]:<25} : Circular Mean = {c_mean:.4f} deg (circ std = {c_std:.4f} deg) [360-deg circular]")

        quantiles = dyfunc.quantile(res.samples[:, i], [0.159, 0.5, 0.841], weights=weights)
        median = quantiles[1]
        m1 = median - quantiles[0]
        p1 = quantiles[2] - median
        if 'flux' in label_lower:
            flux_mjy = (10.0**median) * 1e3
            logging.info(f"  {labels[i]:<25} : {median:.4f} (+{p1:.4f} / -{m1:.4f}) {units[i]}  -->  Flux = {flux_mjy:.4f} mJy")
        elif 'sigma' in label_lower:
            sigma_arcsec = 10.0**median
            fwhm_arcsec = 2.35482 * sigma_arcsec
            logging.info(f"  {labels[i]:<25} : {median:.4f} (+{p1:.4f} / -{m1:.4f}) {units[i]}  -->  Sigma = {sigma_arcsec:.4f}\", FWHM = {fwhm_arcsec:.4f}\"")
        else:
            logging.info(f"  {labels[i]:<25} : {median:.4f} (+{p1:.4f} / -{m1:.4f}) {units[i]}")

    pdf_plot = os.path.join(output_dir, run_name + '_plots.pdf')
    pp = PdfPages(pdf_plot)
    logging.info(f'Plot File: {pdf_plot}')

    # --------------------------------------------------------------------------
    # 2. Dynesty Run Summary & Corner Plots
    # --------------------------------------------------------------------------
    fig, axes = dyplot.runplot(res)
    fig.tight_layout()
    pp.savefig(fig)
    plt.close(fig)
    logging.info('Successfully saved the summary plot...')

    logging.info(f"Total samples: {len(weights)}")
    logging.info(f"Non-zero weight samples: {np.count_nonzero(weights)}")
    logging.info(f"Max weight / Sum weight: {np.max(weights) / np.sum(weights):.4f}")
        
    fig, axes = dyplot.cornerplot(
        res, labels=labels, quantiles=[0.159, 0.5, 0.841],
        color='dodgerblue', show_titles=True
    )
    pp.savefig(fig, dpi=300)
    plt.close(fig)
    logging.info('Successfully saved the corner plot...')

    # --------------------------------------------------------------------------
    # 3. Load Observed Visibilities for Residual Calculation
    # --------------------------------------------------------------------------
    # The CASA folder comes from --casa-dir (chosen by the launch script from the data file name)
    ms = './' + casa_dir + '/M95_C5+C2_cont93_uvtable.ms'
    msx = './' + casa_dir + '/M95_C5+C2_cont93_trimmedXX.ms'
    msy = './' + casa_dir + '/M95_C5+C2_cont93_trimmedYY.ms'

    data_imgname = './' + casa_dir + '/M95_cont93GHz_auto'
    resid_imgname = './' + casa_dir + '/M95_cont93GHz_residual'

    # Ingest XX baseline visibilities with frequency awareness
    raw_x = np.require(np.loadtxt(msx + '.uvtable.txt', unpack=True), requirements='C')
    if len(raw_x) >= 6:
        u_datx, v_datx, Re_datx, Im_datx, w_datx, freq_x = raw_x[:6]
        wavelength_x = 299792458.0 / freq_x
        u_datx = u_datx / wavelength_x
        v_datx = v_datx / wavelength_x
    else:
        u_datx, v_datx, Re_datx, Im_datx, w_datx = raw_x[:5]
    vis_datx = np.array(Re_datx + 1j * Im_datx, dtype=np.complex256)

    # Ingest YY baseline visibilities with frequency awareness
    raw_y = np.require(np.loadtxt(msy + '.uvtable.txt', unpack=True), requirements='C')
    if len(raw_y) >= 6:
        u_daty, v_daty, Re_daty, Im_daty, w_daty, freq_y = raw_y[:6]
        wavelength_y = 299792458.0 / freq_y
        u_daty = u_daty / wavelength_y
        v_daty = v_daty / wavelength_y
    else:
        u_daty, v_daty, Re_daty, Im_daty, w_daty = raw_y[:5]
    vis_daty = np.array(Re_daty + 1j * Im_daty, dtype=np.complex256)

    # Compute Fourier grid dimensions
    _, dxy = get_image_size(u_datx, v_datx, verbose=True)
    nxy = IMAGE_NXY
    dxy_arcsec = dxy * 206265.0
    logging.info(f'nxy: {nxy} pixels')
    logging.info(f'dxy: {dxy} radians')
    logging.info(f'dxy: {dxy_arcsec} arcsecs')
    args_vis = (nxy, dxy)
    vis_x_dat = (u_datx, v_datx, Re_datx, Im_datx, w_datx)

    # Sample best-fit model visibilities using Galario
    logging.info('Evaluating best-fit model visibilities via Galario...')
    model = model_prof(pars_bf, args_vis, vis_x_dat, 'vis', fittype)
    logging.info('Successfully computed best fit model visibilities...')

    # Compute residual complex visibilities
    resid_visx = vis_datx - model
    resid_visy = vis_daty - model
    logging.info('Residual visibilities calculated...')

    # --------------------------------------------------------------------------
    # 3b. Visibility-Domain uvplot Diagnostic
    # --------------------------------------------------------------------------
    chi2_vis_x = np.sum(w_datx * (np.real(resid_visx)**2 + np.imag(resid_visx)**2))
    dof_x = 2 * len(vis_datx) - ndim
    red_chi2_x = chi2_vis_x / dof_x
    logging.info(f"Visibility-domain XX fit: chi2 = {chi2_vis_x:.2e}, dof = {dof_x}, reduced chi2 = {red_chi2_x:.4f}")

    logging.info('Generating visibility radial profile via uvplot...')
    try:
        uv_data = UVTable(
            uvtable=[u_datx, v_datx, Re_datx, Im_datx, w_datx],
            columns=['u', 'v', 'Re', 'Im', 'weights']
        )
        uv_mod = UVTable(
            uvtable=[u_datx, v_datx, np.real(model), np.imag(model), w_datx],
            columns=['u', 'v', 'Re', 'Im', 'weights']
        )
        uvdist_max = np.max(np.hypot(u_datx, v_datx))
        uvbin_size = uvdist_max / 40.0

        fig_uv = plt.figure(figsize=(24, 10))
        gs = fig_uv.add_gridspec(2, 1, height_ratios=[4, 1], hspace=0.0)
        ax_uv1 = fig_uv.add_subplot(gs[0])
        ax_uv2 = fig_uv.add_subplot(gs[1], sharex=ax_uv1)
        axes_list = [ax_uv1, ax_uv2]

        uv_data.plot(axes=axes_list, color='black', linestyle='.', label='Observed Data', uvbin_size=uvbin_size)
        uv_mod.plot(axes=axes_list, color='crimson', linestyle='-', label='Model Best Fit', uvbin_size=uvbin_size, yerr=False)

        ax_uv1.yaxis.set_label_coords(-0.05, 0.5)
        ax_uv2.yaxis.set_label_coords(-0.05, 0.5)
        ax_uv1.legend(loc='upper right', fontsize=16)
        if ax_uv2.get_legend():
            ax_uv2.get_legend().remove()
        fig_uv.subplots_adjust(left=0.08, right=0.98, top=0.95, bottom=0.12, hspace=0.0)
        pp.savefig(fig_uv)
        plt.close(fig_uv)
        logging.info('Successfully saved uvplot visibility diagnostics plot...')
    except Exception as e:
        logging.warning(f"Could not generate uvplot diagnostic: {e}")

    # --------------------------------------------------------------------------
    # 4. Implant Residual Visibilities into CASA Measurement Sets
    # --------------------------------------------------------------------------
    tb = table()

    tb.open(msx)
    msdata = tb.getcol('DATA')
    tb.close()

    msdata_shape = msdata.shape
    implant_visx = np.reshape(resid_visx, msdata_shape)
    implant_visy = np.reshape(resid_visy, msdata_shape)

    # Write residuals for XX polarization
    os.system('rm -rf ' + msx + '.residual.ms')
    os.system('cp -R ' + msx + ' ' + msx + '.residual.ms')
    tb.open(msx + '.residual.ms', nomodify=False)
    tb.putcol('DATA', implant_visx)
    tb.flush()
    tb.close()

    # Write residuals for YY polarization
    os.system('rm -rf ' + msy + '.residual.ms')
    os.system('cp -R ' + msy + ' ' + msy + '.residual.ms')
    tb.open(msy + '.residual.ms', nomodify=False)
    tb.putcol('DATA', implant_visy)
    tb.flush()
    tb.close()

    logging.info('Residual data put into .residual.ms')

    # --------------------------------------------------------------------------
    # 5. CASA Synthesis Imaging and Primary Beam Correction
    # --------------------------------------------------------------------------
    # Clean observed data
    os.system('rm -rf ' + data_imgname + '.*')
    tclean(
        vis=ms,
        datacolumn='data',
        imagename=data_imgname,
        imsize=[nxy, nxy],
        cell=dxy_arcsec,
        specmode='mfs',
        gridder='standard',
        deconvolver='hogbom',
        restoringbeam='common',
        weighting='briggs',
        robust=1.0,
        niter=10000,
        interactive=False,
        threshold='5.52e-5 Jy',
        # Clean mask: 17 arcsec radius, centre offset 0.17 arcsec in y (set in arcsec so it is independent of pixel size)
        mask=f'circle[[{nxy // 2}pix,{nxy // 2 + round(0.17 / dxy_arcsec)}pix],{round(17.0 / dxy_arcsec)}pix]'
    )

    # Image residual visibilities: use niter=0 for pristine dirty residual diagnostic
    os.system('rm -rf ' + resid_imgname + '.*')
    tclean(
        vis=[msx + '.residual.ms', msy + '.residual.ms'],
        datacolumn='data',
        imagename=resid_imgname,
        imsize=[nxy, nxy],
        cell=dxy_arcsec,
        specmode='mfs',
        gridder='standard',
        deconvolver='hogbom',
        restoringbeam='common',
        weighting='briggs',
        robust=1.0,
        niter=0,  # Dirty residual map: prevents non-linear deconvolution of noise
        interactive=False
    )

    # Primary beam correction and FITS export
    os.system('rm -rf ' + data_imgname + '.image.pbcor')
    os.system('rm -rf ' + data_imgname + '.fits')
    os.system('rm -rf ' + data_imgname + '.image.fits')
    os.system('rm -rf ' + resid_imgname + '.image.pbcor')
    os.system('rm -rf ' + resid_imgname + '.fits')
    os.system('rm -rf ' + resid_imgname + '.dirty.fits')

    # Export both uncorrected dirty residual (stationary noise) and PB-corrected images
    exportfits(data_imgname + '.image', fitsimage=data_imgname + '.image.fits', dropdeg=True)
    impbcor(data_imgname + '.image', pbimage=data_imgname + '.pb', outfile=data_imgname + '.image.pbcor')
    exportfits(data_imgname + '.image.pbcor', fitsimage=data_imgname + '.fits', dropdeg=True)

    exportfits(resid_imgname + '.image', fitsimage=resid_imgname + '.dirty.fits', dropdeg=True)
    impbcor(resid_imgname + '.image', pbimage=resid_imgname + '.pb', outfile=resid_imgname + '.image.pbcor')
    exportfits(resid_imgname + '.image.pbcor', fitsimage=resid_imgname + '.fits', dropdeg=True)

    logging.info('CASA imaging and FITS export completed...')

    # --------------------------------------------------------------------------
    # 6. Generate 2D Model Sky Map & Multi-Panel Comparison Figures
    # --------------------------------------------------------------------------
    data_wcs, data_plot = img_prepper(data_imgname + '.fits')
    resid_wcs, resid_plot = img_prepper(resid_imgname + '.fits')

    # Header parameters for restoring beam
    hdr_data = fits.open(data_imgname + '.fits')[0].header
    bmaj_deg = hdr_data.get('BMAJ', 0.0)
    bmin_deg = hdr_data.get('BMIN', 0.0)
    bpa_deg = hdr_data.get('BPA', 0.0)

    logging.info(f'Beam Parameters: BMAJ={bmaj_deg*3600}, BMIN={bmin_deg*3600}, BPA={bpa_deg}')

    numpix = data_plot.shape[0]
    pixarcsec = abs(data_wcs.wcs.cdelt[1]) * 3600.0

    args_plot = (numpix, pixarcsec)
    logging.info(f'Parameters for model grid: {args_plot}')

    ring_model_intrinsic = model_prof(pars_bf, args_plot, vis_x_dat, 'plot', fittype)
    logging.info('Successfully computed intrinsic model for plotting...')

    # Convolve model with synthesized restoring beam for like-for-like comparison
    ring_model = convolve_model_with_beam(ring_model_intrinsic, bmaj_deg, bmin_deg, bpa_deg, pixarcsec)
    logging.info('Convolved intrinsic model with restoring beam...')

    phase_center = SkyCoord(PHASE_CENTER_RA, PHASE_CENTER_DEC, frame='icrs')
    mod_wcs = make_model_wcs(phase_center.ra.deg, phase_center.dec.deg, pixarcsec, shape=(numpix, numpix))

    # Pre-calculate celestial coordinates for the ring peak profile (white dashed ellipse)
    # (Models with their own ring use the fitted values; others use the fixed best-fit 3-blob ring from model_defs.py.)
    ring_rad, inc_deg, pa_deg, dRA, dDec = get_spec(fittype).display_ring_geometry(pars_bf)
    inc = np.radians(inc_deg)
    pa = np.radians(pa_deg)

    theta_ellipse = np.linspace(0, 2 * np.pi, 500)
    x_pa = ring_rad * np.cos(inc) * np.sin(theta_ellipse)
    y_pa = ring_rad * np.cos(theta_ellipse)

    x_shifted = x_pa * np.cos(pa) + y_pa * np.sin(pa)
    y_shifted = -x_pa * np.sin(pa) + y_pa * np.cos(pa)

    ngc3351_center = phase_center.spherical_offsets_by(dRA * u.arcsec, dDec * u.arcsec)
    ellipse_sky = ngc3351_center.spherical_offsets_by(x_shifted * u.arcsec, y_shifted * u.arcsec)
    ellipse_ra = ellipse_sky.ra.deg
    ellipse_dec = ellipse_sky.dec.deg

    # Convert surface brightness from Jy/sr to MJy/sr
    data_plot /= 1e6
    resid_plot /= 1e6
    ring_model /= 1e6
    ring_model_intrinsic_mjy = ring_model_intrinsic / 1e6

    dynest_coords = dynest_radec(pars_bf, fittype)
    dynest_ra, dynest_dec = zip(*dynest_coords)

    # --- Combined 2x3 Comparison (Data, Model, Residuals with & without Overlays) ---
    fig = plt.figure(figsize=(24, 15))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 0.04], wspace=0.08, hspace=0.08,
                           left=0.08, right=0.91, bottom=0.09, top=0.94)

    vmin_full = np.percentile(data_plot, 1)
    vmax_full = np.percentile(data_plot, 99.95)

    # Row 0: Data, Model, Dirty Residuals
    ax00 = fig.add_subplot(gs[0, 0], projection=data_wcs)
    im00 = ax00.imshow(data_plot, vmin=vmin_full, vmax=vmax_full, origin='lower', cmap='inferno', rasterized=True)

    ax01 = fig.add_subplot(gs[0, 1], projection=mod_wcs)
    im01 = ax01.imshow(ring_model, vmin=vmin_full, vmax=vmax_full, origin='lower', cmap='inferno', rasterized=True)

    ax02 = fig.add_subplot(gs[0, 2], projection=data_wcs)
    im02 = ax02.imshow(resid_plot, vmin=vmin_full, vmax=vmax_full, origin='lower', cmap='inferno', rasterized=True)

    row0_axes = [ax00, ax01, ax02]
    for ax, col_title in zip(row0_axes, COLUMN_TITLES):
        ax.set_title(col_title, size=24)
        safe_add_beam(ax, header=hdr_data, frame=False, color='white', corner='bottom left')

    # Row 1: Data, Model, Dirty Residuals with Fitted Cluster & Ring Overlays
    ax10 = fig.add_subplot(gs[1, 0], projection=data_wcs)
    im10 = ax10.imshow(data_plot, vmin=vmin_full, vmax=vmax_full, origin='lower', cmap='inferno', rasterized=True)

    ax11 = fig.add_subplot(gs[1, 1], projection=mod_wcs)
    im11 = ax11.imshow(ring_model, vmin=vmin_full, vmax=vmax_full, origin='lower', cmap='inferno', rasterized=True)

    ax12 = fig.add_subplot(gs[1, 2], projection=data_wcs)
    im12 = ax12.imshow(resid_plot, vmin=vmin_full, vmax=vmax_full, origin='lower', cmap='inferno', rasterized=True)

    row1_axes = [ax10, ax11, ax12]
    for ax in row1_axes:
        ax.set_autoscale_on(False)
        safe_add_beam(ax, header=hdr_data, frame=False, color='white', corner='bottom left')
        # Plot ring peak profile as white dashed ellipse underneath scatter markers
        if ellipse_ra is not None:
            ax.plot(ellipse_ra, ellipse_dec, transform=ax.get_transform('world'),
                    color='white', linestyle='--', linewidth=1.5, zorder=12, label='Ring Ridge Peak')
        ax.scatter(dynest_ra, dynest_dec, transform=ax.get_transform('world'), facecolors='none', edgecolors='dodgerblue', s=100, linewidth=1, zorder=15, label='Fitted Model')
        ax.scatter(phase_center.ra.deg, phase_center.dec.deg, transform=ax.get_transform('world'), color='yellow', marker='+', s=120, linewidth=2, zorder=15, label='Phase Center')

    all_axes = row0_axes + row1_axes
    for ax in all_axes:
        ax.set_xlabel(r'', size=0)
        ax.set_ylabel(r'', size=0)

    # Hide y tick labels on cols 1 and 2
    for ax in [ax01, ax02, ax11, ax12]:
        ax.coords[1].set_ticklabel_visible(False)

    # Hide x tick labels on row 0
    for ax in row0_axes:
        ax.coords[0].set_ticklabel_visible(False)

    # Shared colorbar spanning both rows on the right
    cax = fig.add_subplot(gs[:, 3])
    cbar = fig.colorbar(im12, cax=cax)
    cbar.set_label(r'Specific Intensity (MJy/sr)', size=22)

    fig.canvas.draw()
    # Shared y-axis label in the middle of the two rows
    bbox_top = ax00.get_position()
    bbox_bot = ax10.get_position()
    y_mid = (bbox_top.y1 + bbox_bot.y0) / 2
    fig.text(0.025, y_mid, r"Declination (J2000)", va='center', ha='center', rotation='vertical', size=22)

    # Shared x-axis label in the middle of the 3 columns
    bbox_left = ax10.get_position()
    bbox_right = ax12.get_position()
    x_mid = (bbox_left.x0 + bbox_right.x1) / 2
    fig.text(x_mid, 0.028, r"Right Ascension (J2000)", ha='center', va='center', size=22)

    pp.savefig(fig)
    plt.close(fig)

    # --- 1x3 page: same panels as row 0 above, with each blob's position prior overlaid ---
    prior_outlines = prior_sector_outlines(pars_bf, fittype, prior_ranges)
    if prior_outlines:
        render_prior_sector_page(pp, data_plot, ring_model, resid_plot, data_wcs, mod_wcs, hdr_data,
                                 prior_outlines, vmin_full, vmax_full)
        logging.info('Saved the blob position-prior overlay page...')

    # Save FITS products with full WCS information
    header_data = data_wcs.to_header()
    header_model = mod_wcs.to_header()

    hdu_data = fits.PrimaryHDU(data=data_plot, header=header_data)
    hdu_model = fits.PrimaryHDU(data=ring_model, header=header_model)
    hdu_resid = fits.PrimaryHDU(data=resid_plot, header=header_data)

    carta_dir = os.path.join(output_dir, "carta_files")
    os.makedirs(carta_dir, exist_ok=True)
    hdu_data.writeto(os.path.join(carta_dir, "data_plot.fits"), overwrite=True)
    hdu_model.writeto(os.path.join(carta_dir, "ring_model.fits"), overwrite=True)
    hdu_resid.writeto(os.path.join(carta_dir, "resid_plot.fits"), overwrite=True)

    # --------------------------------------------------------------------------
    # 7. Zoomed-In Blob Analysis & 1D Brightness Profiles (Data, Model, Residuals)
    # --------------------------------------------------------------------------
    blob_box_size = [2 * u.arcsecond, 2 * u.arcsecond]

    for b_idx, (b_ra, b_dec) in enumerate(dynest_coords):
        blob_coord = SkyCoord(b_ra * u.deg, b_dec * u.deg, frame='icrs')

        cutout_data = Cutout2D(data_plot, blob_coord, blob_box_size, wcs=data_wcs)
        cutout_mod = Cutout2D(ring_model, blob_coord, blob_box_size, wcs=mod_wcs)
        cutout_res = Cutout2D(resid_plot, blob_coord, blob_box_size, wcs=data_wcs)
        cutout_mod_int = Cutout2D(ring_model_intrinsic_mjy, blob_coord, blob_box_size, wcs=mod_wcs)

        # Shared scale for convolved data, convolved model, and residuals
        shared_cut_data = [cutout_data.data, cutout_mod.data, cutout_res.data]
        vmin_shared = min(0.0, min(np.percentile(d, 1) for d in shared_cut_data))
        vmax_shared = max(np.max(d) for d in shared_cut_data)
        ylim_min_shared = vmin_shared - 0.02 * (vmax_shared - vmin_shared) if vmin_shared < 0 else 0.0
        ylim_max_shared = vmax_shared * 1.05

        # Independent scale for the unconvolved intrinsic model
        unconv_data = cutout_mod_int.data
        vmin_unconv = min(0.0, float(np.percentile(unconv_data, 1)))
        vmax_unconv = float(np.max(unconv_data))
        ylim_min_unconv = vmin_unconv - 0.02 * (vmax_unconv - vmin_unconv) if vmin_unconv < 0 else 0.0
        ylim_max_unconv = vmax_unconv * 1.05

        cutouts = [
            (cutout_data, vmin_shared, vmax_shared, ylim_min_shared, ylim_max_shared, True),    # Data image
            (cutout_mod, vmin_shared, vmax_shared, ylim_min_shared, ylim_max_shared, False),
            (cutout_res, vmin_shared, vmax_shared, ylim_min_shared, ylim_max_shared, False),
            (cutout_mod_int, vmin_unconv, vmax_unconv, ylim_min_unconv, ylim_max_unconv, False)
        ]

        fig = plt.figure(figsize=(24, 20))
        fig.suptitle(f"YMC {b_idx + 1}", size=24, y=0.98)

        gs = fig.add_gridspec(4, 3, width_ratios=[1.2, 1, 1], wspace=0.32, hspace=0.22,
                               left=0.07, right=0.96, bottom=0.07, top=0.93)

        axes_img = []
        axes_ra = []
        axes_dec = []
        cbars = []

        for r, (cutout, vmin_zoom, vmax_zoom, ylim_min, ylim_max, is_data_img) in enumerate(cutouts):
            cut_data = cutout.data
            cut_wcs = cutout.wcs

            cx_f, cy_f = cut_wcs.world_to_pixel(blob_coord)
            cx = int(round(float(cx_f)))
            cy = int(round(float(cy_f)))

            ny_cut, nx_cut = cut_data.shape

            # 1D RA brightness profile (horizontal slice across all X at Y=cy)
            ra_profile = np.mean(cut_data[cy - 1 : cy + 2, :], axis=0)
            x_indices = np.arange(nx_cut)
            pixel_world_ra = cut_wcs.pixel_to_world(x_indices, np.full(nx_cut, cy))
            # Relative RA offset in arcseconds centered on Gaussian center b_ra
            ra_offsets_arcsec = (pixel_world_ra.ra.deg - b_ra) * np.cos(np.radians(b_dec)) * 3600.0

            # 1D Dec brightness profile (vertical slice across all Y at X=cx)
            dec_profile = np.mean(cut_data[:, cx - 1 : cx + 2], axis=1)
            y_indices = np.arange(ny_cut)
            pixel_world_dec = cut_wcs.pixel_to_world(np.full(ny_cut, cx), y_indices)
            # Relative Dec offset in arcseconds centered on Gaussian center b_dec
            dec_offsets_arcsec = (pixel_world_dec.dec.deg - b_dec) * 3600.0

            # --- Column 0: 2D Zoomed Cutout (row label as the panel title) ---
            ax_img = fig.add_subplot(gs[r, 0], projection=cut_wcs)
            ax_img.set_title(BLOB_ROW_TITLES[r], size=18)
            im_zoom = ax_img.imshow(cut_data, vmin=vmin_zoom, vmax=vmax_zoom, origin='lower', cmap='inferno', rasterized=True)
            cbar_zoom = fig.colorbar(im_zoom, ax=ax_img, orientation='vertical', location='right', pad=0.04, shrink=0.85, aspect=15)
            cbars.append(cbar_zoom)

            # Restoring beam: gray dotted ellipse
            safe_add_beam(ax_img, header=hdr_data, frame=False, color='gray', corner='bottom left', fill=False, linestyle=':')

            # Overlay ring peak profile ellipse
            ax_img.set_autoscale_on(False)
            if ellipse_ra is not None:
                ax_img.plot(ellipse_ra, ellipse_dec, transform=ax_img.get_transform('world'),
                            color='white', linestyle='--', linewidth=1.5, zorder=12)

            # In data image only, mark the brightest pixel with a magenta *
            if is_data_img:
                bright_y, bright_x = np.unravel_index(np.argmax(cut_data), cut_data.shape)
                ax_img.scatter(bright_x, bright_y, marker='*', color='magenta', s=160, zorder=20)

            # Slice indicators
            ax_img.axhline(cy - 1.5, color='crimson', linestyle=':', linewidth=1.5)
            ax_img.axhline(cy + 1.5, color='crimson', linestyle=':', linewidth=1.5)
            ax_img.axvline(cx - 1.5, color='dodgerblue', linestyle=':', linewidth=1.5)
            ax_img.axvline(cx + 1.5, color='dodgerblue', linestyle=':', linewidth=1.5)

            ax_img.set_ylabel(r'', size=0)
            if r == 3:
                ax_img.set_xlabel(r"Right Ascension (J2000)", size=18)
            else:
                ax_img.set_xlabel(r'', size=0)
            axes_img.append(ax_img)

            # --- Column 1: 1D RA Profile ---
            ax_ra = fig.add_subplot(gs[r, 1])
            ax_ra.plot(ra_offsets_arcsec, ra_profile, color='crimson', lw=2.5)
            ax_ra.axvline(0.0, color='gray', linestyle='--', alpha=0.7)
            ax_ra.axhline(0.0, color='gray', linestyle='--', alpha=0.7)
            ax_ra.set_xlim(ra_offsets_arcsec[0], ra_offsets_arcsec[-1])
            ax_ra.set_ylim(ylim_min, ylim_max)
            ax_ra.set_ylabel(r'', size=0)
            ax_ra.xaxis.set_major_locator(ticker.MaxNLocator(nbins=5))
            ax_ra.grid(True, alpha=0.3, linestyle=':')
            if r == 0:
                ax_ra.set_title(r"1D RA Profile", size=18)
            if r == 3:
                ax_ra.set_xlabel(r"$\Delta$RA Offset (arcsec)", size=18)
            else:
                ax_ra.set_xlabel(r'', size=0)
            axes_ra.append(ax_ra)

            # --- Column 2: 1D Dec Profile ---
            ax_dec = fig.add_subplot(gs[r, 2])
            ax_dec.plot(dec_offsets_arcsec, dec_profile, color='dodgerblue', lw=2.5)
            ax_dec.axvline(0.0, color='gray', linestyle='--', alpha=0.7)
            ax_dec.axhline(0.0, color='gray', linestyle='--', alpha=0.7)
            ax_dec.set_xlim(dec_offsets_arcsec[0], dec_offsets_arcsec[-1])
            ax_dec.set_ylim(ylim_min, ylim_max)
            ax_dec.set_ylabel(r'', size=0)
            ax_dec.xaxis.set_major_locator(ticker.MaxNLocator(nbins=5))
            ax_dec.grid(True, alpha=0.3, linestyle=':')
            if r == 0:
                ax_dec.set_title(r"1D Dec Profile", size=18)
            if r == 3:
                ax_dec.set_xlabel(r"$\Delta$Dec Offset (arcsec)", size=18)
            else:
                ax_dec.set_xlabel(r'', size=0)
            axes_dec.append(ax_dec)

        fig.canvas.draw()

        # Shared y-axis label for Column 0 (Declination)
        bbox_img_top = axes_img[0].get_position()
        bbox_img_bot = axes_img[3].get_position()
        y_mid_img = (bbox_img_top.y1 + bbox_img_bot.y0) / 2
        fig.text(0.02, y_mid_img, r"Declination (J2000)", va='center', ha='center', rotation='vertical', size=18)

        # Shared y-axis label for Column 1 & 2 (Specific Intensity)
        bbox_ra_top = axes_ra[0].get_position()
        bbox_ra_bot = axes_ra[3].get_position()
        y_mid_ra = (bbox_ra_top.y1 + bbox_ra_bot.y0) / 2
        cbar_bbox = cbars[0].ax.get_position()
        x_pos_ra_label = (cbar_bbox.x1 + bbox_ra_bot.x0) / 2
        fig.text(x_pos_ra_label, y_mid_ra, r"Specific Intensity (MJy/sr)", va='center', ha='center', rotation='vertical', size=18)

        pp.savefig(fig)
        plt.close(fig)

    # --------------------------------------------------------------------------
    # 8. Summary Table of Posterior Estimates and Derived Quantities
    # --------------------------------------------------------------------------
    logging.info('Rendering summary table page to PDF...')
    render_summary_table_page(res, pars_bf, weights, fittype, prior_user, prior_ranges, pp)

    pp.close()
    logging.info('Post-processing and figure generation finished successfully!')

if __name__ == '__main__':
    main()
