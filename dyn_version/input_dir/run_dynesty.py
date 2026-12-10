r"""
Bayesian Visibility Modeling with Dynesty Dynamic Nested Sampling
===================================================================
This script performs Bayesian parameter estimation and model selection by fitting
2D brightness profile models directly to calibrated ALMA interferometric visibility
data $(u, v, \text{Re}, \text{Im}, \text{weight})$ using the **Dynesty** dynamic
nested sampling library and **Galario**.

Key Concepts:
- **Interferometric Visibilities**: Radio interferometers like ALMA do not take direct
  sky pictures; they sample spatial Fourier frequencies $(u, v)$ of the sky brightness.
  Fitting models directly in the Fourier $(u, v)$ domain avoids deconvolution artifacts
  and non-linear imaging biases.
- **Dynamic Nested Sampling**: Simultaneously explores multi-modal parameter spaces,
  computes the Bayesian evidence $\mathcal{Z} = \int \mathcal{L}(\theta)\pi(\theta)d\theta$
  (for model comparison), and produces posterior probability distributions with
  reliable uncertainty estimates.
- **Wavelength Ingestion**: Assumes external data export provides $(u, v)$ coordinates
  in units of observing wavelength per datum/channel ($u_\lambda = u / \lambda$, $v_\lambda = v / \lambda$),
  or provides an explicit frequency column, avoiding erroneous single-wavelength approximations.
- **Multiprocessing Pool**: Uses `dynesty.pool.Pool` to evaluate log-likelihoods
  in parallel across CPU cores. Threading libraries (OpenMP/MKL/OpenBLAS) are restricted
  to single threads to prevent CPU oversubscription.

Usage:
    python run_dynesty.py <fittype> [--run-name NAME] [--prior-card prior_card.pc] [--nlive 250] [--maxbatch 5] [--dlogz 0.1] [--seed 42] [--no-resume]

    Prior ranges are read from the prior card (see prior_tform.py); the launch
    scripts stage the run's card as ./prior_card.pc.

    Output files are named after the run (--run-name, default: the fittype):
    ./output/<run_name>_dynesty.log and ./output/<run_name>_checkpoint.save.
    A run resumes from its checkpoint when that file exists;
    pass --no-resume to ignore it and start fresh.

Example:
    python run_dynesty.py twod_gaussring --nlive 250 --maxbatch 5 --dlogz 0.1 --seed 42

The number of CPU cores used by the multiprocessing Pool is NCORES (below).
"""

import os

# 1. Enforce single-threading BEFORE loading C extensions
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import time
import logging
import argparse
import numpy as np
import multiprocessing
from dynesty.pool import Pool
from dynesty import utils as dyfunc
from dynesty import DynamicNestedSampler

from galario.double import get_image_size
from model_prof import model_prof, model_addon, IMAGE_NXY
from model_defs import get_spec
import prior_tform

# Number of CPU cores for the multiprocessing Pool (the launcher requests the same number from CANFAR)
NCORES = 16

# Module-level variable to store visibility data, avoiding inter-process serialization overhead
GLOBAL_DATA = None

def initialize_data(data_file):
    r"""
    Loads and prepares interferometric visibility data for Galario.

    Reads baseline coordinates $(u, v)$, complex visibilities $(\text{Re}, \text{Im})$,
    and statistical weights. Supports data files where $(u, v)$ are already in units
    of observing wavelength ($\lambda$), or files containing a 6th frequency column.

    Parameters
    ----------
    data_file : str
        Path to the ASCII visibility table.

    Returns
    -------
    args : tuple
        Image grid parameters `(nxy, dxy)`:
            - `nxy` (int): Number of pixels along image edge.
            - `dxy` (float): Pixel scale in radians.
    vis_data : tuple
        Visibility arrays `(u, v, re, im, w)`:
            - `u, v` (numpy.ndarray): Spatial frequencies in units of wavelength.
            - `re, im` (numpy.ndarray): Real and Imaginary visibility components in Jy.
            - `w` (numpy.ndarray): Statistical weights ($1/\sigma^2$) in $\text{Jy}^{-2}$.
    """
    raw_data = np.require(np.loadtxt(data_file, unpack=True), requirements='C')

    # If table has 6+ columns, column 5 is frequency in Hz
    if len(raw_data) >= 6:
        u_raw, v_raw, re, im, w, freq = raw_data[:6]
        c_light = 299792458.0
        wavelength = c_light / freq
        u = u_raw / wavelength
        v = v_raw / wavelength
    else:
        # Assumes external export script provided (u, v) in units of wavelength (u_lambda, v_lambda)
        u, v, re, im, w = raw_data[:5]

    # Pixel scale from baseline extrema; the number of pixels is fixed (IMAGE_NXY) to limit memory
    _, dx = get_image_size(u, v)
    nx = IMAGE_NXY
    logging.info(f'nx: {nx} pixels')
    logging.info(f'dx: {dx} radians')
    dx_arcsec = dx * 206265.0
    logging.info(f'dx: {dx_arcsec} arcsecs')

    args = (nx, dx)
    vis_data = (u, v, re, im, w)

    return args, vis_data

def log_likelihood(pars, args, fittype):
    r"""
    Calculates the log-likelihood probability $\ln \mathcal{L}$ under a Gaussian noise model.

    Evaluates the model visibilities via Galario and computes the total $\chi^2$ sum:
        $\ln \mathcal{L} = -\frac{1}{2} \chi^2 = -\frac{1}{2} \sum_k w_k \left| V_{\text{obs}, k} - V_{\text{mod}, k} \right|^2$

    Parameters
    ----------
    pars : numpy.ndarray
        1D vector of physical model parameters proposed by the sampler.
    args : tuple
        Image grid properties `(nxy, dxy)` passed to Galario.
    fittype : str
        Model configuration name (e.g. `'twod_gaussring'`).

    Returns
    -------
    float
        The log-likelihood value $-0.5 \cdot \chi^2$.
    """
    global GLOBAL_DATA  # Access globally cached visibility data
    chi2 = model_prof(pars, args, GLOBAL_DATA, 'chi2', fittype)
    return -0.5 * chi2

# Pre-load visibility dataset into global memory
args, GLOBAL_DATA = initialize_data('uvtable.txt')

def main():
    """
    Main driver for Dynesty dynamic nested sampling.
    """
    global GLOBAL_DATA

    parser = argparse.ArgumentParser(
        description="Run Dynesty dynamic nested sampling for ALMA visibility modeling."
    )
    parser.add_argument("fittype", type=str, help="Model profile identifier (e.g., 'twod_gaussring').")
    parser.add_argument("--run-name", type=str, default=None, help="Run name used to name the output files (default: the fittype).")
    parser.add_argument("--prior-card", type=str, default="prior_card.pc", help="Prior card file (default: prior_card.pc).")
    parser.add_argument("--nlive", type=int, default=250, help="Initial number of live points (default: 250).")
    parser.add_argument("--maxbatch", type=int, default=5, help="Maximum number of dynamic batches to add (default: 5).")
    parser.add_argument("--dlogz", type=float, default=0.1, help="Target evidence stopping criterion dlogz (default: 0.1).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility (default: 42).")
    parser.add_argument("--no-resume", dest="resume", action="store_false",
                        help="Ignore any existing checkpoint and start fresh (default: resume from the checkpoint if it exists).")
    pargs = parser.parse_args()

    fittype = pargs.fittype
    run_name = pargs.run_name or fittype
    nlive = pargs.nlive
    maxbatch = pargs.maxbatch
    dlogz = pargs.dlogz
    seed = pargs.seed

    # Set random seed
    np.random.seed(seed)

    # Configure run logger
    os.makedirs('./output', exist_ok=True)
    logfile = './output/' + run_name + '_dynesty.log'
    logging.basicConfig(
        filename=logfile,
        filemode='a',
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        force=True
    )
    logging.info('=================================================================')
    logging.info('Dynesty Bayesian Visibility Modeling Execution Started')
    logging.info('=================================================================')
    logging.info('Run name: %s', run_name)
    logging.info('Fittype: %s', fittype)
    logging.info('Random seed: %d', seed)
    logging.info('nlive_init: %d, maxbatch: %d, dlogz_init: %.3f', nlive, maxbatch, dlogz)

    # Build the prior transform from the run's prior card
    try:
        prior_transform = prior_tform.make_ptform(fittype, pargs.prior_card)
    except (OSError, ValueError) as e:
        logging.warning(f"Could not load prior card '{pargs.prior_card}': {e}")
        raise

    card_model, _ = prior_tform.read_prior_card(pargs.prior_card)
    logging.info(f"Prior card: {pargs.prior_card} (model: {card_model})")

    labels, units, ndim = model_addon(fittype)

    logging.info(f"Dimensions for {fittype}: {ndim}")
    logging.info(f"Parameters for {fittype}: {labels}")

    logging.info("==========Prior Ranges==========")
    low_u = np.zeros(ndim)
    low_v = prior_transform(low_u)
    high_u = np.zeros(ndim) + 1.0
    high_v = prior_transform(high_u)
    
    for i in range(ndim):
        logging.info(f"{labels[i]:<30} [{low_v[i]:.2f}, {high_v[i]:.2f}] {units[i]}")

    # Periodic dimensions come from the model registry (model_defs.py): ring PA (index 4) and the
    # non-uniform ring offset (index 7). simgauss PA is restricted to [0, 15] deg so is not periodic;
    # resid models do not sample PA.
    periodic_dims = get_spec(fittype).periodic_dims
    periodic = periodic_dims if len(periodic_dims) > 0 else None
    logging.info("Periodic parameter indices: %s", periodic_dims)

    check_file = './output/' + run_name + '_checkpoint.save'
    fit_start = time.perf_counter()

    logging.info('Initializing Dynesty DynamicNestedSampler with dynesty.pool.Pool(%d)...', NCORES)
    with Pool(NCORES, log_likelihood, prior_transform, logl_args=(args, fittype)) as pool:
        sampler = None

        # Try to pick up where a previous run left off
        if pargs.resume and os.path.exists(check_file):
            logging.info("Restoring existing sampler state from checkpoint: %s", check_file)
            try:
                sampler = DynamicNestedSampler.restore(check_file, pool=pool)
                sampler.run_nested(
                    resume=True,
                    dlogz_init=dlogz,
                    maxbatch=maxbatch,
                    checkpoint_file=check_file
                )
            except Exception as e:
                logging.warning(f"Could not resume from checkpoint ({e}). Starting fresh sampler.")
                sampler = None

        # Fresh start (no checkpoint, --no-resume, or the resume attempt above failed)
        if sampler is None:
            sampler = DynamicNestedSampler(
                pool.loglike,
                pool.prior_transform,
                ndim,
                nlive=nlive,
                bound='multi',
                sample='rwalk',
                periodic=periodic,
                pool=pool,
                queue_size=NCORES
            )
            sampler.run_nested(
                dlogz_init=dlogz,
                maxbatch=maxbatch,
                checkpoint_file=check_file
            )

    logging.info('Sampling finished successfully. Results saved to %s', check_file)
    fit_end = time.perf_counter()
    wall_time = fit_end - fit_start
    logging.info("Duration of the fitting run is {0:.1f} seconds".format(wall_time))
    logging.info("Duration of the fitting run is {0:.1f} days".format((wall_time) / 86400))

    # --------------------------------------------------------------------------
    # Dynesty Diagnostics & Performance Metrics
    # --------------------------------------------------------------------------
    logging.info("==========Dynesty Diagnostics Summary==========")

    res = sampler.results

    n_mean = int(np.round(np.mean(res.samples_n)))
    niter = res.niter
    ncall = np.sum(res.ncall)
    eff = res.eff
    eval_thruput = ncall / wall_time if wall_time > 0 else 0

    logging.info(f"average number of live points  : {n_mean} ")
    logging.info(f"number of iterations           : {niter} ")
    logging.info(f"total number of function calls : {ncall} ")
    logging.info(f"overall sampling efficiency    : {eff:.2f}%")
    logging.info(f"function call/wall time        : {eval_thruput:.2f} evals/sec")

    # --------------------------------------------------------------------------
    # Dynesty Parameter Estimation & Evidence Summary
    # --------------------------------------------------------------------------
    logging.info("==========Dynesty Results Summary==========")

    logz = res.logz[-1]
    logz_err = res.logzerr[-1]

    logl_max = np.max(res.logl)
    logvol_stop = res.logvol[-1]
    logz_stop = res.logz[-1]
    logz_remain = logl_max + logvol_stop
    remaining_dlogz = np.logaddexp(logz_stop, logz_remain) - logz_stop

    weights = np.exp(res.logwt - logz)

    logging.info(f"log evidence ln(Z)             : {logz:.3f} +/- {logz_err:.3f}")
    logging.info(f"remaining dlogz                : {remaining_dlogz:.4f}")

    # Maximum likelihood (best-fit) parameter vector
    best_idx = np.argmax(res.logl)
    ml_pars = res.samples[best_idx]
    logging.info("==========Maximum Likelihood (ML) Parameter Estimates==========")
    for i in range(ndim):
        logging.info(f"{labels[i]:<30} (ML) : {ml_pars[i]:.4f} {units[i]}")

    logging.info("==========Posterior Marginal Quantiles (16th, 50th, 84th)==========")
    for i in range(ndim):
        quantiles = dyfunc.quantile(res.samples[:, i], [0.159, 0.5, 0.841], weights=weights)
        median = quantiles[1]
        minus_1sig = median - quantiles[0]
        plus_1sig = quantiles[2] - median
        logging.info(f"{labels[i]:<30} : {median:.3f}  (+{plus_1sig:.3f} / -{minus_1sig:.3f}) {units[i]}")

if __name__ == '__main__':
    try:
        multiprocessing.set_start_method('fork', force=True)
    except RuntimeError:
        pass

    main()
