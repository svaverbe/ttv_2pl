#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
TOI-2202 — unified TTV + RV pipeline
Features:
 - DE (derivative-free, robust)
 - emcee sampling (initialized from DE)
 - optional dynesty nested sampling
 - JaxTTV-based TTV likelihood
 - multi-instrument RV likelihood with per-instrument gamma & jitter
 - optional quasi-periodic GP for RV activity
 - plotting (TTV data+model, RV data+model), corner plots
Author: Generated for user
"""

import os, sys, csv, shutil, pickle, time
# os.environ["XLA_FLAGS"] = ""
# XLA-instellingen: lege string = geen verouderde flags meegeven.
# Op Colab met GPU worden deze automatisch overschreven door de cel hieronder
# als je JAX met CUDA gebruikt. Verwijder elke verwijzing naar
# --xla_cpu_use_thunk_runtime (verouderd sinds JAX 0.4.25).

os.environ["XLA_FLAGS"] = "--xla_cpu_use_thunk_runtime=false"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.85"  # max 85% GPU-geheugen

# Zorg dat de outputmap bestaat vóór dynesty checkpoints probeert te schrijven
OBJNAME_EARLY = "TOI3686"
os.makedirs(OBJNAME_EARLY + "_posteriors", exist_ok=True)

# JAX / JaxTTV
import jax
import jax.numpy as jnp
from jax import config, jit, lax
config.update("jax_enable_x64", True)

# core python scientific stack
import numpy as np
import matplotlib.pyplot as plt
from itertools import cycle
from scipy.stats import linregress
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import differential_evolution
from scipy.optimize import minimize

# sampling libs
import emcee
import dynesty
from dynesty import plotting as dyplot
import corner
from celerite2 import GaussianProcess
from celerite2 import terms
from lxml import etree
from scipy.stats import qmc # Vereist voor LHS


# jnkepler / JaxTTV and fallback NbodyRV
from jnkepler.jaxttv import JaxTTV
# fallback nbodyrv if needed
try:
    from jnkepler.nbodyrv import NbodyRV
except Exception:
    NbodyRV = None

# -------------------------
# User toggles / config
# -------------------------
OBJNAME = "TOI3686"
outdir=OBJNAME+'_posteriors'
# INPUT_XML = "TOI-2202.01_000.xml"
INPUT_XML = "TOI-3686.01_000.xml"

USE_DE_CLASSIC = False    # If False: the optax variant is NOT recommended for discontinuous TTVs
RUN_EMCEE = False
RUN_DYNESTY = True
INCLUDE_RV = False          # whether to include RVs in likelihood
USE_GP_FOR_RV = False      # optionally add quasi-periodic GP per instrument
PLOT_RESULTS = True
RV_MODEL = "kepler"  # nbody or kepler
GP_ENGINE="celerite"  # numpy or celerite
USE_TTV_JITTER=True

# -------------------------
# Global RV integrator cache
# -------------------------
_NBODYRV_CACHE = None
_NBODYRV_TMIN = None
_NBODYRV_TMAX = None


def init_nbodyrv(times_all):
    
    """
    Initialise NbodyRV once for all RV likelihood calls.
    """
    global _NBODYRV_CACHE, _NBODYRV_TMIN, _NBODYRV_TMAX

    rv_tmin = np.min(times_all) - 5.0
    rv_tmax = np.max(times_all) + 5.0

    tmin = min(t_start, rv_tmin)
    tmax = max(t_end, rv_tmax)

    if _NBODYRV_CACHE is None:
        print(f"→ Initialising NbodyRV once: [{tmin:.2f}, {tmax:.2f}]")
        _NBODYRV_CACHE = NbodyRV(tmin, tmax, dt)
        _NBODYRV_TMIN = tmin
        _NBODYRV_TMAX = tmax


def load_rv_file(

    filename,
    instrument,
    time_col=0,
    rv_col=1,
    err_col=2,
    delimiter=None,
    comment_char="#",
    subtract_mean=True,
):
    """
    Load RV data from a text file and return arrays.

    Parameters
    ----------
    filename : str
        Path to RV file
    instrument : str
        Instrument name (e.g. 'HARPS', 'HIRES')
    time_col, rv_col, err_col : int
        Column indices for time, RV, RV error
    delimiter : str or None
        Passed to np.loadtxt (None = whitespace)
    subtract_mean : bool
        Subtract mean RV (recommended when fitting offsets)

    Returns
    -------
    times, rvs, errs : np.ndarray
    """

    data = np.loadtxt(filename, comments=comment_char, delimiter=delimiter)

    times = data[:, time_col]
    rvs   = data[:, rv_col]
    errs  = data[:, err_col]

    if subtract_mean:
        rvs = rvs - np.mean(rvs)

    print(f"→ Loaded {len(times)} RVs from {instrument} ({os.path.basename(filename)})")

    return times, rvs, errs


# -------------------------
# Utility: parse the TOI XML for transit times
# -------------------------
def parse_toi_xml(filename):
    tree = etree.parse(filename)
    times, err_m, err_p, cycles = [], [], [], []
    for row in tree.findall(".//row"):
        if row.find("ok").text == "True":
            t = float(row.find("transit_midtime").text)
            cycle=float(row.find("cycle").text)
            cycles.append(cycle)
            times.append(t)
            err_m.append(abs(float(row.find("transit_midtime_min").text)))
            err_p.append(float(row.find("transit_midtime_plus").text))
    times = np.array(times)
    cycles=np.array(cycles)
    errors = np.array([np.mean([m, p]) for m, p in zip(err_m, err_p)])
    idx = np.argsort(times)
    return times[idx], errors[idx], cycles[idx]

# -------------------------
# Load data
# -------------------------
times_obs, errors_obs, cycles_obs= parse_toi_xml(INPUT_XML)
print(f"→ {len(times_obs)} transits loaded")

# convert to JAX arrays where needed
times_obs_jax = jnp.array(times_obs)
errors_obs_jax = jnp.array(errors_obs)

# -------------------------
# Problem constants (example values from your earlier script)
# -------------------------
conv = 0.000954588     # M_jup -> M_sun
M_jup=1.898e+27
M_sun=1.9891e+30
M_earth=M_jup/317.8
P1 = 5.077806417648  # orbital period in days
m1_jup = 317.0*M_earth/M_jup  # predicted mass from exoFOP
stellarmass_msolar = 0.901
G = 2.959122082855911e-4  # AU^3 / (Msun day^2)
AU_DAY_TO_M_S = 1.495978707e11 / 86400.0

# Integration window for JaxTTV
t_start = times_obs.min() - 0.1
t_end   = times_obs.max() + 0.1
dt = 0.1

# init JaxTTV
jttv = JaxTTV(t_start, t_end, dt, [times_obs], [P1], errorobs=[errors_obs])

# -------------------------
# RV data (example structure) -- replace / load your real RVs here
# Format: dict per instrument
# Example placeholders (empty). Replace with actual arrays.
# -------------------------

if INCLUDE_RV:

   rv_files = {
      "HARPS": "RVS_HARPS.txt",
      "PFS": "RVS_PFS.txt",
      "FEROS": "RVS_FEROS.txt",
   }

   rv_times, rv_values, rv_errors = {}, {}, {}

   for inst, fname in rv_files.items():
       t, rv, err = load_rv_file(fname, inst)
       rv_times[inst]  = t
       rv_values[inst] = rv
       rv_errors[inst] = err
    # print(rv_times[inst],rv_values[inst],rv_errors[inst])
      
   print('RV data loaded successfully')

   all_rv_times = np.concatenate(list(rv_times.values()))
   init_nbodyrv(all_rv_times)
   
   
# -------------------------
# Parameter bounds (base 14 + per-instrument gamma & log_jitter + optional GP params)
# Order base params: [m1, m2, P1, P2, e1, e2, inc1, inc2, w1, w2, Om1, Om2, tic1, tic2]
# -------------------------
base_bounds = [
    [0.5*m1_jup, 1.5*m1_jup],     # m1 (M_jup)
    [0.01, 1.0],    # m2 (M_jup)
    [0.9999*P1, 1.0001*P1],   # P1
    # [23.0, 25.0],   # P2
    [6.0, 20.0],   # P2
    # [2*P1-1.0,2*P1+1.0],   # P2
    [1e-6, 0.1],    # e1
    [1e-6, 0.1],    # e2
    # [87.0, 90.0],   # inc1 (deg)
    # [50.0, 95.0],   # inc2 (deg)
    [85.0, 90.0],   # inc1 (deg)
    [80.0, 90.0],   # inc2 (deg)
    [0.0, 360.0],   # w1
    [0.0, 360.0],   # w2
    [0.0, 360.0],   # Om1
    [0.0, 360.0],   # Om2
    #[0.0, 0.001],   # Om1
    # [0.0, 0.001],   # Om2
    [times_obs[0]-0.1, times_obs[0]+0.1],  # tic1
    [t_start, t_start+100.0]                 # tic2 
]

# build full bounds depending on RV instruments
if INCLUDE_RV:
    
   instrument_list = list(rv_times.keys())   # empty if no RVs
   n_instruments = len(instrument_list)

# For each instrument add gamma and log_jitter bounds
   gamma_bounds = [[-20.0, 20.0]] * n_instruments  # m/s offsets
   logj_bounds  = [[np.log(1e-3), np.log(10.0)]] * n_instruments # log jitter (m/s)

# Optional GP param bounds per instrument: [A, lambda, Prot, Gamma]
   if GP_ENGINE=="numpy":
      gp_bounds_per_inst = [[np.log10(0.001), np.log10(50.0)], [np.log10(1.0), np.log10(1000.0)], \
      [np.log10(1.0), np.log10(100.0)], [np.log10(0.1), np.log10(10.0)]]
   elif GP_ENGINE=="celerite":
      gp_bounds_per_inst = [[np.log10(0.001), np.log10(50.0)], [np.log10(1.0), np.log10(1000.0)], \
      [np.log10(1.0), np.log10(100.0)], [np.log10(0.1), np.log10(1000.0)]]
     
# assemble bounds
   bounds = list(base_bounds) + gamma_bounds + logj_bounds
   if USE_GP_FOR_RV:
      for _ in range(n_instruments):
          bounds += gp_bounds_per_inst
else:
   bounds=list(base_bounds)
   n_instruments=0
   
if USE_TTV_JITTER:
   ttv_jitter_bounds=[np.log10(0.5/24.0/60.0),np.log10(30.0/24.0/60.0)]
   bounds.append(ttv_jitter_bounds)

ndim = len(bounds)
print(f"→ total ndim = {ndim}")

# emcee settings
if RUN_EMCEE:
    
   NWALKERS = max(2 * ndim, 50)
   print(f"→ Using NWALKERS = {NWALKERS}")
   BURNIN = 100
   NSAMPLES = 500

# dynesty settings (if used)

if RUN_DYNESTY:
    
   NLIVE = 400
   DLOGZ = 0.1              # stopcriterium
   CHECKPOINT_EVERY = 500  # De sampler elke 500 iteraties opslaan
   RESUME_DYNESTY = False
   DYNESTY_BLOCK_ITERS=10000  # maximum aantal iteraties
   MAX_WALLTIME = 3600      # 1 uur
   DYNESTY_MAX_BLOCKS=1
   TARGET_LOGZ_ERR = 0.1

# DE settings
# POP_SIZE =40
POP_SIZE=10*ndim
DE_MAXITER = 1000
strategy="current-to-best"
n_obs=len(times_obs)

if INCLUDE_RV:
   n_data_total = len(times_obs) + sum(len(rv_times[k]) for k in rv_times)
else:
   n_data_total = len(times_obs)
   
ndof=n_data_total-ndim

# -------------------------
# Helper: theta -> par_dict for JaxTTV
# expects theta in order of base_params (12) and tic1,tic2 provided

# -------------------------
def theta_to_par_dict(theta):
    """
    theta: array-like (14 base params). In this pipeline we treat tic1 and tic2 as direct parameters.
    Gebruikt jnp.stack i.p.v. jnp.array([...]) om onnodige heap-allocaties per call te vermijden.
    """
    # ensure jnp array — één conversie, geen kopie als het al een jnp-array is
    theta = jnp.asarray(theta)
    m1, m2, P1, P2, e1, e2, inc1, inc2, w1, w2, Om1, Om2, tic1, tic2 = theta

    m1_msol = m1 * conv
    m2_msol = m2 * conv

    w1r  = jnp.deg2rad(w1);  w2r  = jnp.deg2rad(w2)
    i1r  = jnp.deg2rad(inc1); i2r  = jnp.deg2rad(inc2)
    Om1r = jnp.deg2rad(Om1);  Om2r = jnp.deg2rad(Om2)

    return {
        "pmass":  jnp.stack([m1_msol, m2_msol]),
        "period": jnp.stack([P1, P2]),
        "ecosw":  jnp.stack([e1 * jnp.cos(w1r), e2 * jnp.cos(w2r)]),
        "esinw":  jnp.stack([e1 * jnp.sin(w1r), e2 * jnp.sin(w2r)]),
        "tic":    jnp.stack([tic1, tic2]),
        "cosi":   jnp.stack([jnp.cos(i1r), jnp.cos(i2r)]),
        "lnode":  jnp.stack([Om1r, Om2r]),
        "smass":  stellarmass_msolar
    }

# -------------------------
# JIT-gecompileerde TTV-kernfunctie
# -------------------------
# De integratie (get_transit_times_obs) én de chi²-berekening zitten samen in één
# @jax.jit kernel. JAX compileert dit eenmalig naar GPU/CPU XLA-code.
# De try/except zit BUITEN de jit-grens als vangnet voor echte crashes,
# maar het normale pad gaat volledig via de gecompileerde kernel.

@jax.jit
def _compute_ttv_pred(par_dict):
    """
    JIT-compiled: par_dict → transit tijden (JAX-array).
    Geeft een array van lengte n_obs terug.
    Wordt eenmalig gecompileerd door XLA; nadien quasi geen overhead.
    """
    pred, _ = jttv.get_transit_times_obs(par_dict)
    return pred

@jax.jit
def _compute_loglike_core(pred, ttv_jitter_sq):
    """
    JIT-compiled: transit tijden + jitter² → (ll, sum_of_squares).
    ttv_jitter_sq: scalar jitter² in dag² (0.0 als geen jitter)
    """
    resid_raw = (pred - times_obs_jax) / errors_obs_jax
    sum_of_squares = jnp.sum(resid_raw * resid_raw)

    errors_j = jnp.sqrt(errors_obs_jax**2 + ttv_jitter_sq)
    resid    = (pred - times_obs_jax) / errors_j

    nu = 5.0
    ll = -0.5 * (nu + 1.0) * jnp.sum(jnp.log(1.0 + resid**2 / nu))
    return ll, sum_of_squares


def safe_get_ttv_times(par_dict):
    """
    Roept de JIT-gecompileerde kernfunctie aan.
    try/except zit hier (buiten JIT) als vangnet voor integratie-crashes.
    """
    try:
        return _compute_ttv_pred(par_dict)
    except Exception:
        return None

def safe_get_all_transit_times(par_dict):
    try:
        allpred, dump = jttv.get_transit_times_all_list(par_dict)
        return allpred
    except Exception:
        return None

def safe_get_rv_for_times(par_dict, times):
    
    try:
        if _NBODYRV_CACHE is None:
            raise RuntimeError("NbodyRV not initialised. Call init_nbodyrv() first.")

        rv = np.asarray(_NBODYRV_CACHE.get_rv(times, par_dict))

        # sanity check
        if not np.all(np.isfinite(rv)):
            return None

        return rv

    except Exception as e:
        print("RV failure:", e)
        return None
        
def solve_kepler(M, e, tol=1e-10, maxiter=50):
    """Solve Kepler equation M = E - e sin E"""
    E = M.copy()
    for _ in range(maxiter):
        f = E - e*np.sin(E) - M
        fp = 1 - e*np.cos(E)
        dE = -f/fp
        E += dE
        if np.all(np.abs(dE) < tol):
            break
    return E

      
def keplerian_rv(par_dict,times):
    
    """
    Analytic Keplerian RV model.
    par_dict keys:
      pmass, period, ecosw, esinw, tic, cosi, smass
    """
   
    times = np.asarray(times)
    rv = np.zeros_like(times, dtype=float)

    for k in range(len(par_dict["period"])):
        
        P = par_dict["period"][k]
        e = np.hypot(par_dict["ecosw"][k], par_dict["esinw"][k])
        w = np.arctan2(par_dict["esinw"][k], par_dict["ecosw"][k])
        tc = par_dict["tic"][k]
        mp = par_dict["pmass"][k]
        ms = par_dict["smass"]

        sini = np.sqrt(1 - par_dict["cosi"][k]**2)

        n = 2*np.pi/P

        # --------------------------------------------------
        # Convert tc (transit time) → t_periastron
        # --------------------------------------------------
        f_tr = 0.5*np.pi - w

        E_tr = 2.0 * np.arctan(
            np.sqrt((1.0 - e)/(1.0 + e)) * np.tan(f_tr/2.0))

        M_tr = E_tr - e * np.sin(E_tr)

        t_peri = tc - M_tr / n

        M = n*(times - t_peri)
        M = np.mod(M, 2*np.pi)

        E = solve_kepler(M, e)

        nu = 2*np.arctan2(
            np.sqrt(1+e)*np.sin(E/2),
            np.sqrt(1-e)*np.cos(E/2)
        )

        K = ( (2*np.pi*G)/P )**(1/3) * (mp*sini) / (ms + mp)**(2/3) / np.sqrt(1-e**2)

        rv += K*(np.cos(nu + w) + e*np.cos(w))
        
    rv *= AU_DAY_TO_M_S

    return rv
    
    
def compute_rv_model(par_dict, times):
    
    if RV_MODEL == "kepler":
       return keplerian_rv(par_dict,times)

    elif RV_MODEL == "nbody":
       return safe_get_rv_for_times(par_dict, times)

    else:
        raise ValueError(f"Unknown RV_MODEL = {RV_MODEL}")


# -------------------------
# TTV-only loglike — roept JIT-gecompileerde kernfuncties aan
# -------------------------
def loglike_ttv_numpy(theta_base, ttv_jitter):
    par  = theta_to_par_dict(theta_base)
    pred = safe_get_ttv_times(par)   # JIT-compiled, blijft op GPU
    if pred is None:
        return -1e100, 1e100

    # ttv_jitter_sq als JAX-scalar meegeven zodat _compute_loglike_core
    # niet opnieuw gehercompileerd wordt voor elke andere jitter-waarde.
    # (jax.jit recompileert alleen bij verschillende array-shapes/dtypes)
    ttv_jitter_sq = jnp.asarray(float(ttv_jitter)**2 if (USE_TTV_JITTER and ttv_jitter > 0.0) else 0.0)

    ll_j, sos_j = _compute_loglike_core(pred, ttv_jitter_sq)

    # Enkel twee scalars van GPU → CPU
    ll  = float(ll_j)
    sos = float(sos_j)

    if not np.isfinite(ll):
        return -1e100, sos
    return ll, sos

# -------------------------
# RV loglik (numpy) including offsets, jitter and optional GP per instrument
# gamma_dict and logj_dict map instrument -> value
# gp_params: dict(inst -> [A, lam, Prot, Gamma])
# -------------------------

def gp_loglike_quasi_periodic(t, y, yerr, A, lam, Prot, Gam):
    # small helper - uses numpy
    t = np.asarray(t)
    y = np.asarray(y)
    yerr = np.asarray(yerr)
    n = len(t)
    if n == 0:
       return 0.0
    dt = t[:, None] - t[None, :]
    K = (A**2) * np.exp(-(dt**2)/(2*lam**2) - (np.sin(np.pi*dt/Prot)**2) / (2*Gam**2))
    K += np.diag(yerr**2 + 1e-8)
    try:
        c, lower = cho_factor(K, overwrite_a=False, check_finite=False)
        alpha = cho_solve((c, lower), y)
        logdet = 2.0 * np.sum(np.log(np.diag(c)))
        ll = -0.5 * (y @ alpha + logdet + n * np.log(2*np.pi))
        return float(ll)
    except Exception:
        return -1e100
        
        
def gp_loglike_celerite(t, y, yerr, logA, loglam, logProt, logGam):
    
    """
    Quasi-periodic GP via celerite2 SHOTerm

    Parameters (all in log-space):
      logA     : log GP amplitude [m/s]
      loglam   : log evolution timescale [days] (currently unused)
      logProt  : log stellar rotation period [days]
      logGam   : log coherence parameter
    """

    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    yerr = np.asarray(yerr, dtype=float)

    if len(t) == 0:
       return 0.0

    # ------------------------------------------------------------------
    # Convert to linear space
    # ------------------------------------------------------------------
    S0 = np.exp(logA)
    Prot = np.exp(logProt)
    tau = np.exp(logGam)

    # ------------------------------------------------------------------
    # Hard safety bounds (ESSENTIAL for DE)
    # ------------------------------------------------------------------
    #if not (0.01 < S0 < 100.0):
    #    return -1e100
    #if not (0.1 < Prot < 1e4):
    #    return -1e100
    #if not (0.01 < Gam < 10.0):
    #    return -1e100

    # ------------------------------------------------------------------
    # SHOTerm parameterisation (celerite2 expects logs!)
    # ------------------------------------------------------------------
   
    # Derived parameters
    w0 = 2.0 * np.pi / Prot
 
    if w0 <= 0:
       return -1e100

    # Create kernel with EXACTLY one of (w0, rho)
    #try:
    kernel = terms.SHOTerm(
            S0=S0,
            tau=tau,
            w0=w0)       # <-- correct usage)
    #except Exception:
    #   return -1e100

    gp = GaussianProcess(kernel, mean=0.0)
   
    try:
       gp.compute(t, yerr=yerr)
       ll = gp.log_likelihood(y)
       return float(ll)
    except Exception:
       return -1e100


       
def loglike_rv_numpy(theta_base, gamma_vals, logj_vals, gp_pars=None):
    
    """
    theta_base: base params for TTV (14 params)
    gamma_vals: list of gamma for instruments in order instrument_list
    logj_vals: list of log_jitter for instruments
    gp_pars: list (per instrument) of gp params [A, lam, Prot, Gam] or None
    """
    
    par = theta_to_par_dict(theta_base[:14])
    total_ll = 0.0
    sum_of_squares=0.0
   
    for i, inst in enumerate(instrument_list):
        
        t = rv_times[inst]
        n_rvs=len(t)
        y = rv_values[inst]
        e = rv_errors[inst]
        if INCLUDE_RV:
           gamma = gamma_vals[i]
           jitter = np.exp(logj_vals[i])
        
        # get rv prediction at t
        if RV_MODEL=="nbody":
           rv_model = safe_get_rv_for_times(par, t)
        elif RV_MODEL=="kepler":
           rv_model = compute_rv_model(par,t)
        
        if rv_model is None:
           return -1e100
        # ensure shapes match
        if rv_model.shape != y.shape:
            # sometimes get_radial_velocity_all_list returns different grid; try interpolation
            try:
                # try to interpolate model (assume rv_model corresponds to jttv internal times)
                # if jttv provides dump with times in return, user can replace with exact indexing
                rv_model = np.interp(t, times_obs, rv_model[:len(times_obs)])
            except Exception:
                return -1e100

        resid = y - (rv_model + gamma)
        var = e**2 + jitter**2
        # Gaussian independent likelihood
        sum_of_squares+=np.sum(resid**2 / var)
        total_ll += -0.5 * (sum_of_squares + sum(np.log(var))+n_rvs*np.log(2*np.pi))
        
        if USE_GP_FOR_RV and gp_pars is not None and gp_pars[i] is not None:
            logA, loglam, logProt, logGam = gp_pars[i]
            A     = 10.0**logA
            lam   = 10.0**loglam
            Prot  = 10.0**logProt
            Gam   = 10.0**logGam
            # compute GP loglike on (resid)
            if GP_ENGINE=="numpy":
               ll = gp_loglike_quasi_periodic(t, resid, np.sqrt(var), A, lam, Prot, Gam)
            elif GP_ENGINE == "celerite":
               ll = gp_loglike_celerite(t, resid, np.sqrt(var), logA, loglam, logProt, logGam)
            else:
               raise ValueError("Unknown GP_ENGINE")
            total_ll += ll
      
    return float(total_ll),sum_of_squares
    
    

def build_logposterior_emcee(n_instruments, use_gp=False, debug=True):

    def log_prior_full(theta):
        # Uniform priors from bounds
        for val, (lo, hi) in zip(theta, bounds):
            if not np.isfinite(val):
                return -np.inf
            if val < lo or val > hi:
                return -np.inf
        return 0.0

    def log_posterior_full(theta):
        
        # try:
            # ---------- prior ----------
            lp = log_prior_full(theta)
            if not np.isfinite(lp):
                return -np.inf

            theta = np.asarray(theta, dtype=float)

            # ---------- unpack ----------
            theta_base = theta[:14]

            idx = 14
            
            if INCLUDE_RV:
                
               gamma_vals = theta[idx:idx+n_instruments]
               idx += n_instruments

               logj_vals = theta[idx:idx+n_instruments]
               idx += n_instruments
               
               gp_pars = None
               
               if use_gp:
                  gp_pars = []
                  for _ in range(n_instruments):
                    logA, loglam, logProt, logGam = theta[idx:idx+4]
                    
                    A=10.0**logA
                    lam=10.0**loglam
                    Prot=10.0**logProt
                    Gam=10.0**logGam

                    # harde GP sanity checks
                    if A <= 0 or lam <= 0 or Prot <= 0 or Gam <= 0:
                       return -np.inf

                    gp_pars.append([logA, loglam, logProt, logGam])
                    idx += 4

            # ---------- TTV likelihood ----------
            if USE_TTV_JITTER:
               log_ttv_jitter=theta[-1]
               ttv_jitter=10.0**log_ttv_jitter
            else:
               ttv_jitter=0.0
            
            ll_ttv,sum_of_squares_ttv = loglike_ttv_numpy(theta_base,ttv_jitter)

            if not np.isfinite(ll_ttv):
                if debug:
                    print("NaN in TTT loglike:", theta_base)
                return -np.inf

            # ---------- RV likelihood ----------
            ll_rv = 0.0
            if INCLUDE_RV and n_instruments > 0:
                ll_rv,_ = loglike_rv_numpy(
                    theta_base,
                    gamma_vals,
                    logj_vals,
                    gp_pars
                )

                if not np.isfinite(ll_rv):
                    if debug:
                        print("NaN in RV loglike")
                    return -np.inf
                    
            logp = lp + ll_ttv + ll_rv

            if not np.isfinite(logp):
               return -np.inf

            return logp

        #except Exception as e:
        #    if debug:
        #        print("Exception in logp:", e)
        #    return -np.inf

    return log_posterior_full
 
# -------------------------
# SciPy Differential Evolution wrapper
# -------------------------
def scipy_differential_evolution(bounds, maxiter=100, popsize=15, seed=42):
    
    """
    Wrapper around scipy.optimize.differential_evolution.
    Returns best_param (1D array), best_chi2 (float).
    """
    
    print("→ Start SciPy Differential Evolution...")
    
    def objective(theta):
        """Objective function: reduced chi-squared for minimization"""
        theta_base = theta[:14]
        
        # TTV likelihood
        if USE_TTV_JITTER:
           log_ttv_jitter=theta[-1]
           ttv_jitter=10.0**log_ttv_jitter
        else:
           ttv_jitter=0.0
           
        ll_ttv, sum_of_squares_ttv = loglike_ttv_numpy(theta_base,ttv_jitter) 
        if ll_ttv < -1e90 or np.isnan(ll_ttv):
            return 1e50  # Large penalty for invalid parameters
        
        # RV likelihood (if included)
        ll_rv = 0.0
        sum_of_squares_rv=0.0
        
        if INCLUDE_RV and n_instruments > 0:
            
            idx = 14
            gamma_vals = theta[idx:idx+n_instruments]
            idx += n_instruments
            logj_vals = theta[idx:idx+n_instruments]
            idx += n_instruments
            
            gp_pars = None
            if USE_GP_FOR_RV:
                gp_pars = []
                for _ in range(n_instruments):
                    gp_pars.append(theta[idx:idx+4])
                    idx += 4
            
            ll_rv,sum_of_squares_rv = loglike_rv_numpy(theta_base, gamma_vals, logj_vals, gp_pars)
            if ll_rv < -1e90 or np.isnan(ll_rv):
                return 1e50
        
        # Return reduced chi-squared
        total_ll = ll_ttv + ll_rv
        chi2=np.sqrt((sum_of_squares_ttv+sum_of_squares_rv) / ndof)
        
        return chi2
        
    # Run scipy DE
    result = differential_evolution(
        objective,
        bounds,
        maxiter=maxiter,
        popsize=popsize,
        seed=seed,
        polish=True,  # Set to True for local refinement at the end
        atol=0,
        tol=0.01,
        workers=1,  # Set to -1 for parallel processing
        updating='deferred',  # 'immediate' or 'deferred'
        disp=True
    )
    
    best_theta = result.x
    best_cost = result.fun
    
    print(f"  SciPy DE completed: {result.message}")
    print(f"  Function evaluations: {result.nfev}")
    print(f"  Best reduced chi-squared: {best_cost:.3e}")
    
    return best_theta, best_cost


# -------------------------
# Robust derivative-free Differential Evolution (classic)
# -------------------------
def differential_evolution_simple(bounds, maxiter=100, popsize=30, seed=42):
    
    """
    Pure Python/NumPy differential evolution (robust for non-smooth chi2).
    Uses safe chi2 wrapper that returns huge value for invalid parameter sets.
    Returns best_param (1D array), best_chi2 (float).
    """
    
    np.random.seed(seed)
    ndim = len(bounds)
    lower = np.array([b[0] for b in bounds])
    upper = np.array([b[1] for b in bounds])

    pop = np.random.rand(popsize, ndim) * (upper - lower) + lower
    # Evaluate safe cost = chi2 (sum of squared residuals)
    
    def safe_cost(theta):
        
        theta_base = theta[:14]
        
        # TTV likelihood
        if USE_TTV_JITTER:
           log_ttv_jitter=theta[-1]
           ttv_jitter=10.0**log_ttv_jitter
        else:
           ttv_jitter=0.0
        
        ll_ttv, sum_of_squares_ttv = loglike_ttv_numpy(theta_base,ttv_jitter)
        #if ll_ttv < -1e90:
        #    return 1e50  # Large penalty for invalid parameters
        
        # RV likelihood (if included)
        ll_rv = 0.0
        if INCLUDE_RV and n_instruments > 0:
           idx = 14
           gamma_vals = theta[idx:idx+n_instruments]
           idx += n_instruments
           logj_vals = theta[idx:idx+n_instruments]
           idx += n_instruments
            
           gp_pars = None
           if USE_GP_FOR_RV:
              gp_pars = []
              for _ in range(n_instruments):
                  gp_pars.append(theta[idx:idx+4])
                  idx += 4
            
        ll_rv, sum_of_squares_rv = loglike_rv_numpy(theta_base, gamma_vals, logj_vals, gp_pars)
        #if ll_rv < -1e90:
        #   return 1e50
        # Return reduced chi-squared
        total_ll = ll_ttv + ll_rv
        
        return np.sqrt((sum_of_squares_ttv+sum_of_squares_rv)/ndof)

    costs = np.array([safe_cost(ind) for ind in pop])
    best_idx = np.argmin(costs)
    best = pop[best_idx].copy()
    best_cost = costs[best_idx]

    print("→ Start robust Differential Evolution (pure numpy)...")
    
    F = 0.8
    CR = 0.9

    for it in range(maxiter):
        for i in range(popsize):
            idxs = np.arange(popsize)
            idxs = idxs[idxs != i]
            a, b, c = pop[np.random.choice(idxs, 3, replace=False)]
            mutant = a + F * (b - c)
            mutant = np.clip(mutant, lower, upper)
            trial = pop[i].copy()
            # crossover
            mask = np.random.rand(ndim) < CR
            if not np.any(mask):
                mask[np.random.randint(0, ndim)] = True
            trial[mask] = mutant[mask]
            trial_cost = safe_cost(trial)
            if trial_cost < costs[i]:
                pop[i] = trial
                costs[i] = trial_cost
        # elitism: keep best
        cur_best_idx = np.argmin(costs)
        if costs[cur_best_idx] < best_cost:
            best_cost = costs[cur_best_idx]
            best = pop[cur_best_idx].copy()
        # replace worst with best to preserve
        worst_idx = np.argmax(costs)
        pop[worst_idx] = best.copy()
        costs[worst_idx] = best_cost

        print(f"  iter {it:3d} | best cost = {best_cost:.3e} | best chi2 ≈ {best_cost:.3e}")

    # convert best cost back to "chi2" interpretation for printing
    best_chi2 = best_cost
    return best, best_chi2
    
    
def differential_evolution_improved(

    bounds,
    maxiter=150,
    popsize=None,
    seed=42,
    strategy="rand",   # "rand" or "current-to-best"
    elitism_prob=0.2,  # soft elitism
    verbose=True,
):
    
    """
    Improved Differential Evolution for rough likelihoods (TTV/RV).

    Features:
    - dithered mutation factor F
    - adaptive crossover CR
    - soft elitism (prevents premature convergence)
    - optional current-to-best strategy

    Parameters
    ----------
    bounds : list of (low, high)
        Parameter bounds.
    maxiter : int
        Number of generations.
    popsize : int or None
        Population size. If None: uses 8 * ndim (recommended).
    strategy : str
        "rand" or "current-to-best"
    elitism_prob : float
        Probability to inject global best into population.
    """

    np.random.seed(seed)

    ndim = len(bounds)
    lower = np.array([b[0] for b in bounds])
    upper = np.array([b[1] for b in bounds])

    if popsize is None:
       popsize = max(60, 8 * ndim)

    # --- initialize population
    pop = np.random.rand(popsize, ndim) * (upper - lower) + lower

    def safe_cost(theta):
        theta_base = theta[:14]
        
        # TTV likelihood
        if USE_TTV_JITTER:
           log_ttv_jitter=theta[-1]
           ttv_jitter=10.0**log_ttv_jitter
        else:
           ttv_jitter=0.0
           
        ll_ttv, sum_of_squares_ttv = loglike_ttv_numpy(theta_base,ttv_jitter)
        
        # RV likelihood (if included)
        ll_rv = 0.0
        if INCLUDE_RV and n_instruments > 0:
            
           idx = 14
           gamma_vals = theta[idx:idx+n_instruments]
           idx += n_instruments
           logj_vals = theta[idx:idx+n_instruments]
           idx += n_instruments
           
           gp_pars = None
           if USE_GP_FOR_RV:
              gp_pars = []
              for _ in range(n_instruments):
                  gp_pars.append(theta[idx:idx+4])
                  idx += 4
                  
           ll_rv, sum_of_squares_rv = loglike_rv_numpy(theta_base, gamma_vals, logj_vals, gp_pars)
           # print('l1_rv:',ll_rv)
           #if ll_rv < -1e90:
           #   return 1e50
                
        # Return reduced chi-squared
        total_ll = ll_ttv + ll_rv
      
        return np.sqrt((sum_of_squares_ttv+sum_of_squares_rv)/ndof)

    costs = np.array([safe_cost(ind) for ind in pop])

    best_idx = np.argmin(costs)
    best = pop[best_idx].copy()
    best_cost = costs[best_idx]

    if verbose:
       print("→ Start improved Differential Evolution")
       print(f"  ndim = {ndim}, popsize = {popsize}, strategy = {strategy}")

    # ================= MAIN LOOP =================
    for it in range(maxiter):

        for i in range(popsize):

            # choose distinct individuals
            idxs = np.arange(popsize)
            idxs = idxs[idxs != i]
            a, b, c = pop[np.random.choice(idxs, 3, replace=False)]

            # --- dithered mutation factor
            F_i = 0.5 + 0.5 * np.random.rand()   # ∈ [0.5, 1.0]

            # --- mutation
            if strategy == "current-to-best":
                mutant = (
                    pop[i]
                    + F_i * (best - pop[i])
                    + F_i * (b - c)
                )
            else:  # classic rand/1
                mutant = a + F_i * (b - c)

            mutant = np.clip(mutant, lower, upper)

            # --- adaptive crossover
            CR_i = np.random.uniform(0.2, 0.9)
            mask = np.random.rand(ndim) < CR_i
            if not np.any(mask):
                mask[np.random.randint(0, ndim)] = True

            trial = pop[i].copy()
            trial[mask] = mutant[mask]

            # --- selection
            trial_cost = safe_cost(trial)
            if trial_cost < costs[i]:
                pop[i] = trial
                costs[i] = trial_cost

        # --- update global best
        cur_best_idx = np.argmin(costs)
        if costs[cur_best_idx] < best_cost:
            best_cost = costs[cur_best_idx]
            best = pop[cur_best_idx].copy()

        # --- soft elitism (inject best with probability)
        if np.random.rand() < elitism_prob:
            worst_idx = np.argmax(costs)
            pop[worst_idx] = best.copy()
            costs[worst_idx] = best_cost

        if verbose:
            print(
                f"  iter {it:3d} | best reduced χ² ≈ {best_cost:.4f}"
            )

    return best, best_cost
    
    
def differential_evolution_convergent(

    bounds,
    maxiter=500,
    popsize=40,
    F=0.8,
    CR=0.9,
    strategy="rand",   # "rand" or "current-to-best"
    elitism_prob=0.2,  # soft elitism
    seed=None,
    tol_fitness=1e-4,
    stall_iter=25,
    plot_progress=True, 
    verbose=True,
):
    
    """
    Differential Evolution with convergence criteria.

    Parameters
    ----------
    cost_func : callable
        Function f(theta) -> cost (to be minimized)
    bounds : list of (min, max)
        Parameter bounds
    maxiter : int
        Maximum number of DE iterations
    popsize : int
        Population size
    F : float
        Differential weight
    CR : float
        Crossover probability
    seed : int or None
        RNG seed
    tol_fitness : float
        Relative fitness spread convergence threshold
    stall_iter : int
        Number of iterations with no improvement before stopping
    verbose : bool
        Print progress

    Returns
    -------
    best_theta : ndarray
        Best-fit parameter vector
    best_cost : float
        Best cost value
    """
    
    
    
    def cost_func(theta):
        
        theta_base = theta[:14]
        
        # TTV likelihood
        if USE_TTV_JITTER:
           log_ttv_jitter=theta[-1]
           ttv_jitter=10.0**log_ttv_jitter
        else:
           ttv_jitter=0.0
           
        ll_ttv, sum_of_squares_ttv = loglike_ttv_numpy(theta_base,ttv_jitter)
        # print(ll_ttv, sum_of_squares_ttv,theta_base,len(theta_base))
        #if ll_ttv < -1e90:
        #    return 1e50  # Large penalty for invalid parameters
        
        # RV likelihood (if included)
        ll_rv = 0.0
        sum_of_squares_rv=0.0
        if INCLUDE_RV and n_instruments > 0:
           idx = 14
           gamma_vals = theta[idx:idx+n_instruments]
           idx += n_instruments
           logj_vals = theta[idx:idx+n_instruments]
           idx += n_instruments
           
           gp_pars = None
           if USE_GP_FOR_RV:
              gp_pars = []
              for _ in range(n_instruments):
                  gp_pars.append(theta[idx:idx+4])
                  idx += 4
                  
           ll_rv, sum_of_squares_rv = loglike_rv_numpy(theta_base, gamma_vals, logj_vals, gp_pars)
           #if ll_rv < -1e90:
           #   return 1e50
                
        # Return reduced chi-squared
        total_ll = ll_ttv + ll_rv
        
        return np.sqrt((sum_of_squares_ttv+sum_of_squares_rv)/ndof)

    rng = np.random.default_rng(seed)
    ndim = len(bounds)

    # ------------------------------------------------------------
    # Initial population
    # ------------------------------------------------------------
    bounds = np.asarray(bounds, dtype=float)
    lower, upper = bounds[:, 0], bounds[:, 1]

    pop = lower + (upper - lower) * rng.random((popsize, ndim))
    
    best_cost_hist = []
    mean_cost_hist = []
    std_cost_hist  = []

    def safe_cost(x):
        try:
            val = cost_func(x)
            if not np.isfinite(val):
                return 1e100
            return float(val)
        except Exception:
            return 1e100

    costs = np.array([safe_cost(ind) for ind in pop])
    mean_cost=np.mean(costs)

    best_idx = np.argmin(costs)
    best = pop[best_idx].copy()
    best_cost = costs[best_idx]
    std_cost=np.std(costs)
   
    best_history = [best_cost]
    best_cost_hist=[best_cost]
    mean_cost_hist=[mean_cost]
    std_cost_hist=[std_cost]

    # ------------------------------------------------------------
    # Main DE loop
    # ------------------------------------------------------------
    for it in range(maxiter):
        
        for i in range(popsize):

            # choose distinct individuals
            idxs = np.arange(popsize)
            idxs = idxs[idxs != i]
            a, b, c = pop[np.random.choice(idxs, 3, replace=False)]

            # --- dithered mutation factor
            F_i = 0.5 + 0.5 * np.random.rand()   # ∈ [0.5, 1.0]

            # --- mutation
            if strategy == "current-to-best":
                mutant = (
                    pop[i]
                    + F_i * (best - pop[i])
                    + F_i * (b - c)
                )
            else:  # classic rand/1
                mutant = a + F_i * (b - c)

            mutant = np.clip(mutant, lower, upper)

            # --- adaptive crossover
            CR_i = np.random.uniform(0.2, 0.9)
            mask = np.random.rand(ndim) < CR_i
            if not np.any(mask):
               mask[np.random.randint(0, ndim)] = True

            trial = pop[i].copy()
            trial[mask] = mutant[mask]

            # --- selection
            trial_cost = safe_cost(trial)
            if trial_cost < costs[i]:
                pop[i] = trial
                costs[i] = trial_cost

        # --- update global best
        cur_best_idx = np.argmin(costs)
        if costs[cur_best_idx] < best_cost:
           best_cost = costs[cur_best_idx]
           best = pop[cur_best_idx].copy()

        # --- soft elitism (inject best with probability)
        if np.random.rand() < elitism_prob:
            worst_idx = np.argmax(costs)
            pop[worst_idx] = best.copy()
            costs[worst_idx] = best_cost

        if verbose:
            print(
                f"  iter {it:3d} | best reduced χ² ≈ {best_cost:.4f}"
            )

        # --------------------------------------------------------
        # Convergence diagnostics
        # --------------------------------------------------------
        mean_cost = np.mean(costs)
        std_cost = np.std(costs)
        rel_spread = std_cost / (abs(mean_cost) + 1e-12)

        best_history.append(best_cost)
        
        best_cost_hist.append(best_cost)
        mean_cost_hist.append(mean_cost)
        std_cost_hist.append(std_cost)

        if verbose:
            print(
                f"iter {it:4d} | best = {best_cost:.6g} "
                f"| ⟨cost⟩ = {mean_cost:.6g} "
                f"| σ/⟨cost⟩ = {rel_spread:.3e}"
            )

        # --------------------------------------------------------
        # Primary convergence: fitness spread
        # --------------------------------------------------------
        if rel_spread < tol_fitness:
            if verbose:
                print(
                    f"→ DE converged at iter {it} "
                    f"(σ/⟨cost⟩ = {rel_spread:.3e})"
                )
            break

        # --------------------------------------------------------
        # Secondary convergence: stall detection
        # --------------------------------------------------------
        if len(best_history) > stall_iter:
            recent = best_history[-stall_iter:]
            if np.max(recent) - np.min(recent) < 1e-6:
                if verbose:
                    print(
                        f"→ DE stalled for {stall_iter} iterations "
                        f"(Δbest < 1e-6)"
                    )
                break
                
    if plot_progress and outdir is not None:
        
       print(best_cost_hist,mean_cost_hist)
        
       epochs = np.arange(len(best_cost_hist))

       plt.figure(figsize=(8,5))

       plt.plot(epochs, best_cost_hist, lw=2, label="best cost")
       plt.plot(epochs, mean_cost_hist, lw=1.5, ls="--", label="mean cost")

       plt.xlabel("DE iteration")
       plt.ylabel("Cost")
       plt.yscale('log')
       plt.legend()
       plt.grid(alpha=0.3)
       plt.tight_layout()

       fname = f"{OBJNAME}_cost_evolution.png"
       plt.savefig(os.path.join(outdir, fname), dpi=200)
       plt.close()


    return best, best_cost
    

def differential_evolution_robust(
    bounds,
    maxiter=500,
    popsize=None,
    F=0.8,
    CR=0.9,
    strategy="rand",     # "rand" of "best" (of "current-to-best")
    init_strategy="lhs",  # "lhs" of "random"
    max_restarts=2,
    tol_fitness=1e-4,
    stall_iter=30,
    plot_progress=True,
    verbose=True,
    seed=None,
    objname="TOI2202"
):
    
    def cost_func_internal(theta):
        
        theta_base = theta[:14]
        
        # TTV likelihood
        if USE_TTV_JITTER:
           log_ttv_jitter=theta[-1]
           ttv_jitter=10.0**log_ttv_jitter
        else:
           ttv_jitter=0.0
           
        ll_ttv, sum_of_squares_ttv = loglike_ttv_numpy(theta_base,ttv_jitter)
        # print(ll_ttv, sum_of_squares_ttv,theta_base,len(theta_base))
        if ll_ttv < -1e90:
            return 1e50  # Large penalty for invalid parameters
        
        # RV likelihood (if included)
        ll_rv = 0.0
        sum_of_squares_rv=0.0
        if INCLUDE_RV and n_instruments > 0:
           idx = 14
           gamma_vals = theta[idx:idx+n_instruments]
           idx += n_instruments
           logj_vals = theta[idx:idx+n_instruments]
           idx += n_instruments
           
           gp_pars = None
           if USE_GP_FOR_RV:
              gp_pars = []
              for _ in range(n_instruments):
                  gp_pars.append(theta[idx:idx+4])
                  idx += 4
                  
           ll_rv, sum_of_squares_rv = loglike_rv_numpy(theta_base, gamma_vals, logj_vals, gp_pars)
           if ll_rv < -1e90:
              return 1e50
                
        # Return reduced chi-squared
        total_ll = ll_ttv + ll_rv
        
        return np.sqrt((sum_of_squares_ttv+sum_of_squares_rv)/ndof)
    
    """
    Robuuste Differential Evolution met Latin Hypercube Sampling en 
    automatische herstart bij premature convergentie.
    """
    
    rng = np.random.default_rng(seed)
    bounds = np.asarray(bounds, dtype=float)
    ndim = len(bounds)
    lower, upper = bounds[:, 0], bounds[:, 1]

    # Dynamische popsize: minimaal 15x de dimensie voor complexe dynamica
    if popsize is None:
       popsize = max(40, 15 * ndim)

    # --- Initialisatie Functie ---
    def generate_population(n_pop, d, low, high, method="lhs"):
        if method == "lhs":
            try:
                # d is dimensie, n is popsize
                sampler = qmc.LatinHypercube(d=d, seed=seed)
                sample = sampler.random(n=n_pop)
                return qmc.scale(sample, low, high)
            except (ImportError, AttributeError):
                if verbose: print("LHS niet beschikbaar (Scipy < 1.7), fallback naar random.")
                return low + (high - low) * rng.random((n_pop, d))
        else:
            return low + (high - low) * rng.random((n_pop, d))

    # --- Cost Function Wrapper (Inclusief de logica uit jouw origineel) ---
    def safe_cost(theta):
        try:
            # Hier roep je jouw specifieke TTV/RV logica aan
            # Voor dit voorbeeld gebruiken we een placeholder referentie
            val = cost_func_internal(theta) 
            return float(val) if np.isfinite(val) else 1e50
        except Exception:
            return 1e50

    # --- DE START ---
    pop = generate_population(popsize, ndim, lower, upper, method=init_strategy)
    costs = np.array([safe_cost(ind) for ind in pop])

    best_idx = np.argmin(costs)
    best = pop[best_idx].copy()
    best_cost = costs[best_idx]

    best_cost_hist = [best_cost]
    mean_cost_hist = [np.mean(costs)]
    
    restarts_count = 0
    stall_counter = 0

    if verbose:
       print(f"Start DE ({init_strategy}): {ndim} dims, popsize {popsize}")

    for it in range(maxiter):
        for i in range(popsize):
            
            # Mutatie & Crossover
            idxs = [idx for idx in range(popsize) if idx != i]
            a, b, c = pop[rng.choice(idxs, 3, replace=False)]

            # Dither op F verhoogt robuustheid tegen lokale minima
            F_i = 0.5 + 0.5 * rng.random()

            if strategy == "best":
               mutant = best + F_i * (b - c)
            else: # rand/1 strategy
               mutant = a + F_i * (b - c)

            # Reflection bound handling (beter dan clipping voor dynamica)
            for k in range(ndim):
                if mutant[k] < lower[k]:
                    mutant[k] = lower[k] + (lower[k] - mutant[k])
                if mutant[k] > upper[k]:
                    mutant[k] = upper[k] - (mutant[k] - upper[k])
            
            # Crossover
            trial = pop[i].copy()
            mask = rng.random(ndim) < CR
            if not np.any(mask): mask[rng.integers(0, ndim)] = True
            trial[mask] = mutant[mask]

            # Selectie
            t_cost = safe_cost(trial)
            if t_cost < costs[i]:
               costs[i] = t_cost
               pop[i] = trial
               if t_cost < best_cost:
                  best_cost = t_cost
                  best = trial.copy()
                  stall_counter = 0

        # Statistieken update
        mean_c = np.mean(costs)
        std_c = np.std(costs)
        rel_spread = std_c / (abs(mean_c) + 1e-12)
        
        best_cost_hist.append(best_cost)
        mean_cost_hist.append(mean_c)
        stall_counter += 1
      
        if verbose and it % 1 == 0:
           print(f"Iter {it:3d} | Best: {best_cost:.5f} | Spread: {rel_spread:.2e}")

        # --- RESTART LOGICA ---
        # Als de populatie geconvergeerd is op een punt, maar we hebben nog restarts over
        if (rel_spread < tol_fitness or stall_counter > stall_iter) and restarts_count < max_restarts:
            if verbose: print(f"--- RESTART {restarts_count+1} (Stagnatie bij {best_cost:.4f}) ---")
            
            # Behoud de beste, genereer nieuwe rest via LHS/Random
            new_pop = generate_population(popsize, ndim, lower, upper, method=init_strategy)
            new_pop[0] = best 
            pop = new_pop
            costs = np.array([safe_cost(ind) for ind in pop])
            
            restarts_count += 1
            stall_counter = 0

        elif rel_spread < tol_fitness:
            if verbose: print(f"Finale convergentie bij iteratie {it}")
            break

    # --- Plotting ---
    if plot_progress:
        plt.figure(figsize=(10, 6))
        plt.plot(best_cost_hist, label='Best Cost', color='tab:blue', lw=2)
        plt.plot(mean_cost_hist, label='Mean Cost', color='tab:orange', ls='--', alpha=0.7)
        plt.yscale('log')
        plt.xlabel('Iteratie')
        plt.ylabel('Cost')
        plt.title(f'Evolutie {objname} (Restarts: {restarts_count})')
        plt.legend()
        plt.grid(alpha=0.3)
        plt.savefig(os.path.join(outdir, f"{objname}_robust_cost.png"), dpi=200)

    return best, best_cost
    
    
def local_refine_simplex(theta0, cost_func, bounds=None, maxiter=1000):
    """
    Local refinement using Nelder–Mead.
    """

    def safe_cost(x):
        c = cost_func(x)
        if not np.isfinite(c):
            return 1e100
        return c

    result = minimize(
        safe_cost,
        theta0,
        method="Nelder-Mead",
        options=dict(
            maxiter=maxiter,
            xatol=1e-6,
            fatol=1e-6,
            adaptive=True
        )
    )

    return result.x, result.fun

   
def lightweight_corner(outdir, samples, objname, labels, out_prefix, bins=50, figsize_per_ax=2.2,
                       hist_kw=None, hist2d_kw=None, save_npy=True, save_csv=True):
                           
    """
    Lightweight custom corner plot + per-parameter posterior saving.
    - samples: ndarray shape (nsamples, ndim)
    - labels: list of length ndim
    - out_prefix: filename prefix, e.g. "TOI2202_posterior"
    - bins: int or sequence passed to np.histogram2d / hist
    - figsize_per_ax: float sizing per subplot
    - hist_kw/hist2d_kw: dicts for plt.hist / plt.hist2d customization
    - save_npy: save per-parameter arrays to <out_prefix>_<label>.npy
    - save_csv: save flattened samples to <out_prefix>_samples.csv
    """

    samples = np.asarray(samples)
    ns, ndim = samples.shape
    assert len(labels) == ndim, "labels length must equal ndim"

    hist_kw = {} if hist_kw is None else hist_kw
    hist2d_kw = {} if hist2d_kw is None else hist2d_kw

    # --- FIX: Correct handling of output directory ---
    # if out_dir.strip() == "":
    #   out_dir = "."
    # os.makedirs(outdir, exist_ok=True)

    # 1) Save per-parameter arrays and 1D histograms
    summary = {}
    
    for i, lab in enumerate(labels):
        arr = samples[:, i]
        # save numpy
        if save_npy:
           np.save(os.path.join(outdir,f"{out_prefix}_{lab}.npy"), arr)
        # compute percentiles
        p16, p50, p84 = np.percentile(arr, [16,50,84])
        summary[lab] = {"p16": float(p16), "median": float(p50), "p84": float(p84)}
        # 1D histogram plot
        fig = plt.figure(figsize=(4,3))
        ax = fig.add_subplot(1,1,1)
        ax.hist(arr, bins=bins, density=True, alpha=0.9, **hist_kw)
        ax.axvline(p50, color="k", lw=1)
        ax.axvline(p16, color="k", lw=0.8, ls="--")
        ax.axvline(p84, color="k", lw=0.8, ls="--")
        ax.set_xlabel(lab)
        ax.set_ylabel("density")
        ax.set_title(f"{lab}: median={p50:.4g}")
        plt.tight_layout()
        fig.savefig(os.path.join(outdir,f"{out_prefix}_{lab}_hist.png"), dpi=150)
        plt.close(fig)

    # 2) Save full samples as CSV for external inspection (optional)
    if save_csv:
        csvfile = f"{out_prefix}_samples.csv"
        with open(os.path.join(outdir,csvfile), "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(labels)
            for row in samples:
                writer.writerow([f"{x:.12g}" for x in row])

    # 3) Save summary file
    with open(os.path.join(outdir,f"{out_prefix}_summary.txt"), "w") as fh:
        fh.write("# posterior summary (median and +/-1sigma)\n")
        fh.write("param\tmedian\t-1sigma\t+1sigma\n")
        for lab in labels:
            med = summary[lab]["median"]
            dm = med - summary[lab]["p16"]
            dp = summary[lab]["p84"] - med
            fh.write(f"{lab}\t{med:.8g}\t{dm:.8g}\t{dp:.8g}\n")

    # 4) Build triangular plot (lower triangle only)
    figsize = (figsize_per_ax * ndim, figsize_per_ax * ndim)
    fig, axes = plt.subplots(ndim, ndim, figsize=figsize, squeeze=False)
    # iterate
    for i in range(ndim):
        for j in range(ndim):
            ax = axes[i][j]
            # upper triangle -> hide
            if j > i:
                ax.axis("off")
                continue
            # diagonal: 1D hist (reuse saved arrays)
            if i == j:
                arr = samples[:, i]
                ax.hist(arr, bins=bins, density=True, alpha=0.9, **hist_kw)
                # percentiles
                p16, p50, p84 = np.percentile(arr, [16,50,84])
                ax.axvline(p50, color="k", lw=1)
                ax.axvline(p16, color="k", lw=0.8, ls="--")
                ax.axvline(p84, color="k", lw=0.8, ls="--")
                if j == 0:
                    ax.set_ylabel(labels[i])
                else:
                    ax.set_yticklabels([])
                ax.set_xlabel(labels[i] if i == ndim-1 else "")
            else:
                # lower triangle: 2D binned histogram
                x = samples[:, j]
                y = samples[:, i]
                # memory-friendly 2D histogram
                h, xedges, yedges = np.histogram2d(x, y, bins=bins)
                # transpose for correct orientation
                h = h.T
                # plot with pcolormesh for low memory
                X, Y = np.meshgrid(xedges, yedges)
                pcm = ax.pcolormesh(X, Y, h, shading="auto")
                # optional: contour can be expensive -> skip
                if j == 0:
                    ax.set_ylabel(labels[i])
                else:
                    ax.set_yticklabels([])
                if i == ndim-1:
                    ax.set_xlabel(labels[j])
                else:
                    ax.set_xticklabels([])
    plt.tight_layout()
    fig.savefig(os.path.join(outdir,f"{out_prefix}_triangle.png"), dpi=150)
    plt.close(fig)

    print(f"Saved per-param .npy and hist PNGs, CSV, summary and triangle plot with prefix: {out_prefix}")



# -------------------------
# Posterior parameters saving function (works with emcee array or dict)
# -------------------------
def emcee_chain_to_dict(chain, labels):
    chain = np.asarray(chain)
    if chain.ndim == 3:
        nwalkers, nsteps, ndim = chain.shape
        flat = chain.reshape(-1, ndim)
    elif chain.ndim == 2:
        flat = chain
        ndim = flat.shape[1]
    else:
        raise ValueError("emcee chain must be 2D or 3D array")
    if len(labels) != ndim:
        raise ValueError("labels length != ndim")
    res = {}
    for i, lab in enumerate(labels):
        res[lab] = flat[:, i].copy()
    return res

def posterior_parameters(
    outdir,
    samples,
    objname,
    sampler="emcee",
    mcmc=None,
    best_chi2=None,
    labels=None
):
    """
    Extract posterior summary statistics (median + 16/84 percentiles)
    for emcee or dynesty samples.
    """

    print("\n→ Extract posterior parameters (median + percentiles) ...")

    # -------------------------
    # Parse samples
    # -------------------------
    if sampler == "emcee":

        if isinstance(samples, np.ndarray):
            if labels is None:
                raise ValueError("Provide labels when passing ndarray emcee samples")
            flat_dict = emcee_chain_to_dict(samples, labels)

        elif isinstance(samples, dict):
            flat_dict = {k: np.asarray(v).reshape(-1) for k, v in samples.items()}

        else:
            raise ValueError("Unsupported emcee samples format")

        sampler_name = "emcee"

    elif sampler == "dynesty":

        if not isinstance(samples, np.ndarray):
            raise ValueError("Dynesty samples must be a 2D ndarray (resampled posterior)")

        if labels is None:
            raise ValueError("Provide labels for dynesty posterior samples")

        if samples.ndim != 2:
            raise ValueError("Dynesty posterior samples must be 2D (nsamples, ndim)")

        flat_dict = {
            lab: samples[:, i]
            for i, lab in enumerate(labels)
        }

        sampler_name = "dynesty"

    else:
        raise NotImplementedError(
            f"posterior_parameters not implemented for sampler='{sampler}'"
        )

    # -------------------------
    # Median (representative point)
    # -------------------------
    map_values = {
        k: float(np.median(v))
        for k, v in flat_dict.items()
    }

    # -------------------------
    # Percentiles
    # -------------------------
    percentiles = {}
    for k, v in flat_dict.items():
        p16, p50, p84 = np.percentile(v, [16, 50, 84])
        percentiles[k] = (
            float(p50),
            float(p50 - p16),
            float(p84 - p50)
        )

    # -------------------------
    # Write output file
    # -------------------------
    outfile = f"{objname}_results_{sampler_name}.txt"
    with open(os.path.join(outdir, outfile), "w") as f:
        f.write(f"# {objname} posterior results ({sampler_name}, median)\n")
        f.write(f"# Ntransits: {len(times_obs)}\n")
        if best_chi2 is not None:
            f.write(f"# chi2_reduced = {best_chi2:.3f}\n")
        f.write("#\n")
        f.write("# param        median        -1sigma        +1sigma\n")
        for k, (m, dm1, dp1) in percentiles.items():
            f.write(f"{k:12s} {m:12.6f} -{dm1:10.6f} +{dp1:10.6f}\n")

    print(f"→ Saved: {outfile}")

    return map_values, percentiles


def plot_ttvs_with_model(outdir, best_par, objname=OBJNAME, method="DE"):

    pred = safe_get_ttv_times(best_par)
    if pred is None:
        print("Cannot plot TTVs: model integration failed.")
        return

    # ------------------------------------------------------------
    # Use SAME linear ephemeris for data and model
    # ------------------------------------------------------------
    P_ref, t0_ref = linregress(cycles_obs, times_obs)[:2]

    # observed TTVs
    ttv_obs = times_obs - (t0_ref + P_ref * cycles_obs)
    
    # model TTVs evaluated at SAME cycles
    ttv_mod = pred - (t0_ref + P_ref * cycles_obs)
    
    # ------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------
    plt.figure(figsize=(10,6))

    plt.errorbar(
        cycles_obs,
        ttv_obs * 1440,
        yerr=errors_obs * 1440,
        fmt='o',
        color='k',
        label='data'
    )

    plt.plot(
        cycles_obs,
        ttv_mod * 1440,
        color='tab:blue',
        lw=2,
        label='model'
    )

    plt.axhline(0, color='k', ls='--', lw=1)
    plt.xlabel("Transit number")
    plt.ylabel("TTV [minutes]")
    plt.ylim((np.min(ttv_obs)*1440.0-10.0,np.max(ttv_obs)*1440+10.0))
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        os.path.join(outdir, f"{objname}_TTV_bestfit_{method}.png"),
        dpi=200
    )
    plt.close()

    
def rv_time_span(rv_times, pad=10.0):
    """
    Return global min/max RV time over all instruments.
    """
    t_all = np.concatenate(list(rv_times.values()))
    t_rv_min = np.min(t_all) - pad
    t_rv_max = np.max(t_all) + pad

    return t_rv_min, t_rv_max
    
   
def plot_rvs_with_model(outdir, best_par, gamma_map, objname=OBJNAME,method="DE"):
    
    if len(instrument_list) == 0:
       print("No RV instruments provided")
       return
       
    # if USE_GP_FOR_RV:
    #   if GP_ENGINE="celerite":
          
    plt.figure(figsize=(10, 6))

    # use matplotlib default color cycle
    color_cycler = cycle(plt.rcParams['axes.prop_cycle'].by_key()['color'])
    
    t_all = np.concatenate(list(rv_times.values()))
    t_rv_min,t_rv_max=rv_time_span(rv_times, pad=10.0)
   
    t_fine=np.linspace(t_rv_min,t_rv_max,10000)
    rv_model=safe_get_rv_for_times(best_par, t_fine)
   
    for i,inst in enumerate(instrument_list):
        
        color = next(color_cycler)

        t = rv_times[inst]
        y = rv_values[inst]-gamma_map[i]
        e = rv_errors[inst]

        # rv_model = safe_get_rv_for_times(best_par, t)
        # if rv_model is None:
        #    print(f"Cannot generate RV model for {inst}")
        #    continue

        # data
        plt.errorbar(
            t, y, yerr=e,
            fmt='o',
            color=color,
            ecolor=color,
            alpha=0.8,
            label=f"{inst} data"
        )

    # model
    
    plt.plot(t_fine,rv_model,'-',color='k',lw=2,label="Keplerian model")
    plt.xlabel("BJD")
    plt.ylabel("RV [m/s]")
    plt.legend(ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir,f"{objname}_RV_bestfit_{method}.png"), dpi=200)
    plt.close()
    



# -------------------------
# Dynesty likelihood en prior transform — op module-niveau zodat ze
# picklebaar zijn voor multiprocessing spawn-workers.
# -------------------------
def prior_transform(u):
    theta = np.zeros(ndim)
    for i in range(ndim):
        lo, hi = bounds[i]
        theta[i] = lo + u[i] * (hi - lo)
    return theta

def loglike_dyn(theta):
    theta_base = theta[:14]
    if USE_TTV_JITTER:
        log_ttv_jitter = theta[-1]
        ttv_jitter = 10.0**log_ttv_jitter
    else:
        ttv_jitter = 0.0

    ll_ttv, sum_of_squares_ttv = loglike_ttv_numpy(theta_base, ttv_jitter)

    if not np.isfinite(ll_ttv):
        return -1e100

    if n_instruments > 0 and INCLUDE_RV:
        idx = 14
        gamma_vals = []
        for i in range(n_instruments):
            gamma_vals.append(theta[idx]); idx += 1
        logj_vals = []
        for i in range(n_instruments):
            logj_vals.append(theta[idx]); idx += 1
        gp_pars = None
        if USE_GP_FOR_RV:
            gp_pars = []
            for i in range(n_instruments):
                logA = theta[idx]; loglam = theta[idx+1]
                logProt = theta[idx+2]; logGam = theta[idx+3]
                gp_pars.append([logA, loglam, logProt, logGam])
                idx += 4
        ll_rv, _ = loglike_rv_numpy(theta_base, gamma_vals, logj_vals, gp_pars)
        if not np.isfinite(ll_rv):
            return -1e100
    else:
        ll_rv = 0.0

    return ll_ttv + ll_rv


# -------------------------
# Run pipeline: DE -> emcee -> postprocess -> plots
# -------------------------
if __name__ == "__main__":
    
    if RUN_DYNESTY:
        
        # dynesty uses loglike and prior transform defined here
        times_obs_np = np.array(times_obs)
        errors_obs_np = np.array(errors_obs)
        
        labels = ["m1","m2","P1","P2","e1","e2","inc1","inc2","w1","w2","Om1","Om2","tic1","tic2"]
        
        if INCLUDE_RV:
        # append instrument parameter labels
           for inst in instrument_list:
               labels.append(f"gamma_{inst}")
           for inst in instrument_list:
               labels.append(f"logj_{inst}")
           if USE_GP_FOR_RV:
              for inst in instrument_list:
                  labels += [f"A_{inst}", f"lam_{inst}", f"Prot_{inst}", f"Gam_{inst}"]
                  
        if USE_TTV_JITTER:
           labels+=[f"log_ttv_jitter"]
        
        print('initializing dynesty...')
        # prior_transform en loglike_dyn zijn gedefinieerd op module-niveau
        # zodat ze picklebaar zijn voor multiprocessing spawn-workers.

        # ── JIT warmup ──────────────────────────────────────────────────────
        # @jax.jit compileert de integratie + loglike eenmalig naar XLA-code.
        # Op een Colab T4 GPU kan dit 5-15 minuten duren bij de EERSTE aanroep.
        # Door hier expliciet te warmen weet je wanneer de compilatie klaar is
        # en start dynesty pas daarna — zonder mysterieuze lange pauze.
        print("→ JIT warmup: eerste likelihood-aanroep triggert XLA-compilatie...")
        print("  (Dit kan 5-15 min duren op GPU, eenmalig per sessie)")
        _t_warmup = time.time()
        try:
            _theta_warmup = np.array([bounds[i][0] + 0.5*(bounds[i][1]-bounds[i][0])
                                      for i in range(ndim)])
            _ = loglike_dyn(_theta_warmup)
            print(f"→ JIT warmup klaar in {time.time()-_t_warmup:.1f}s — dynesty start nu.")
        except Exception as _e:
            print(f"  Warmup mislukt ({_e}), dynesty probeert toch te starten...")
        # ────────────────────────────────────────────────────────────────────
        
        # prior_transform en loglike_dyn zijn gedefinieerd op module-niveau
        # zodat ze picklebaar zijn voor multiprocessing spawn-workers.
        checkpoint_file = f"{outdir}/{OBJNAME}_dynesty_checkpoint.pkl"
        os.makedirs(outdir, exist_ok=True)   # Zorg dat de map bestaat
        
        if RESUME_DYNESTY and os.path.exists(checkpoint_file):
           print("Resuming dynesty from checkpoint...")
        
        # Geen multiprocessing pool: op een laptop met JAX is de spawn+pickle overhead
        # per likelihood-call groter dan de parallelwinst. Dynesty draait singlethreaded.
        # Op een HPC-cluster met veel cores kan je hier alsnog een SpawnPool toevoegen,
        # maar dan moeten prior_transform en loglike_dyn op module-niveau staan (zie boven).
        sampler_dyn = dynesty.NestedSampler(
            loglike_dyn, prior_transform, ndim,
            nlive=NLIVE, sample="rwalk"
        )
        
        t0 = time.time()
           
        for block in range(DYNESTY_MAX_BLOCKS):
            
            sampler_dyn.run_nested(dlogz=DLOGZ,checkpoint_file=checkpoint_file,checkpoint_every=CHECKPOINT_EVERY, \
            maxiter=DYNESTY_BLOCK_ITERS,print_progress=True, resume=RESUME_DYNESTY)
           
            if time.time() - t0 > MAX_WALLTIME:
               print("Time limit reached → checkpoint & exit")
               break
               
            # --- optional early stopping
            logz = sampler_dyn.results.logz[-1]
            logzerr = sampler_dyn.results.logzerr[-1]
            print(f"logZ = {logz:.3f} ± {logzerr:.3f}")

            if logzerr < TARGET_LOGZ_ERR:
               print("Evidence converged → stopping dynesty.")
               break
           
        with open(checkpoint_file, "wb") as f:
             pickle.dump(sampler_dyn, f)
        
        res = sampler_dyn.results
        weights = np.exp(res["logwt"] - res["logz"][-1])
        post = dynesty.utils.resample_equal(res["samples"], weights)
        
        print("N samples (raw):", res.samples.shape)
        print("logl range:", np.min(res.logl), np.max(res.logl))

        print("weights min/max:", weights.min(), weights.max())
        
        print("posterior shape:", post.shape)
        print("unique posterior rows:", np.unique(post, axis=0).shape[0])
        
        # medians
        med = np.median(post, axis=0)
        theta_base_med = med[:14]
        best_par = theta_to_par_dict(jnp.array(theta_base_med))
        
        gamma_map={}
        logj_map = {}
        
        if INCLUDE_RV:
        # extract gammas gamma_map = {}
           for i, inst in enumerate(instrument_list):
               gamma_map[i] = best[f"gamma_{inst}"]
               print(inst,gamma_map[i])
        # if GP: skip jitter extraction demonstration, but logj present always
           for i, inst in enumerate(instrument_list):
               logj_map[i] = best[f"logj_{inst}"]
               print(inst,logj_map[i])
        
        gp_pars=None
        
        if USE_TTV_JITTER:
           log_ttv_jitter=med[-1]
           ttv_jitter=10.0**log_ttv_jitter
        else:
           ttv_jitter=0.0
        
        l1_ttv,sum_of_squares_ttv=loglike_ttv_numpy(theta_base_med,ttv_jitter)
        
        l1_rv=0.0
        sum_of_squares_rv=0.0
        if INCLUDE_RV:
           l1_rv,sum_of_squares_rv=loglike_rv_numpy(theta_base_med, gamma_map, logj_map,gp_pars)
           
        print(sum_of_squares_ttv,ndof)
        
        chi2_dynesty=np.sqrt((sum_of_squares_ttv+sum_of_squares_rv)/ndof)
        
        # save posterior parameters
        _,_ = posterior_parameters(outdir, post, OBJNAME, sampler="dynesty", labels=labels, best_chi2=chi2_dynesty)
        
        if PLOT_RESULTS:
            
           lightweight_corner(outdir, post, OBJNAME, labels, f"{OBJNAME}_posterior_dynesty", bins=60)
           
           best_par=theta_to_par_dict(theta_base_med[:14])
            
           plot_ttvs_with_model(outdir,best_par, OBJNAME, method="dynesty")
           pred_all = jttv.get_transit_times_all_list(best_par)
           pred_obs = jttv.get_transit_times_obs(best_par)
           
           # print(pred_all,pred_obs)
           jttv.plot_model(pred_all,save=OBJNAME)
           
           src = f"{OBJNAME}_planet1.png"
           dst_dir = f"{OBJNAME}_posteriors"
            
           shutil.move(src, os.path.join(dst_dir, src))
           
           outdir = f"{OBJNAME}_posteriors"
           old_path = os.path.join(outdir, f"{OBJNAME}_planet1.png")
           new_path = os.path.join(outdir, f"{OBJNAME}_planet1_dynesty.png")

           os.rename(old_path, new_path)
           
           gamma_map = {}
           logj_map = {}
           
           if INCLUDE_RV:
        # extract gammas / jitters
              
              for i, inst in enumerate(instrument_list):
                 gamma_map[i] = best[f"gamma_{inst}"]
        # if GP: skip jitter extraction demonstration, but logj present always
              for i, inst in enumerate(instrument_list):
                  logj_map[i] = best[f"logj_{inst}"]
              plot_rvs_with_model(outdir, best_par, gamma_map, OBJNAME, method="dynesty")
           
        print("dynesty done. logZ:", res.logz[-1])
        print("Pipeline complete.")

    if USE_DE_CLASSIC:
        
       # print(instrument_list)
       # best_theta, best_cost = differential_evolution_simple(bounds, maxiter=DE_MAXITER, popsize=POP_SIZE)
       # best_theta,best_cost=differential_evolution_convergent(bounds,maxiter=DE_MAXITER,popsize=POP_SIZE,F=0.8,CR=0.9,strategy=strategy, 
       # elitism_prob=0.2,tol_fitness=1e-4,stall_iter=100,plot_progress=True, verbose=True)
       # best_theta,best_cost=differential_evolution_improved(bounds,maxiter=DE_MAXITER,popsize=POP_SIZE,seed=42, \
       # strategy="rand",   # "rand" or "current-to-best"
       # elitism_prob=0.2,  # soft elitism
       # verbose=True)
       best_theta,best_cost=differential_evolution_robust(bounds,maxiter=DE_MAXITER,popsize=POP_SIZE,F=0.8,CR=0.9, strategy="rand", \
       init_strategy="lhs",max_restarts=2,tol_fitness=1e-4,stall_iter=30,plot_progress=True,verbose=True,seed=None,objname=OBJNAME)
    else:
       best_theta, best_cost = scipy_differential_evolution(bounds, maxiter=DE_MAXITER, popsize=POP_SIZE)

    print("DE best theta (unit cube->param):")
    print(best_theta)
    print("DE best cost:", best_cost)
    
    best_par=theta_to_par_dict(best_theta[:14])
    plot_ttvs_with_model(outdir,best_par,OBJNAME,method="DE")
    
    # -- Voorspel de TTV’s
    pred_all = jttv.get_transit_times_all_list(best_par)
    red_obs = jttv.get_transit_times_obs(best_par)
    jttv.plot_model(pred_all,save=OBJNAME)
            
    src = f"{OBJNAME}_planet1.png"
            
    dst_dir = f"{OBJNAME}_posteriors"
            
    shutil.move(src, os.path.join(dst_dir, src))
            
    outdir = f"{OBJNAME}_posteriors"
    old_path = os.path.join(outdir, f"{OBJNAME}_planet1.png")
    new_path = os.path.join(outdir, f"{OBJNAME}_planet1_DE.png")

    os.rename(old_path, new_path)

    # 2) Initialize emcee walkers around DE result
    if RUN_EMCEE:
        
        # ensure p0 shape (nwalkers, ndim)
        p0 = best_theta + 1e-4 * np.random.randn(NWALKERS, ndim)
        logp = build_logposterior_emcee(n_instruments, use_gp=USE_GP_FOR_RV)
        
        if NWALKERS < 2 * ndim:
           raise RuntimeError(
           f"NWALKERS={NWALKERS} < 2*ndim={2*ndim}. "
           "Increase number of walkers."
           )

        sampler = emcee.EnsembleSampler(NWALKERS, ndim, logp)
        print("Running burn-in...")
        state = sampler.run_mcmc(p0, BURNIN, progress=True)
        sampler.reset()
        print("Running production...")
        sampler.run_mcmc(state, NSAMPLES, progress=True)
        samples = sampler.get_chain(flat=True)  # (nwalkers*nsteps, ndim)
    
        # corner plot
        try:
            lightweight_corner(outdir, samples, OBJNAME, labels, f"{OBJNAME}_posterior", bins=60)
            # fig = corner.corner(samples, labels=labels, show_titles=True)
            # fig.savefig(f"{OBJNAME}_emcee_corner.png", dpi=200)
            # plt.close()
        except Exception as e:
            print("Corner failed:", e)

        # derive best median and map to dict
        best_emcee = np.median(samples, axis=0)
        best = {lab: float(val) for lab, val in zip(labels, best_emcee)}
        # build best_par for TTV
        base_labels = labels[:14]
        theta_base_med = jnp.array([best[k] for k in base_labels])
        theta_med=jnp.array([best[k] for k in labels])
        best_par = theta_to_par_dict(theta_base_med)
        
        gamma_map = {}
        logj_map={}
        
        if INCLUDE_RV:
        # extract gammas / jitters
           
           for i, inst in enumerate(instrument_list):
               gamma_map[i] = best[f"gamma_{inst}"]
               print(inst,gamma_map[i])
        # if GP: skip jitter extraction demonstration, but logj present always
           for i, inst in enumerate(instrument_list):
               logj_map[i] = best[f"logj_{inst}"]
               print(inst,logj_map[i])
        
        gp_pars=None
        
        if USE_TTV_JITTER:
           log_ttv_jitter=theta_med[-1]
           ttv_jitter=10.0**log_ttv_jitter
        else:
           ttv_jitter=0.0
        
        l1_ttv,sum_of_squares_ttv=loglike_ttv_numpy(theta_base_med,ttv_jitter)
        
        l1_rv=0.0
        sum_of_squares_rv=0.0
        if INCLUDE_RV:
           l1_rv,sum_of_squares_rv=loglike_rv_numpy(theta_base_med, gamma_map, logj_map,gp_pars)
        
        chi2_emcee=np.sqrt((sum_of_squares_ttv+sum_of_squares_rv)/ndof)

        # compute RV model + plot
        if PLOT_RESULTS:
            
            # best_par = theta_to_par_dict(jnp.array(theta_base_med))
            
            plot_ttvs_with_model(outdir, best_par, OBJNAME, method="MCMC")
            # -- Voorspel de TTV’s
            pred_all = jttv.get_transit_times_all_list(best_par)
            pred_obs = jttv.get_transit_times_obs(best_par)
            jttv.plot_model(pred_all,save=OBJNAME)
            
            src = f"{OBJNAME}_planet1.png"
            
            dst_dir = f"{OBJNAME}_posteriors"
            
            shutil.move(src, os.path.join(dst_dir, src))
            
            outdir = "TOI2202_posteriors"
            old_path = os.path.join(outdir, f"{OBJNAME}_planet1.png")
            new_path = os.path.join(outdir, f"{OBJNAME}_planet1_MCMC.png")

            os.rename(old_path, new_path)

            if INCLUDE_RV:
               plot_rvs_with_model(outdir, best_par, gamma_map, OBJNAME,method="MCMC")

        # save posterior parameters
        _mapvals, _perc = posterior_parameters(outdir, samples, OBJNAME, sampler="emcee", labels=labels, best_chi2=chi2_emcee)

    print("Pipeline complete.")
