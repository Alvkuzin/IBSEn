# ibsen/spec.py
import numpy as np
from ibsen.utils import (loggrid, trapz_loglog, \
        interplg, unpack_params, alpha_syn)
from ibsen.fitting.utils_fit import index_simple, index, avg, powerlaw_approx

import astropy.units as u
from ibsen.get_obs_data import get_parameters, known_names
from ibsen.el_ev import e_syn_el, e_ic_el
import ibsen.absorption.absorption as absb
import naima
from naima.models import Synchrotron, InverseCompton

sed_unit = u.erg / u.s / u.cm**2
from astropy import constants as const

EV_TO_ERG = float(const.e.value) * 1e7
M_E = float(const.m_e.cgs.value)
K_BOLTZ = float(const.k_B.cgs.value)
C_LIGHT = float(const.c.cgs.value)
MC2E = M_E * C_LIGHT**2

E_ELECTRON = 4.803204e-10

def _to_iter(required_n, arr=None, default_for_None=1.0, descr_for_errors='this arr'):
    if arr is None:
        res = [default_for_None for _i in range(required_n)]
    elif isinstance(arr, float) or isinstance(arr, int):
        res = [float(arr) for _i in range(required_n)]
    elif isinstance(arr, np.ndarray):
        if arr.ndim==1 and arr.shape[0]==required_n:
            res = arr
        else:
            raise ValueError(f"If '{descr_for_errors}' is an np.array, it should be a 1d array of length {required_n}.")
    elif  isinstance(arr, list) or isinstance(arr, tuple):
        if len(arr)==required_n:
            res = arr
        else:
            raise ValueError(f"If '{descr_for_errors}' is an iterable, it should be of length {required_n}.")
    else:
        raise ValueError(f"'{descr_for_errors}' should be either iterable of length {required_n}, or int/float, or None.")
    return res

def _key_from_mechanism(mechanism, ic_ani):
    """
    Turns user-passed key for mechanism and boolean ic_ani into internal
    key for the emisison mechanism calculation: 'syn', 'ic', 'ic_ani'.

    """
    if mechanism.lower() in ('s', 'sy', 'syn', 'synchr', 'synchrotron'):
        emiss_key = 'syn'
        
    elif mechanism.lower() in ('i', 'ic', 'inv', 'inverse_compton',
                        'inverse compton'):
        if ic_ani:
            emiss_key = 'ic_ani'
        else:
            emiss_key = 'ic'
    
    else:
        raise ValueError('I don\'t know this model. Try `Syn` or `IC`.' )
    return emiss_key

def _cell_signature_matrix(spatial_shape, *fields, decimals=None):
    """
    Build a 2D signature matrix: one row per spatial cell.

    Each field may be either:
      - scalar over space: shape == spatial_shape
      - vector over space:  shape == spatial_shape + (k,)

    The rows are concatenated into a single numeric signature.
    """
    mats = []
    for f in fields:
        a = np.asarray(f)

        if a.shape == spatial_shape:
            mats.append(a.reshape(-1, 1))
        elif a.shape[:-1] == spatial_shape:
            mats.append(a.reshape(-1, a.shape[-1]))
        else:
            raise ValueError(
                f"Incompatible shape {a.shape}, expected {spatial_shape} "
                f"or {spatial_shape + (a.shape[-1],)}"
            )

    sig = np.concatenate(mats, axis=1)

    # Optional approximate symmetry detection:
    # if decimals is None -> exact matching
    # if decimals is set -> round before unique
    if decimals is not None:
        sig = np.round(sig, decimals=decimals)

    _, first_idx, inv = np.unique(sig, axis=0, return_index=True, return_inverse=True)
    return first_idx, inv



def doppler_transform_sed(sed_prime, delta, weights, e_big, e_out):
    """
    Given the SED calculated in an extended zone (..., Ne), in co-moving
    frames on a photon energies `e_big`, calculates the Doppler-boosted SED in 
    a lab frame on photon energies `e_out`:
        
        SED(E) = SED_prime(E/delta) * weight.
    
    Parameters
    ----------
    sed_prime : array, shape (..., Ne_big)
        Comoving-frame SED in each cell.
    delta : array, shape (...)
        Doppler factor in each cell.
    weights : array, shape (...)
        The weights at which to multiply the lab-frame SED.
    e_big : array, shape (Ne_big,)
        Energy grid on which sed_prime is tabulated.
    e_out : array, shape (Ne,)
        Desired lab-frame energy grid.

    Returns
    ----------
    sed_lab : array, shape (..., Ne)
        Lab-frame SED.
        
    Notes
    ----------
    
    Puts all spatial dimensions in one row, obtaining the array 
    (N_spat_tot, Ne_big), then interpolates, in a self-written manner, over
    energies to recalculate SED(e) --> SED(e/delta_{ij...}). Then multiplies
    by `weights`, which are typically expected to be delta^(3...4). 
    
    The interpolation is in a log-log scale. The SED_prime values are clipped
    from below at the level of 2x numpy minimum non-zero value.
    
    If the inputs: `sed_prime` or `delta` or `weights`, contain NaNs/infs,
    the behaviour is undefined.
        
    """
    delta = np.asarray(delta, dtype=float)
    weights = np.asarray(weights, dtype=float)
    
    spatial_shape = delta.shape
    M = delta.size
    Ne_big = e_big.size
    Ne = e_out.size

    sed2 = sed_prime.reshape(M, Ne_big)
    d = delta.reshape(M)
    w = weights.reshape(M)
    _tiny = np.finfo(float).tiny

    # Work in log-energy space
    logE_big = np.log(e_big)
    logE_out = np.log(e_out)
    
    # Target comoving-frame energies for each cell and each output energy
    logEt = logE_out[None, :] - np.log(d)[:, None]   # shape (M, Ne)
    
    # Find bracketing indices in log-energy grid
    idx = np.searchsorted(logE_big, logEt, side="left")
    idx = np.clip(idx, 1, Ne_big - 1)
    
    i0 = idx - 1
    i1 = idx
    
    # Bracketing coordinates in log-energy
    x0 = logE_big[i0]
    x1 = logE_big[i1]
    
    # Bracketing SED values
    y0 = np.take_along_axis(sed2, i0, axis=-1)
    y1 = np.take_along_axis(sed2, i1, axis=-1)
    
    # Log-log interpolation:
    # interpolate log(SED) linearly as a function of log(E)
    logy0 = np.log(np.maximum(y0, 2.*_tiny))
    logy1 = np.log(np.maximum(y1, 2.*_tiny))
    
    t = (logEt - x0) / (x1 - x0)
    log_sed_interp = (1.0 - t) * logy0 + t * logy1
    
    # Back to linear space and apply weights
    sed_lab = w[:, None] * np.exp(log_sed_interp)

    return sed_lab.reshape(spatial_shape + (Ne,))

def calculate_sed_1zone_naima(e_photon, sed_function, dne_de, e_el, distance,
                          **sed_function_kwargs):
    """
    Helper to calculate an SED using Naima emission models.
        1. Prepares a naima-readable electron population function from electron
        spectrum (dne_de, e_el);
        2. Initializes an emisison model as sed_object = sed_function(e_spec_for_naima,
                                                         **sed_function_kwargs);
        3. Calculates the SED at the photon energies e_photon as a method 
        of sed_object

    Parameters
    ----------
    e_photon : 1d np.narray (Nph, )
        Photon energies [eV].
    sed_function : callable
        Naima lepton emission model function: Synchrotron, InverseCompton.
    dne_de : 1d np.narray (Ne, )
        Relativistic electrons spectrum dne/de [1/eV].
    e_el : 1d np.narray (Ne, )
        Electron energies at whch dne/de is passed.
    distance : float
        Distance to the source in cm. Can be 0, then the luminosity is returned.
    **sed_function_kwargs : 
        Kwargs for the Naima model.

    Returns
    -------
    1d np.narray (Nph, )
        SED calculated at photon energies e_photon.

    """
    ok = (dne_de > 0) & np.isfinite(dne_de)
    if e_el[ok].size < 2:
        raise ValueError("Less than 2 OK e-energies for Naima")
    if np.all(dne_de == 0.):
        return e_photon * 0.
    e_spec_for_naima = naima.models.TableModel(e_el[ok]*u.eV,
                                               (dne_de[ok])/u.eV )
    sed_object = sed_function(e_spec_for_naima, **sed_function_kwargs)
    return sed_object.sed(e_photon * u.eV, distance = distance * u.cm) / sed_unit

def calculate_synchrotron_sed_scaled(dne_de, e_el, b, dopls, e_ph, distance,
                                    *, b_ref=None, electron_weights=None,
                                    delta_power=4., nEed=51):
    """Calculate per-cell synchrotron SEDs from one shifted reference SED.
    
    Not currently in use. The idea was to modity the 'simple' spec calculation,
    and instead of using the approx SED \propto B^{(p+1)}/2... etc etc, and then 
    rescale it, --- well instead of that, calculate the spec with some effective
    fields and then rescale + interpolate it, using the fact that we know how
    the cyclotron frequency depends on the B-field. 
    
    It turned out that this approximation works worse: about 40% relative
    error, compared to 10% of the 'simple' method currently implemented.

    Parameters
    ----------
    dne_de : array_like, shape (..., Ne)
        Comoving electron distributions dN/de [1/eV] in each cell, all on
        the same electron-energy grid. Values must be finite and nonnegative.
    e_el : array_like, shape (Ne,)
        Strictly increasing, positive comoving electron energies [eV].
    b : array_like, broadcastable to dne_de.shape[:-1]
        Comoving magnetic-field strengths [G]. Zero-field cells emit zero.
    dopls : array_like, broadcastable to dne_de.shape[:-1]
        Positive observer Doppler factors. Pass 1. to obtain comoving SEDs.
    e_ph : array_like, shape (Nph,)
        Positive output photon energies [eV], in the observer frame when
        Doppler factors are supplied. Their input order is preserved.
    distance : float
        Source distance [cm]. Pass 0. to return luminosity SEDs.
    b_ref : float, optional
        Reference magnetic field [G]. Defaults to the electron-weighted
        geometric mean over emitting cells. Must be positive if supplied.
    electron_weights : array_like, optional
        Nonnegative relative electron normalizations, broadcastable to the
        cell shape. Defaults to particle counts integrated over e_el. These
        are normalized to fractions f_i; band-limited counts or energy
        contents can be supplied instead. Do not include Doppler/B factors.
    delta_power : float, optional
        Doppler amplitude exponent, default 4. Energy shifts always use dopls.
    nEed : int, optional
        Electron integration-grid density passed to Naima, default 51.
    n_dec : float, optional
        Reference photon-grid points per decade, default 100. Increase this
        to reduce interpolation error near sharp spectral curvature.

    Returns
    -------
    ndarray, shape (..., Nph)
        Per-cell E^2 dN_gamma/dE SEDs [erg/s/cm^2], or [erg/s] if distance=0.
        Doppler boosting is already applied; absorption and summation are not.

    Notes
    -----
    One Naima calculation uses the summed electron spectrum at b_ref. With
    r_i = b_i / b_ref, the returned SED is

        S_i(E) = f_i * r_i^2 * D_i^delta_power * S_0(E / (D_i * r_i)).

    The reference photon grid covers both e_ph and all shifted energies
    E/(D_i*r_i), with a 5% margin at both ends, so interpolation does not
    extrapolate. Zero-weight or zero-field cells are excluded from the shifts.

    The scaling is exact up to numerical errors when every electron spectrum
    is f_i times the summed spectrum, including common breaks and cutoffs.
    Different local electron shapes are approximated by this common shape.
    """
    dne_de = np.asarray(dne_de, dtype=float)
    e_el = np.asarray(e_el, dtype=float)
    e_ph = np.asarray(e_ph, dtype=float)
    if (e_el.ndim != 1 or e_el.size < 2 or
            not np.all(np.isfinite(e_el) & (e_el > 0)) or
            not np.all(np.diff(e_el) > 0)):
        raise ValueError("e_el must be a positive, strictly increasing 1D grid.")
    if dne_de.ndim < 1 or dne_de.shape[-1] != e_el.size:
        raise ValueError("dne_de must have shape (..., e_el.size).")
    if not np.all(np.isfinite(dne_de) & (dne_de >= 0)):
        raise ValueError("dne_de must be finite and nonnegative.")
    if (e_ph.ndim != 1 or e_ph.size == 0 or
            not np.all(np.isfinite(e_ph) & (e_ph > 0))):
        raise ValueError("e_ph must be a nonempty, positive, finite 1D grid.")
    if not np.isfinite(distance) or distance < 0:
        raise ValueError("distance must be finite and nonnegative.")
    if not np.isfinite(delta_power):
        raise ValueError("delta_power must be finite.")
    if b_ref is not None and (not np.isfinite(b_ref) or b_ref <= 0):
        raise ValueError("b_ref must be finite and positive.")

    spatial_shape = dne_de.shape[:-1]
    b = np.broadcast_to(np.asarray(b, dtype=float), spatial_shape)
    dopls = np.broadcast_to(np.asarray(dopls, dtype=float), spatial_shape)
    if not np.all(np.isfinite(b) & (b >= 0)):
        raise ValueError("b must be finite and nonnegative.")
    if not np.all(np.isfinite(dopls) & (dopls > 0)):
        raise ValueError("dopls must be finite and positive.")

    if electron_weights is None:
        electron_weights = trapz_loglog(dne_de, e_el, axis=-1)
    electron_weights = np.broadcast_to(
        np.asarray(electron_weights, dtype=float), spatial_shape)
    if not np.all(np.isfinite(electron_weights) & (electron_weights >= 0)):
        raise ValueError("electron_weights must be finite and nonnegative.")

    sed_cells = np.zeros(spatial_shape + (e_ph.size,))
    active = (b > 0) & (electron_weights > 0)
    if not np.any(active):
        return sed_cells

    fractions = electron_weights / np.sum(electron_weights)
    if b_ref is None:
        b_ref = np.exp(np.average(np.log(b[active]),
                                  weights=electron_weights[active]))
    r = b[active] / b_ref
    shift = dopls[active] * r
    amplitudes = fractions[active] * r**2 * dopls[active]**delta_power

    e_min = min(np.min(e_ph), np.min(e_ph) / np.max(shift)) / 1.05
    e_max = max(np.max(e_ph), np.max(e_ph) / np.min(shift)) * 1.05
    n_dec = int(1.2 * e_ph.size /
                np.log10(e_max / e_min)
                )
    e_ph_ext = loggrid(e_min, e_max, n_dec=n_dec)
    dne_de_tot = np.sum(dne_de.reshape(-1, e_el.size), axis=0)
    sed_ref = np.asarray(calculate_sed_1zone_naima(
        e_photon=e_ph_ext, sed_function=Synchrotron,
        dne_de=dne_de_tot, e_el=e_el, distance=distance,
        B=b_ref * u.G, nEed=nEed), dtype=float)

    sed_cells[active] = doppler_transform_sed(
        sed_prime=np.broadcast_to(sed_ref, (shift.size, e_ph_ext.size)),
        delta=shift, weights=amplitudes, e_big=e_ph_ext, e_out=e_ph)
    return sed_cells

docstr_specibs =  rf"""
    Spectral energy distribution (SED) from an intrabinary shock (IBS).

    Builds broadband SEDs produced along the IBS at a chosen orbital epoch,
    using the precomputed electron distribution on the shock and optionally
    applying Lorentz boosting of values and line-of-sight
    absorption. Supports synchrotron and inverse-Compton (IC; isotropic or
    anisotropic) emission, sums up segment contributions over the whole IBS,
    and defines helpers for band fluxes, photon indexes, and quick-look plots.
    Energies are in eV; SEDs are in erg /s/ cm2. 
    Parameters
    ----------
    els : ElectronsOnIBS
        Electron distribution and IBS geometry at the chosen epoch (provides
        per-segment spectra, B/u scaling, Doppler factors, and arc-length grid).
    mechanisms : list of {'syn','ic'}, optional
        Emission mechanisms to include. Case-insensitive aliases accepted
        (e.g., 's', 'synchrotron', 'i', 'inverse_compton'). Default ['syn','ic'].
    method: str {'full', 'simple', 'apex'}, optional
        How to calculate the spectrum of the IBS. Default 'full'.
            - if 'full', Naima calculates SEDs in every mid-point of the
        IBS with its values of fields, on the populations of electrons 
        corresponding to this IBS point. The total SED is calculated by  
        summing up all SEDs (with doppler-boosting, of course).
            - if 'simple', Naima calculates one SED and then rescales it to 
        every point of the IBS. Some effective 
        values of fields, temperatures, scattering angles, and some 
        averaged electron population, etc, are used. Then this
        SED is rescaled to all mid-points of the IBS, and then properly
        doppler-boosted. 
            - if 'apex', the values of fields in the apex are used. The 
        electron population is summed over the whole IBS.
        
    ic_ani : bool, optional
        If True, compute anisotropic IC using the IBS scattering angle; else
        isotropic IC. Default False.
    sys_name : {known_names} or None, optional
        If str, load default distance to the system via ``get_parameters(sys_name)``.
         Explicit keyword arguments
        below override any defaults. If None, distance must be
        given explicitly or be in a dict `sys_params`.
    sys_params : dict or None, optional
        If dict, load distance from this dictionary. Explicit keywords
        below override any defaults. If None, distance must be
        given explicitly or be in `sys_name`.
    delta_power : float, optional
        Exponent of the Doppler weight for SEDs used when summing up segments,
        i.e. weight \propto \delta^{{delta_power}}. Default 4. 
    lorentz_boost : bool, optional
        If True, transform fields and electron spectra to the comoving frame
        before radiation calculation and use comoving scattering angles for
        anisotropic IC. Default True. 
    boost_type : str, optional
        For recalculating the SED into co-moving frames. Whether to use
        the ``train of blobs'' (boost_type='blob') approximation, 
        with SED = D^4 SED', or a 'continuous flow' approximation with
        SED = D^3/Gamma SED' (boost_type='continuous'). Default 'continuous'.
    ani_lorentz_boost : bool, optional
        Whether to use the anisotropic approximations for the Lorentz transformations
        of u_g and Teff. Default True.

    abs_photoel : bool, optional
        Apply photoelectric absorption (TBabs-like) to the final SED. Default False.
    abs_gg : bool, optional
        Apply γγ absorption along the line of sight. Default False. 
    nh_tbabs : float, optional
        Hydrogen column density for photoelectric absorption (10^22 cm-2 units as
        used by XSpec). Default 0.8. 
    distance : float or None, optional
        Source distance [cm]. If None, taken from system defaults via
        ``unpack_dist(orbit.name, distance)``.
    mode : str, optional
        Retained configuration option for compatibility. It is stored but is
        not used by the current SED calculation path.
    ne_mult : float, optional
        The density of nods at the auxilary energy grid. ne_mult=1 means
        the same density as the input e_ph of calculate(e_ph).
        ne_mult < 1 (slightly rarer than the input) is +- OK, as far as 
        ne_mult >= 0.3-0.5, while ne_mult > 1 is redundant.
        Default 0.7
    nEed_syn : int, optional
        `nEed` Naima input for Synchrotron. If None, set to 51. Default None 
    nEed_ic : int, optional
        `nEed` Naima input for InverseCompton. If None, set to 171. 
        Default None 
    
    Attributes
    ----------
    els : ElectronsOnIBS
        Electron/IBS container used for radiation.
    _orb : Orbit
        Orbit of the system (from ``els.ibs.winds.orbit``).
    _ibs : IBS or IBS3D
        IBS geometry at the evaluation time.
    distance : tuple of float
        Adopted source distance [cm], as returned by ``unpack_params``.
    method : {'full', 'simple', 'apex'}
        Selected spatial radiation calculation.
    mechanisms, ic_ani, delta_power, lorentz_boost, ani_lorentz_boost :
        Stored radiation and Doppler-frame configuration.
    abs_photoel, abs_gg, nh_tbabs : bool, bool, float
        Stored line-of-sight absorption configuration.
    mode, ic_approx, ne_mult, nEed_syn, nEed_ic
        Stored interpolation/approximation and Naima-grid controls.
    dopls, spatial_shape : ndarray, tuple
        Midpoint Doppler factors and their spatial-grid shape.  This is
        ``(2*Ns-1,)`` for the signed 2D IBS and ``(Nphi, Ns-1)`` for IBS3D.
    b, u, temp_eff, scat_ang : ndarray
        Local midpoint quantities used for the last SED calculation.  They
        are lab-frame quantities when ``lorentz_boost=False`` and the selected
        comoving approximations otherwise.
    e_el, dne_de, ne_i : ndarray
        Electron energy grid, per-segment spectra, and integrated segment
        populations selected from ``els``. ``dne_de`` has shape
        ``spatial_shape + (Ne,)``.
    b_apex, u_apex, scat_ang_apex, dopl_apex : float
        Apex values used by ``method='apex'``; ``T_s`` is the stellar
        temperature and ``symm_ax`` is the shock symmetry axis.
    abs_tot, abs_tot_apex : ndarray
        Total transmission for midpoint cells and the apex. Set by
        :meth:`_set_absorption`.
    e_ph : ndarray
        Photon-energy grid used for the last computed SED [eV].
    sed : ndarray
        Total SED integrated over the IBS [erg s-1 cm-2].
    sed_s : ndarray
        Per-segment SED array with shape ``(2*Ns-1, Nph)`` for 2D or
        ``(Nphi, Ns-1, Nph)`` for 3D [erg s-1 cm-2].
    sed_sy, sed_ic, sed_s_sy, sed_s_ic : ndarray, optional
        Mechanism-separated total and per-segment SEDs, set only for requested
        mechanisms.
    calculated : bool
        Whether the SED was calculated.

    Methods
    -------
    _set_sed_parameters()
        Select the IBS midpoint and electron attributes used by all radiation
        methods, in either the lab or the requested comoving frame.
    _set_absorption(e_ph), _extended_photon_energies(e_ph)
        Build line-of-sight transmissions and the Doppler-safe internal photon
        grid.
    sed_pex(self, e_ext, emiss_mechanism)
        Compute an SED using the apex fields values and a total el spectrum.
    sed_simple(self, e_ext, emiss_mechanism)
        Compute an SED over the IBS using a simple and fast approach.
    sed_full(self, e_ext, emiss_mechanism, decimals=None)
        Compute an SED over the IBS using the fully correct method.
    calculate(e_ph=np.logspace(2,14,1000), to_return=False)
        Compute and store SED(s) on energy grid e_ph;
        optionally return (e_ph, sed_tot, sed_s_).
    flux(e1, e2, epow=1)
        Band integral over [e1, e2] of order ``epow`` of dN/dE (derived from SED),
        returned in erg^{{epow}} s-1 cm-2. Raises ValueError if interpolation fails.
    fluxes(bands, epows=None)
        Vectorized band fluxes for many (e1,e2) intervals; ``epows`` may be None,
        a scalar, or an iterable matching ``bands``. 
    index(e1, e2)
        Photon index fitted over [e1, e2] assuming dN/dE \propto E^{{-index}}; returns NaN
        if the fit fails. 
    indexes(bands)
        Vectorized photon indexes for many bands. 
    peek(ax=None, to_label=True, show_many=True, **kwargs)
        Quick-look plot: total SED and emissivity (energy-integrated per segment).

    Notes
    -----
    * **Segment treatment.** If ``method != 'apex'``, each segment’s SED uses
      its local electron spectrum and B/u values.  The current full method
      evaluates every distinct local parameter combination; it does not rely
      on a two-horn symmetry shortcut.
    * **Boosting & integration.** Segment SEDs are Doppler-boosted, absorbed,
      and summed along arclength; The internal energy grid are extended
      by the maximum Doppler factor to avoid edge losses. 
    * **Units.** Input energies e_ph, e1, e2 are in eV. Stored/returned SEDs are in
      erg s-1 cm-2. The band integral uses a log-grid and applies the necessary
      eV --> erg factor for general moment ``epow``. 

    """
class SpectrumIBS: #!!!
    __doc__ = docstr_specibs
    def __init__(self, els, 
                 mechanisms=['syn', 'ic'], 
                 method='full',
                 ic_ani=False, 
                 sys_name=None, sys_params=None,
                 delta_power=4.0, lorentz_boost=True,
                 ani_lorentz_boost=True,
                 boost_type='continuous',
                 abs_photoel=False, abs_gg=False, 
                 nh_tbabs=0.8, 
                 distance = None,
                 mode='int',
                 ne_mult=0.7,
                 ic_approx='KN',
                 nEed_syn = None,
                 nEed_ic = None):
        """Configure a spectrum calculator for one calculated IBS snapshot."""
        self.calculated = False
        self.els = els
        try:
            self._orb = self.els.ibs.winds.orbit
            self._ibs = self.els.ibs
        except:
            print("No attributes 'ibs' and 'winds.orbit' here!")
        self.method = method
        self.ic_ani = ic_ani
        self.delta_power = delta_power
        self.lorentz_boost = lorentz_boost
        self.ani_lorentz_boost = ani_lorentz_boost
        self.boost_type = boost_type
        self.abs_photoel = abs_photoel
        self.abs_gg = abs_gg
        
        self.nh_tbabs = nh_tbabs
        self.mechanisms = mechanisms
        
        (_dist,) = unpack_params(('D', ),
            orb_type=sys_name, sys_params=sys_params,
            known_types=known_names, get_defaults_func=get_parameters,
                               D=distance)
        self.distance = _dist
        self.mode = mode
        self.ic_approx = ic_approx
        self.ne_mult = ne_mult
        self.nEed_syn = nEed_syn if nEed_syn is not None else 51
        self.nEed_ic = nEed_ic if nEed_ic is not None else 171
        
        self._set_sed_parameters()
        
    def _set_sed_parameters(self):
        """
        fetches parameters from `ibs` and `els` needed for SED calculation.
        Only the parameters set here should be used for SED. 
        
        E.g.,instead of using self.els.ibs.b_mid somewhere in synchrotron SED
        computation, set here self.b = self.els.ibs.b_mid and use only that.
        """
        if not self.els.calculated:
            print('no dNe_deds_IBS in els, calculating...')
            self.els.calculate()

        ##### --------- general --------- ####
        self.T_s = self._ibs.winds.star.T_s
        ##### ---------- apex ----------- ####
        if self.method == 'apex':
            self.b_apex = self._ibs.b_apex
            self.u_apex = self._ibs.ug_apex
            self.scat_ang_apex = self._ibs.scatter_angle_apex
            self.symm_ax = self._ibs.symm_ax
            self.dopl_apex = self._ibs.dopl_apex_eff
            self.gamma_apex = self._ibs.gamma_max
            self.dne_de_tot = self.els.dNe_de_tot
            self.e_el = self.els.e_vals
            return
        
        ##### ---------- extended zone props, incl dNe_de ----------- ####
        self.dopls = self._ibs.dopl_mid 
        self.gamma = self._ibs.g_mid
        self.spatial_shape = self.dopls.shape
        if self.lorentz_boost:
            b_2horns = self._ibs.b_mid_comov
            scat_ang_2horns = self._ibs.scattering_angle_mid_comov
            e_vals = self.els.e_vals_comov
            dne_de_mid = self.els.dNe_de_mid_comov
            ne_i_mid = self.els.n_i_mid_comov
            if not self.ani_lorentz_boost:
                u_2horns = self._ibs.ug_mid_comov_iso
                temp_2horns = self._ibs.T_s_eff_mid_comov_iso
            else:
                u_2horns = self._ibs.ug_mid_comov_ani
                temp_2horns = self._ibs.T_s_eff_mid_comov_ani

        else:
            b_2horns = self._ibs.b_mid
            u_2horns = self._ibs.ug_mid
            temp_2horns = self._ibs.T_s_eff_mid
            scat_ang_2horns = self._ibs.scattering_angle_mid
            e_vals = self.els.e_vals
            dne_de_mid = self.els.dNe_de_mid
            ne_i_mid = self.els.n_i_mid
            
        self.b = b_2horns
        self.u = u_2horns
        self.temp_eff = temp_2horns
        self.scat_ang = scat_ang_2horns
        self.e_el = e_vals
        self.dne_de = dne_de_mid
        self.ne_i = ne_i_mid
        #####  ------- needed for a fallback in 'simple' calc ------- ######
        self.pe_default = self.els.p_e

        
        
    def _set_absorption(self, e_ph):
        """
        Sets absorption coefficient e^-tau for energies `e_ph` in every point of
        IBS as self.abs_tot : array of shape (s_mid.size, e_ph.size).   

        Parameters
        ----------
        e_ph : np.ndarray
            Photon energies [eV].

        Returns
        -------
        None
            Stores ``abs_tot`` and ``abs_tot_apex``.

        """
        
        _abs_ph = np.ones(e_ph.size)
        if self.abs_photoel:
            _abs_ph = absb.abs_photoel(E=e_ph, Nh = self.nh_tbabs)
            
        if self.method == 'apex':
            _abs_gg_apex = np.ones(e_ph.size)
            if self.abs_gg:
                _abs_gg_apex = self._ibs.gg_abs_apex(e_ph)
            self.abs_tot_apex = _abs_gg_apex * _abs_ph
            self.abs_tot = self.abs_tot_apex[None, ...]
            return 
            
        _abs_gg = np.ones(self.spatial_shape + (e_ph.size, ))
        if self.abs_gg:          
            _abs_gg = self._ibs.gg_abs_mid(e_ph)  # array of shape (s_mid.size, e_ph.size) or (n_phi, n-1, e_ph.size)           
            
        self.abs_tot = _abs_gg * _abs_ph[..., :]
        
    
    def _extended_photon_energies(self, e_ph):
        """
        Returns an auxillary grid of photon energies e_ext. 
        Parameters
        ----------
        e_ph : np.ndarray
            Photon energies [eV].

        Returns
        -------
        ndarray
            Internal photon-energy grid [eV].

        """
        ### Introduce an auxillary extended grid over photon energries
        if self.method != 'apex':
            d_max = max(np.max(self.dopls), 1. / np.min(self.dopls))
        else:
            d_max = max(self.dopl_apex, 1. / self.dopl_apex)
        
            
        ndec_ = int(self.ne_mult * e_ph.size /
                    np.log10(np.max(e_ph) / np.min(e_ph))
                    )
        e_ext = loggrid(np.min(e_ph)/d_max/1.05, np.max(e_ph)*d_max*1.05,
                        ndec_)

        return e_ext
    
    def _dopl_boost_weights(self, doppler_factor, gamma, add_pow=0):
        if self.boost_type in ('blob', 'blobs', 'b'):
            return doppler_factor ** (self.delta_power + add_pow)
        elif self.boost_type in ('c', 'contin', 'continuous'):
            return doppler_factor ** (3 + add_pow) / gamma
        else:
            raise ValueError('boost_type should be blob or continuous.')
    
    def sed_apex(self, e_ph, emiss_mechanism):
        """
        Calculates a non-boosted SED using the values of fields in the apex.
        The electron population is summed over the whole IBS.

        Parameters
        ----------
        e_ph : np.ndarray
            The photon energies [eV].
        emiss_mechanism : str {'syn', 'ic', 'ic_ani'}
            How to calculate the emission.

        Returns
        -------
        The boosted and absorbed 'apex SED'
        sed (e_ph.size,)

        """
        e_ext = self._extended_photon_energies(e_ph=e_ph)
        # dne_de_tot = np.sum(self.dne_de, axis=tuple(range(self.dne_de.ndim-1)))
        dne_de_tot = self.dne_de_tot

        if emiss_mechanism == 'syn':
            emiss_function = Synchrotron
            kwargs = dict(B = self.b_apex * u.G, nEed=self.nEed_syn)
        if emiss_mechanism == 'ic':
            emiss_function = InverseCompton
            kwargs = dict(seed_photon_fields=[['star',
                                self.T_s * u.K,
                                self.u_apex * u.erg / u.cm**3]],
                          nEed=self.nEed_ic)
        if emiss_mechanism == 'ic_ani':
            emiss_function = InverseCompton
            kwargs = dict(seed_photon_fields=[['star',
                                self.T_s * u.K,
                                self.u_apex * u.erg / u.cm**3,
                                self.scat_ang_apex * u.rad
                                ]],
                          nEed=self.nEed_ic)
        sed_apex = calculate_sed_1zone_naima(e_photon=e_ext,
                                    sed_function=emiss_function,
                                    dne_de=dne_de_tot,
                                    e_el=self.e_el,
                                    distance = self.distance,
                                    **kwargs)
        
        sed_nonabs_boosted = doppler_transform_sed(
            sed_prime = sed_apex,
            delta = self.dopl_apex, 
            weights = self._dopl_boost_weights(doppler_factor=self.dopl_apex,
                                               gamma=self.gamma_apex),
            e_big = e_ext, 
            e_out = e_ph)
        
        sed_here = sed_nonabs_boosted * self.abs_tot_apex
        
        return sed_here
        
    
    def sed_simple(self, e_ph, emiss_mechanism, ic_approx='KN'):
        """
        Calculates a non-boosted SED using effective values of fields
        and the total electron population summed over the whole IBS. The
        SED is then rescaled to every point of the IBS. The effective
        values are chosen as to give the best results for 
        energies around 1 keV (for synchrotron) and around 1 TeV (for IC).

        For synchrotron, the effective B is calculated assuming
        that in the energy range around 1 keV (for photons), 
        electron population is powerlaw like (the effective index p is
        found), and that emissivity \propto B^(p+1)/2. So

        B_eff^(p+1)/2  = average( B^(p+1)/2) with 
            weights = weight_for_SED * dopl^(sed_slope) * n_e_relevant 
          
         For IC,
        in analogy, we assume that the emissivity \propto T^2 N_i (1 - cos psi).
        With the same weights, we average T^2, U, and 1-cos(psi).
        
        Synchrotron and IC emission are then rescaled as
        sed_sy(s) = sed_eff_sy * (B(s) / B_eff)^((p_eff+1)/2) * n_i(s) / n_i_tot.
        sed_ic(s) = sed_eff_ic * (T(s) / T_eff)^2 * n_i(s) / n_i_tot.
        For anisotropic IC, the rescaling additionally has 
        (1-cos psi) / (1-cos psi_eff)
        
        These approximations seem to work with an accuracy of
         ~ a few % for 'syn' around 1 keV, and about 5-10 % for 1-10 keV flux,
         ~ 10-50 % for 'ic_ani' around 1 TeV, but up to 100% for flux 0.4-10 TeV.

        Parameters
        ----------
        e_ev : np.ndarray
            The photon energies [eV].
        emiss_mechanism : str {'syn', 'ic', 'ic_ani'}
            How to calculate the emission.
        ic_approx : str ('KN', 'Thompson'):
            Whether to use the Klein-Nishina or Thompson limit approximation.

        Returns
        -------
        (
        sed_s absorbed boosted (ibs_shape, e_ph.size); 
        sed (e_ph.size,)
        )

        """
        e_ext = self._extended_photon_energies(e_ph=e_ph)

        dne_de_tot = np.sum(self.dne_de, axis=tuple(range(self.dne_de.ndim-1)))
    
        if emiss_mechanism == 'syn':
            _b_avg = np.sqrt(np.average(self.b**2))

            e_el_sy_low, e_el_sy_high = (e_syn_el(e_ph=1e3, b=_b_avg, return_dim='eV'),
                                         e_syn_el(e_ph=1e4, b=_b_avg, return_dim='eV'))
            sy_r = (self.e_el > e_el_sy_low)  & (self.e_el < e_el_sy_high)
            n_i_syn = trapz_loglog(self.dne_de[..., sy_r]*self.e_el[sy_r], self.e_el[sy_r], axis=-1)
            n_norm_sy = n_i_syn / np.sum(n_i_syn) 
            
            emiss_function = Synchrotron
            _ptot = index(dne_de_tot, self.e_el, e_el_sy_low/5., e_el_sy_high*5.)
            ptot = _ptot if np.isfinite(_ptot) else self.pe_default
            sed_slope = 0.5 * (ptot - 3.)
            # dopl_pow = self.delta_power + sed_slope
            b_eff = avg(self.b, power=0.5*(ptot+1.), weights= n_i_syn * self._dopl_boost_weights(
                                                    self.dopls, self.gamma, sed_slope))
            kwargs = dict(B = b_eff * u.G, nEed=self.nEed_syn)
            rescale_coef = (self.b / b_eff)**(0.5*(ptot+1.)) * n_norm_sy
            
        else:
            emiss_function = InverseCompton
            _e_soft_avg = np.average( (self.temp_eff * K_BOLTZ * u.erg).to('eV').value)
            one_minus_cos_psi = np.clip((1. - np.cos(self.scat_ang)), 0.001,  1.999)
            psi_avg = np.arccos(np.clip(1. - avg(one_minus_cos_psi), -0.999, 0.999))
            # psi_avg = avg(self.scat_ang)
            e_el_ic_low, e_el_ic_high = (e_ic_el(e_ph=4e11, e_soft=_e_soft_avg, return_dim='eV', psi=psi_avg*u.rad),
                                         e_ic_el(e_ph=1e13, e_soft=_e_soft_avg, return_dim='eV', psi=psi_avg*u.rad))

            _pe_u = index(dne_de_tot, self.e_el, e_el_ic_low/5., e_el_ic_high*5.)
            pe_u = _pe_u if np.isfinite(_pe_u) else self.pe_default
            if ic_approx.lower() == 'kn':
                T_pow = 2.0
                sed_ic_slope = pe_u - 1.
            elif ic_approx.lower() in ('t', 'th', 'thompson'):
                T_pow = 0.5 * (pe_u + 5.)
                sed_ic_slope = 0.5 * (pe_u - 3.)
            else:
                raise ValueError("ic_approx should be either KN or Thompson.")

            ic_r = (self.e_el > e_el_ic_low/5.)  & (self.e_el < e_el_ic_high*5.)
            n_i_ic = trapz_loglog(self.dne_de[..., ic_r]*self.e_el[ic_r], self.e_el[ic_r], axis=-1)
            n_norm_ic = n_i_ic / np.sum(n_i_ic) 
            # dopl_pow = self.delta_power + sed_ic_slope
            
            if emiss_mechanism in ('ic', ):
                w_ic = n_i_ic * self._dopl_boost_weights(self.dopls, self.gamma, sed_ic_slope)
                temp_eff_eff = avg(self.temp_eff, power=T_pow, weights=w_ic)
                u_eff = avg(self.u, power = 1.0, weights=w_ic)
                rescale_coef = (self.temp_eff / temp_eff_eff) ** T_pow * n_norm_ic# * (self.u / u_eff) 
                kwargs = dict(seed_photon_fields=[['star',
                                    temp_eff_eff * u.K,
                                    u_eff * u.erg / u.cm**3]],
                              nEed=self.nEed_ic)
                
            if emiss_mechanism == 'ic_ani':
                w_ic_a = (n_i_ic *
                          one_minus_cos_psi * 
                          self._dopl_boost_weights(self.dopls, self.gamma, sed_ic_slope))
                temp_eff_eff = avg(self.temp_eff, power=T_pow, weights=w_ic_a) 
                u_eff = avg(self.u, power=1.0, weights=w_ic_a)
                rescale_coef = (self.temp_eff / temp_eff_eff) ** T_pow * n_norm_ic #* (self.u / u_eff)
                one_minus_cos_psi_eff = avg(one_minus_cos_psi,
                                             power=1.0, 
                                             weights=w_ic_a,
                                            )
                scat_ang_eff = np.arccos(np.clip((1. - one_minus_cos_psi_eff), -0.999, 0.999))
                if np.abs(one_minus_cos_psi_eff) < 1e-3:
                    rescale_coef *= (one_minus_cos_psi) / (one_minus_cos_psi_eff + 1e-3)
                else:
                    rescale_coef *= one_minus_cos_psi / one_minus_cos_psi_eff
                
                
                kwargs = dict(seed_photon_fields=[['star',
                                    temp_eff_eff * u.K,
                                    u_eff * u.erg / u.cm**3,
                                    scat_ang_eff * u.rad
                                    ]],
                              nEed=self.nEed_ic)
        
        sed_eff = calculate_sed_1zone_naima(e_photon=e_ext,
                                    sed_function=emiss_function,
                                    dne_de=dne_de_tot,
                                    e_el=self.e_el,
                                    distance = self.distance,
                                    **kwargs)
    
        sed_rescaled = rescale_coef[..., None] * sed_eff
        

        sed_s_nonabs_boosted = doppler_transform_sed(
            sed_prime = sed_rescaled,
            delta = self.dopls, 
            weights = self._dopl_boost_weights(doppler_factor = self.dopls,
                                               gamma = self.gamma),
            e_big = e_ext, 
            e_out = e_ph)
        
        sed_s_here = sed_s_nonabs_boosted * self.abs_tot
        sed_here = np.sum(sed_s_here, axis=tuple(np.arange(sed_s_here.ndim - 1)))
        return sed_s_here, sed_here 
 
    def sed_full(self, e_ph, emiss_mechanism, decimals=None):
        """
        Calculates the non-boosted SED in every point of the emission zone,
        but only once for each unique set of local parameters.
    
        Parameters
        ----------
        e_ph : np.ndarray
            Photon energies [eV].
        emiss_mechanism : str {'syn', 'ic', 'ic_ani'}
            Emission mechanism.
        decimals : int or None
            If None, cells are considered identical only if all parameters match
            exactly. If an integer is given, parameters are rounded to that many
            decimals before deduplication.
    
        Returns
        -------
        ( sed_s nonabs nonboosted (ibs_shape, e_ext.size); 
        sed_s nonabs boosted (ibs_shape, e_ph.size);
        sed_s absorbed boosted (ibs_shape, e_ph.size); 
        sed (e_ph.size,)
        )
        """
        
        e_ext = self._extended_photon_energies(e_ph=e_ph)
        # Spatial shape is the shape of the scalar fields
        spatial_shape = np.shape(self.b)
        M = int(np.prod(spatial_shape))
    
        flat_dne = self.dne_de.reshape(M, self.dne_de.shape[-1])
    
        if emiss_mechanism == "syn":
            emiss_function = Synchrotron
    
            # Parameters that define the SED for a cell
            sig_fields = (self.b, self.dne_de)
    
            def build_kwargs(i):
                return dict(
                    B=self.b.reshape(M)[i] * u.G,
                    nEed=self.nEed_syn,
                )
    
        elif emiss_mechanism == "ic":
            emiss_function = InverseCompton
            sig_fields = (self.u, self.temp_eff, self.dne_de)
    
            def build_kwargs(i):
                return dict(
                    seed_photon_fields=[[
                        "star",
                        self.temp_eff.reshape(M)[i] * u.K,
                        self.u.reshape(M)[i] * u.erg / u.cm**3,
                    ]],
                    nEed=self.nEed_ic,
                )
    
        elif emiss_mechanism == "ic_ani":
            emiss_function = InverseCompton
            sig_fields = (self.u, self.temp_eff, self.scat_ang, self.dne_de)
    
            def build_kwargs(i):
                return dict(
                    seed_photon_fields=[[
                        "star",
                        self.temp_eff.reshape(M)[i] * u.K,
                        self.u.reshape(M)[i] * u.erg / u.cm**3,
                        self.scat_ang.reshape(M)[i] * u.rad,
                    ]],
                    nEed=self.nEed_ic,
                )
    
        else:
            raise ValueError(f"Unknown emiss_mechanism={emiss_mechanism!r}")
    
        # Find unique parameter combinations
        first_idx, inv = _cell_signature_matrix(spatial_shape, *sig_fields, decimals=decimals)
    
        # Compute each unique SED once
        sed_unique = np.empty((len(first_idx), e_ext.size), dtype=float)
    
        for k, i in enumerate(first_idx):
            # If there are no electrons in this cell, set SED to zero
            dne = flat_dne[i]
            _ok = np.isfinite(dne) & (dne > 0)
            if dne[_ok].size < 2:
                sed_unique[k] = 0.0
                continue
            
            sed_unique[k, :] = calculate_sed_1zone_naima(
                e_photon=e_ext,
                sed_function=emiss_function,
                dne_de=flat_dne[i],
                e_el=self.e_el,
                distance=self.distance,
                **build_kwargs(i),
            )
    
        # Scatter back to all cells
        sed_flat = sed_unique[inv]
        sed_s_nonabs_nonboosted = sed_flat.reshape(spatial_shape + (e_ext.size,))
        
        dopls_to_use = self.dopls
        absorb_to_use = self.abs_tot
        sed_s_nonabs_boosted = doppler_transform_sed(
            sed_prime = sed_s_nonabs_nonboosted,
            delta = dopls_to_use, 
            weights = self._dopl_boost_weights(doppler_factor = self.dopls,
                                               gamma = self.gamma),
            e_big = e_ext, 
            e_out = e_ph)
        
        sed_s_here = sed_s_nonabs_boosted * absorb_to_use
        sed_here = np.sum(sed_s_here, axis=tuple(np.arange(sed_s_here.ndim - 1)))
        return sed_s_nonabs_nonboosted, sed_s_nonabs_boosted, sed_s_here, sed_here 
        

    def calculate(self, e_ph = np.logspace(2, 14, 1000),
                             to_return=False,
                             ):
        """
        Calculates emission from the intrabinary shock (IBS) for given
        mechanisms. The SED is calculated for the whole emission zone and
        then summed up, doppler-boosted, and absorbed.
        The SED is calculated in erg/s/cm2, and e_ph is in eV.

        Parameters
        ----------
        e_ph : 1d np.array, optional
            Photon energies to calculate the SEDs on. 
            The default is np.logspace(2, 14, 1000).
        to_return : bool, optional
            Whether to return e_ph, sed (total, shape (e_ph.size, )),
              sed-s (in every IBS segmens, (spatial_shape, e_ph.size)). 
              The default is False.

        Raises
        ------
        ValueError
            If the radiation mechanism is not {'syn', 'ic'}.
            
        ValueError
            If the calculation method is not {'apex', 'simple', 'full'}.

        Returns
        -------
        e_ph : np.array
            Photon energies (eV).
        sed_tot : np.array of size of e_ph
            SED summed over the emisison zone (erg/s/cm2).
        sed_s_ : N+1-dim np.array of (..., e_ph.size) where N is the dimension
            of the emission zone.
            SED in every segment of the emission zone (erg/s/cm2).

        """
        
        self._set_absorption(e_ph=e_ph)
        # -------------------------------------------------------------------------
        # for each segment of IBS, we calulate a spectrum and put it into
        # the array sed_s_ (..., Ne_ext). The E_ph is the same for all cells and it is 
        # extended e_ph: ~ min(e_ph) / max(delta) < E_ph < max(e_ph) * max(delta)
        # -------------------------------------------------------------------------
        sed_tot = np.zeros(e_ph.size)
        if self.method == 'apex':
            sed_s_ = np.zeros(e_ph.size)
        else:
            sed_s_ = np.zeros(self.spatial_shape + (e_ph.size,))

        for mechanism in self.mechanisms:
            emiss_key = _key_from_mechanism(mechanism, self.ic_ani)
            if self.method == 'apex':
                sed_here = self.sed_apex(e_ph=e_ph,
                                                emiss_mechanism=emiss_key)
                sed_s_here = sed_here
                
            elif self.method == 'simple':
                (sed_s_here,
                 sed_here) = self.sed_simple(e_ph=e_ph,
                                                     emiss_mechanism=emiss_key,
                                                     ic_approx=self.ic_approx)
            elif self.method == 'full':
                (_,
                 _,
                 sed_s_here,
                 sed_here) = self.sed_full(e_ph=e_ph,
                                                 emiss_mechanism=emiss_key,
                                                 decimals=6)
            else:
                raise ValueError("""I don\'t know this method.
                                 Try `apex`, `simple`, or 'full'.""")

            sed_tot += sed_here
            sed_s_ += sed_s_here 
           
            if emiss_key == 'syn':
                self.sed_sy = sed_here
                self.sed_s_sy = sed_s_here
            if emiss_key in ('ic', 'ic_ani'):
                self.sed_ic = sed_here
                self.sed_s_ic = sed_s_here
                
        ### now SEDs are in erg / s / cm2 
        ### but e_ph is in eV
        self.sed = sed_tot
        self.sed_s = sed_s_
        self.e_ph = e_ph
        self.calculated = True
        if to_return:    
            return e_ph, sed_tot, sed_s_
    
    
    def flux(self, e1, e2, epow=1):
        """
        Flux in the band [e1, e2]: flux = \int_e1^e2 e^epow dN/de de

        Parameters
        ----------
        e1 : float
            Lower energy [eV].
        e2 : float
            Upper energy [eV].
        epow : float, optional
            Which moment of dN/de to integrate. epow=0 gives the number of
            photons in [e1, e2] [s^-1]; epow=1 gives flux [erg/s].
            The default is 1.

        Returns
        -------
        float
            Flux in the band [e1, e2]. More precisely, a moment of order epow
            of the photon distribution dN/de.

        """
        
        _mask = np.logical_and(self.e_ph >= e1/1.2, self.e_ph <= e2*1.2)
        _good = _mask & np.isfinite(self.sed)
        if np.all(self.sed[_good] == 0.):
            return 0.
        # Below, there's the interpolation. Without `fill_value`, the interpolation sed_here 
        # later in this funcion sometimes raises an error saying that e1, e2 are out of
        # interpolation bands. That should not happen, but apparently IS happening 
        # because of `_good` mask and random NaNs that are often in IC SED. Idk. 
        # Now we are filling everything to the left with the leftmost SED value
        # and the same with the right from the good interval: e_ph[_good].
        # It's gonna be bad only if there are a LOT of NaNs in a SED, which
        # should not be the case...

        ### we are shooting ourselves in a knee, potentially
        _E = loggrid(e1, e2, n_dec = 23) # eV
        _E_erg = (_E * u.eV).to("erg").value
        sed_here = interplg(_E, 
                            self.e_ph[_good], 
                            self.sed[_good],
                            fill_value=(np.log10(self.sed[_good][0]),
                                        np.log10(self.sed[_good][-1])),
                            bounds_error=False,) 
                                
        return trapz_loglog(sed_here / _E_erg**2 * _E_erg**epow, _E_erg)  # erg^epow /s/cm^2
 
    
    def fluxes(self, bands, epows=None):
        """
        Compute band fluxes for multiple (e1, e2) bands.
    
        Parameters
        ----------
        bands : iterable of (e1, e2)
            Each element is a 2-tuple or 2-list with lower/upper energy.
        epows : None | scalar | iterable of scalars
            If None, use epow=1 for all bands.
            If scalar, use that same epow for all bands.
            If iterable, must have the same length as bands (per-band epow).
    
        Returns
        -------
        np.ndarray
            One flux value per band, in the same order as input.
        """
        bands = list(bands)
        n = len(bands)
    
        epows_list = _to_iter(required_n=n, arr=epows, default_for_None=1.0, 
                              descr_for_errors='epows')
    
        fluxes_ = [
            SpectrumIBS.flux(self, e1, e2, epow=epow)
            for (e1, e2), epow in zip(bands, epows_list)
        ]
        return np.asarray(fluxes_)
    
    def index(self, e1, e2):
        """
        Photon index of a spectrum dN/de. Fits a dN/de in a given range 
        [e1, e2] with a powerlaw.

        Parameters
        ----------
        e1 : float
            Lower energy [eV].
        e2 : float
            Upper energy [eV].

        Returns
        -------
        float | np.nan
            If the fit is successful, the photon index is returned. If the 
            curve_fit raised an error, np.nan is returned.

        """
            
        _mask = np.logical_and(self.e_ph >= e1/1.2, self.e_ph <= e2*1.2)
        _good = _mask & np.isfinite(self.sed)
        if np.all(self.sed[_good] == 0.):
            return np.nan
        ind_ = index_simple(self.sed[_good] / self.e_ph[_good]**2,
                            self.e_ph[_good])
        return ind_
        
    def indexes(self, bands):
        """
        Compute photon indexes for multiple [e1, e2] bands.

        Parameters
        ----------
        bands : iterable of (e1, e2)
            Each element is a 2-tuple or 2-list with lower/upper energy.

        Returns
        -------
        np.ndarray
            One index value per band, in the same order as input.

        """
        indexes_ = []
        for band in bands:
            e1, e2 = band
            indexes_.append(SpectrumIBS.index(self, e1, e2))
        return np.array(indexes_)
        

    def peek(self, ax=None, 
            to_label=False,
        show_many = True,
        **kwargs):
        """
        Quick look at the SED and emissivity along the IBS.
        Draws on ax[0] the SED, and on ax[1] the emissivity along the IBS.

        Parameters
        ----------
        ax : ax object of pyplot, optional
            The axis to draw on. None or the axis with at least
             1 row and 2 colummns. If None, the ax obect is created.
               The default is None.
        to_label : bool, optional
            Whether to put legend on the ax[0]. The default is True.
        show_many : bool, optional
            Whether to show several SEDs from different parts of the IBS
            in addition to the total SED. The default is True.
        **kwargs : 
            kwargs for ax[0] and ax[1] (same for both).

        Raises
        ------
        ValueError
            If SED was not calculated before with calculate().

        """
    
        if ax is None:
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 2, figsize=(8, 4))    

        if self.sed is None:
            raise ValueError("You should call `calculate()` first to set SED")
        
        ax[0].plot(self.e_ph, self.sed, label=None, **kwargs)
        
        
        emiss_to_integr = np.where(np.isfinite(self.sed_s), self.sed_s, 0)
        s_plot = self._ibs.s_mid
        if s_plot.ndim==2:
            _where = (self._ibs.phis<np.pi)
            emiss_to_integr_m, emiss_to_integr_p = emiss_to_integr.copy(), emiss_to_integr.copy()
            emiss_to_integr_p[_where, :, :] = 0
            emiss_to_integr_m[~_where, :, :] = 0
            emiss_to_integr_p = np.sum(emiss_to_integr_p, axis=0)
            emiss_to_integr_m = np.sum(emiss_to_integr_m, axis=0)
            emiss_to_integr = np.concatenate((emiss_to_integr_p[::-1], 
                                              emiss_to_integr_m))
            s_plot = np.concatenate((-self._ibs.s_mid[0][::-1], self._ibs.s_mid[0]))
            
        emiss_s = trapz_loglog(emiss_to_integr, self.e_ph, axis=-1)
        ax[1].plot(s_plot, emiss_s/np.nanmax(emiss_s), **kwargs)
        
        if show_many:
            _n = self._ibs.n-1
            for i_s in (int(_n * 0.15),
                        int(_n * 0.7),
                        int(_n*1.3),
                        int(_n*1.85),
                    ):
                ilo, ihi = int(i_s-_n/10), int(i_s+_n/10)
                label_interval = f"{(s_plot[ilo] / self._ibs.s_max_cm) :.2f}-{(s_plot[ihi] / self._ibs.s_max_cm) :.2f}"
                label_s = fr"$s = ({label_interval})~ s_\mathrm{{max}}$"
                int_sed_here = np.sum(emiss_to_integr[ilo : ihi, :], axis=0)
                
   
                ax[0].plot(self.e_ph, int_sed_here, alpha=0.3,
                           label=label_s, **kwargs)

            
        if to_label:
            ax[0].legend()
        
        ax[0].set_xscale('log')
        ax[0].set_yscale('log')
        ax[0].set_xlabel(r'$E_\gamma$ [eV]')
        ax[0].set_ylabel(r'$E^2 dN/dE$ [erg cm$^{-2}$ s$^{-1}$]')
        ax[0].set_title(r'SED')
        isfinite_sed = np.isfinite(self.sed)
        ax[0].set_ylim(np.nanmax(self.sed[isfinite_sed]) * 1e-3,
                       np.nanmax(self.sed[isfinite_sed]) * 2)
        ax[1].set_ylim(1e-3, 1.4)
        

        ax[1].set_xlabel(r'$s$')
        # ax[1].set_ylabel(r'Emissivity')
        ax[1].set_yscale('linear')
        ax[1].set_title(r'Emissivity along IBS')
        
        
