# ibsen/lc.py
import numpy as np
from numpy import pi
from scipy.interpolate import interp1d
import warnings

from joblib import Parallel, delayed, cpu_count
import os

import matplotlib.pyplot as plt

from ibsen.get_obs_data import get_parameters, known_names
from ibsen.utils import unpack_params, loggrid, fill_nans, trapz_loglog
from ibsen import (Orbit, Winds, IBS, IBS3D, SpectrumIBS,
                   ElectronsOnIBS, OpticalStar, Pulsar)

import astropy.units as u

DAY = 86400.
sed_unit = u.erg / u.s / u.cm**2


ALLOWED_FOR_MULTIPLICATION = [
    # IBS
    'gamma_max', 's_max', 's_max_g', 'coef_quench', 'shield_star',
    # ElectronsOnIBS
    'ecut', 'ebr', 'p_e', 'norm_e', 'beta_e', 'delta_p_e',
    'epow_norm_e', 'n_e_cut', 'eta_a', 'eta_syn', 'eta_ic',
    'where_cut_theta',
    # SpectrumIBS
    'delta_power', 'nh_tbabs', 'distance',
]

def _t_to_nu(orbit, times):
    """
    Recalculates inputs for p(or h)_enh_times to p(or h)_enh_true_an, keeping
    keywords 't1' and 't2'.
    
    orbit : Orbit
        class `Orbit`. Only the method `Orbit.true_an(t)` is used.
    times : list
        List of the type [float, 't1', 't2', [float, float], ['t_i', 't_j'],...]
    """
    if isinstance(times, list):
        return [_t_to_nu(orbit, item) for item in times]

    if times in ('t1', 't2'):
        return times

    return orbit.true_an(times)

### !!! correct the docstring!
docstr_lc = f""" 
Broadband light curve builder for an intrabinary shock (IBS) system.

For a grid of times, this class assembles the full pipeline —
:class:`Orbit` --> :class:`Winds` --> :class:`IBS`/'IBS3D' --> :class:`ElectronsOnIBS`
--> :class:`SpectrumIBS`,  and tabulates band fluxes, photon indices,
SEDs, and auxiliary physical quantities (separations, apex fields, etc.).
Energies are in eV, distances in cm, times in seconds, and SEDs in
erg s-1 cm-2.

Parameters
----------
times : array_like, shape (Nt,)
    Time grid (relative to periastron, seconds) at which to compute the LC.
bands : iterable of (float, float), optional
    Energy bands [e1, e2] (eV) for band-integrated fluxes. Default ``([3e2, 1e4],)``.
bands_ind : iterable of (float, float), optional
    Energy bands (eV) for photon-index fits. Default ``([3e3, 1e4],)``. Note that
    the absorbed photon spectrum is fitted.
epows : None | scalar | iterable, optional
    Moment order(s) for band flux integrals (see `SpectrumIBS.fluxes`)
    (the result will be in [erg^epow_i / s / cm2]).
    If None, epow=1 is used for all bands. 
    If scalar, the same epow is used for all; if iterable, must match ``len(bands)``.
time_multipliers : iterable of dict, optional
    Time-dependent multiplicative modifiers. Each item must contain
    ``{{'parameter': name, 'func': callable}}``; the callable is evaluated as
    ``func(t_i)`` during initialization and the effective value is
    ``parameter * func(t_i)``. Multiple entries for the same parameter are
    composed multiplicatively. Allowed parameters are: ``gamma_max``,
    ``s_max``, ``s_max_g``, ``coef_quench``, ``shield_star``, ``ecut``,
    ``ebr``, ``p_e``, ``norm_e``, ``beta_e``, ``delta_p_e``,
    ``epow_norm_e``, ``n_e_cut``, ``eta_a``, ``eta_syn``, ``eta_ic``,
    ``where_cut_theta``, ``delta_power``, ``nh_tbabs``, and ``distance``.
    Unknown parameters are ignored with a warning.
to_parall : bool, optional
    If True, compute times in parallel with joblib. Default False.
n_cores : int, or 'all', or None, optional
    Number of CPU cores to use in paralleling. If 'all' or None (default),
    all cores are used. 
full_spec : bool, optional
    If True, compute SEDs on a global grid (``logspace(2,14,1000)``);
    otherwise build per-band grids expanded by ±20% and concatenate.
    Default False.

# Orbit / system parameters (forwarded via ``unpack_params``)
    sys_name : {known_names}, or None, optional
        If provided, load default systep parameters via
        ``ibsen.get_obs_data.get_parameters(sys_name)``; explicit arguments
        below override those defaults. 
        If None, all parameters must be contained in `sys_params` dictionary or
        given explicitly.
    sys_params : dict or None, optional
          If provided, a dictionary of orbital parameters to use instead of
          default values from ``get_parameters``. Keys are: 
            `T`, `e`, `M_s`, `M_p`, `nu_los`, `incl_los`, 'R_s', 'T_s', 'D'.
          Explicit arguments below override those in
          this dictionary. If None, all parameters must be given explicitly.  
    T, e, M_s, M_p, nu_los, incl_los : float, optional
        Orbital period (s), eccentricity, optical-star and pulsar masses (g),
        LoS positional angle (rad), and LoS inclination (rad). The orbit uses
        ``M_s + M_p`` in Kepler's law. ``M_s`` is also passed to
        :class:`OpticalStar`/:class:`Winds` for the decretion-disc model; as in
        those classes, it may formally differ from ``Orbit.M_s`` when models
        are assembled manually, although this wrapper passes one shared value.


# Star / Pulsar / Winds (external media & fields)
    R_s, T_s, M_s : float, optional
        Optical star radius (cm), temperature (K), and mass (g).
    f_p : float, optional
        Pulsar-wind pressure normalization. Default 0.1.
    alpha_disk_deg, incl_disk_deg : float, optional
        Disk orientation angles in degrees (see :class:`Winds`). Defaults 0 and 30.
    f_d : float, optional
        Disk pressure normalization. Default 10.
    p_enh : list of floats and lists of length 2, optional
        A list of multipliers for the disk pressure. Default [1,].
    h_enh : list of floats and lists of length 2, optional
        A list of multipliers for the disk height. Default [1,].
    p_enh_times : list of floats, or lists of length 2, or {'t1', 't2'}, optional
        A list of times for pressure enhancement. Default [0,].
    h_enh_times : list of floats, or lists of length 2, or {'t1', 't2'}, optional
        A list of times for pressure enhancement. Default [0,].
    np_disk : float, optional
        Disk radial power-law index. Default 3.
    delta : float, optional
        Disk opening half-angle at the stellar surface. Default 0.01.
    height_exp : float, optional
        Exponent in the disk opening law. Default 0.5.
    rad_prof : {'pl','bkpl'}, optional
        Disk radial profile (power law or broken power law). Default 'pl'.
    r_trunk : float or None, optional
        Disk truncation radius (cm) for broken-profile models.
    hyst, k_time, alpha_interaction : bool or float, optional
        For the stand-off point calculation with hysteresis, see docs for 
        `Winds`.
    incl_puls_vel : bool, optional
        Whether to calculate the the winds direction for the IBS orientation
        in the pulsar frame (incl_puls_vel==True) or not. Default False
    puls_b_model, puls_b_ref, puls_r_ref, puls_L_spindown, puls_sigma_magn :
        Pulsar magnetic-field model and parameters (see :class:`Pulsar`).
    s_b_model, s_b_ref, s_r_ref :
        Stellar magnetic-field model and parameters.
    

# IBS geometry
    ibs_ndim : int, 2 or 3
        The dimensoin of the IBS to use. Default 2.
    s_max : float, optional
        Dimensionless arclength cutoff passed to :class:`IBS_norm`. Default 1.0.
    gamma_max : float, optional
        Max bulk Lorentz factor at ``s_max_g``. Default 3.0.
    s_max_g : float, optional
        Arclength at which ``gamma==gamma_max`` (dimensionless). Default 4.0.
    n_ibs : int, optional
        Sampling points (per horn/arch) for IBS construction. Default 31.
    n_phi : int, optional
        Sampling points over azimuth for 3D IBS construction. Default 33.
    orientation : array_like or None, optional
        Optional 3D shock-orientation vector forwarded to :class:`IBS3D` and
        to the corresponding apex-distance and field diagnostics.
    coef_quench, shield_star : float, optional
        IBS emission-quenching and stellar-shielding controls forwarded to the
        physical IBS classes. Defaults 0.

    
# Electrons on IBS
    cooling : {'no','stat_apex','stat_ibs','stat_mimic',
               'leak_apex','leak_ibs','leak_mimic','adv'}, optional
        Cooling/evolution mode for :class:`ElectronsOnIBS`. Default 'stat_mimic'.
    to_inject_e : {'pl','ecpl','secpl', 'bkpl'}, optional
        Injection law in energy. Default 'ecpl'.
    to_inject_theta : {'2d','3d'}, optional
        Spatial weighting along IBS. Default '3d'.
    ecut : float, optional
        Cutoff energy for ECPL/SECPL (eV). Default 1e12.
    ebr : float, optional
        Break energy for BKPL (eV). Default 1e12.    
    n_e_cut : float, optional
        The treal cutoff energy is calculated as ecut * (1 [G] / b)**n_e_cut.
        Default 0.
    p_e : float, optional
        Injection spectral index. Default 2.0.
    delta_p_e : float, optional
        Difference in spectral indexes for the 'bkpl'. Default 0.5    
    beta_e : float, optional
        Super-exponential cutoff index for ``to_inject_e='secpl'``. Default 1.
    norm_e : float, optional
        Injection normalization (s-1). Default 1e37.
    epow_norm_e : float, optional
        What moment of injection distribution to normalize:
            \int f_inj E^epow_norm_e dE
    eta_a, eta_syn, eta_ic : float, optional
        Multipliers for adiabatic, synchrotron, and IC terms. Defaults 1, 1, 1.
    emin, emax : float, optional
        Injection energy band (eV). Defaults 1e9, 5.1e14.
    emin_grid, emax_grid : float, optional
        Solver grid bounds (eV). Defaults 1e8, 5.1e14.
    to_cut_e : bool, optional
        Zero injection outside [emin, emax]. Default True.
    to_cut_theta : bool, optional
        Cut injection to |theta| < ``where_cut_theta``. Default False.
    where_cut_theta : float, optional
        Angular cut (rad) if ``to_cut_theta`` is True. Default pi/2.
    el_boost_type : str, optional
        For recalculating the spectrum into co-moving frames. Whether to use
        the ``train of blobs'' (el_boost_type='blob') approximation, 
        with N'(E', mu') = D^-1 N(E), or a 'continuous flow' approximation with
        N'(E', mu') = Gamma D^-2 N(E) (el_boost_type='continuous').
        Independent from 'boost_type'.
        Default 'continuous'.
    el_transform : str, optional
        How to Lorentz-transform the spectra into co-moving frames. Can be:
            - 'iso': sets dN'/de' == dN/de (lab); e' == e.
            - 'avg': transforms the spectrum properly; then averages 
                dN'/de' (e', mu') over mu'.
            - 'forward': transforms the spectrum properly; then uses the value
                of dN'/de' (e', mu'(mu_LoS)).
        Default 'avg'.

# Spectrum / radiation
    distance : float or None, optional
        Source distance (cm); if None and a named system is used, taken from
        system defaults.
    delta_power : float, optional
        Doppler weight exponent (segment integration). Default 4.
    lorentz_boost : bool, optional
        Apply comoving-frame treatment/boosting. Default True.
    ani_lorentz_boost : bool, optional
        Whether to use the anisotropic approximations for the Lorentz transformations
        of u_g and Teff. Default True.
    boost_type : str, optional
        For recalculating the SED into co-moving frames. Whether to use
        the ``train of blobs'' (boost_type='blob') approximation, 
        with SED = D^4 SED', or a 'continuous flow' approximation with
        SED = D^3/Gamma SED' (boost_type='continuous'). 
        Independent from 'el_boost_type'.
        Default 'continuous'.
    method : {'full', 'simple', 'apex'}, optional
        Per-segment Naima calculation, approximate rescaling calculation, or
        an apex-only calculation. Default 'full'.
    abs_photoel : bool, optional
        Apply photoelectric absorption. Default True.
    abs_gg : bool, optional
        Apply gamma_gamma absorption along LoS (system-dependent). Default False.
    abs_gg_filename: str or None, optional
        Name of the file with tabulated gamma-gamma absorption. If None,
        (default), IBSEn tries to find a tabulated
        gg-abs file if `sys_name` is a known system.
    nh_tbabs : float, optional
        Column density for photoelectric absorption (10^22 cm-2 units used by helper).
        Default 0.8.
    ic_ani : bool, optional
        Use anisotropic IC (requires IBS angles). Default False.
    mechanisms : list of {'syn','ic'}, optional
        Emission mechanisms to include. Default ``['syn','ic']``.
    mode : str, optional
        Compatibility option stored by :class:`SpectrumIBS`; the current SED
        calculation does not use it. Default ``'int'``.
    ne_mult : float, optional
        Internal photon-grid density multiplier passed to :class:`SpectrumIBS`.
        Default 0.7.
    nEed_syn, nEed_ic : int or None, optional
        Naima integration-grid controls for synchrotron and IC calculations.

    Attributes
    ----------
    t, bands, bands_ind, epows : ndarray or iterable
        Stored time grid and requested flux/index band definitions.
    to_parall, n_cores, full_spec : bool, int or str, bool
        Execution and photon-grid controls.
    sys_name, sys_params, allow_missing
        System-parameter source and missing-parameter policy passed to
        :func:`unpack_params`.
    T, e, M_s, M_p, M, nu_los, incl_los : float
        Resolved system parameters; ``M = M_s + M_p`` is the Keplerian total mass.
    R_s, T_s, distance : float
        Stellar radius [cm], stellar temperature [K], and source distance [cm].
    star, pulsar : OpticalStar, Pulsar
        Components constructed by :meth:`set_orbit` and shared by the winds model.
    orbit : Orbit
        Initialized orbit object built from the provided/system parameters.
    winds : Winds
        Wind/disk/field model bound to the orbit.
    ibs_ndim, n_ibs, n_phi, s_max, gamma_max, s_max_g, orientation :
        Stored IBS geometry controls. ``orientation`` is forwarded to the 3D IBS
        and its apex diagnostics.
    coef_quench, shield_star : float
        Stored IBS radiation-quenching and stellar-shielding controls.
    f_p, alpha_disk_deg, incl_disk_deg, f_d, p_enh, p_enh_times, h_enh,
    h_enh_times, np_disk, delta, height_exp, rad_prof, r_trunk, np_disk_in,
    vert_prof, hyst, k_time, alpha_interaction, incl_puls_vel :
        Stored stellar-wind/decretion-disc and interaction controls.
    puls_b_model, puls_b_ref, puls_r_ref, puls_L_spindown, puls_sigma_magn,
    s_b_model, s_b_ref, s_r_ref :
        Stored pulsar and optical-star magnetic-field controls.
    cooling, to_inject_e, to_inject_theta, ecut, ebr, p_e, norm_e :
        Stored electron-transport and injection controls; the remaining electron
        constructor options are stored under their input names as well.
    method, mechanisms, lorentz_boost, ani_lorentz_boost, ic_ani :
        Stored :class:`SpectrumIBS` radiation controls. ``abs_photoel``,
        ``abs_gg``, ``nh_tbabs``, ``nEed_syn``, ``nEed_ic``, ``ne_mult``, and
        ``mode`` are likewise forwarded to each spectrum object.
    true_an : ndarray, shape (Nt,)
        True anomalies corresponding to ``t`` after :meth:`set_orbit`.
    r_sps : ndarray, shape (Nt,)
        Star–pulsar separation r_sp(t) [cm].
    r_pes : ndarray, shape (Nt,)
        Pulsar→apex distance r_pe(t) [cm].
    r_ses : ndarray, shape (Nt,)
        Star→apex distance r_se(t) [cm].
    B_p_apexs, B_s_apexs : ndarray, shape (Nt,)
        Pulsar/stellar magnetic fields at the apex [G].
    ibs_classes : list of IBS
        IBS objects at each time.
    els_classes : list of ElectronsOnIBS
        Electron-population objects at each time.
    spec_classes : list of SpectrumIBS
        Spectrum calculators at each time.
    dNe_des : ndarray
        Midpoint electron distributions ``dN/dE`` in each IBS segment, with shape
        ``(Nt, 2*Ns-1, Ne)`` (2D) or ``(Nt, Nphi, Ns-1, Ne)`` (3D) [eV-1].
    e_es : ndarray
        Energy grids corresponding to ``dNe_des`` (eV).
    seds : ndarray, shape (Nt, Nph)
        Total SEDs per time (erg s-1 cm-2).
    seds_s : ndarray
        Per-segment SEDs with shape ``(2*Ns - 1, Nph)`` or ``(Nphi, Ns - 1, Nph)``
        [erg s-1 cm-2].
    e_phots : list of ndarray, length Nt
        Photon-energy grids used for the SEDs (eV).
    emiss_s : list of ndarray, length Nt
        Per-segment energy-integrated SEDs. Their shape is ``(2*Ns-1,)`` (2D) or
        ``(Nphi, Ns-1)`` (3D); they are not yet divided by a segment length.
    fluxes : ndarray, shape (Nt, Nb)
        Band fluxes in ``bands`` (erg s-1 cm-2).
    indexes : ndarray, shape (Nt, Ni)
        Photon indices fitted in ``bands_ind``.
    f_ds_eff, deltas_eff : ndarray, shape (Nt,)
        Effective disc pressure and opening parameters sampled at ``true_an``.
    ss : ndarray
        IBS midpoint arclength grids at each epoch: ``(Nt, 2*Ns-1)`` in 2D or
        ``(Nt, Nphi, Ns-1)`` in 3D.
    dne_des, dne_des_tot, seds_e_tot : ndarray
        Midpoint electron spectra, their spatial sum, and ``E^2 dN/dE`` at each
        requested epoch.
    calculated : bool
        True after :meth:`calculate` populates the result attributes.
    
    Methods
    -------
    set_orbit()
        Build and assign the :class:`Orbit` object from inputs/defaults, as well as
        class:`OpticalStar`, class:`Pulsar`, and class:`Winds`.
    calculate_at_time(t)
        Compute IBS, electrons, spectrum, and derived quantities at one time;
        returns a tuple of all per-epoch results.
    calculate()
        Loop over all times (optionally in parallel), fill attributes listed above.
    sed(t), sed_s(t), s(t), sed_e_tot(t), flux(t, which), index(t, which), emiss(t),
        r_se(t), r_sp(t), r_pe(t), b_p_apex(t), b_s_apex(t)
        Interpolate stored SED, electron, geometric, field, or band results in
        time. The ``r_*`` quantities are scalar physical distances, independent of
        the barycentric coordinate origin.
    peek(ax=None, **kwargs)
        Quick-look plot with three panels: band fluxes, photon indices, and SEDs
        at three representative times.
    peek_animation(ibs_color='doppler', filename='animation.mp4', fps=None,
                   duration=None)
        Save an animation of the barycentric binary/IBS geometry and selected
        electron and photon SEDs.


"""

class LightCurve: # !!!
    __doc__ = docstr_lc
    def __init__(self,
                 times, 
                 bands = ( [3e2, 1e4], ), bands_ind = ( [3e3, 1e4], ),
                 epows=None,
                 time_multipliers=None,
                    to_parall=False, # lc itself
                    n_cores=None,
                 full_spec = False,
                 sys_name=None, sys_params=None,
                 T=None, e=None, M_s=None, M_p=None, nu_los=None,
                 incl_los=None,
                 R_s=None, T_s=None, distance = None,
                 allow_missing=False,
                 
                 f_p = 0.1,
                 alpha_disk_deg=0, incl_disk_deg=30.,   
                 f_d=10., np_disk = 3., delta=0.01, 
                 p_enh = [1, ], p_enh_times = [0, ], 
                 h_enh = [1, ], h_enh_times = [0, ],
                 height_exp = 0.5,
                 rad_prof = 'pl', r_trunk = None, np_disk_in=None,
                 vert_prof='gauss', incl_puls_vel=False,
                 
                 hyst=False,  k_time=1.0, alpha_interaction=0.0,
                 
                ibs_ndim=2, s_max=1., gamma_max=3., s_max_g=4., n_ibs=31, n_phi=33,   # ibs
                orientation=None, coef_quench=0.0, shield_star = 0.0,
                              
                cooling='stat_mimic', to_inject_e = 'ecpl',   # el_ev
                to_inject_theta = '3d', ecut = 1.e12, p_e = 2., norm_e = 1.e37,
                beta_e = 1.0, ebr=1.e12, epow_norm_e=0., delta_p_e=0.5,
                n_e_cut = 0.0,
                eta_a = 1.,
                eta_syn = 1., eta_ic = 1.,
                emin = 1e9, emax = 5.1e14, to_cut_e = True, 
                emin_grid=1e8, emax_grid=5.1e14,
                to_cut_theta =  False, 
                where_cut_theta = 0.5*pi,
                use_mimic_eta=False,
                el_boost_type = 'c',
                el_transform = 'avg',

                puls_b_model = 'linear', puls_b_ref = 1, puls_r_ref = 1e13,
                puls_L_spindown = None, puls_sigma_magn = None,
                s_b_model = 'linear', s_b_ref = 0, s_r_ref = 1e12,
                             
                             
                delta_power=4, lorentz_boost=True, method='full',          # spec
                ani_lorentz_boost=True, boost_type='c',
                abs_photoel=True, abs_gg=False, abs_gg_filename=None, nh_tbabs=0.8,
                ic_ani=False, mechanisms=['syn', 'ic'],
                mode='int',
                ne_mult=0.7,
                 nEed_syn = None,
                 nEed_ic = None,
                 
                 ):
        ############## ---------- LC own arguments ---------- #################
        self.t = times # array of t to calc LC on
        self.bands = bands # tuple of bands ([e1, e2], [e3, e4]) to calc flux in
        self.epows = epows # moment order for flux calc 
        self.bands_ind = bands_ind # tuple of bands to estimate phot index in
        self.to_parall = to_parall # whether to parall with Parallel
        self.n_cores = n_cores
        self.full_spec = full_spec # if to calculate spec just in bands=bands 
                                   # or across all energies
        ################ ---- arguments from orbit ---- #######################
        self.calculated = False
        self.sys_name = sys_name
        self.sys_params=sys_params
        self.allow_missing = allow_missing
        (T_, e_, M_s_, M_p_, nu_los_, incl_los_, T_s_, R_s_,
         distance_) = unpack_params(('T', 'e', 'M_s', 'M_p', 'nu_los',
            'incl_los', 'T_s', 'R_s', 'D'),
            orb_type=sys_name, 
            sys_params=sys_params,
            known_types=known_names,
            get_defaults_func=get_parameters,
            T=T, e=e, M_s=M_s, M_p=M_p, nu_los=nu_los,
            incl_los=incl_los, T_s=T_s, R_s=R_s, D=distance,
            allow_missing=allow_missing)
        self.T = T_
        self.e = e_  
        self.M_s = M_s_
        self.M_p = M_p_
        self.M = self.M_s + self.M_p
        self.nu_los = nu_los_
        self.incl_los = incl_los_
        self.R_s = R_s_
        self.T_s = T_s_
        self.distance = distance_
        ################ ---- arguments from winds ---- #######################
        self.f_p = f_p
        self.alpha_disk_deg = alpha_disk_deg
        self.incl_disk_deg = incl_disk_deg
        self.f_d = f_d
        self.p_enh = p_enh
        self.p_enh_times = p_enh_times
        self.h_enh = h_enh
        self.h_enh_times = h_enh_times
        self.np_disk = np_disk
        self.delta = delta
        self.height_exp = height_exp
        self.rad_prof = rad_prof
        self.vert_prof = vert_prof
        self.r_trunk = r_trunk
        self.np_disk_in = np_disk_in
        self.hyst = hyst
        self.k_time = k_time
        self.alpha_interaction = alpha_interaction
        self.incl_puls_vel = incl_puls_vel
        ####### ---------  about magn fields --------- ########
        self.puls_b_model = puls_b_model
        self.puls_b_ref = puls_b_ref
        self.puls_r_ref = puls_r_ref
        self.puls_L_spindown = puls_L_spindown
        self.puls_sigma_magn = puls_sigma_magn
        self.s_b_model = s_b_model
        self.s_b_ref = s_b_ref
        self.s_r_ref = s_r_ref
        ################ ----- arguments from ibs ----- #######################
        self.s_max = s_max
        self.gamma_max = gamma_max
        self.s_max_g = s_max_g
        self.n_ibs = n_ibs
        self.n_phi = n_phi
        self.ibs_ndim = ibs_ndim
        self.orientation = orientation
        self.coef_quench = coef_quench
        self.shield_star = shield_star
        ################ ---- arguments from el_ev ---- #######################
        self.cooling = cooling
        self.to_inject_e = to_inject_e
        self.to_inject_theta = to_inject_theta
        self.ecut = ecut
        self.ebr = ebr
        self.delta_p_e = delta_p_e
        self.epow_norm_e = epow_norm_e
        self.n_e_cut = n_e_cut
        self.p_e = p_e
        self.beta_e = beta_e
        self.norm_e = norm_e
        self.eta_a = eta_a
        self.eta_syn = eta_syn
        self.eta_ic = eta_ic
        self.emin = emin
        self.emax = emax
        self.emin_grid = emin_grid
        self.emax_grid = emax_grid
        self.el_boost_type = el_boost_type
        self.el_transform = el_transform
        
        self.to_cut_e = to_cut_e
        self.to_cut_theta = to_cut_theta
        self.where_cut_theta = where_cut_theta
        self.use_mimic_eta = use_mimic_eta
        ################ ---- arguments from spec ----- #######################
        self.delta_power = delta_power
        self.lorentz_boost = lorentz_boost
        self.ani_lorentz_boost = ani_lorentz_boost
        self.boost_type = boost_type
        self.method = method
        self.abs_photoel = abs_photoel
        self.abs_gg = abs_gg
        self.abs_gg_filename = abs_gg_filename
        
        self.nh_tbabs = nh_tbabs
        self.ic_ani = ic_ani
        self.mechanisms = mechanisms
        self.mode = mode
        self.ne_mult = ne_mult
        self.nEed_syn = nEed_syn
        self.nEed_ic = nEed_ic

        # Store only the calculated values, not the callables. This keeps user
        # functions out of the LightCurve object serialized by joblib workers.
        self._precalculate_effective_values(time_multipliers)
        
        ####################################################################
        self.orbit = None
        self.set_orbit()

    def _precalculate_effective_values(self, time_multipliers):
        """Evaluate and store all configured time multipliers on ``self.t``."""
        self._effective_values = {}
        if time_multipliers is None:
            return

        try:
            rules = list(time_multipliers)
        except TypeError:
            warnings.warn(
                "Ignoring time_multipliers because it is not iterable.",
                UserWarning,
                stacklevel=2,
            )
            return

        for i_rule, rule in enumerate(rules):
            if not isinstance(rule, dict):
                warnings.warn(
                    f"Ignoring time_multipliers[{i_rule}]: expected a dict.",
                    UserWarning,
                    stacklevel=2,
                )
                continue

            parameter = rule.get('parameter')
            if parameter not in ALLOWED_FOR_MULTIPLICATION:
                warnings.warn(
                    f"Ignoring time multiplier for {parameter!r}: parameter is "
                    "not in ALLOWED_FOR_MULTIPLICATION.",
                    UserWarning,
                    stacklevel=2,
                )
                continue

            func = rule.get('func')
            if not callable(func):
                warnings.warn(
                    f"Ignoring time multiplier for {parameter!r}: 'func' is "
                    "not callable.",
                    UserWarning,
                    stacklevel=2,
                )
                continue

            factors = []
            for i_t, t_i in enumerate(self.t):
                factor = np.asarray(func(t_i))
                if factor.ndim != 0:
                    raise ValueError(
                        f"time multiplier for {parameter!r} returned a "
                        f"non-scalar value at time index {i_t}"
                    )
                factor = factor.item()
                try:
                    finite = np.isfinite(factor)
                except TypeError as exc:
                    raise TypeError(
                        f"time multiplier for {parameter!r} returned a "
                        f"non-numeric value at time index {i_t}"
                    ) from exc
                if not finite:
                    raise ValueError(
                        f"time multiplier for {parameter!r} returned a "
                        f"non-finite value at time index {i_t}"
                    )
                factors.append(factor)

            if parameter in self._effective_values:
                base_values = self._effective_values[parameter]
            else:
                base_value = getattr(self, parameter)
                if base_value is None:
                    raise TypeError(
                        f"cannot apply a time multiplier to {parameter!r} "
                        "because its base value is None"
                    )
                base_values = np.full(len(self.t), base_value)
            try:
                effective_values = base_values * np.asarray(factors)
                finite_effective = np.isfinite(effective_values)
            except (TypeError, ValueError) as exc:
                raise TypeError(
                    f"cannot multiply parameter {parameter!r} by its "
                    "time-dependent factors"
                ) from exc
            if not np.all(finite_effective):
                raise ValueError(
                    f"effective values for {parameter!r} are not finite"
                )
            self._effective_values[parameter] = effective_values

    def _effective(self, attribute, i_t=None):
        """Return a base parameter or its precomputed value at time index ``i_t``."""
        if attribute not in self._effective_values:
            return getattr(self, attribute)
        if i_t is None:
            raise ValueError(
                f"time index is required for time-dependent parameter {attribute!r}"
            )
        return self._effective_values[attribute][i_t]

    ############################################################
    def set_orbit(self):
        """Set the orbit object based on the system parameters.
        """
        if self.orbit is None:

            orb = Orbit(sys_name = self.sys_name,
                        sys_params=self.sys_params,
                        T=self.T,
                        e=self.e,
                        M_s=self.M_s,
                        M_p=self.M_p,
                        nu_los=self.nu_los,
                        incl_los=self.incl_los,
                        allow_missing=self.allow_missing,
                        n=1001)
            
            self.orbit = orb
        self.true_an = orb.true_an(t = self.t)
            
        star = OpticalStar(sys_name = self.sys_name,
                        alpha_disk_deg=self.alpha_disk_deg, 
                        incl_disk_deg=self.incl_disk_deg,
                        f_d=self.f_d,
                        p_enh = self.p_enh,
                        p_enh_true_an = _t_to_nu(orbit=orb, times=self.p_enh_times), 
                        h_enh = self.h_enh,
                        h_enh_true_an = _t_to_nu(orbit=orb, times=self.h_enh_times), 
                        delta=self.delta,
                        np_disk=self.np_disk,
                        rad_prof=self.rad_prof,
                        height_exp=self.height_exp,
                        r_trunk=self.r_trunk,
                        np_disk_in=self.np_disk_in,
                        vert_prof=self.vert_prof,
                        R_s = self.R_s,
                        T_s=self.T_s, 
                        M_s=self.M_s,
                        
                        b_model= self.s_b_model,
                        b_ref = self.s_b_ref,
                        r_b_ref = self.s_r_ref,
                        )
        self.star = star
        
        pulsar = Pulsar(f_p=self.f_p,
                        r_p_ref=star.R_s,
                        b_model=self.puls_b_model,
                        b_ref=self.puls_b_ref,
                        r_b_ref=self.puls_r_ref,
                        L_spindown=self.puls_L_spindown,
                        sigma_magn=self.puls_sigma_magn,
                        )
        
        self.pulsar = pulsar
        
        winds = Winds(orbit = orb, 
                      star=star, 
                      pulsar=pulsar,
                      hyst=self.hyst, 
                      # t_precalculate=wrap_grid(x=self.t, frac=0.03, num_points=self.t.size+2),
                      k_time=self.k_time, 
                      alpha_interaction=self.alpha_interaction,
                      incl_puls_vel=self.incl_puls_vel)
        self.winds = winds
        

    def calculate_at_time(self, t_, i_t=None):
        """
        Auxillary function to calculate a lot of stuff at one moment of time.
        Initializes IBS, then ElectronsOnIBS, then SpectrumIBS, and calculates
        a bunch of stuff.

        Parameters
        ----------
        t : float
            Time to calculate verything at [s].
        i_t : int or None, optional
            Index of ``t`` in the configured time grid. Used internally to
            retrieve precomputed time-dependent parameters. If omitted while
            multipliers are active, the index is inferred from ``t``.

        Returns
        -------
        tuple of (
                  r_sp (float): distance from the pulsar to the star [cm], \\
                  r_pe (float): distance from the pulsar to the apex of IBS [cm], \\
                  r_se (float): distance from the star to the apex of IBS [cm], \\
                  Bp_apex (float): magnetic field at the apex of IBS due to pulsar [G], \\
                  B_s_apex (float): magnetic field at the apex of IBS due to star [G], \\
                  ibs (IBS object): the IBS object at time t, \\
                  els (ElectronsOnIBS object): the ElectronsOnIBS object at time t, \\
                  dNe_de_IBS (np.array): electron distribution on IBS [1/cm/eV], \\
                  e_vals (1d np.array): electron energies grid [eV], \\
                  spec (SpectrumIBS object): the SpectrumIBS object at time t, \\
                  E_ph (1d np.array): photon energies grid [eV], \\
                  sed_tot (1d np.array): total SED on IBS [erg/s/cm2], \\ 
                  sed_s (np.array): SED in every segment of IBS [erg/s/cm2], \\
                  fluxes (1d np.array): fluxes in self.bands [erg/s/cm2], \\
                  indexes (1d np.array): photon indexes in self.bands_ind, \\
                  emissiv (1d np.array): emissivity along the IBS [erg/s/cm]. \\
                  )

        """
        
        if i_t is None and self._effective_values:
            matching_indexes = np.flatnonzero(np.asarray(self.t) == t_)
            if matching_indexes.size == 0:
                raise ValueError(
                    "calculate_at_time requires a time from the configured "
                    "time grid when time_multipliers are used"
                )
            i_t = int(matching_indexes[0])

        if self.ibs_ndim == 2:
            ibs_now = IBS(winds=self.winds, 
                    gamma_max=self._effective('gamma_max', i_t),
                    s_max=self._effective('s_max', i_t),
                    s_max_g=self._effective('s_max_g', i_t),
                    n=self.n_ibs, 
                    t_to_calculate_beta_eff=t_,
                    abs_gg_filename=self.abs_gg_filename,
                    coef_quench=self._effective('coef_quench', i_t),
                )
        if self.ibs_ndim == 3:
            ibs_now = IBS3D(winds=self.winds, 
                    gamma_max=self._effective('gamma_max', i_t),
                    s_max=self._effective('s_max', i_t),
                    s_max_g=self._effective('s_max_g', i_t),
                    n=self.n_ibs, 
                    n_phi = self.n_phi,
                    t_to_calculate_beta_eff=t_,
                    abs_gg_filename=self.abs_gg_filename,
                    orientation=self.orientation,
                    coef_quench=self._effective('coef_quench', i_t),
                    shield_star=self._effective('shield_star', i_t)
                )
            
        r_sp_now = self.orbit.r(t=t_)
        if self.ibs_ndim == 3:
            r_pe_now, r_se_now = self.winds.dist_pe(
                t=t_, orientation=self.orientation, return_se=True
            )
            Bp_apex_now, B_s_apex_now = self.winds.magn_fields_apex(
                t_, orientation=self.orientation
            )
        else:
            r_se_now = self.winds.dist_se_1d(t=t_)
            r_pe_now = r_sp_now - r_se_now
            Bp_apex_now, B_s_apex_now = self.winds.magn_fields_apex(t_)

        els_now = ElectronsOnIBS(ibs = ibs_now,
                            cooling=self.cooling,
                            eta_a = self._effective('eta_a', i_t),
                            eta_syn = self._effective('eta_syn', i_t),
                            eta_ic = self._effective('eta_ic', i_t),
                            to_inject_e = self.to_inject_e,
                            to_inject_theta = self.to_inject_theta,
                            ecut = self._effective('ecut', i_t),
                            ebr=self._effective('ebr', i_t),
                            delta_p_e=self._effective('delta_p_e', i_t),
                            epow_norm_e=self._effective('epow_norm_e', i_t),
                            n_e_cut=self._effective('n_e_cut', i_t),
                            p_e=self._effective('p_e', i_t),
                            beta_e=self._effective('beta_e', i_t),
                            norm_e = self._effective('norm_e', i_t),
                            emin = self.emin,
                            emax = self.emax,
                            emin_grid = self.emin_grid,
                            emax_grid = self.emax_grid,
                            to_cut_e = self.to_cut_e,
                            to_cut_theta = self.to_cut_theta,
                            where_cut_theta = self._effective('where_cut_theta', i_t),
                            use_mimic_eta = self.use_mimic_eta,
                            el_boost_type=self.el_boost_type,
                            el_transform=self.el_transform,
                            ) 

        e_vals_now, dNe_de_IBS_now = els_now.calculate(to_return=True, 
                                            require_lorentz=self.lorentz_boost)
        spec_now = SpectrumIBS(els=els_now,
                                delta_power = self._effective('delta_power', i_t),
                                lorentz_boost = self.lorentz_boost,
                                ani_lorentz_boost=self.ani_lorentz_boost,
                                boost_type=self.boost_type,
                                method = self.method,
                                abs_photoel = self.abs_photoel,
                                abs_gg = self.abs_gg,
                                nh_tbabs = self._effective('nh_tbabs', i_t),
                                mechanisms=self.mechanisms,
                                ic_ani=self.ic_ani,
                                distance = self._effective('distance', i_t),
                                ne_mult=self.ne_mult,
                                mode=self.mode,
                                nEed_ic=self.nEed_ic,
                                nEed_syn=self.nEed_syn,
                                )
        if self.full_spec:
            E_ = loggrid(1e2, 1e14, 51)
        else:
            E_ = []
            for band in self.bands:
                # ndec=20-25 is enough for accuracy >1%
                E_in_band = loggrid(band[0]/1.2, band[1]*1.2, 37)
                E_.append(E_in_band)
            E_ = np.concatenate(E_)

        E_ph_now, sed_tot_now, sed_s_now = spec_now.calculate(e_ph =  E_,                                         
                                        to_return=True)
        
        emissiv_now = trapz_loglog(sed_s_now/E_ph_now, E_ph_now, axis=-1)
        fluxes_now = spec_now.fluxes(bands=self.bands, epows=self.epows)
        indexes_now = spec_now.indexes(bands=self.bands_ind)
        return (r_sp_now, r_pe_now, r_se_now, Bp_apex_now, B_s_apex_now,
                ibs_now, els_now, 
                dNe_de_IBS_now, e_vals_now, spec_now,
                E_ph_now, sed_tot_now, sed_s_now, fluxes_now, indexes_now, 
                emissiv_now,
                )
    
    def _njobs_for_lc(self):
        available_cpus = cpu_count()

        # Some Slurm installations do not enforce CPU affinity, so also respect the
        # explicit per-task allocation when it is available.
        slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK")
        if slurm_cpus is not None:
            try:
                available_cpus = min(available_cpus, int(slurm_cpus))
            except ValueError:
                pass
        
        if self.n_cores is None:
            # Conservative automatic setting for interactive/laptop use.
            requested_jobs = min(4, available_cpus)
        elif self.n_cores == "all":
            requested_jobs = available_cpus
        elif (
            isinstance(self.n_cores, int)
            and not isinstance(self.n_cores, bool)
            and self.n_cores > 0
        ):
            requested_jobs = self.n_cores
        else:
            raise ValueError(
                "n_cores must be None, 'all', or a positive integer."
            )
        
        # There cannot be more simultaneous calculations than time points.
        n_jobs = min(requested_jobs, available_cpus, len(self.t))
        n_jobs = max(1, n_jobs)
        return n_jobs 
    
    ############################################################
    def calculate(self):
        """
        Calculates a bunch of stuff on the grid self.t of times (relative
        to the periastron passage) and sets some attributes:
            
        self.r_sps (np.array of size of self.t): distance from the pulsar to the star [cm], \\
        self.r_ses (np.array of size of self.t): distance from the star to the IBS apex [cm], \\
        self.r_pes (np.array of size of self.t): distance from the pulsar to the IBS apex [cm], \\
        self.B_p_apexs (np.array of size of self.t): pulsar magn field the IBS apex [cm], \\
        self.B_s_apexs (np.array of size of self.t): star magn field the IBS apex [cm], \\
        self.ibs_classes (list of IBS objects of size of self.t): IBS objects at every time, \\
        self.els_classes (list of ElectronsOnIBS objects of size of self.t): 
                            ElectronsOnIBS objects at every time, \\
        self.spec_classes (list of SpectrumIBS objects of size of self.t):
                                 SpectrumIBS objects at every time, \\
        self.dNe_des = (list of 2d np.arrays of size of self.t): electron distribution on IBS [1/s/cm/eV], \\
        self.e_es = (list of 1d np.arrays of size of self.t): electron energies grid [eV], \\
        self.seds = (list of 1d np.arrays of size of self.t): total SED on IBS [erg/s/cm2], \\
        self.seds_s = (list of 2d np.arrays of size of self.t): SED in every segment of IBS [erg/s/cm2], \\
        self.e_phots = (list of 1d np.arrays of size of self.t): photon energies grid [eV], \\
        self.emiss_s = (list of 1d np.arrays of size of self.t): emissivity along the IBS [erg/s/cm], \\
        self.fluxes = (np.array of size of self.t x len(self.bands)): fluxes in self.bands [erg/s/cm2], \\
        self.indexes = (np.array of size of self.t x len(self.bands_ind)): photon indexes in self.bands_ind. \\
        self.f_ds_eff = (np.array of size of self.t): effective f_d at every time, \\
        self.deltas_eff = (np.array of size of self.t): effective disk z/r at every time. \\

        """

        fluxes = np.zeros((self.t.size, len(self.bands)))
        indexes = np.zeros((self.t.size, len(self.bands_ind)))
        r_sps = np.zeros(self.t.size)
        r_ses = np.zeros(self.t.size)
        r_pes = np.zeros(self.t.size)
        B_p_apexs = np.zeros(self.t.size)
        B_s_apexs = np.zeros(self.t.size)
        
        ibs_classes = []
        els_classes = []
        spec_classes = []
        dNe_des = []
        e_es = []
        seds = []
        seds_s = []
        e_phots = []
        emiss_s = []
        
        if not self.to_parall:
            for i_t, t_ in enumerate(self.t):
                (r_sp_now, r_pe_now, r_se_now, Bp_apex_now, B_s_apex_now,
                    ibs_now, els_now, dNe_de_IBS_now, e_vals_now, spec_now,
                    E_ph_now, sed_tot_now, sed_s_now, fluxes_now, indexes_now, 
                    emissiv_now,
                    ) = self.calculate_at_time(t_, i_t=i_t)
                ###################################
                r_sps[i_t] = r_sp_now
                r_pes[i_t] = r_pe_now
                r_ses[i_t] = r_se_now
                B_p_apexs[i_t] = Bp_apex_now
                B_s_apexs[i_t] = B_s_apex_now 
                ###################################
                els_classes.append(els_now)
                ibs_classes.append(ibs_now)
                dNe_des.append(dNe_de_IBS_now)
                e_es.append(e_vals_now)
                ####################################
                spec_classes.append(spec_now)
                e_phots.append(E_ph_now)
                seds.append(sed_tot_now)
                seds_s.append(sed_s_now)
                fluxes[i_t, :] = spec_now.fluxes(bands=self.bands, epows=self.epows)
                indexes[i_t, :] = spec_now.indexes(bands=self.bands_ind)
                emiss_s.append(emissiv_now)
                ####################################
                
        if self.to_parall:
            def func_to_parall(i_t):
                (r_sp_now, r_pe_now, r_se_now, Bp_apex_now, B_s_apex_now,
                    ibs_now, els_now, dNe_de_IBS_now, e_vals_now, spec_now,
                    E_ph_now, sed_tot_now, sed_s_now, fluxes_now, indexes_now, 
                    emissiv_now,
                    ) = self.calculate_at_time(self.t[i_t], i_t=i_t)
                
                return (r_sp_now, r_pe_now, r_se_now, Bp_apex_now, B_s_apex_now,
                    ibs_now, els_now, dNe_de_IBS_now, e_vals_now, spec_now,
                    E_ph_now, sed_tot_now, sed_s_now, fluxes_now, indexes_now, 
                    emissiv_now,
                    )
            res= Parallel(n_jobs=self._njobs_for_lc())(delayed(func_to_parall)(i_t)
                                 for i_t in range(0, len(self.t)))

            r_sps, r_pes, r_ses, B_p_apexs, B_s_apexs, ibs_classes, els_classes, \
            dNe_des, e_es, spec_classes, e_phots, seds, seds_s, \
            fluxes, indexes, emiss_s = zip(*res)

            r_sps, r_pes, r_ses, B_p_apexs, B_s_apexs, fluxes, indexes, dNe_des, e_es = [np.array(ar) 
                for ar in (r_sps, r_pes, r_ses, B_p_apexs, B_s_apexs, fluxes,
                           indexes, dNe_des, e_es)]
            ibs_classes = list(ibs_classes)
            els_classes = list(els_classes)
            spec_classes = list(spec_classes)
            e_phots = list(e_phots)
        seds, seds_s, emiss_s, dNe_des, e_es = [np.array(ar) for ar in (seds, 
                                        seds_s, emiss_s, dNe_des, e_es)]
        
        
        dne_des = np.array([els_i.dNe_de_mid for els_i in els_classes])
        if self.ibs_ndim == 2:
            dne_des_tot = np.sum(dne_des, axis=1)
        if self.ibs_ndim == 3:
            dne_des_tot = np.sum(dne_des, axis=(1, 2))
            
        sed_e_tot = np.array([ dne_des_tot[it_, :] * e_es[it_, :]**2 for 
                              it_ in range(self.t.size)])
        self.r_sps = r_sps
        self.r_ses = r_ses
        self.r_pes = r_pes
        self.B_p_apexs = B_p_apexs
        self.B_s_apexs = B_s_apexs
        
        self.ibs_classes = ibs_classes
        self.els_classes = els_classes
        self.spec_classes = spec_classes
        self.dne_des = dne_des
        self.e_es = e_es
        self.dne_des_tot = dne_des_tot
        self.seds_e_tot = sed_e_tot
        
        self.seds = seds
        self.seds_s = seds_s
        self.ss = np.array([ibs_classes[i_t].s_mid for i_t in range(self.t.size)])
        self.e_phots = e_phots
        self.emiss_s = emiss_s
        self.fluxes = fluxes
        self.indexes = indexes    
        
        self.f_ds_eff = np.array([self.star._f_d_eff(true_an=nu) for nu in self.true_an])
        self.deltas_eff = np.array([self.star._delta_eff(true_an=nu) for nu in self.true_an])
        self.calculated = True
    
    def sed(self, t):
        """
        SED at the time t

        Parameters
        ----------
        t : np.array
            Time [s].

        Returns
        -------
        np.ndarray (t.size, Ne)
            SED.

        """
        seds_ok = fill_nans(self.seds)
        spl_ = interp1d(self.t, seds_ok, axis=0)
        return spl_(t)

    def sed_s(self, t):
        """
        SED as function of s at the time t

        Parameters
        ----------
        t : np.array
            Time [s].

        Returns
        -------
        np.ndarray (t.size, Ns_mid, Ne)
            SED_s.

        """
        seds_s_ok = fill_nans(self.seds_s)
        spl_ = interp1d(self.t, seds_s_ok, axis=0)
        return spl_(t)
    
    def s(self, t):
        """
        Arclength s on IBS at the time t

        Parameters
        ----------
        t : np.array
            Time [s].

        Returns
        -------
        np.ndarray (t.size, Ns)
            s.

        """
        ss_ok = fill_nans(self.ss)
        spl_ = interp1d(self.t, ss_ok, axis=0)
        return spl_(t)
    
    
    def sed_e_tot(self, t):
        """
        Electron SED at the time t

        Parameters
        ----------
        t : np.array
            Time [s].

        Returns
        -------
        np.ndarray (t.size, Ne_el)
            Electron SED.

        """
        sed_e_ok = fill_nans(self.seds_e_tot)
        spl_ = interp1d(self.t, sed_e_ok, axis=0)
        return spl_(t)
    
    def flux(self, t, which=None):
        """
        Flux at the time t.

        Parameters
        ----------
        t : np.array
            Time [s].
        which : int or None, optional
            Which flux to use (used as a numpy index: which==0 means the first
                    flux, etc.). If None, which=0 is set. Defult None

        Returns
        -------
        np.ndarray (t.size, )
            Flux.

        """
        if which is None:
            which = 0
        ok = np.isfinite(self.fluxes[:, which])
        spl_ = interp1d(self.t[ok], self.fluxes[ok, which], kind='cubic')
        return spl_(t)
    
    def index(self, t, which=None):
        """
        Index at the time t.

        Parameters
        ----------
        t : np.array
            Time [s].
        which : int or None, optional
            Which index to use (used as a numpy index: which==0 means the first
                    index, etc.). If None, which=0 is set. Defult None

        Returns
        -------
        np.ndarray (t.size, )
            Index.

        """
        if which is None:
            which = 0
        ok = np.isfinite(self.indexes[:, which])
        spl_ = interp1d(self.t[ok], self.indexes[ok, which], kind='cubic')
        return spl_(t)
    
    def emiss(self, t):
        """
        Emission on IBS at the time t

        Parameters
        ----------
        t : np.array
            Time [s].

        Returns
        -------
        np.ndarray (t.size, Ns)
            Emission.

        """
        ok = np.isfinite(self.emiss_s)
        spl_ = interp1d(self.t[ok], self.emiss_s[ok], axis=0)
        return spl_(t)
    
    def r_sp(self, t):
        """
        Distance from the optical star (s) to the neutron star (p)
         at the time t

        Parameters
        ----------
        t : np.array
            Time [s].

        Returns
        -------
        np.ndarray (t.size,)
            r_sp.

        """
        ok = np.isfinite(self.r_sps)
        spl_ = interp1d(self.t, self.r_sps[ok])
        return spl_(t)
    
    def r_se(self, t):
        """
        Distance from the optical star (s) to the IBS apex (e, emission zone)
         at the time t

        Parameters
        ----------
        t : np.array
            Time [s].

        Returns
        -------
        np.ndarray (t.size,)
            r_se.

        """
        ok = np.isfinite(self.r_ses)
        spl_ = interp1d(self.t, self.r_ses[ok])
        return spl_(t)
    
    def r_pe(self, t):
        """
        Distance from the neutron star (p) to the IBS apex (e, emission zone)
         at the time t

        Parameters
        ----------
        t : np.array
            Time [s].

        Returns
        -------
        np.ndarray (t.size,)
            r_pe.

        """
        ok = np.isfinite(self.r_pes)
        spl_ = interp1d(self.t, self.r_pes[ok])
        return spl_(t)
    
    def b_p_apex(self, t):
        """
        Pulsar magnetic field in the IBS apex
         at the time t

        Parameters
        ----------
        t : np.array
            Time [s].

        Returns
        -------
        np.ndarray (t.size,)
            b_p.

        """
        ok = np.isfinite(self.B_p_apexs)
        spl_ = interp1d(self.t, self.B_p_apexs[ok])
        return spl_(t)
    
    def b_s_apex(self, t):
        """
        Optical magnetic field in the IBS apex
         at the time t

        Parameters
        ----------
        t : np.array
            Time [s].

        Returns
        -------
        np.ndarray (t.size,)
            b_s.

        """
        ok = np.isfinite(self.B_s_apexs)
        spl_ = interp1d(self.t, self.B_s_apexs[ok])
        return spl_(t)
    

    def peek(self,
                ax=None, to_label=True,
                **kwargs):
        """
        Quick look at the results. If ax is None, creates a new figure with
        4 subplots: fluxes(t), indexes(t),
          SED at 3 times, emissivity at 3 times.

        Parameters
        ----------
        ax : pyplot ax object, optional
            Axes to plot on. None or axes with at least 1 row and 
             4 columns. If None, the object ax is created. The default is None.
        to_label : bool, optional
            Whether to add legends to figures. Default True
        **kwargs : .
            extra arguments to pass to plot() function. Passed to all plots.
        """
        
        if ax is None:
            # import matplotlib.pyplot as plt
            fig, ax = plt.subplots(nrows=1, ncols=3,
                                    figsize=(16, 4))
        
        ax_first = ax[0]


        for i, band in enumerate(self.bands):
            log_lo = np.log10(band[0])
            log_hi = np.log10(band[1])
            ax_first.plot(self.t/DAY, 
                        self.fluxes[:, i], 
                        label=f'logE = {log_lo:.2}-{log_hi:.2} eV', **kwargs)
            
        for i, band in enumerate(self.bands_ind):
            log_lo = np.log10(band[0])
            log_hi = np.log10(band[1])
            
            ax[1].plot(self.t/DAY, 
                        self.indexes[:, i], 
                        label=f'logE = {log_lo:.2f}-{log_hi:.2f} eV', **kwargs)
        
        _nt = self.t.size
        for i_t in (int(0.2*_nt), int(0.5*_nt), int(0.8*_nt)):
            t_now_days = self.t[i_t] / DAY
            ax[2].scatter(self.e_phots[i_t], self.seds[i_t],
                        label=f't = {t_now_days:.2f} days',  **kwargs,
                        )
            # ax[3].plot(self.ibs_classes[i_t].s_mid, self.emiss_s[i_t],
            #             label=f't = {t_now_days:.2f} days', **kwargs)

        
        ax_first.grid()
        for i in range(3):   
            if to_label:
                ax[i].legend()
            ax[i].grid()
            if i == 2: 
                ax[i].set_xscale('log')
                ax[i].set_yscale('log')
            if i == 0:
                ax[i].set_yscale('log')

        ax_first.set_title('Light Curve')
        ax[1].set_title('Index')
        ax[2].set_title('SED')
        # ax[3].set_title('Emissivity')
        
        ax_first.set_xlabel('t, days')
        ax_first.set_ylabel(r'$F$ erg s^-1 cm^-2')
        
        ax[1].set_xlabel('t, days')
        ax[2].set_xlabel('E, eV')
        # ax[3].set_xlabel(r'$s$')

        maxsed = np.nanmax(self.seds[np.isfinite(self.seds)])
        ax[2].set_ylim(1e-3*maxsed, maxsed*1.5)
        
        
        
    def peek_animation(self,
                       ibs_color='doppler',
                       filename="animation.mp4",
                       fps=None,
                       duration=None):
        """
        Save a movie corresponding to the light curve.

        Parameters
        ----------
        ibs_color : str, optional
            Keyword for the IBS coloring. The default is 'doppler'.
        filename : str, optional
            Name of the movie to save. The default is "animation.mp4".
        fps : int, optional
            Frames per second. The default is None.
        duration : float, optional
            Duration of the movie in seconds. If provided, 
            `fps` is ignored. The default is None.

        Returns
        -------
        None.

        """
        import imageio.v2 as imageio

        colors = ['b', 'r', 'g', 'k', 'm']
        Nt = len(self.t)
    
        if duration is not None:
            fps_final = Nt / duration
        else:
            fps_final = fps if fps is not None else 30
    
        writer = imageio.get_writer(filename, fps=fps_final, codec="libx264")
    
        fig, ax = plt.subplots(2, 2, figsize=(8, 6))
        ax00, ax01 = ax[0]
        ax10, ax11 = ax[1]
    
        winds_static = (
            self.winds.star.p_enh == [1,]
            and self.winds.star.h_enh == [1,]
        )

        if winds_static:
            self.winds.peek(
                ax=ax00,
                showtime=(np.min(self.t), np.max(self.t)),
                plot_rs=False
            )
        ax00.set_title("System scheme")
    
        # [1,0] light curve background (curves only, no points yet)
        lc_points = []
        for if_, flux_ in enumerate(self.fluxes.T):
            ax10.plot(self.t / DAY, flux_, lw=1, color=colors[if_])
        ax10.set_xlabel(r"$t-t_\mathrm{p}$, days")
        ax10.set_title("Light curves")
    
        # [0,1] electron SED axes
        ax01.set_xscale("log")
        ax01.set_yscale("log")
        ax01.set_title("Electron SED")
        ax01.set_xlabel(r"$E_e$, eV")
        ax01.set_xlim(np.min(self.e_es), np.max(self.e_es))
    
        sed_e_good = np.isfinite(self.seds_e_tot)
        ax01.set_ylim(
            np.nanmax(self.seds_e_tot[sed_e_good]) / 1e3,
            np.nanmax(self.seds_e_tot[sed_e_good]) * 1.1,
        )
    
        ax11.set_xscale("log")
        ax11.set_yscale("log")
        ax11.set_title("Photon SED")
        ax11.set_xlabel(r"$E_\gamma$, eV")
        ax11.set_xlim(np.min(self.e_phots), np.max(self.e_phots))
    
        sed_good = np.isfinite(self.seds)
        ax11.set_ylim(
            np.nanmax(self.seds[sed_good]) / 1e3,
            np.nanmax(self.seds[sed_good]) * 1.1
        )
    
        fig.tight_layout()
        
        s0 = self.orbit.vector_s(self.t[0])
        p0 = self.orbit.vector_p(self.t[0])
        xs0, ys0 = s0[0], s0[1]
        xp0, yp0 = p0[0], p0[1]
        star_scatter = ax00.scatter(xs0, ys0, color='gold', s=60, zorder=5)


        fig.canvas.draw()
        if winds_static:
            background = fig.canvas.copy_from_bbox(fig.bbox)

        pulsar_scatter = ax00.scatter(xp0, yp0, color='k', s=30, zorder=6)
        # bary_scatter = ax00.scatter(0, 0, color='k', marker='x')
        
        
        line_sp, = ax00.plot([xs0, xp0], [ys0, yp0],
                             color='gray', ls='--', lw=1.0, zorder=4)
        ibs_lines = self.ibs_classes[0].peek(
            fig=fig, ax=ax00, show_winds=False,
            showtime=(np.min(self.t), np.max(self.t)),
            ibs_color=ibs_color,
            to_label=False
        )
        if not isinstance(ibs_lines, (list, tuple)):
            ibs_lines = [ibs_lines]
    
        for if_, flux_ in enumerate(self.fluxes.T):
            pt = ax10.scatter(self.t[0] / DAY, flux_[0],
                              color=colors[if_], zorder=3)
            lc_points.append(pt)
        (line_electron,) = ax01.plot(self.e_es[0], self.seds_e_tot[0], color="C0")
    
        line_photon = ax11.scatter(self.e_phots[0], self.seds[0], color="C3")


        for i_t in range(Nt):
            if winds_static:

                fig.canvas.restore_region(background)

                for artist in ibs_lines:
                    artist.remove()
    
                ibs_lines = self.ibs_classes[i_t].peek(
                    ax=ax00, fig=fig, show_winds=False,
                    showtime=(np.min(self.t), np.max(self.t)),
                    ibs_color=ibs_color,
                    to_label=False
                )
                if not isinstance(ibs_lines, (list, tuple)):
                    ibs_lines = [ibs_lines]
    
                for artist in ibs_lines:
                    ax00.draw_artist(artist)
    
            else:

                ax00.cla()
                self.winds.peek(
                    ax=ax00,
                    showtime=(np.min(self.t), np.max(self.t)),
                    plot_rs=False
                )
                ibs_lines = self.ibs_classes[i_t].peek(
                    ax=ax00, fig=fig, show_winds=False,
                    showtime=(np.min(self.t), np.max(self.t)),
                    ibs_color=ibs_color,
                    to_label=False
                )
                if not isinstance(ibs_lines, (list, tuple)):
                    ibs_lines = [ibs_lines]
                ax00.set_title("System scheme")

            if winds_static and pulsar_scatter in ax00.collections:
                pulsar_scatter.remove()
            if winds_static and line_sp in ax00.lines:
                line_sp.remove()
            
            puls_vector = self.orbit.vector_p(self.t[i_t])
            star_vector = self.orbit.vector_s(self.t[i_t])
            xp, yp = puls_vector[0], puls_vector[1]
            xs, ys = star_vector[0], star_vector[1]

            if not winds_static:
                star_scatter = ax00.scatter(xs, ys, color='gold', s=60, zorder=5)
            
            pulsar_scatter = ax00.scatter(xp, yp, color='k', s=30, zorder=6)
            line_sp, = ax00.plot([xs, xp], [ys, yp], color='gray', ls='--', lw=1.0, zorder=4)
            
            ax00.draw_artist(pulsar_scatter)
            ax00.draw_artist(line_sp)

            pulsar_scatter.set_offsets([[xp, yp]])
            ax00.draw_artist(pulsar_scatter)

            star_scatter.set_offsets([[xs, ys]])
            ax00.draw_artist(star_scatter)
            
            line_sp.set_data([xs, xp], [ys, yp])
            ax00.draw_artist(line_sp)
    

            for if_, flux_ in enumerate(self.fluxes.T):
                lc_points[if_].set_offsets([self.t[i_t] / DAY, flux_[i_t]])
                if winds_static:
                    ax10.draw_artist(lc_points[if_])

            line_electron.set_xdata(self.e_es[i_t])
            line_electron.set_ydata(self.seds_e_tot[i_t])
            if winds_static:
                ax01.draw_artist(line_electron)
    

            line_photon.set_offsets(
                np.column_stack([self.e_phots[i_t], self.seds[i_t]])
            )

            if winds_static:
                ax11.draw_artist(line_photon)

            if winds_static:
                fig.canvas.blit(fig.bbox)
            else:
                fig.canvas.draw()

            buf = fig.canvas.buffer_rgba()
            frame = np.asarray(buf, dtype=np.uint8)[:, :, :3]
            writer.append_data(frame)
    
        writer.close()
        plt.close(fig)
