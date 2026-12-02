# ibsen/el_ev.py
import numpy as np
from numpy import pi, sin, exp
import astropy.units as u
from astropy import constants as const
from scipy.integrate import trapezoid, cumulative_trapezoid, solve_ivp, quad
from scipy.interpolate import interp1d
from scipy.optimize import brentq

from ibsen.utils import  beta_from_g, loggrid, t_avg_func, \
    trapz_loglog, lor_trans_e_spec_iso, pl, ecpl, secpl, bkpl, interplg_positive, \
        interplg, lor_trans_e_spec_aniso, vector_angle, mydot, absv
from ibsen.fitting.utils_fit import index_simple
from ibsen.transport_solvers.transport_on_ibs_solvers import (
    nonstat_characteristic_solver, solveTranspFDM)
from ibsen.ibs import IBS


G = float(const.G.cgs.value)
K_BOLTZ = float(const.k_B.cgs.value)
HBAR = float(const.hbar.cgs.value)
C_LIGHT = float(const.c.cgs.value)
SIGMA_BOLTZ = float(const.sigma_sb.cgs.value)
M_E = float(const.m_e.cgs.value)
E_ELECTRON = 4.803204e-10
MC2E = M_E * C_LIGHT**2
R_ELECTRON = E_ELECTRON**2 / MC2E

R_SOLAR = float(const.R_sun.cgs.value)
M_SOLAR = float(const.M_sun.cgs.value)
PARSEC = float(const.pc.cgs.value)

ERG_TO_EV = 6.24E11 # 1 erg = 6.24E11 eV
DAY = 86400.
sed_unit = u.erg / u.s / u.cm**2

def syn_loss(ee, B):
    """
    Synchrotron losses, dE/dt.
    https://www.mpi-hd.mpg.de/personalhomes/frieger/HEA5.pdf
    
    Parameters
    ----------
    ee : np.ndarray
        Electron energy [eV].
    B : np.ndarray
        Magnetic field [cgs].

    Returns
    -------
    np.ndarray
        Synchrotron losses, dE/dt [eV/s]

    """
    # return -4e5 * B**2 * (ee/1e10)**2 # that was Denys expression ???
    return -2.5e5 * B**2 * (ee/1e10)**2 # that's what I get???

def gfunc(x, a = -0.362, b = 0.826, alpha = 0.682, beta = 1.281): 
    """
    Auxillary function from 1310.7971
    """
    return 1. / (1. +  (a * x ** alpha) / (1. + b * x ** beta) )
    
def Gani(u_, c = 6.13):
    """
    G_ani from 1310.7971, eq. (35)
    """
    cani = c
    return cani * u_ * np.log(1 + 2.16 * u_ / cani) / (1 + cani * u_ / 0.822)

def Giso(u_, c = 4.62):
    """
    G_iso from 1310.7971, eq. (38)
    """
    ciso = c
    return ciso * u_ * np.log(1 + 0.722 * u_ / ciso) / (1 + ciso * u_ / 0.822)

def Giso_full(x):
    """
    Full G_iso from 1310.7971, which is G_iso times gfunc
    """
    return Giso(x, 5.68) * gfunc(x)

def ic_loss(Ee, T_s, R_s, dist):
    """
    Inverse Compton (isotropic) losses dE/de 

    Parameters
    ----------
    Ee : np.ndarray
        Electron energy [eV].
    T_s : np.ndarray
        Effective temperature of a star [K].
    R_s : np.ndarray
        Star radius [cm].
    dist : np.ndarray
        Distance from the star.

    Returns
    -------
        np.ndarray.
        IC losses for a single electron dE/dt [eV/s].

    """
    kappa = (R_s / 2. / dist)**2 # approximation
    T_me = (K_BOLTZ * T_s / MC2E)
    Ee_me = Ee  / ERG_TO_EV / MC2E
    coef = 2. * R_ELECTRON**2 * M_E**3 * C_LIGHT**4 * kappa * T_me**2 / pi / HBAR**3 # 1/s
    Edot = coef * MC2E * ERG_TO_EV * Giso_full(4. * T_me * Ee_me) #[eV/s]
    return -Edot #[eV/s]

    
def t_adiab(dist, eta_flow):
    """
    Adiabatic (?) time defined as t_ad = eta_flow * dist / c.

    Parameters
    ----------
    dist : np.ndarray
        Characteristic distance, e.g. the binary separation [cm].
    eta_flow : np.ndarray
        Proportionality coefficient.

    Returns
    -------
    np.ndarray
        t_ad [s].

    """
    return eta_flow * dist / C_LIGHT



def total_loss(ee, B, T_s, R_s, dist, eta_flow, eta_syn, eta_IC, dist_ad=None):
    """
    Total losses dE/dt = eta_syn * syn_loss + eta_IC * ic_loss - E/t_ad.
    Negative! For a single electron.

    Parameters
    ----------
    ee : np.ndarray
        Electron energy [eV].
    B : np.ndarray
        Magnetic field [cgs].
    T_s : np.ndarray
        Optical star effective temperature [K].
    R_s : np.ndarray
        Optical star radius [cm].
    dist : np.ndarray
        Distance from the optical star [cm].
    eta_flow : np.ndarray
        Proportionality coefficient for the adiabatic time.
        If > 1e10, adiabatic losses are neglected.
    eta_syn : np.ndarray
        Proportionality coefficient for the synchrotron losses.
    eta_IC : np.ndarray
        Proportionality coefficient for the inverse Compton losses.
    dist_ad : np.ndarray or None, optional
        The distance to calculate the adiabatic losses from. If None (default),
        taken equal to `dist`. 

    Returns
    -------
    np.ndarray
        Total loss for a single electron dE/dt [eV/s].

    """
    eta_flow_max = np.max(np.asarray(eta_flow))
    if dist_ad is None:
        dist_ad = dist
    if eta_flow_max < 1e10:
        return eta_syn * syn_loss(ee, B) + eta_IC * ic_loss(ee, T_s, R_s, dist) - ee / t_adiab(dist_ad, eta_flow)
    else:
        return eta_syn * syn_loss(ee, B) + eta_IC * ic_loss(ee, T_s, R_s, dist)

def e_syn_ph(e_el, b, return_dim = 'eV'):
    """
    Synchrotron photon energy as a function of an electron energy. 
    
    e_el : float | np.ndarray in [eV] OR Quantity.
    b in [G].
    return_dim: 'eV' or 'erg' or any other str of energy. Default 'eV'.
    
    returns float | np ndarray in units of `return_dim`.
    """
    try:
        e_el_erg = e_el.to('erg').value
    except:
        e_el_erg = (e_el * u.eV).to('erg').value
    e_syn = 1.5 * E_ELECTRON * HBAR * b / M_E / C_LIGHT * (e_el_erg / MC2E)**2
    return (e_syn * u.erg).to(return_dim).value
    
def e_syn_el(e_ph, b, return_dim = 'eV'):
    """
    Synchrotron electron energy as a function of a photon energy. 
    
    e_ph : float | np.ndarray in [eV] OR Quantity.
    b in [G].
    return_dim: 'eV' or 'erg' or any other str of energy. Default 'eV'.
    
    returns float | np ndarray in units of `return_dim`.
    """
    try:
        e_ph_erg = e_ph.to('erg').value
    except:
        e_ph_erg = (e_ph * u.eV).to('erg').value
    e_syn_el = MC2E * np.sqrt(e_ph_erg * 2./3. * M_E * C_LIGHT / E_ELECTRON / HBAR / b)
    return (e_syn_el * u.erg).to(return_dim).value

def e_ic_ph(e_el, e_soft, return_dim = 'eV', numerical_coef=4.0, use_rel=True,
            psi=90. * u.deg):
    """
    Inverse Compton photon energy as a function of an electron energy. 
    Defined as e_soft * numerical_coef * (e_el / me c^2)^2.
    
    e_el, e_soft : float | np.ndarray in [eV] OR Quantity.
    return_dim: 'eV' or 'erg' or any other str of energy. Default 'eV'.
    numerical_coef : float, default 4.0
    
    use_rel: whether to use the relativistic approximation by Khangulyan+14.
        If true, then `psi` [rad] is used. 
    
    returns float | np ndarray in units of `return_dim`.
    """
    try:
        e_el_erg = e_el.to('erg').value
    except:
        e_el_erg = (e_el * u.eV).to('erg').value
        
    try:
        e_soft_erg = e_soft.to('erg').value
    except:
        e_soft_erg = (e_soft * u.eV).to('erg').value
        
    try:
        psi_rad = psi.to('rad').value
    except:
        psi_rad = psi
        
    
    if not use_rel:
        e_ic_ph = numerical_coef * e_soft_erg * (e_el_erg / MC2E)**2
    else:
        gamma = (e_el_erg / MC2E)
        theta = psi_rad
        dimensionless_temperature = e_soft_erg / MC2E
        t_theta = 2.0 * gamma * dimensionless_temperature * (1.0 - np.cos(theta))
        z_mean = (
            t_theta
            / (t_theta + 0.2)
            * np.log1p(t_theta / 2.0)
            / np.log1p(2.0 * t_theta)
        )
        e_ic_ph = z_mean * e_el_erg
    return (e_ic_ph * u.erg).to(return_dim).value

def e_ic_el(e_ph, e_soft, return_dim = 'eV', numerical_coef=4.0, use_rel=True,
            psi=90. * u.deg):
    """
    Inverse Compton electron energy as a function of a photon energy. 
    Calculated from: e_ic_ph = e_soft * numerical_coef * (e_el / me c^2)^2.
    
    e_ph, e_soft : float | np.ndarray in [eV] OR Quantity.
    return_dim: 'eV' or 'erg' or any other str of energy. Default 'eV'.
    numerical_coef : float, default 4.0
    
    use_rel: whether to use the relativistic approximation by Khangulyan+14.
        If true, then `psi` [rad] is used. 
    
    returns float | np ndarray in units of `return_dim`.
    """
    try:
        e_ph_erg = e_ph.to('erg').value
    except:
        e_ph_erg = (e_ph * u.eV).to('erg').value
        
    try:
        e_soft_erg = e_soft.to('erg').value
    except:
        e_soft_erg = (e_soft * u.eV).to('erg').value
        

    
    if not use_rel:
        e_ic_el = MC2E * np.sqrt(e_ph_erg / numerical_coef / e_soft_erg)
    else:
        try:
            psi_rad = psi.to('rad').value
        except:
            psi_rad = psi
        psi_cl = max(psi_rad, 1e-2)
        to_solve = lambda _e: e_ph_erg - e_ic_ph(_e*u.erg, e_soft_erg*u.erg,
                                                 return_dim = 'erg',
                                                 numerical_coef=numerical_coef,
                                                 use_rel=use_rel, psi=psi_cl*u.rad)
        emin = e_ph_erg/1.1
        emax = emin * 1e4
        e_ic_el = brentq(to_solve, emin, emax, xtol=1e-100, rtol=1e-6)
    return (e_ic_el * u.erg).to(return_dim).value

        
    
def stat_distr(Es, Qs, Edots):
    """
    calculates the stationary spectrum of electrons: the solution of
    d(n * Edot)/dE = Q(E), which is
        
    n(E) = 1/|Edot| \int_E ^\infty Q(E') dE' 
                                                
    Parameters
    ----------
    Es : np.ndarray of shape (Ne, )
        A grid of electron energies.
    Qs : np.ndarray (..., Ne)
        The right-hand side Q calculated at a grid Es.
    Edots : np.ndarray (..., Ne)
        The total losses Edot calculated at a grid Es.

    Returns
    -------
    np.ndarray (..., Ne)
        The stationary electron spectrum.

    """

    integral_here = -cumulative_trapezoid(Qs[..., ::-1], Es[::-1], initial = 0, axis=-1)[..., ::-1]
    return integral_here / np.abs(Edots)


def stat_distr_with_leak(Es, Qs, Edots, Ts, mode = 'ivp'):
    """  
    Calculates the stationary spectrum with leakage: the solution of
    d(n * Edot)/dE + n/T(E) = Q(E), which is
        
    n(E) = 1/|Edot| \int_E ^\infty Q(E') K(E, E') dE', where
    K(E, E') = exp( \int_E^E' dE''/ (Edot(E'') * T(E'') )  )

    Parameters
    ----------
    Es : np.ndarray
        A grid of electron energies.
    Qs : np.ndarray
        The right-hand side Q calculated on a grid Es.
    Edots : np.ndarray
        The total losses Edot calculated on a grid Es.
    Ts : np.ndarray
        The leakage times T calculated on a grid Es.
    mode: Optional, str
        How to solve the equation. If mode == /'ivp/' (default), it is solvedcos
        with scipy.integrate.solve_ivp. Honest, but sometimes doesnt work 
        and usually slow. If mode == /'analyt/', the general solution for the
        equation is used. Faster, but sometimes wrong hehehhhehehe

    Returns
    -------
    np.ndarray
        The stationary electron spectrum on a grid Es.

    """
    if mode == 'ivp':
        q_ = lambda en: interplg_positive(en, Es, Qs)
        edot_ = lambda en: -interplg(en, Es, -Edots)
        T_ = lambda en: interplg(en, Es, Ts)
        
        def ode_rhs(e_, u):
            edot_val = edot_(e_)
            T_val = T_(e_)
            q_val = q_(e_)
            return q_val - u / (edot_val * T_val)
        
        # Solve backwards: from e_max to e_min
        sol = solve_ivp(ode_rhs, [Es[-1], Es[0]], [0],method='RK45',
                        rtol=1e-3, atol=1e-40, dense_output=True)
        
        u_numeric = sol.sol(Es)[0]#[::-1]        
        n_numeric = u_numeric / Edots
        return n_numeric
    if mode == 'analyt':
        _good = (Edots<0)
        Es, Ts, Qs, Edots = [ar[_good] for ar in (Es, Ts, Qs, Edots)]
        Ts = np.maximum(1e1, Ts)
        P = 1 / (Ts * Edots)
        cumP = np.concatenate(([0.0], cumulative_trapezoid(P, Es)))
        cumP_Emax = cumP[-1]
        weight_Q = Qs * np.exp(cumP - cumP_Emax)
        F = np.concatenate(([0.0], cumulative_trapezoid(weight_Q, Es)))
        S = F[-1] - F
        y_Emax = 0# n_Emax * Edot[-1]
        n_analytic = np.exp(cumP_Emax - cumP) / Edots * (y_Emax - S)

        return n_analytic
    
    
def evolved_e_advection(s_, edot_func, f_inject_func,
              tot_loss_args, f_args, vel_func, v_args, emin_grid = 1e9, 
              emax_grid = 5.1e14):  
    """
    Calculates the electron spectrum on a grid of positions s_ along the
    IBS, taking into account advection and cooling. The solution is obtained
    with the finite-difference method for the transport equation:
    v(s) * dn/ds + d(edot * n)/de = f_inject(s, e).

    Parameters
    ----------
    s_ : np.ndarray of shape (Ns,)
        The grid of positions along the IBS [cm]. Internally
        the equation is solved on a grid 0 < s < 1.01* max(s_) with Ns=601 points.
    edot_func : callable with signature edot_func(s, e, *tot_loss_args)
        The total losses dE/dt [eV/s] for a single electron.
    f_inject_func : callable with signature f_inject_func(s, e, *f_args)
        The injection function dNdot/dsde [1/s/cm/eV].
    tot_loss_args : tuple
        Optional arguments for edot_func.
    f_args : tuple
        Optional arguments for f_inject_func.
    vel_func : callable with signature vel_func(s, *v_args)
        Bulk motion velocity along the IBS [cm/s].
    v_args : tuple
        Optional arguments for vel_func.
    emin_grid : float, optional
        The min of energy grid to solve the equaion on.
         Internally the equation is solved from emin_grid/10 to emax_grid*2.
           The default is 1e9.
    emax_grid : float, optional
        The max of energy grid to solve the equaion on.
         Internally the equation is solved from emin_grid/10 to emax_grid*2.
           The default is 5.1e14.
    t_runaway_func : callable with signature func(s, e) or None.
        A runaway time: adds a term "-n/T" to the right hand side if not None.

    Returns
    -------
    dNe_deds_IBS : np.ndarray of shape (Ns, Ne)
        The electron spectra dNedot/deds on the grid s_ and on a grid of energies
        between emin_grid and emax_grid.
    e_vals : np.ndarray of shape (Ne,)
        The electron energy grid on which the solution is provided.

    """    
    # we calculate it on e-grid emin / extend_d < e <  emax * extend_u
    # and hope that zero boundary conditions will be not important
    
    # extend_u = 10; extend_d = 10; 
    extend_u = 1; extend_d = 1; 
    Ns, Ne_dec = 201, 123 
    # Ns, Ne = 201, 203 
 
    e_vals_sample = loggrid(emin_grid / extend_d, emax_grid * extend_u,
                            Ne_dec)
    
    ### now we'll look where the f_inject is not negligible and only there
    ### will we solve the equation 
    ### Currently it's set so that the eq is solved at all energies 
    ssmesh, emesh = np.meshgrid(s_, e_vals_sample, indexing='ij')
    f_sample = f_inject_func(ssmesh, emesh, *f_args)
    f_sample_sed = f_sample[1, :] * e_vals_sample**2
    e_where_good = np.where(f_sample_sed > np.max(f_sample_sed) / (-1e6) )
    s_vals = np.linspace(np.max(s_)/101.0, np.max(s_)*1.01, Ns)
    e_vals = e_vals_sample[e_where_good]

    dNe_deds = solveTranspFDM(a1= lambda _s1, _e1: vel_func(_s1, ) + 0*_e1, 
                              a2=edot_func, 
                              Q=f_inject_func, x_grid=s_vals, y_grid=e_vals,
                              conserv=True)
    
    # #### Only leave the part of the solution between emin_grid < e < emax_grid 
    ind_int = np.logical_and(e_vals <= emax_grid, e_vals >= emin_grid)
    e_vals = e_vals[ind_int]
    dNe_deds = np.abs(dNe_deds[:, ind_int])
    interp_x = interp1d(s_vals, dNe_deds,
                        axis=0, kind='linear', fill_value='extrapolate')
    dNe_deds_IBS = interp_x(s_)

    return dNe_deds_IBS, e_vals
    

def evolved_e_nonstat_1zone(t_start, t_stop,  
                            q_func, edot_func, 
                          init='stat',
                          e_grid=None,
                          emin=1e9, emax=5.1e14, coef_down=10, ne_dec=101,
                          eps_big=3e-3, eps_small=1e-3, dt_min=1e-2*DAY,
                          dt_max=5*DAY, dt_first=None, adaptive_dt=False):
    """
    A solver for a non-stationary equation of electrons population cooling n(e, t):
    dn/dt + d(edot_func(e, t) * n)/de = q_func(e, t). It uses the solver for the equation
    with stationary edot and q, and then applies it multiple times.

    Please note: the energy grid e_grid that you provide OR the energy grid
    that is calculated from emin, emax, coef_down, ne_dec is used to calculate
    the EDGES of energy bins, while the solution is calulated on the
    CENTRES of the bins (these centre energies are returned as e_bins).

    Parameters
    ----------
    t_start : float
        Start time of evolution.
    t_stop : float
        End time of evolution.
    q_func : callable
        Injection function [1/s], of signature q_func(e, t).
    edot_func : callable
        Cooling function [eV/s], of signature edot_func(e, t).
    init :  optional
        Desctibes the initial distribution n(e, t=t_start). You can set it to:
        - 'zero' -- n(e, t=t_start) = 0
        - 'stat' -- n(e, t=t_start) = stationary distribution at t=t_start
        - tuple (e, n0) -- where e is a grid of energies and n0 is the initial spectrum
        The default is 'stat'.
    e_grid : 1d-array, optional
        The energy grid to calculate the evolution on. The default is None.
    emin : float, optional
        If e_grid is not set, this is used as the energy grid minimum 
        (but see `coef_down`). The default is 1e9.
    emax : float, optional
        If e_grid is not set, this is used as the energy grid maximum. The default is 5.1e14.
    coef_down : float, optional
        If e_grid is not set, this is used to calculate the REAL minimum
        energy: emin_real = emin/coef_down. The default is 10.
    ne_dec : int, optional
        If e_grid is not set, this is used as a number of energy nods
        per decade. The default is 101.
    eps_big : float, optional
        If adaptive_dt=True, this is treated as the critical relative error
        to refine a time step dt. The default is 3e-3.
    eps_small : float, optional
        If adaptive_dt=True, this is treated as the critical relative error
        to increase a time step dt. Should be < eps_big (not forced).
        The default is 1e-3.
    dt_min : float, optional
        If adaptive_dt=True, this is treated as the floor for a time step dt.
        Should be < dt_max (not forced).
          If adaptive_dt=False, this is the constant time step.
            The default is 1e-2*DAY.
    dt_max : float, optional
        If adaptive_dt=True, this is treated as the ceiling for a time step dt.
         Should be > dt_min (not forced). The default is 5*DAY.
    dt_first : float, optional
        The first time step. Caution: you should not make it too large, it should
        be << t_stop-t_start.
          The default is None (which sets actual dt_first=dt_min).
    adaptive_dt : bool, optional
        If False, the time evolution proceeds with a constant dt=dt_min.
         If True, the adaptive time step is chosen by comparing the solution
        of the equation with one step dt and two half-steps dt/2.
             The default is False.

    Raises
    ------
    ValueError
        if the initial spectrum (e, n0) is not reognized
        as having a required form.

    Returns
    -------
    ts : np. 1d-array 
        The time grid of evolution.
    e_bins : np. 1d-array 
        The energy grid of evolution (energy bins CENTRES).
    dNe_des : np. 2d-array 
        The 2d-array of electron spectra n(e, t) at each time step
        (energy bins CENTRES).
        dNe_des[i, j] = n(e_bins[j], ts[i]).
    edots_avg : np. 2d-array 
        average cooling function at each time step (on energy bins EDGES).
    q_avg : np. 2d-array 
        average injection function at each time step (on energy bins EDGES).
    Sorryyyyyyyy for the mess with edges and centres of energy bins.

    """
    if e_grid is None:
        e_grid = loggrid(emin/coef_down, emax, ne_dec)
        
    if isinstance(init, str):
        if init == 'zero':
            _n_prev =  0 * e_grid
        elif init == 'stat':
           _n_prev = stat_distr(Es = e_grid,  
                                Qs = q_func(e_grid, t_start),
                                Edots = edot_func(e_grid, t_start)
                                ) 
        e_prev = e_grid
    elif isinstance(init, tuple) or isinstance(init, list):
        e_prev, _n_prev = init
    else:
        raise ValueError('init should be only zero or stat or tuple (e, n0)')
        
    tt_now = t_start
    # as initial dt, take 1/3rd of max evolving time
    # dt = np.max(-e_grid/edot_func(e_grid, t_start)) / 3. 
    if dt_first is None:
        dt_first = dt_min
    dt = dt_first
    dNe_des = [  ]
    ts = [  ]
    edots_avg = []
    q_avg = []
    
    while tt_now < t_stop:
        # print(tt_now/DAY)
        #### first, let's do one step
        _edot_e_1 = t_avg_func(edot_func, tt_now, tt_now+dt, 3)
        _q_e_1 = t_avg_func(q_func, tt_now, tt_now+dt, 3)

        e_bins, n_1step = nonstat_characteristic_solver(t_evol=dt,
                        test_energies=e_grid,
                        edot_func=_edot_e_1,
                        Q_func = _q_e_1,
                        init_cond = (e_prev, _n_prev),
                        )
        if not adaptive_dt:
            tt_now += dt
            # e_grids.append(e_bins)
            dNe_des.append(n_1step)
            ts.append(tt_now)
            e_prev, _n_prev = e_bins, n_1step
            edots_avg.append(_edot_e_1(e_grid))
            q_avg.append(_q_e_1(e_grid))

        if adaptive_dt:
            ##### if adaprive t-step, do two half-steps and compare with 
            ##### the result from 1 whole step
            _edot_e_1of2 = t_avg_func(edot_func, tt_now, tt_now+dt/2, 3)
            _edot_e_2of2 = t_avg_func(edot_func, tt_now+dt/2, tt_now+dt,3)
            _q_e_1of2 = t_avg_func(q_func, tt_now, tt_now+dt/2, 3)
            _q_e_2of2 = t_avg_func(q_func, tt_now+dt/2, tt_now+dt, 3)
            
            e_bins1of2, n_1of2step = nonstat_characteristic_solver(t_evol=dt/2,
                            test_energies=e_grid,
                            edot_func=_edot_e_1of2,
                            Q_func = _q_e_1of2,
                            init_cond = (e_prev, _n_prev),)
            
            e_bins2of2, n_2of2step = nonstat_characteristic_solver(t_evol=dt/2,
                            test_energies=e_grid,
                            edot_func=_edot_e_2of2,
                            Q_func = _q_e_2of2,
                            init_cond = (e_bins1of2, n_1of2step),)
            
            # #### now compare e-SEDs (in 1 step) with n (in 2 half-steps )
            e_mask = (e_bins2of2 > emin) | (e_bins2of2 < emax)
            xarr = e_bins2of2[e_mask] # cut the edges just in case
            char_value = np.max(n_2of2step[e_mask] * xarr**2)
            # logsed2 = np.log10()
            _norm_diff = (
                (
                trapezoid( (n_2of2step[e_mask] * xarr**2 - n_1step[e_mask] * xarr**2)**2,
                                   xarr
                          ) 
                )**0.5 / (np.max(xarr) - np.min(xarr)) 
                )
            _norm_n2step = ( (trapezoid( (n_2of2step[e_mask] * xarr**2)**2, xarr) 
                              )**0.5 / (np.max(xarr) - np.min(xarr)) 
                            )
    
            eps_here = _norm_diff / (_norm_n2step + 1e-20 * char_value)
            # print(eps_here)
            
            if (eps_here >= eps_big) and dt > dt_min:
                dt = max(dt/2, dt_min)
                continue
            else:
                tt_now += dt
                # e_grids.append(e_bins)
                dNe_des.append(n_1step)
                ts.append(tt_now)
                e_prev, _n_prev = e_bins2of2, n_2of2step
                edots_avg.append(_edot_e_1(e_grid))
                q_avg.append(_q_e_1(e_grid))
                if eps_here <= eps_small:
                    dt = min(dt * 1.3, dt_max)
                    
                
    ts, dNe_des, edots_avg, q_avg = [np.array(ar_) for ar_ in (ts, dNe_des,
                                                            edots_avg, q_avg)]
    
    return ts, e_bins, dNe_des, edots_avg, q_avg
    
def evolved_e(cooling, r_SP, ss, rs, thetas, edot_func, f_inject_func,
              tot_loss_args, f_args, vel_func = None, v_args = None, emin = 1e9, 
              emax = 5.1e14, t_func = None, t_args = None, eta_flow_func = None, 
              eta_flow_args = None):
    """
    The function previously used to calculate the electron spectrum on the IBS
    taking into account cooling, providing a single interface (and by the interface 
    I mean, well, this function) for various cooling modes which are possible. But the initial
    idea was that it requires only the necessary parameters, because you don't have
    to know much about the IBS and winds actually.

    Parameters
    ----------
    cooling : str
        A string describing the cooling mode. It can be:
        - 'no' -- no cooling, the electron spectrum is just the injected one
        - 'stat_apex' -- stationary cooling, but the injection function is averaged
          over the IBS (i.e. f_inject(s, e) --> <f_inject(e)>_s )
        - 'stat_ibs' -- stationary cooling, the injection function is not averaged
          over the IBS (i.e. f_inject(s, e) is used as is)
        - 'stat_mimic' -- stationary cooling, the injection function is not averaged
          over the IBS (i.e. f_inject(s, e) is used as is), but the adiabatic losses are
          mimicked by increasing the radiative losses
        - 'leak_apex' -- stationary cooling with leakage, the same meaning as 
            with stat_apex
        - 'leak_ibs' -- stationary cooling with leakage, the same meaning as 
            with stat_ibs
        - 'leak_mimic' -- stationary cooling with leakage, the same meaning as 
            with stat_mimic but the leakage time is mimicked
        - 'adv' -- stationary cooling with advection, the injection function is not
          averaged over the IBS (i.e. f_inject(s, e) is used as is); the solution
          of  the advection equation is obtained with the finite-difference method. 
    r_SP : float
        Binary separation [cm].
    ss : np.array of shape (Ns,) or 
        An array of positions along the IBS in units of r_SP.
    rs : np.array of shape (Ns,)
        An array of distances from the pulsar to the IBS in units of r_SP.
    thetas : np.array of shape (Ns,)
        An array of angles between the line of centers and the direction
        from the pulsar to the IBS in radians.
    edot_func : callable of signature edot_func(s, e, *tot_loss_args)
        A total energy loss function dE/dt [eV/s] for a single electron.
    f_inject_func : callable of signature f_inject_func(s, e, *f_args)
        An injection function dNdot/dsde [1/s/cm/eV].
    tot_loss_args : tuple
        Optional arguments for edot_func.
    f_args : tuple
        Optional arguments for f_inject_func.
    vel_func : callable, of signature vel_func(s, *v_args),  optional
        A bulk motion velocity along the IBS [cm/s]. If cooling != 'adv',
          vel_func is not used. The default is None.
    v_args : tuple, optional
        Optional argumetns for vel_func. The default is None.
    emin : float, optional
        Energy grid minimum. The default is 1e9.
    emax : float, optional
        Energy grid maximum. The default is 5.1e14.
    t_func : callable of signature t_func(s, e, *t_args). 
        A leakage time function T [s] for a single electron.
        The default is None.
    t_args : tuple, optional
        Optional arguments for t_func. The default is None.
    eta_flow_func : callable, of signature eta_flow_func(s, *eta_flow_args),
      optional
        Eta_ad for stat_mimic. The default is None.
    eta_flow_args : tuple, optional
        Optional arguments for eta_flow_func. The default is None.

    Returns
    -------
    dNe_de_IBS : np.ndarray of shape (Ns, Ne)
        The electron spectra dNedot/deds on the grid s_ and on a grid of energies
        between emin and emax.
    e_vals : np.ndarray of shape (Ne,)
        The electron energy grid on which the solution is provided.

    """
    if cooling not in ('no', 'stat_apex', 'stat_ibs', 'stat_mimic', 'leak_apex', 'leak_ibs',
                       'leak_mimic', 'adv'):
        print('cooling should be one of these options:')
        print('no', 'stat_apex', 'stat_ibs','stat_mimic', 'leak_apex', 'leak_ibs',
                           'leak_mimic', 'adv')
        print('setting cooling = \'no\' ')
        cooling = 'no'
    # e_vals = loggrid(emin, emax, n_dec)
    if cooling == 'no':
        # For each s, --> injected distribution
        e_vals = np.logspace(np.log10(emin), np.log10(emax), 977)
        smesh, emesh = np.meshgrid(ss*r_SP, e_vals, indexing = 'ij')
        dNe_de_IBS = f_inject_func(smesh, emesh, *f_args)
        
    if cooling in ('stat_apex', 'stat_ibs', 'stat_mimic'):
        # For each s, --> stationary distribution
        e_vals = np.logspace(np.log10(emin), np.log10(emax), 979)
        smesh, emesh = np.meshgrid(ss*r_SP, e_vals, indexing = 'ij')
        if cooling == 'stat_mimic':
            (B0, T_s, R_s, r_SE, eta_fl, eta_sy, eta_ic, ss, rs, thetas, r_SP) = tot_loss_args
            eta_fl_new = eta_flow_func(smesh, *eta_flow_args)
            tot_loss_args = (B0, T_s, R_s, r_SE, eta_fl_new * eta_fl,
                                 eta_sy, eta_ic, ss, rs, thetas, r_SP)    
        f_inj_se = f_inject_func(smesh, emesh, *f_args)
        edots_se = edot_func(smesh, emesh, *tot_loss_args)
        dNe_de_IBS = np.zeros((ss.size, e_vals.size))
        
        if cooling == 'stat_apex':
            f_inj_av = np.average(f_inj_se, axis=0)# / np.max(ss)
            dNe_de_IBS = stat_distr(e_vals, f_inj_av, edots_se[0, :])[None, :]
        if cooling in ('stat_ibs', 'stat_mimic'):
            dNe_de_IBS = stat_distr(e_vals, f_inj_se, edots_se)                
        # for i_s in range(ss.size):
        #     if cooling == 'stat_apex':
        #         f_inj_av = np.average(f_inj_se, axis=0)# / np.max(ss)
        #         dNe_de_IBS[i_s, :] = stat_distr(e_vals, f_inj_av, edots_se[0, :])
        #     if cooling in ('stat_ibs', 'stat_mimic'):
        #         dNe_de_IBS[i_s, :] = stat_distr(e_vals, f_inj_se[i_s, :], edots_se[i_s, :])

    if cooling in ('leak_apex', 'leak_ibs', 'leak_mimic'):
        e_vals = np.logspace(np.log10(emin), np.log10(emax), 987)
        smesh, emesh = np.meshgrid(ss*r_SP, e_vals, indexing = 'ij')
        f_inj_se = f_inject_func(smesh, emesh, *f_args)
        edots_se = edot_func(smesh, emesh, *tot_loss_args)
        dNe_de_IBS = np.zeros((ss.size, e_vals.size))
        ts_leak = t_func(smesh, emesh, *t_args)

        for i_s in range(ss.size):
            if cooling == 'leak_ibs':
                # dNe_de_IBS[i_s, :] = Stat_distr_with_leak_ivp(e  = e_vals,
                    # q_func, edot_func, T_func, q_args, edot_args, T_args)
                dNe_de_IBS[i_s, :] = stat_distr_with_leak(Es = e_vals,
                    Qs = f_inj_se[i_s, :], Edots = edots_se[i_s, :], Ts = ts_leak[i_s, :],
                    mode = 'analyt')
            if cooling == 'leak_apex':
                f_inj_av = trapezoid(f_inj_se, ss, axis=0) / np.max(ss)
                dNe_de_IBS[i_s, :] = stat_distr_with_leak(Es = e_vals,
                    Qs = f_inj_av, Edots = edots_se[0, :], Ts = ts_leak[0, :])
            if cooling == 'leak_mimic':
                dNe_de_IBS[i_s, :] = stat_distr_with_leak(Es = e_vals,
                    Qs = f_inj_se[i_s, :], Edots = edots_se[i_s, :], 
                    Ts = ts_leak[i_s, :], mode = 'analyt') 
        
    if cooling == 'adv':
        dNe_de_IBS, e_vals = evolved_e_advection(s_ = ss*r_SP, edot_func=edot_func,
                    f_inject_func=f_inject_func, tot_loss_args=tot_loss_args,
                      f_args=f_args, vel_func=vel_func, v_args=v_args,
                      emin_grid=emin, emax_grid=emax)
            
    return dNe_de_IBS, e_vals
    
class ElectronsOnIBS: #!!!
    """
    Electron injection and cooling on the intrabinary shock (IBS).

    This class builds and evolves the electron distribution on a single IBS
    snapshot (given by an :class:`IBS` or :class:`IBS3D` instance) using several
    cooling models.
    It provides injection profiles in energy and along the shock, radiative and
    adiabatic loss rates, optional leakage/advection mimics, and solvers for
    stationary/leaky/advection cases. Energies are in eV, lengths in cm, and
    times in seconds. The supplied ``ibs`` must already be initialized with a
    valid ``winds`` (and thus an ``orbit``), so it must be a physical
    ``IBS``/``IBS3D`` rather than ``IBS_norm``/``IBS3D_norm``. Coordinates of
    a physical IBS are barycentric, but the loss calculation deliberately uses
    star-relative and pulsar-relative *distances*: ``ibs.s_interp(..., 'r1')``
    for the stellar photon density in IC cooling, and
    ``ibs.s_interp(..., 'r')`` for the pulsar-to-IBS adiabatic length.

    Parameters
    ----------
    ibs : IBS or IBS3D
        IBS geometry at a chosen epoch (must have ``ibs.winds`` with an
        attached ``orbit``). Used for arc-length grid, angles, gamma,
        and distances needed by losses. 
    cooling : {'no', 'stat_apex', 'stat_ibs', 'stat_mimic',
               'leak_apex', 'leak_ibs', 'leak_mimic', 'adv'} or None, optional
        Cooling/evolution mode. A value outside this set (including ``None``)
        raises ``ValueError`` when :meth:`calculate` is called. See *Notes*
        for meanings.
    to_inject_e : {'pl', 'ecpl', 'secpl', 'bkpl'}, optional
        Energy part of the injection law: power law, exponential cutoff PL,
        or super-exponential cutoff PL. Default 'ecpl'.
    to_inject_theta : {'2d', '3d'}, optional
        Angular weighting along the curve: uniform ('2d') or ∝ sin{theta} ('3d').
        Default '3d'. (You can also restrict to |theta| < ``where_cut_theta``.)
    ecut : float, optional
        Cutoff energy for 'ecpl'/'secpl' [eV]. Default 1e12.
    ebr : float, optional
        Break energy for 'bkpl' [eV]. Default 1e12.
    n_e_cut : float, optional
        Cutoff energy index: e_cut_real = ecut * (1 [G]/ b)**n_e_cut. Default 0.
    p_e : float, optional
        Injection spectral index. Default 2.0.
    delta_p_e : float, optional
        Difference in spectral indexes for the 'bkpl'. Default 0.5
    norm_e : float, optional
        Injection normalization (particles/s or eV/s) .
    epow_norm_e : float, optional
        What moment of injection distribution to normalize:
            \int f_inj E^epow_norm_e dE
    beta_e : float, optional
        Super-exponential index for 'secpl'. Default 1.
    eta_a : float or None, optional
        Adiabatic-time scale factor. If None, set internally to 1e20 which
        effectively **disables** the adiabatic term in losses. Default None.
    eta_syn, eta_ic : float, optional
        Multipliers for synchrotron and inverse-Compton losses. Defaults 1.0.
    emin, emax : float, optional
        Injection energy bounds used for optional cutting [eV]. Defaults
        1e9 and 5.1e14.
    emin_grid, emax_grid : float, optional
        Energy range for the solver grids [eV]. Defaults 1e8 and 5.1e14.
    to_cut_e : bool, optional
        If True, set injection to zero outside [``emin``, ``emax``]. Default True.
    to_cut_theta : bool, optional
        If True, inject only for |θ| < ``where_cut_theta``. Default False.
    where_cut_theta : float, optional
        Angular cut (radians) if ``to_cut_theta`` is True. Default π/2.
    use_mimic_eta : bool, optional
        Whether to use the specially defined eta_a(s) when cooling='stat_mimic'.
        Default False
    el_boost_type : str, optional
        For recalculating the spectrum into co-moving frames. Whether to use
        the ``train of blobs'' (el_boost_type='blob') approximation, 
        with N'(E', mu') = D^-1 N(E), or a 'continuous flow' approximation with
        N'(E', mu') = Gamma D^-2 N(E) (el_boost_type='continuous').
        Default 'continuous'.
    el_transform : str, optional
        How to Lorentz-transform the spectra into co-moving frames. Can be:
            - 'iso': sets dN'/de' == dN/de (lab); e' == e.
            - 'avg': transforms the spectrum properly; then averages 
                dN'/de' (e', mu') over mu'.
            - 'forward': transforms the spectrum properly; then uses the value
                of dN'/de' (e', mu'(mu_LoS)).
        Default 'avg'.
            
        
    Attributes
    ----------
    ibs : IBS/IBS3D
        Supplied physical IBS snapshot. Its positions are barycentric, while
        ``r1`` and ``r`` remain the star-to-IBS and pulsar-to-IBS distances
        used by the loss calculation.
    orbit : Orbit
        Convenience reference to ``ibs.winds.orbit``.
    r_sp : float
        Star–pulsar separation at the IBS epoch [cm].
    eta_a, eta_syn, eta_ic : float
        Coefficients controlling adiabatic, synchrotron, and IC losses.
        Note that is cooling==`stat_mimic`, ``eta_a`` is scaled along the IBS.
    cooling, to_inject_e, to_inject_theta : str
        Selected transport solver and injection laws.
    ecut, ebr, n_e_cut, p_e, delta_p_e, beta_e, norm_e, epow_norm_e : float
        Stored injection-spectrum and normalization parameters.
    emin, emax, emin_grid, emax_grid : float
        Injection cut and electron-solver energy bounds [eV].
    to_cut_e, to_cut_theta : bool
        Flags for the energy and angular injection cuts; ``where_cut_theta``
        is the latter cut in radians.
    integral_f_deds : float
        Integral used to normalize :meth:`f_inject` to ``norm_e``.
    s_1d_dim : ndarray, shape (Ns,)
        Positive-arclength grid on the computed horn (2D) or reference arch at
        ``phi=0`` (3D), in cm.
    allowed_coolings : tuple of str
        Cooling-mode names accepted by :meth:`calculate`.
    e_vals : shape (Ne,) 
        The energies [eV] of electrons for the electron spectrum.
    e_vals_comov : shape (Ne_comov,) 
        The energies [eV] of electrons for the electron spectra in 
        comoving reference frames. Its length Ne_comov is calculated as
        to have the same nods per decade as e_vals (see above).
    smesh, emesh : shapes (n, Ne) 
        Results of np.meshgrid(s_1horn, e_vals, indexing='ij').
    dNe_deds_IBS_1horn : shape (n, Ne)
        The electron spectrum dNe/ds/de [1 / cm / eV] calculated on
        one horn (one arch) of the IBS.
    _vel, _f_inj, _edot : ndarray, shape (Ns, Ne)
        Bulk speed, injection rate, and loss rate on ``smesh, emesh`` for the
        computed one-arch solution.
    dNe_deds_IBS : shape (2n, Ne) for 2D IBS and (n_phi, n, Ne) for 
    3D IBS. 
        The electron spectrum dNe/ds/de [1 / cm / eV] calculated on
        the whole IBS. Obtained by copying, in the right order, the spectrum
        from one horn, because of the assumed axial symmetry.
    e2dNe_deds_IBS : shape (2n, Ne) for 2D IBS and (n_phi, n, Ne) for
    3D IBS. 
        electron "SED": e^2 * dNe_deds_IBS (see above) [eV / cm].
    dNe_deds_mid : shape (2n-1, Ne) for 2D IBS and (n_phi, n-1, Ne) for
    3D IBS. 
        The electron spectrum dNe_deds_IBS (see above) calculated in the
        IBS midpoints. Has units [1 / cm / eV].
    dNe_ds_mid : shape (2n-1,) for 2D IBS and (n_phi, n-1, ) for
    3D IBS. 
        The electron spectrum dNe_ds_IBS [1 / cm] defined as
        \int_{all_energies} dNe/ds/de * de.
    dNe_de_mid : shape (2n-1, Ne) for 2D IBS and (n_phi, n-1, Ne) for
    3D IBS. 
        The electron spectrum dNe_de [1 / eV]; for each midpoint of the IBS, 
        it is defined as: 
        dNe_de_i = dNe_deds_i * (length of the i-th interval of the arc). 
    dNe_de_mid_comov : shape (2n-1, Ne) for 2D IBS and (n_phi, n-1, Ne) for
    3D IBS. 
        The electron spectrum dNe_de [1 / eV], for each midpoint of the IBS
        is it dNe_de_mid, but transfered into a comoving reference frame. 
    e2dNe_de_mid : shape (2n-1, Ne) for 2D IBS and (n_phi, n-1, Ne) for
    3D IBS. 
        The electron spectrum "SED" defined as e^2 dNe_de_mid (see above).
        has units [eV].
    n_i_mid : shape (2n-1, ) for 2D IBS and (n_phi, n-1, ) for
    3D IBS. 
        The total number of electrons in each section of the IBS, defined
        as: n_i_mid = \int_{all_evergies} dNe_de_mid * de. Dimensionless.
    n_i_mid_comov : shape (2n-1, ) for 2D IBS and (n_phi, n-1, ) for
    3D IBS. 
        The total number of electrons in each section of the IBS, calculated
        from the co-moving spectrum of electrons. Physically, should 
        be = n_i_mid, but it is not guaranteed (though it was tested to be so).
    ntot : float 
        The total number of electrons on the IBS. Defined as 
        \sum_{all IBS sections} n_i_mid.
    ntot_comov : float
        The total number of electrons on the IBS calculated
        from the co-moving spectrum of electrons. Physically, should 
        be = ntot, but it is not guaranteed (though it was tested to be so).
    calculated : bool
        Whether the e-spec was calculated.

    Methods
    -------
    _check_and_set_ibs(), _normalize_injection()
        Validate the physical IBS input, select the one-arch grid, and build
        the injection normalization.
    effective_e_cut(spat_coord, type_coord='s')
        Local cutoff energy from the shock magnetic field.
    inject_over_theta(spat_coord, type_coord='s', force_no_spatial_cut=False)
        Spatial factor of the injection law, including the ``s``/``theta``
        Jacobian when appropriate.
    inject_over_e(spat_coord, e, type_coord='s')
        Energy factor of the injection law at the specified position.
    _f_inject_nonnormalized(...), f_inject(...)
        Unnormalized and normalized injection rates in ``(s,E)`` or
        ``(theta,E)`` coordinates.
    calculate_spec_stat(...), calculate_spec_leak(...), calculate_spec_adv()
        One-arch stationary, leaky-stationary, and advective transport
        solvers, respectively.
    _calculate_one_arch(), _set_solution_onto_ibs(), _calculate_comoving_e_spec()
        Internal assembly of the one-arch solution, full spatial grid, and
        optional comoving spectra.
    _up, _low, _up_mid, _low_mid : ndarray property
        Index arrays for the signed upper/lower 2D horns and their midpoint
        cells; unavailable for the 3D IBS.
    calculate(to_return=False, require_lorentz=True)
        Build the electron distribution on the IBS according to ``cooling``;
        mirrors one horn to the full two-horn array (or all arches of the IBS,
        in case of 3D IBS). Optionally returns the distribution and its energy grid.
    f_inject(spat_coord, e, type_coord='s', force_no_spatial_cut=False)
        Injection law in (s, E). Supports 's' or 'theta' as the spatial density.
    edot(s_, e_)
        Total electron energy loss rate dE/dt at (s, E) including synchrotron,
        IC, and optional adiabatic term.
    vel(s)
        Bulk flow speed along the IBS from the gamma(s) profile.
    analyt_adv_Ntot_self()
        Total number of electrons along the **upper** horn (integrated over E).
    analyt_adv_Ntot(s_1d, f_inj_integrated)
        Integral form for N_tot(s) given \int f_inject(s,E) dE.
    t_leakage(s, e), eta_flow_mimic(s)
        Leakage time and position-dependent adiabatic factor used by the
        transport approximations.
    dne_de_tot(comov=True, return_e_el=True), n_e(e1, e2, comov=True, epow=0)
        Total electron spectrum and its integrated moment over an energy band.
    index(e1, e2, comov=True)
        Effective power-law index of the IBS-integrated electron spectrum.
    peek(ax=None, to_label=True, show_many=True, **kwargs)
        Quick-look plots of E-SEDs, s * N(s), and apex cooling time.

    Notes
    -----
    **Cooling modes**
      - ``'no'`` : no cooling; distribution equals the injected one.
      - ``'stat_apex'`` : stationary; uses an IBS-averaged injection and apex losses.
      - ``'stat_ibs'`` : stationary; uses local injection and local losses.
      - ``'stat_mimic'`` : stationary; like 'stat_ibs' but scales adiabatic term
        via :meth:`eta_flow_mimic` to emulate advection. 
      - ``'leak_apex'`` / ``'leak_ibs'`` / ``'leak_mimic'`` : stationary with
        leakage term T(s,E) from :meth:`t_leakage`; 'apex' uses averaged injection,
        others use local. 'mimic' uses the same leakage form as 'ibs' but is
        intended to approximate advective escape.
      - ``'adv'`` : finite-difference solution of the advection–cooling transport
        equation along s (uses ``evolved_e_advection``).

    Adiabatic loss handling
        If ``eta_a`` is very large (>=1e10) the adiabatic loss term is effectively
        disabled in :func:`total_loss`. Setting ``eta_a=None`` at init enforces
        this behavior. 

    """
    def __init__(self, ibs: IBS, cooling=None, to_inject_e = 'ecpl',
                 to_inject_theta = '3d', 
                 ecut = 1.e12, p_e = 2., norm_e = 1.e37, epow_norm_e=0.,
                 beta_e=1,
                 ebr = 1.e12, delta_p_e = 0.5,
                 n_e_cut = 0.0,
                 eta_a = None, eta_syn = 1., eta_ic = 1.,
                 emin = 1e9, emax = 5.1e14, 
                 emin_grid=1e8, emax_grid=5.1e14,
                 el_boost_type='continuous',
                 el_transform='avg',
                 to_cut_e = True, 
                 to_cut_theta =  False, 
                 where_cut_theta = pi/2,
                 use_mimic_eta=False):
        """Store the physical IBS snapshot and configure injection/loss models."""
        self.calculated = False
        self.ibs = ibs # must contain ibs.winds 
        self.cooling = cooling
        self.allowed_coolings = ('no', 
                                 'stat_apex', 'stat_ibs', 'stat_mimic',
                                  'leak_apex', 'leak_ibs', 'leak_mimic',
                                 'adv')
        
        
        if eta_a  is None:
            self.eta_a = 1e20
        else:
            self.eta_a = eta_a # to scale adiabatic time

        self.eta_syn = eta_syn # to scale synchrotron losses
        self.eta_ic = eta_ic # to scale inverse compton losses
        
        self.to_inject_e = to_inject_e # injection function along energies
        self.to_inject_theta = to_inject_theta # injection function along theta
        self.p_e = p_e  # injection function spectral index
        self.ecut = ecut  # injection function cutoff energy for 'ecpl'/'secpl'
        self.ebr = ebr # break energy for 'bkpl'
        self.delta_p_e = delta_p_e # Gamma2 - Gamma1 for 'bkpl'
        self.n_e_cut = n_e_cut
        self.beta_e = beta_e # index for super-exponential cutoff PL
        self.norm_e = norm_e # injection function normalization
        self.epow_norm_e = epow_norm_e # what moment of the distr. function to normalize
        self.emin = emin  # minimum energy for the injection function
        self.emax = emax  # maximum energy for the injection function
        self.emin_grid = emin_grid  # minimum energy for e-energy grid
        self.emax_grid = emax_grid  # maximum energy for e-energy grid
        self.el_boost_type = el_boost_type
        self.el_transform = el_transform
        
        self.to_cut_e = to_cut_e # whether to leave only the part emin < e < emax
        self.to_cut_theta = to_cut_theta # whether to inject only at theta < where_cut_theta
        self.where_cut_theta = where_cut_theta # see above
        self.use_mimic_eta = use_mimic_eta
        
        self._check_and_set_ibs() #checks if there's right ibs and sets r_sp

        self.integral_f_deds = self._normalize_injection()

    def _check_and_set_ibs(self):
        """
        Checks if ibs contains ibs.winds and ibs.winds.orbit
        """
        try:
            self.orbit = self.ibs.winds.orbit
            self.r_sp = self.ibs.winds.orbit.r(self.ibs.t_forbeta)
        except:
            raise ValueError(""""Your ibs:IBS should contain ibs.winds""")
                             
        if self.ibs.ndim == 2:
            ### upper horn
            s_1d_dim = self.ibs.s[self.ibs.n : 2*self.ibs.n] 
        if self.ibs.ndim == 3:
            ### the arch corresponding to phi=0
            s_1d_dim = self.ibs.s[0, :]
        self.s_1d_dim = s_1d_dim
                             
    def _normalize_injection(self):
        """
        Calculates the integral of the (non-normalized) injection function 
        over spatial and energy coordinates. By the non-normalized inj. func.,
        we mean a multiplication:
            inject_over_theta(theta or s) * inject_over_e(theta or s, e)
        
        """
        _theta_helper = np.linspace(0., np.pi/2., 103)
        _e_helper = loggrid(self.emin_grid, self.emax_grid, 101)
        _tt, _ee = np.meshgrid(_theta_helper, _e_helper, indexing='ij')
        _f_inj_quarter = self._f_inject_nonnormalized(spat_coord = _tt, e = _ee, 
                            type_coord='theta', force_no_spatial_cut=True)
        _int_f_dtheta = trapezoid(_f_inj_quarter, _theta_helper, axis=0)
        _int_d_dtheta_de = trapz_loglog(_int_f_dtheta * _e_helper**self.epow_norm_e, _e_helper)    
        if self.ibs.ndim == 2:
            return _int_d_dtheta_de * 4.
        if self.ibs.ndim == 3:
            return _int_d_dtheta_de * 2.
        
    def effective_e_cut(self, spat_coord, type_coord='s'):
        """
        The real exponential cutoff energy used in the injection spectrum.
        Calculated as 
            ecut * (1 [G] / B_tot)^(n_e_cut).
        Parameters
        ----------
        spat_coord : float or np.ndarray of the shape (Ns,) or (Ns, ...)
            An arclength, `s`, to the points on IBS from the apex [cm]; or the
            angle of this archlength relative to the pulsar [rad] `theta`.
        type_coord : str, optional
            Which coordinate is `spat_coord`. The default is 's'.

        Returns
        -------
        res : float or np.ndarray of the shape (Ns,) or (Ns, ...)
            The cutoff energy [eV].

        """
        _b = self.ibs.s_interp(where = spat_coord, what = 'b', input_value=type_coord)
        res = self.ecut * (1.0 / _b)**self.n_e_cut
        return res
        

    def vel(self, s):
        """
        Velocity of a bulk motion along the shock.    
        Calculated from the bulk motion Lorentz factor.

        Parameters
        ----------
        s : np.ndarray
            The arclength from the apex to the point of interest [cm].
        Returns
        -------
        v : np.ndarray
        The velocity [cm/s].
    
        """
        _gammas = self.ibs.gma(s)
        return C_LIGHT * (beta_from_g(_gammas) + 1e-5)


    def edot(self, s_, e_, eta_adiab = None): 
        """
        The total energy loss function dE/dt [eV/s] for a single electron
        at the position s_ (in cm) from the apex and with energy e_ (in eV).

        Parameters
        ----------
        s_ : np.ndarray with the shape matching e_.
            The position(s) along the IBS from the apex [cm].
        e_ : np.ndarray with the shape matching s_.
            The energy(ies) of electrons [eV].
        eta_adiab : float or None, optional
            The value to use as an 'adiabatic' eta. If None, self.eta_a is used.

        Returns
        -------
        np.ndarray with the shape matching s_ and e_.
            The total energy loss function dE/dt [eV/s] for a single electron
            at the position s_ from the apex and with energy e_.

        """
        if eta_adiab is None:
            eta_adiab = self.eta_a
        eta_ic_eff = self.eta_ic
        if self.ibs.ndim == 3:
            eta_ic_eff *= self.ibs.s_interp(s_, 'soft_ph_abs')  
        return total_loss(ee = e_, 
                          B = self.ibs.s_interp(s_, 'b'), 
                          T_s = self.ibs.winds.star.T_s,
                          R_s=self.ibs.winds.star.R_s,
                          dist = self.ibs.s_interp(s_, 'r1'),
                          eta_flow = eta_adiab, 
                          eta_syn = self.eta_syn,
                          eta_IC = eta_ic_eff,
                          dist_ad = self.ibs.s_interp(s_, 'r'), 
                          # dist_ad = self.ibs.r_sp,
                          
                          )
    
    def inject_over_theta(self, spat_coord, type_coord='s', force_no_spatial_cut=False):
        """
        A spatial part of the injection function which is decomposed into
        f_inject = inject_over_theta(s or theta) * inject_over_e(s or theta, e).
        As the total injection function is normalized later, you can put anything 
        here: it is simply a functional dependence. Note also an ambiguity of
        such a decomposition.

        Parameters
        ----------
        spat_coord : float or np.ndarray of the shape (Ns,) or (Ns, ...)
            An arclength `s` to the points on IBS from the apex [cm] or the
            angle of this archlength relative to the pulsar [rad] `theta`.
        type_coord : str, optional
            Which coordinate is `spat_coord`. Can be either 's' or 'theta'. Note
            that depending on `type-coord`, either d Ndot /de/ds OR d Ndot /de/dtheta
            will be returned. The default is 's'.
        force_no_spatial_cut : bool, optional
            Whether to ignore the argument ElectronsOnIBS.to_cut_theta even
            if to_cut_theta=True. Default False.

        Raises
        ------
        ValueError
            If type_coord is not in ('s, 'theta'). 
            If to_inject_theta is not in ('2d', '3d').

        Returns
        -------
        thetas_part : float or np.ndarray of the shape (Ns,) or (Ns, ...)
            A spatial part of the decomposition of the injection function.

        """
        if type_coord == 's':
            thetas_here = self.ibs.s_interp(spat_coord, what = 'theta')
        elif type_coord == 'theta':
            thetas_here = spat_coord
        else:
            raise ValueError('`type_coord` can be only one of: {`s`, `theta`}.')
        
        if self.to_inject_theta == '2d':
            thetas_part = 0.*thetas_here + 1. # uniform along theta
        elif self.to_inject_theta == '3d':
            thetas_part = np.abs(sin(thetas_here)) # \propto sin(th) how it should be in 3d
        else:
            raise ValueError("I don't know this `to_inject_theta`. It should be {'2d', '3d'}.")
            
        if type_coord == 's':
            ds_dthetas_here =  self.ibs.s_interp(spat_coord,
                                                 what = 'ds_dtheta')
            thetas_part /= ds_dthetas_here
            
        if self.to_cut_theta and not force_no_spatial_cut:
            thetas_part[(np.abs(thetas_here) >= self.where_cut_theta)] = 0.
        return thetas_part 
       
    def inject_over_e(self, spat_coord, e, type_coord='s',):
        """
        An energies part of the injection function which is decomposed into
        f_inject = inject_over_theta(s or theta) * inject_over_e(s or theta, e).
        As the total injection function is normalized later, you can put anything 
        here: it is simply a functional dependence. Note also an ambiguity of
        such a decomposition.

        Parameters
        ----------
        spat_coord, type_coord : see docstrings for `inject_over_theta` or 
            `f_inject`.
        e : float or np.ndarray of the shape (Ne,) or (Ns, Ne)
            Energies of electrons [eV].

        Raises
        ------
        ValueError
            If `to_inject_e` is not in ('pl', 'ecpl', 'secpl', 'bkpl').

        Returns
        -------
        e_part : TYPE
            An energies part of the decomposition of the injection function.

        """
        if self.to_inject_e == 'pl':
            e_part = pl(e, ind=self.p_e, norm=1)
        elif self.to_inject_e == 'ecpl':
            ecut_eff = self.effective_e_cut(spat_coord=spat_coord, type_coord=type_coord)
            e_part = ecpl(e, ind=self.p_e, ecut=ecut_eff, norm=1.)
        elif self.to_inject_e == 'secpl':
            ecut_eff = self.effective_e_cut(spat_coord=spat_coord, type_coord=type_coord)
            e_part = secpl(e, ind=self.p_e, ecut=ecut_eff, norm=1.,
                          beta_e = self.beta_e)
        elif self.to_inject_e == 'bkpl':
            e_part = bkpl(e, g1 = self.p_e, g2 = self.p_e + self.delta_p_e,
                          ebr=self.ebr, norm=1.)
        else:
            raise ValueError("I don't know this to_inject_e. It should be pl or ecpl or secpl.")
                    
        if self.to_cut_e:
            mask = (e < self.emin) | (e > self.emax)
            e_part = np.where(mask, 0.0, e_part)
        return e_part 

    def _f_inject_nonnormalized(self, spat_coord, e, type_coord='s', 
                                force_no_spatial_cut=False): 
        """
        Same as the method `f_inject` (see further) but not normalized
        for norm_e.  Purely 
            inject_over_theta(theta or s) * inject_over_e(theta or s, e).

        """

        thetas_part = self.inject_over_theta(spat_coord=spat_coord, 
                                             type_coord=type_coord,
                            force_no_spatial_cut=force_no_spatial_cut)
        e_part = self.inject_over_e(spat_coord=spat_coord, e=e, 
                                        type_coord=type_coord)
        result = thetas_part * e_part 
        return result

    def f_inject(self, spat_coord, e, type_coord='s', force_no_spatial_cut=False): 
        """
        An injection function at the position  `spat_coord` (arclength s or angle theta)
        from the apex and with energy e (in eV).
        Essentially it is (d N_injected / dt ) / de / d X
        where X is eitehr `theta` or `s`, specified by `type_coord`.
        The function is normalized to self.norm_e: the total number
        of injected particles per second in the whole 4pi steradian should be
        = norm_e. The function is assumed
        to be decomposed into A(X) * B(X, e). 
        A(X) is given by `inject_over_theta`, while B(X, e) by `inject_over_e`.
        
        
        Inputs support numpy broadcasting rules.

        Parameters
        ----------
        spat_coord : float or np.ndarray of the shape (Ns,) or (Ns, Ne)
            An arclength `s` to the points on IBS from the apex [cm] or the
            angle of this archlength relative to the pulsar [rad] `theta`.
        e : float or np.ndarray of the shape (Ne,) or (Ns, Ne)
            Energies of electrons [eV].
        type_coord : str, optional
            Which coordinate is `spat_coord`. Can be either 's' or 'theta'. Note
            that depending on `type-coord`, either d Ndot /de/ds OR d Ndot /de/dtheta
            will be returned, and they have different dimensions.
            The default is 's'.
        force_no_spatial_cut : bool, optional
            Whether to ignore the argument ElectronsOnIBS.to_cut_theta even
            if to_cut_theta=True. Default False.

        Returns
        -------
        float or np.ndarray
            The injection function at the position spat_coord from the apex
            and with energy e.

        """

        result = self._f_inject_nonnormalized(spat_coord=spat_coord, e=e,
            type_coord=type_coord, force_no_spatial_cut=force_no_spatial_cut)
        result *= self.norm_e / self.integral_f_deds
        if self.ibs.ndim == 3:
            result /= float(self.ibs.n_phi)
        return result


    def analyt_adv_Ntot_self(self, epsrel=1e-6):
        r"""Evaluate the energy-integrated A.8 normalization along one horn.

        With q(s) = integral f_inject(s, E) dE, the required integral is
        N(s) = integral_0^s q(s') / v(s') ds'. For the IBS velocity law
        Gamma(s) = 1 + a*s, substitute s = L*u**2, where L is the horn length.
        Writing k = a*L gives the regular Jacobian

            ds / v = 2*L*(1 + k*u**2) / (c*sqrt(k)*sqrt(2 + k*u**2)) du.

        Its apex limit is finite, including for nonzero q(0). Thus neither
        a numerical 0/0 nor the velocity floor in ``vel`` enters this integral.
        Adaptive quadrature is split at the spatial interpolation knots and
        injection cutoff. The energy integral retains the existing log grid.

        Parameters
        ----------
        epsrel : float, optional
            Relative tolerance for the spatial quadrature, default 1e-6.

        Returns
        -------
        np.ndarray of shape (Ns,)
            The total number of electrons in a point
              on the IBS.

        Raises
        ------
        ValueError
            If the horn has no outward acceleration (Gamma_max <= 1).
            Zero velocity everywhere does not admit this advective solution.
        """
        s_values = np.asarray(self.s_1d_dim, dtype=float)
        if np.any(~np.isfinite(s_values)) or np.any(s_values < 0):
            raise ValueError("A.8 requires finite, nonnegative horn arclengths.")
        length = np.max(s_values)
        if length == 0:
            return np.zeros_like(s_values)
        # Use the actual, possibly quenched Gamma_max of the normalized IBS.
        # Form Gamma-1 directly to avoid subtractive cancellation near the apex.
        k = (self.ibs.ibs_n.gamma_max - 1.0) * length / self.ibs.s_max_g
        if not np.isfinite(k) or k <= 0:
            raise ValueError("A.8 requires Gamma_max > 1 and positive s_max_g; "
                             "zero flow has no finite advective normalization.")

        e_vals = loggrid(self.emin_grid, self.emax_grid, 201)

        def integrand(u):
            s = length * u**2
            q = trapz_loglog(self.f_inject(np.full_like(e_vals, s), e_vals),
                            e_vals, axis=-1)
            jacobian = (2.0 * length / (C_LIGHT * np.sqrt(k))
                        * (1.0 + k*u**2) / np.sqrt(2.0 + k*u**2))
            return float(q * jacobian)

        knots = np.unique(np.r_[0.0, s_values])
        if self.to_cut_theta:
            def cutoff(s):
                return float(np.abs(self.ibs.s_interp(s, 'theta'))
                             - self.where_cut_theta)

            if cutoff(0.0) < 0 < cutoff(length):
                s_cut = brentq(cutoff, 0.0, length)
                knots = np.unique(np.r_[knots, s_cut])

        u_knots = np.sqrt(knots / length)
        increments = [quad(integrand, lo, hi, epsabs=0.0, epsrel=epsrel)[0]
                      for lo, hi in zip(u_knots[:-1], u_knots[1:])]
        cumulative = np.r_[0.0, np.cumsum(increments)]
        return cumulative[np.searchsorted(knots, s_values)]
        
    
    def analyt_adv_Ntot(self, s_1d, f_inj_integrated):
        """
        The total number of electrons on the IBS at
        the arclength s_1d (in cm) from the apex,
        given the injection function integrated over energies
        f_inj_integrated (in 1/s/cm), i.e.
        f_inj_integrated(s) = \int f_inject(s, e) de.
        If f1(s) = \int f_inject(s, e) de, then
        Ntot(s) = \int_0^s f1(s') / v(s') ds', where v(s) is the bulk
        motion velocity along the IBS.

        Parameters
        ----------
        s_1d : float | np.ndarray (i think?..)
            Arclength from the apex to the point of interest [cm].
        f_inj_integrated : np.ndarray of shape (Ns,)
            The e-integrated injection function at the points s_1d [1/s/cm].

        Returns
        -------
        res : np.ndarray of shape (Ns,)
            N_tot(s_1d).

        """
        ### s [cm] and f_inj_integrated --- 1-dimensional
        gammas = self.ibs.gma(s = s_1d)
        vs_ = beta_from_g(gammas) * C_LIGHT
        res = cumulative_trapezoid(f_inj_integrated / vs_, s_1d, initial=0)+1e10
        return res
    
    def t_leakage(self, s, e):
        """
        The leakage time function T [s] for a single electron
        as to simulate the advection equation. Defined as
        Ntot(s) / v(s) / (dNtot/ds), where Ntot(s) is the total number
        of electrons on the IBS horn at the arclength s from the apex,
        and v(s) is the bulk motion velocity along the IBS.

        Parameters
        ----------
        s : np.ndarray with the shape matching e
            Arclength from the apex to the point of interest [cm].
        e : np.ndarray with the shape matching s
            Electron energies [eV].

        Returns
        -------
        np.ndarray with the shape matching s and e
            T_leak_mimic(s, e) [s].

        """
        f_ = self.f_inject(spat_coord=s, e=e, type_coord='s')
        f_integrated = trapz_loglog(f_, e, axis=-1)
        _s_1d = s[:, 0] # in cm
        Ntot = ElectronsOnIBS.analyt_adv_Ntot(self, s_1d = _s_1d,
                                              f_inj_integrated = f_integrated)
        gammas = self.ibs.gma(s = _s_1d)
        betas = beta_from_g(gammas)
        res = 1. /C_LIGHT * Ntot / np.gradient(Ntot, _s_1d, edge_order=2)/betas
        tleak = res[:,None] * s / (1e-17 + s)
        return np.maximum(1e-1, tleak)
    
    def eta_flow_mimic(self, s):
        """eta_flow(s) for testing. Defined so that eta_flow(s)*dorb/c_light =
        = time of the bulk flow from apex to s = s.
        
        s in [cm]

        """
        _ga = self.ibs.gamma_max - 1.
        s_max_g_dimless = self.ibs.ibs_n.s_max_g 
        _x = _ga * s / s_max_g_dimless / self.r_sp
        x1 = 1 + _x
        res_ = s_max_g_dimless / _ga**2 *( (x1**2 - 1.)**0.5 - np.log(x1 + (x1**2 - 1.)**0.5) )
        floor_eta_a_ = 1e-3
        res_[res_ < floor_eta_a_] = floor_eta_a_
        return res_ * s / self.ibs.s_interp(s, 'r')
    
    def calculate_spec_stat(self, e=None, cooling_type='stat_ibs'):
        """Solve the stationary one-arch transport problem on an energy grid."""
        allowed_types = ('stat_apex', 'stat_ibs', 'stat_mimic')
        if cooling_type not in allowed_types:
            raise ValueError(f"`cooling_type` should be one of: {allowed_types}.")
        if e is None:
            e = loggrid(self.emin_grid, self.emax_grid, 101)
        smesh, emesh = np.meshgrid(self.s_1d_dim, e, indexing = 'ij')
        if self.use_mimic_eta:
            eta_fl_new = self.eta_flow_mimic(smesh) * self.eta_a
        else:
            eta_fl_new = self.eta_a
            
        f_inj_se = self.f_inject(smesh, emesh,)
        edots_se = self.edot(smesh, emesh, eta_fl_new)
        dNe_deds_IBS = np.zeros((self.s_1d_dim.size, e.size))
        
        if cooling_type == 'stat_apex':
            f_inj_av = trapezoid(f_inj_se, self.s_1d_dim, axis=0) / np.max(self.s_1d_dim)
            _stat_apex_dndeds = stat_distr(e, f_inj_av, edots_se[0, :])
            dNe_deds_IBS = np.array([_stat_apex_dndeds for _i in range(self.s_1d_dim.size)])
        if cooling_type in ('stat_ibs', 'stat_mimic'):
            dNe_deds_IBS = stat_distr(e, f_inj_se, edots_se)

        if cooling_type in ('stat_mimic', ):
            ntot = trapz_loglog(dNe_deds_IBS, e, axis=-1)
            dNe_deds_IBS *= (self.analyt_adv_Ntot_self() / ntot)[:, None]
        
        return dNe_deds_IBS, e, smesh, emesh
    
    def calculate_spec_leak(self, e=None, cooling_type='leak_ibs'):
        """Solve the one-arch stationary transport problem with leakage."""
        allowed_types = ('leak_apex', 'leak_ibs', 'leak_mimic')
        if cooling_type not in allowed_types:
            raise ValueError(f"`cooling_type` should be one of: {allowed_types}.")
        if e is None:
            e = loggrid(self.emin_grid, self.emax_grid, 101)
        smesh, emesh = np.meshgrid(self.s_1d_dim, e, indexing = 'ij')

        f_inj_se = ElectronsOnIBS.f_inject(self, smesh, emesh)
        edots_se = ElectronsOnIBS.edot(self, smesh, emesh)
        dNe_deds_IBS = np.zeros((self.s_1d_dim.size, e.size))
        ts_leak = ElectronsOnIBS.t_leakage(self, smesh, emesh)

        for i_s in range(self.s_1d_dim.size):
            if cooling_type == 'leak_ibs':
                dNe_deds_IBS[i_s, :] = stat_distr_with_leak(Es = e,
                    Qs = f_inj_se[i_s, :], Edots = edots_se[i_s, :], Ts = ts_leak[i_s, :],
                    mode = 'analyt')
            if cooling_type == 'leak_apex':
                f_inj_av = trapezoid(f_inj_se, self.s_1d_dim, axis=0) / np.max(self.s_1d_dim)
                dNe_deds_IBS[i_s, :] = stat_distr_with_leak(Es = e,
                    Qs = f_inj_av, Edots = edots_se[0, :], Ts = ts_leak[0, :])
            if cooling_type == 'leak_mimic':
                dNe_deds_IBS[i_s, :] = stat_distr_with_leak(Es = e,
                    Qs = f_inj_se[i_s, :], Edots = edots_se[i_s, :], 
                    Ts = ts_leak[i_s, :], mode = 'analyt') 
        return dNe_deds_IBS, e, smesh, emesh
    
    def calculate_spec_adv(self):
        """Solve the one-arch advection--cooling transport problem."""
        edot_func = lambda s_, e_: self.edot(s_, e_)
        f_inject_func = lambda s_, e_: self.f_inject( s_, e_)
        vel_func = lambda s_: self.vel(s_)
        
        dNe_deds_IBS, e_vals = evolved_e_advection(s_ = self.s_1d_dim,
            edot_func=edot_func, f_inject_func=f_inject_func, 
            tot_loss_args=(), f_args=(), vel_func=vel_func, v_args=(),
            emin_grid=self.emin_grid, emax_grid=self.emax_grid,)
        smesh, emesh = np.meshgrid(self.s_1d_dim, e_vals, indexing = 'ij')
        return dNe_deds_IBS, e_vals, smesh, emesh
    
    def _calculate_one_arch(self):
        """
        Calculates the electron spectrum on the one arch of the IBS. 
        
        The spectrum calculated
        here is NOT suitable for immediate SED calculation, as it represents
        dNe/ds/de and has unit [1 / length / energy]. To get a normal 
        dNe/de [1 / energy] in each segment of the IBS, it needs to be further
        multiplied by ds_i. Ah well, formally, it needs to be integrated. 
        This is done in '_set_solution_onto_ibs'.
        
        Sets attributes: e_vals, smesh, emesh, dNe_deds_IBS_1horn.
        
        """

        if self.cooling not in self.allowed_coolings:
            raise ValueError(f"""cooling should be one of these options:{self.allowed_coolings},
                             \nbut the value cooling={self.cooling} was given.""")
        
        if self.cooling == 'no':
            e_vals = loggrid(self.emin_grid, self.emax_grid, 301)
            smesh, emesh = np.meshgrid(self.s_1d_dim, e_vals, indexing = 'ij')
            dNe_deds_IBS = ElectronsOnIBS.f_inject(self, smesh, emesh)
            
        elif self.cooling in ('stat_apex', 'stat_ibs', 'stat_mimic'):
            dNe_deds_IBS, e_vals, smesh, emesh = self.calculate_spec_stat(e=None, cooling_type=self.cooling)
                
        elif self.cooling in ('leak_apex', 'leak_ibs', 'leak_mimic'):
            dNe_deds_IBS, e_vals, smesh, emesh = self.calculate_spec_leak(e=None, cooling_type=self.cooling)

        elif self.cooling == 'adv':
            dNe_deds_IBS, e_vals, smesh, emesh = self.calculate_spec_adv()
        else:
            raise ValueError('I don\'t know this `cooling`!')

        self.e_vals = e_vals
        self.smesh, self.emesh = smesh, emesh
        self.dNe_deds_IBS_1horn = dNe_deds_IBS
        
    def _set_solution_onto_ibs(self):
        """Map the one-arch solution to IBS cells and form segment spectra."""
        # we fill the 2nd horn with the values 
        # from the 1st horn
        self._vel = ElectronsOnIBS.vel(self, s=self.smesh)
        self._f_inj = ElectronsOnIBS.f_inject(self, self.smesh, self.emesh)
        self._edot = ElectronsOnIBS.edot(self, self.smesh, self.emesh)
        
        dNe_deds = self.dNe_deds_IBS_1horn
        if self.ibs.ndim == 2:
            dNe_deds_IBS_2horns = np.zeros((self.ibs.s.size, self.e_vals.size ))
            dNe_deds_IBS_2horns[:self.ibs.n, :] = -dNe_deds[::-1, :] # in reverse order from s=smax to ~0
            dNe_deds_IBS_2horns[self.ibs.n : 2*self.ibs.n, :] = dNe_deds        
            self.dNe_deds_IBS = dNe_deds_IBS_2horns
        if self.ibs.ndim == 3:
            self.dNe_deds_IBS = np.array([dNe_deds for _i in range(self.ibs.n_phi)])
            
        self.e2dNe_deds_IBS = self.dNe_deds_IBS * (self.e_vals**2)[..., :]
        self.dNe_deds_mid = 0.5 * (self.dNe_deds_IBS[..., 1:, :] + self.dNe_deds_IBS[..., :-1, :])
        self.dNe_ds_mid = trapz_loglog(self.dNe_deds_mid, self.e_vals, axis=-1)
        self.dNe_de_mid = np.abs(self.dNe_deds_mid * self.ibs.ds[..., None])
        self.e2dNe_de_mid =  np.abs(self.dNe_de_mid) * (self.e_vals**2)[..., :]
        self.dNe_de_tot = np.sum(self.dNe_de_mid, axis=tuple(range(self.dNe_de_mid.ndim-1)))
        self.n_i_mid = trapz_loglog(np.abs(self.dNe_de_mid),
                                        self.e_vals, axis=-1) 
        self.ntot = np.sum(self.n_i_mid) 
        
    def _e_vals_comov(self, e_lab, g):
        beta_v_ = beta_from_g(g)
        emi_co = np.min(e_lab) * np.min(g * (1.0 - beta_v_))
        ema_co = np.max(e_lab) * np.max(g * (1.0 + beta_v_))
        needed_len = int(len(e_lab) * np.log10(ema_co / emi_co) / 
                         np.log10(np.max(e_lab) / np.min(e_lab)))
        e_comov = np.geomspace(emi_co, ema_co, needed_len)
        return e_comov
        
    def _calculate_comoving_one_zone(self, _e_vals, _dNede, _g, e_comov):
        if self.el_transform == 'avg':
            _, dn_comov_ = lor_trans_e_spec_iso(E_lab=_e_vals,
                                             dN_dE_lab=_dNede,
                                             gamma=_g,
                                             E_comov=e_comov,
                                             transform_type=self.el_boost_type)
        else:
            raise ValueError('in _calculate_comoving_one_zone, el_transform',
                             'should be only avg or forward')
        return dn_comov_
    
    def _calculate_comoving_e_spec_aux(self):
        """
        Calculate e-spectrum in the co-moving reference frame on the 
        extended grid of e-energies.
        """
        if self.ibs.ndim == 2:
            g_unique, dNe_de_unique = self.ibs.g_mid, self.dNe_de_mid
        if self.ibs.ndim == 3:
            g_unique, dNe_de_unique = self.ibs.g_mid[0, :], self.dNe_de_mid[0, :, :]
            
        if self.el_transform == 'iso':
            return self.e_vals, dNe_de_unique
        mu_los_primes = np.cos(vector_angle(self.ibs.unit_los, 
                                            self.ibs.unit_beta_mid,
                                            vec_beta=self.ibs.vec_beta_mid,
                                            lor_trans=True))
        e_comov = self._e_vals_comov(self.e_vals, self.ibs.g_mid)
        
        if self.el_transform == 'forward' and self.ibs.ndim == 3:
            dNe_de_mid_comov = np.zeros((self.ibs.n_phi, g_unique.size, e_comov.size))
            for i_f in range(self.ibs.n_phi):
                for i_s in range(self.ibs.n-1):
                    _, dNe_de_mid_comov[i_f, i_s, :] = lor_trans_e_spec_aniso(
                                                    self.e_vals, self.dNe_de_mid[i_f, i_s, :],
                                                    gamma=self.ibs.g_mid[i_f, i_s], 
                                                    mu_prime=mu_los_primes[i_f, i_s],
                                                    transform_type=self.el_boost_type,
                                                    E_comov=e_comov,
                                                )
            return e_comov, dNe_de_mid_comov
                    
        dNe_de_mid_comov_unique = np.zeros((g_unique.size, e_comov.size))


        for i_s, g in enumerate(g_unique):
            dNe_de_mid_comov_unique[i_s, :] = self._calculate_comoving_one_zone(
                                            _e_vals=self.e_vals,
                                            _dNede=dNe_de_unique[i_s, :],
                                            _g = g,
                                            e_comov=e_comov)
        if self.ibs.ndim == 2:
            dNe_de_mid_comov = dNe_de_mid_comov_unique
        if self.ibs.ndim == 3:
            dNe_de_mid_comov = np.array([dNe_de_mid_comov_unique for _i in range(self.ibs.n_phi)])
        return e_comov, dNe_de_mid_comov
        
    def _calculate_comoving_e_spec(self):            
        e_comov, dNe_de_mid_comov = self._calculate_comoving_e_spec_aux()
        self.dNe_de_mid_comov = dNe_de_mid_comov
        self.e_vals_comov = e_comov
        self.n_i_mid_comov = trapz_loglog(np.abs(self.dNe_de_mid_comov),
                                        e_comov, axis=-1) 
        self.dNe_de_tot_comov = np.sum(self.dNe_de_mid_comov, axis=tuple(range(self.dNe_de_mid_comov.ndim-1)))
        self.ntot_comov = np.sum(self.n_i_mid_comov)

    def calculate(self, to_return=False, require_lorentz=True):
        """
        Calculates the electron spectrum on the IBS.
        Sets the attributes: 
            self._vel (vel calculated at s_mesh),
            self._f_inj (f_inj calculated at s_mesh x e_mesh),
            self._edots (edot calculated at s_mesh x e_mesh),
            self.dNe_deds_IBS (dNe/dsde calculated at s_mesh x e_mesh),
            self.e_vals (energy grid),
            self.dNe_deds_mid (same as dNe_deds_IBS but at midpoints of s-grid),
            self.dNe_ds_mid (tot number of e at midpoints, 1/cm),
            self.dNe_de_mid (e-spec for every segmens at midpoints, 1/eV).
            self.n_i_mid (total number of e in each segment of the IBS),
            self.ntot (tot number of e on the IBS),
            and parameters into the comoving frames:
            self.e_vals_comov,
            self.dNe_de_mid_comov.
            self.n_i_mid_comov,
            self.ntot_comov.

        Parameters
        ----------
        to_return : bool, optional
            Whether to return dNe_deds_IBS_2horns and e_vals.
              The default is False.

        Raises
        ------
        ValueError
            If `cooling` is not recognized.

        Returns
        -------
        dNe_deds_IBS_2horns : np.ndarray of shape (Ns, Ne)
            The electron spectra dNe/deds on the grid self.ibs.s 
            and on a grid of energies evals between emin_grid and emax_grid,
            [1/cm/eV].
        e_vals : TYPE
            The grid of energies [eV].

        """
        self._calculate_one_arch()
        self._set_solution_onto_ibs()
        if require_lorentz:
            self._calculate_comoving_e_spec()
        self.calculated = True
        if to_return:
            return self.e_vals, self.dNe_deds_IBS
        
    @property
    def _up(self):
        """
        Aux function for indexes on the upper IBS horn:
            e.g. self.dNe_deds_IBS[self._up, :] gives you the dNe/dsde on
            the upper horn (incl zero).
        """
        if self.ibs.ndim == 2:
            return np.where(self.ibs.theta >= 0)[0]
        else:
            raise NotImplementedError("'up'  is not defined for a 3D IBS.")
    
    @property
    def _low(self):
        """
        Aux function for indexes on the lower IBS horn:
            e.g. self.dNe_deds_IBS[self._low, :] gives you the dNe/dsde on
            the lower horn (without zero).
        """
        if self.ibs.ndim == 2:
            return np.where(self.ibs.theta < 0)[0]
        else:
            raise NotImplementedError("'low'  is not defined for a 3D IBS.")

    @property
    def _up_mid(self):
        """
        Aux function for indexes on the upper IBS horn midpoints:
            e.g. self.dNe_deds_mid[self._up_mid, :] gives you the dNe/dsde on
            the upper horn midpoints (incl zero).
        """
        if self.ibs.ndim == 2:
            return np.where(self.ibs.theta_mid >= 0)[0]
        else:
            raise NotImplementedError("'up_mid'  is not defined for a 3D IBS.")
    
    @property
    def _low_mid(self):
        """
        Aux function for indexes on the lower IBS horn midpoints:
            e.g. self.dNe_deds_mid[self._low_mid, :] gives you the dNe/dsde on
            the lower horn midpoints (without zero).
        """
        if self.ibs.ndim == 2:
            return np.where(self.ibs.theta_mid < 0)[0]
        else:
            raise NotImplementedError("'low_mid'  is not defined for a 3D IBS.")
            
    def dne_de_tot_calculate(self, comov=True, return_e_el=True):
        """
        The total dNe/de, summed over the IBS. 

        Parameters
        ----------
        comov : bool, optional
            Whether to sum over the spectra in co-moving frames. 
            The default is True.
        return_e_el : bool, optional
            Whether to return additionally the e-grid. The default is True.

        Raises
        ------
        ValueError
            If `comov`==True, but the spectrum was calculated only in a lab 
            frame.

        Returns
        -------
        np.ndarray (Ne,)
            The total electron spectrum.

        """
        try:
            _ = self.dNe_de_mid_comov
        except:
            raise ValueError("`comov=True` was required in `dne_de_tot`, but the spec was calculated only in a lab frame.")
        if self.ibs.ndim == 2:
            if comov:
                _dne_de_tot = np.sum(self.dNe_de_mid_comov, axis=0)
                e_to_use = self.e_vals_comov
            else:
                _dne_de_tot = np.sum(self.dNe_de_mid, axis=0)
                e_to_use = self.e_vals
        if self.ibs.ndim == 3:
            if comov:
                _dne_de_tot = np.sum(self.dNe_de_mid_comov, axis=(0, 1))
                e_to_use = self.e_vals_comov
            else:
                _dne_de_tot = np.sum(self.dNe_de_mid, axis=(0, 1))
                e_to_use = self.e_vals
        if return_e_el:
            return _dne_de_tot, e_to_use
        return _dne_de_tot
    
    def n_e(self, e1, e2, comov=True, epow=0):
        """
        A number of electrons in a band [e1, e2], defined as
        \int_e1^e2 dn/de e^epow de. In case epow=0, it is indeed a number of 
        particles, and if epow=1 it is a total energy of electrons.

        Parameters
        ----------
        e1 : float
            Low electron energy [eV].
        e2 : float
            High electron energy [eV].
        comov : bool, optional
            Whether to sum over the spectra in co-moving frames. 
            The default is True.
        epow : float, optional
            Which moment of dN/de to integrate. epow=0 gives the number of
            electrons in [e1, e2]; epow=1 gives energy [erg].
            The default is 0.

        Raises
        ------
        ValueError
            If the spectrum of electrons was not calculated.

        Returns
        -------
        float
            The number of particles [erg^epow].

        """
        if not self.calculated:
            raise ValueError("To calculate the number of electrons, the spectrum should be calculated first.")
        _dne_de_tot, e_to_use = self.dne_de_tot(comov=comov, return_e_el=True)
        _mask = np.logical_and(e_to_use >= e1/1.2, e_to_use <= e2*1.2)
        _good = _mask & np.isfinite(_dne_de_tot)
        _dne_de_tot = (_dne_de_tot / u.eV).to("1/erg").value
        _E = loggrid(e1, e2, n_dec = 23) # eV
        _E_erg = (_E * u.eV).to("erg").value # erg
        dnde_here = interplg(_E, 
                            e_to_use[_good], 
                            _dne_de_tot[_good],
                            fill_value=(np.log10(_dne_de_tot[_good][0]),
                                        np.log10(_dne_de_tot[_good][-1])),
                            bounds_error=False,) 
                                
        return trapz_loglog(dnde_here * _E_erg**epow, _E_erg)  # [erg^epow]
    
    def index(self, e1, e2, comov=True):
        """
        Effective power-law index of the electron spectrum between e1 and e1.
        The data of log(dNtot/de) VS log(e) is fitted with a linear function,
        and a coefficient is returned.

        Parameters
        ----------
        e1 : float
            Low electron energy [eV].
        e2 : float
            High electron energy [eV].
        comov : bool, optional
            Whether to sum over the spectra in co-moving frames. 
            The default is True.

        Returns
        -------
        ind_ : float
            The effective index for the electron population between [e1, e2].

        """
        _dne_de_tot, e_to_use = self.dne_de_tot(comov=comov, return_e_el=True)
        _mask = np.logical_and(e_to_use >= e1/1.2, e_to_use <= e2*1.2)
        _good = _mask & np.isfinite(_dne_de_tot)
        ind_ = index_simple(_dne_de_tot[_good],
                            e_to_use[_good])
        return ind_
            

    def peek(self, ax=None, 
             to_label=True,
            show_many = True,
            **kwargs):
        """
        Quick look at the results of calculation.
        Plots the electron SED at the apex-averaged (over s) and
        at several positions on the IBS, and the total number of electrons
        on the IBS horn as a function of arclength from the apex.
        Also plots the cooling time at the apex as a function of energy.

        Parameters
        ----------
        ax : ax object of pyplot, optional
            Axis to draw on. Either None (then they are
              created), or axes with at least 1 row and 3 columns.
                The default is None.
        to_label : bool, optional
            Whether to show legends on axes 0 and 1. 
            The default is True.
        show_many : bool, optional
            Whether to show e-SEDs for several points at the IBS
            in addition to the IBS-averages e-SED.
              The default is True.
        **kwargs : 
            additional arguments, used simultaneously 
              on axes 0 and 1.

        Raises
        ------
        ValueError
            If the electron spectrum is not calculated yet.

        """
    
        if ax is None:
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 3, figsize=(8, 6))    

        if self.dNe_deds_IBS is None or self.e_vals is None:
            raise ValueError("You should call `calculate()` first to set dNe_deds_IBS and e_vals")
        
        if self.ibs.ndim == 2:
            Ne_tot_s = trapz_loglog(self.dNe_de_mid, self.e_vals, axis=-1)
            sed_e_up = self.e2dNe_de_mid[self._up_mid, :]
            edot_avg = np.average(self._edot, axis=0) 
            s_mid_ = self.ibs.s_mid
        if self.ibs.ndim == 3:
            Ne_tot_s_phi = trapz_loglog(self.dNe_de_mid, self.e_vals, axis=-1)
            Ne_tot_s = np.sum(Ne_tot_s_phi, axis=0)
            sed_e_up = np.sum(self.e2dNe_de_mid, axis=0)
            edot_avg = np.average(self._edot, axis=0)
            s_mid_ = self.ibs.s_mid[0]
        
        sed_e_up[~np.isfinite(sed_e_up)] = np.nan
        e_sed_averageS = np.nanmean(sed_e_up, axis=0)

        ax[0].plot(self.e_vals, e_sed_averageS, label=f'{self.cooling}', **kwargs)
        ax[1].plot(s_mid_,
                   Ne_tot_s,  label=f'{self.cooling}', **kwargs)


        if show_many:
            _n = self.ibs.n-1
            for i_s in (
                        int(_n * 1/7),
                        int(_n * 1/2),
                        int(_n * 6/7)
                        ):
                if self.ibs.ndim==2:
                    label_s = fr"{self.cooling}, $s = {((s_mid_[self._up_mid])[i_s] / self.ibs.s_max_cm) :.2f} s_\mathrm{{max}}$"
                if self.ibs.ndim==3:
                    label_s = fr"{self.cooling}, $s = {(s_mid_[i_s] / self.ibs.s_max_cm) :.2f} s_\mathrm{{max}}$"
                
                ax[0].plot(self.e_vals, sed_e_up[i_s, :], alpha=0.3,
                           label=label_s, **kwargs)

            
        if to_label:
            ax[0].legend()
            ax[1].legend()
        
        ax[0].set_xscale('log')
        ax[0].set_yscale('log')
        ax[0].set_xlabel(r'$E$ [eV]')
        ax[0].set_ylabel(r'$E^2 dN/dE$ [eV]')
        ax[0].set_title(r'$E^2dN/dE$')

        ax[0].set_ylim(np.nanmax(sed_e_up * 1e-3), 
                       np.nanmax(sed_e_up * 2))

        ax[1].set_xlabel(r'$s$')
        ax[1].set_title(r'$N_e(s)$')    
        
        ax[2].plot(self.e_vals, -self.e_vals / edot_avg)
        ax[2].set_xlabel('e, eV')
        ax[2].set_title('avg t cool(e) [s]')
        ax[2].set_xscale('log')
        ax[2].set_yscale('log')
        
        
class NonstatElectronEvol: #!!!
    """
    Time-dependent (non-stationary) one-zone electron evolution at the IBS apex.

    This class evolves the electron energy distribution N(E, t) in a single
    emission zone located at the intrabinary-shock (IBS) apex, using losses and
    injection that depend on the binary phase via a supplied :class:`Winds`
    model. It provides helpers to compute the instantaneous loss rate at the
    apex, the injection spectrum, a stationary comparator, and the fully
    time-evolved spectrum on a log-energy grid. Energies are in eV and times in
    seconds. 

    Parameters
    ----------
    winds : Winds
        Wind/geometry model used to obtain apex distance, fields, and stellar
        parameters as functions of time. 
    t_start : float
        Start time of the evolution window [s].
    t_stop : float
        Stop time of the evolution window [s].
    n_t : int, optional
        Nominal number of time samples (currently not used in the solver).
        Default is 105. 
    to_inject_e : {'ecpl', 'pl'}, optional
        Injection law in energy: exponential cut-off power law ('ecpl') or
        pure power law ('pl'). Default 'ecpl'. 
    to_inject_theta : {'2d','3d'}, optional
        Angular option placeholder (not used by the one-zone model). Default '3d'.
    ecut : float, optional
        Cut-off energy for 'ecpl' [eV]. Default 1e12.
    p_e : float, optional
        Injection spectral index. Default 2.0.
    norm_e : float, optional
        Injection normalization [1/s]. Default 1e37. The code renormalizes the
        spectrum so that the integrated rate in the forward hemisphere equals
        ``norm_e/2``. 
    eta_a : float or None, optional
        Adiabatic-timescale factor; if ``None`` it is set to a very large value
        (≈1e20), effectively disabling the adiabatic term. Default 1.0. 
    eta_syn, eta_ic : float, optional
        Multipliers for synchrotron and inverse-Compton losses. Defaults 1.0.
    emin, emax : float, optional
        Injection energy bounds [eV]. Defaults 1e9 and 5.1e14.
    to_cut_e : bool, optional
        If True, injection is zeroed outside ``[emin, emax]``. Default True. 
    emin_grid, emax_grid : float, optional
        Energy range for the evolution grid [eV]. Defaults 3e8 and 6e14.
    coef_down : float, optional
        Energy-grid parameter defining e_min_grid=emin_feid/coef_down for 
        the solver. Default 10. 
    n_dec_e : int, optional
        Points per decade for the log-energy grid. Default 35. 
    init_distr : {'stat','zero', tuple (e, n0)}, optional
        Initial condition for N(E,t) at ``t_start``.
        Can be a tuple of two arrays (e_grid, n_0(e_grid)).
        Default 'stat'. 
    eps_small, eps_big : float, optional
        Relative tolerances controlling the adaptive stepping heuristics.
        Defaults 1e-3 and 3e-3. 
    adaptive_dt : bool, optional
        Enable adaptive time-stepping. Default False. 
    dt_min, dt_max : float, optional
        Minimum/maximum allowed time steps [s]. Defaults 0.01*DAY and 5*DAY.
    dt_first : float or None, optional
        First time step [s]; if None, chosen automatically.

    Attributes
    ----------
    t_start, t_stop : float
        Evolution time window [s].
    winds : Winds
        The supplied winds model used for apex geometry/fields.
    eta_a, eta_syn, eta_ic : float
        Loss scaling parameters for adiabatic, synchrotron, and IC terms.
    emin, emax : float
        Injection band [eV]; applied if ``to_cut_e`` is True.
    emin_grid, emax_grid : float
        Energy range of the solver grid [eV].
    n_dec_e, coef_down : int, float
        Grid control parameters.
    ts : ndarray, shape (nt,)
        Time grid returned by the solver [s]. Set by :meth:`calculate`. 
    e_edg : ndarray
        Log-energy grid produced for the spectrum (treated as bin edges). Set by
        :meth:`calculate`. 
    e_c : ndarray, shape (ne,)
        Energy grid corresponding to the spectra [eV]. Set by :meth:`calculate`.
    dNe_des : ndarray, shape (nt, ne)
        Time-dependent spectra :math:`\\mathrm{d}N/\\mathrm{d}E` [1/eV]. Set by
        :meth:`calculate`. 
    edots_avg, q_avg : ndarray, shape (nt, ne)
        Time-averaged loss rates and injection used by the solver. Set by
        :meth:`calculate`.
    dn_de_spl, dnstat_de_spl : scipy.interpolate.interp1d
        Interpolants that return :math:`\\mathrm{d}N/\\mathrm{d}E` at arbitrary
        times for the non-stationary and stationary solutions, respectively.
        Set by :meth:`calculate`. 
    nstat : ndarray, shape (nt, ne)
        Stationary comparator spectra at the same time grid. 

    Methods
    -------
    edot_apex(e_, t_)
        Total loss rate :math:`\\dot E(E,t)` at the apex (synchrotron + IC +
        adiabatic). 
    f_inject(e_, t_)
        Injection spectrum :math:`Q(E,t)` (ECPL or PL) with optional energy cuts
        and internal renormalization. 
    stat_distr_at_time(t_, e_=None)
        Stationary spectrum at a given time using instantaneous losses and
        injection. 
    calculate(to_return=False)
        Run the non-stationary solver and populate grids/spectra. Optionally
        return ``ts, e_bins, dNe_des``. 
    dn_de(t), dnstat_de(t)
        Interpolate non-stationary / stationary spectra at time(s) ``t``.
    n_tot(t, emin=None, emax=None), nstat_tot(t, emin=None, emax=None)
        Integrate spectra over an energy band to get total N(t). 

    Notes
    -----
    * **Loss model.** The apex loss rate combines synchrotron, isotropic IC, and
      an adiabatic term (with timescale ``t_ad = eta_a * d / c``), using
      stellar parameters and apex distance from ``winds``. Signs follow the
      convention that losses are negative. 
    * **Adiabatic disabling.** Passing ``eta_a=None`` sets ``eta_a≈1e20`` inside
      the class, effectively removing the adiabatic term. 
    * **Grids.** The solver builds a log-energy grid over ``[emin_grid, emax_grid]``
      with ``n_dec_e`` points per decade; time sampling may be adaptive between
      ``dt_min`` and ``dt_max``. 
    
    Experimental. Currently cannot be used for the spec/LC calculation.
    My God I'm tired of writing the docs...
    All classes docstrings are ChatGPT-generated btw.
    """

    def __init__(self, winds, t_start, t_stop, n_t=105, 
                     
    to_inject_e = 'ecpl',   # el_ev
                 ecut = 1.e12, p_e = 2., norm_e = 1.e37, epow_norm_e=0.,
                 beta_e=1,
                 ebr = 1.e12, delta_p_e = 0.5,
                 n_e_cut = 0.0,
                 eta_a = None, eta_syn = 1., eta_ic = 1.,
                 emin = 1e9, emax = 5.1e14, 
                 emin_grid=1e8, emax_grid=5.1e14,
                 to_cut_e = True, 
    
   coef_down=10,
     n_dec_e=35, 

     init_distr='stat', 
     eps_small = 1e-3, eps_big = 3e-3,
     adaptive_dt = False,
     dt_min = 1e-2 * DAY, dt_max = 5 * DAY, dt_first=None
    ):
       
        self.t_start = t_start
        self.t_stop = t_stop
        self.n_t = n_t # not used???
        self.winds = winds

        if eta_a  is None:
            self.eta_a = 1e20
        else:
            self.eta_a = eta_a # to scale adiabatic time

        self.eta_syn = eta_syn # to scale synchrotron losses
        self.eta_ic = eta_ic # to scale inverse compton losses
        
        self.to_inject_e = to_inject_e # injection function along energies
        self.p_e = p_e  # injection function spectral index
        self.ecut = ecut  # injection function cutoff energy
        self.epow_norm_e = epow_norm_e
        self.beta_e = beta_e
        self.ebr = ebr
        self.delta_p_e = delta_p_e
        self.n_e_cut = n_e_cut
        self.norm_e = norm_e # injection function normalization
        self.emin = emin  # minimum energy for the injection function
        self.emax = emax  # maximum energy for the injection function
    
        self.to_cut_e = to_cut_e # whether to leave only the part emin < e < emax
  
        self.emin_grid = emin_grid
        self.emax_grid = emax_grid
        self.coef_down = coef_down
        self.n_dec_e = n_dec_e
        self.init_distr = init_distr
        
        # self.n_t_avg = n_t_avg
        self.eps_small = eps_small
        self.eps_big = eps_big
        self.adaptive_dt = adaptive_dt
        self.dt_min = dt_min
        self.dt_max = dt_max
        self.dt_first = dt_first
        self.integral_f_deds = self._normalize_injection()
        
    def _normalize_injection(self):
        """
        Calculates the integral of the (non-normalized) injection function. 
        """
        _e_helper = loggrid(self.emin_grid, self.emax_grid, 101)
        _f_inj_quarter = self.inject_over_e(e = _e_helper)
        _int_d_dtheta_de = trapz_loglog(_f_inj_quarter * _e_helper**self.epow_norm_e, _e_helper)    
        return _int_d_dtheta_de

    
    def edot_apex(self, e_, t_): 
        """
        Energy loss rate in the emission zone [eV/s].

        Parameters
        ----------
        e_ : np.ndarray
            e-energy [eV].
        t_ : float
            time [s].

        Returns
        -------
        np.ndarray
            Edot(e_, t).

        """
        r_sa = self.winds.dist_se_1d(t=t_)
        B_p_apex, B_s_apex = self.winds.magn_fields_apex(t=t_)
        return total_loss(ee = e_, 
                          B = B_p_apex + B_s_apex, 
                          T_s = self.winds.star.T_s,
                          R_s=self.winds.star.R_s,
                          dist = r_sa, 
                          eta_flow = self.eta_a, 
                          eta_syn = self.eta_syn,
                          eta_IC = self.eta_ic)

    def inject_over_e(self, e):
        """

        Parameters
        ----------
        e : float or np.ndarray of the shape (Ne,) or (Ns, Ne)
            Energies of electrons [eV].

        Raises
        ------
        ValueError
            If `to_inject_e` is not in ('pl', 'ecpl', 'secpl', 'bkpl').

        Returns
        -------
        e_part : TYPE
            An energies part of the decomposition of the injection function.

        """
        if self.to_inject_e == 'pl':
            e_part = pl(e, ind=self.p_e, norm=1)
        elif self.to_inject_e == 'ecpl':
            # ecut_eff = self.effective_e_cut(spat_coord=spat_coord, type_coord=type_coord)
            e_part = ecpl(e, ind=self.p_e, ecut=self.ecut, norm=1.)
        elif self.to_inject_e == 'secpl':
            # ecut_eff = self.effective_e_cut(spat_coord=spat_coord, type_coord=type_coord)
            e_part = secpl(e, ind=self.p_e, ecut=self.ecut, norm=1.,
                          beta_e = self.beta_e)
        elif self.to_inject_e == 'bkpl':
            e_part = bkpl(e, g1 = self.p_e, g2 = self.p_e + self.delta_p_e,
                          ebr=self.ebr, norm=1.)
        else:
            raise ValueError("I don't know this to_inject_e. It should be pl or ecpl or secpl.")
                    
        if self.to_cut_e:
            mask = (e < self.emin) | (e > self.emax)
            e_part = np.where(mask, 0.0, e_part)
        return e_part 

    def f_inject(self, e, t): 
        """
        An injection with energy e (in eV).
        Essentially it is (d N_injected / dt ) / de. 
        The function is normalized to self.norm_e: the total number
        of injected particles per second in the whole 4pi steradian should be
        = norm_e.
        
        Parameters
        ----------
        e : float or np.ndarray of the shape (Ne,) 
            Energies of electrons [eV].

        Returns
        -------
        float or np.ndarray
            The injection function and with energy e.

        """

        result = self.inject_over_e(e=e)
        result *= self.norm_e / self.integral_f_deds
        return result
    
    def stat_distr_at_time(self, t_, e_=None):
        """
        Stat e-spectrum at time t_, dNe/de [1/eV].

        Parameters
        ----------
        t_ : float
            time [s].
        e_ : np.ndarray
            e-energy [eV].

        Returns
        -------
        np.ndarray
            dNe/de(e_) |_{at t=t_}.

        """
        if e_ is None:
            e_ = self.e_grid
        return stat_distr(Es = e_,  
                    Qs = self.f_inject(e_, t_),
                    Edots = self.edot_apex(e_, t_)
                             )

    def calculate(self, to_return=False):
        """
        Calculates the non-stationary evolution of the electron spectrum
        at the emission zone. Sets the attributes:
        self.e_edg --- energy bin edges for dNe_des. I think, if ne is the 
        number of energy bins, then e_edg has the shape (ne+1,)
        self.dNe_des (shape (nt, ne)) -- the electron spectrum dNe/de at times ts
        self.ts (shape (nt,)) -- the time grid
        self.edots_avg (shape (nt, ne)) -- edot averaged over the time steps
        self.q_avg = (shape (nt, ne)) -- injection function averaged over the time steps
        self.dn_de_spl -- interp1d object for dNe/de at arbitrary time
        self.e_c = e_bins -- the energy grid for dNe_des
        self.nstat (shape (nt, ne)) -- the stationary spectrum at times ts
        self.dnstat_de_spl -- interp1d object for nstat at arbitrary time
        
        Parameters
        ----------
        to_return : bool, optional
            Whether to return ts, e_bins, dNe_des.
              The default is False.

        Returns
        -------
        ts : np.array of shape (nt,)
            The time grid [s].
        e_bins : np.array of shape (ne,)
            The energy grid [eV].
        dNe_des : np.array of shape (nt, ne)
            The electron spectrum dNe/de at times ts [1/eV].

        """
        _edot_func = lambda e_, t_: self.edot_apex(e_, t_)
        _q_func = lambda e_, t_:  self.f_inject(e_, t_)
        
        
        ts, e_bins, dNe_des, edots_avg, q_avg = \
              evolved_e_nonstat_1zone(t_start=self.t_start,
                                       t_stop = self.t_stop,  
                            q_func=_q_func,
                              edot_func= _edot_func, 
                          init=self.init_distr,
                          e_grid=None,
                          emin=self.emin_grid,
                            emax=self.emax_grid,
                              coef_down=1., 
                              ne_dec=self.n_dec_e,
                          eps_big=self.eps_big,
                            eps_small=self.eps_small,
                              dt_min=self.dt_min,
                          dt_max=self.dt_max,
                            dt_first=self.dt_first,
                              adaptive_dt=self.adaptive_dt,)
        self.e_edg = loggrid(x1 = self.emin_grid, 
                                  x2 = self.emax_grid, 
                                  n_dec = int(self.n_dec_e))
        self.e_bins = e_bins
        self.dNe_des = dNe_des
        self.ts = ts
        self.edots_avg = edots_avg
        self.q_avg = q_avg
        self.dn_de_spl = interp1d(self.ts, self.dNe_des, axis=0)
        self.e_c = e_bins
        
        nstat = []
        for t_ in ts:
            nstat.append(self.stat_distr_at_time(t_=t_,
                                                                e_=e_bins))
        nstat=np.array(nstat)
        self.nstat=nstat
        self.dnstat_de_spl = interp1d(self.ts, self.nstat, axis=0)
        
        
        if to_return:
            return ts, e_bins, dNe_des
        
    def dn_de(self, t):
        """
        E-spectrum at time t, dNe/de [1/eV].

        Parameters
        ----------
        t : np.ndarray
            Time [s].

        Raises
        ------
        ValueError
            If the electron spectrum is not calculated yet.

        Returns
        -------
        np.ndarray
            dNe/de |_{at t}.

        """
        if self.dNe_des is None:
            raise ValueError('you should calculate() first')
        return self.dn_de_spl(t)
    
    def dnstat_de(self, t):
        """
        Stationary E-spectrum at time t, dNe/de [1/eV].

        Parameters
        ----------
        t : np.ndarray
            Time [s].

        Raises
        ------
        ValueError
            If the electron spectrum is not calculated yet.

        Returns
        -------
        np.ndarray
            dNe_stat/de|_{at t}.

        """
        if self.dNe_des is None:
            raise ValueError('you should calculate() first')
        return self.dnstat_de_spl(t)
    
    
    def n_tot(self, t, emin=None, emax=None):
        """
        The total number of electrons at time t, N_tot,
        between emin and emax.

        Parameters
        ----------
        t : np.ndarray
            Times [s].
        emin : float, optional
            Min energy, [eV]. The default is None.
        emax : float, optional
            Max energy, [eV]. The default is None.
        Returns
        -------
        np.ndarray
            Ntot(t).

        """
        if emin is None:
            emin = self.emin
        if emax is None:
            emax = self.emax
        mask = np.logical_and(self.e_c >= emin, self.e_c <= emax)
        return trapz_loglog(self.dn_de(t)[:, mask], self.e_c[mask], axis=1)

    def nstat_tot(self, t, emin=None, emax=None):
        """
        The total number of electrons at time t, N_tot,
        between emin and emax, for a stationary spectrum.

        Parameters
        ----------
        t : np.ndarray
            Times [s].
        emin : float, optional
            Min energy, [eV]. The default is None.
        emax : float, optional
            Max energy, [eV]. The default is None.
        Returns
        -------
        np.ndarray
            N_stat_tot(t).

        """
        if emin is None:
            emin = self.emin
        if emax is None:
            emax = self.emax
        mask = np.logical_and(self.e_c >= emin, self.e_c <= emax)
        return trapz_loglog(self.dnstat_de(t)[:, mask], self.e_c[mask], axis=1)



    
