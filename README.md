# IBSEn: calculates the IBS Emissivity for PSR B1259-63.

IBSEn: **I**ntra**B**inary **S**hock **E**mission **n**-**n**ot-mea**n**i**n**g-a**n**ythi**n**g is a Python package for modeling and visualizing observational data of the gamma-ray binariy pulsars, especially PSR B1259-63. This project includes tools to compute intrabinary shock (IBS) emissivity: spectra and light curves, and fit theoretical models to light curves and spectra.

**Note 02.12.2026: the code is up to date, but the documentation and tutorials may be outdated. Specifically it concerns the Doppler-boosting coefficient and the Lorentz boosting of an electron spectrum.**

## Installation & Requirements 
### Installation

Clone and install manually. Normal installation:

```bash
git clone https://github.com/Alvkuzin/IBSEn
cd IBSEn
pip install .
```

For the installation and contributing, replace the last line with 

```bash
pip install -e .
```

If you want to use the graphical interface and be able to save gifs, use instead

```bash
pip install -e ".[gui]"
```


### Requirements
This project requires:
 - Python 3 (please install yourself),
 - [Naima](https://naima.readthedocs.io/en/latest/installation.html),
 - And some standard scientific and graphic libraries. 

**Note on Naima.** Sometimes there are sometimes unexpected conflicts with Naima dependencies. That's why the IBSEn dependence includes one particular Naima commit. 


### Test the installation

The regression tests compare explicit tabulated results of calculations for orbit,
 wind, IBS, electron, spectrum, light-curve, and absorption. Mostly, for PSRB1259.
with saved reference tables:

```bash
python -m pip install -e '.[test]'
python -m pytest
```

See [src/ibsen/tests/README.md](src/ibsen/tests/README.md) for table contents, tolerances, and how to
regenerate the references.

The quick smoke-test script performs the full calculation chain and prints
results for manual comparison:
```bash
python test_ibsen.py --testall True --ndim -1 > my_test.txt 

```
Compare the output with the file `ibsen_test_results_0_6_0.txt`

## Usage
There is a poor attempt at the graphical interface: run it with
```bash
ibsen
```
You can explore how the IBS, SEDs, and light curves change for different parameters there, as well as display some data together with a model, and perform a simple normalization fitting to SEDs / LCs. 

The graphical interface is mainly for amusement; do not use it for scientific results. The package is meant to be ran as a part of a python script.

The package consists of six main classes, you can find their description and usage examples in ``tutorials``. The general idea is this: you define
an orbit of the binary, then the outflows ("winds") properties, then the intrabinary shock (IBS), then compute the electrons evolution/transport over IBS,
then calculate the photon spectrum. There is also a possibility of doing all these steps at once by calculating a light curve.
 
 1. ``Orbit`` (self-explanatory);
Let's initiate an Orbit object and plot an orbit: 
```python
from ibsen import Orbit
import matplotlib.pyplot as plt   
import numpy as np
DAY = 86400
orb = Orbit(T=25*DAY, e=0.7, M_s=30*2e33, M_p=1.4*2e33,
                 nu_los=np.deg2rad(90), incl_los=np.deg2rad(20))
t = np.linspace(-20*DAY, 70*DAY, 1000)
plt.plot(orb.x(t), orb.y(t))
```
 2. ``Winds`` in which currently all information about NS, optical star, and their winds are stored. Here you can calculate the magnetic/photon fields in any point, winds pressure, the position of the equilibrium between pulsar and optical stars winds as a function of time, etc.
Initiate `Winds` with a decretion disk pressure 100 times stronger than the polar wind (see tutorials for further info) and plot the star-to-emission zone distance VS time.
```python
from ibsen import Pulsar, OpticalStar, Winds
star = OpticalStar(f_d=100, R_s=7e11, M_s=28*2e33, T_s=4e4)
pulsar = Pulsar(b_ref=10, r_b_ref=star.R_s, r_p_ref=star.R_s)
winds = Winds(orbit=orb, star=star, pulsar=pulsar)
t1 = np.linspace(-3*DAY, 3*DAY, 1000)
plt.plot(t1/DAY, winds.dist_se_1d(t1))
td1, td2 = winds.times_of_disk_passage
plt.axvline(td1/DAY)
plt.axvline(td2/DAY)
```
 3. ``IBS/IBS3D``: Intrabinary shock - an object with stuff about IBS geometry and the bulk motion along it;
Initiate IBS at a time of 2 days after the periastron and take a look at it, colorcoding it with the doppler factor of matter bulk motion.
```python
from ibsen import IBS
ibs = IBS(winds=winds, t_to_calculate_beta_eff=2*DAY)
ibs.peek(showtime=(-3*DAY, 3*DAY), show_winds=True, ibs_color='doppler')
```
 4. ``ElectronsOnIBS`` describes the population of ultra-relativistic electrons on the IBS, allows to calculate stationary e-spectra in each point of IBS;
Take a look at the electron spectrum over IBS if the apex magnetic field is 10 [G] (was specified in `Winds`):
```python
from ibsen import ElectronsOnIBS
elev = ElectronsOnIBS(ibs=ibs, cooling='stat_mimic')
elev.calculate()
elev.peek()
```
 5. ``SpectrumIBS`` computes the non-thermal photon spectrum emitted by the ultra-relativistic electrons;
Calculate the synchrotron + inverse Compton spectrum from the population of electrons we just found:
```python
from ibsen import SpectrumIBS
spec = SpectrumIBS(els=elev, method='simple', mechanisms=['syn', 'ic',], distance=3e3*3e18)
spec.calculate(e_ph = np.geomspace(3e2, 1e13, 1001))
spec.peek()
```
 6. ``LightCurve`` performs the spectrum calculation for a number of moments of time, returning the light curve and all intermediate calculation results.
```python
from ibsen import LightCurve
t_lc = np.linspace(-3*DAY, 3*DAY, 100)
lc = LightCurve(times = t_lc, 
                to_parall=True, n_cores=4,
                T=25*DAY, e=0.7, M_s=30*2e33, M_p=30*2e33,
                 nu_los=np.deg2rad(90), incl_los=np.deg2rad(20), 
                 R_s=7e11,T_s=4e4,
                distance=3e3*3e18,
                bands = ([300, 1e4], ), cooling='stat_mimic',
                f_d=100, 
                puls_b_ref=10, puls_r_ref=star.R_s, 
                method='simple', mechanisms=['syn', 'ic'])
lc.calculate()
lc.peek()
```
See tutorials in `tutorials` folder for the complete description of these models.


### TODO and known issues
 1. How to visualize winds in 3D?
 2. If one is bored so much that one feels the need to make the graphical interface better, it'd be cool to add all gamma-ray binaies systems in the drop-down windows, as well as allow for the basic system parameters variation (such as Torb, Mopt, e...) instead of keeping them strictly fixed. Also, the default values and ranges of sliders should be system-dependent.
 3. The spectrum calculation utils are currently very close to being a general function for calculating the non-thermal spectra from an extended emission zone. 
It'd be a good idea to actually make it so.
 4. Occasional NaNs in IC spectrum.
 5. `Orbit.t\_from\_true\_an` seems to have problems passing through nu = -pi
 


## License 

This project is licensed under the MIT License. See the LICENSE file for details.
---
