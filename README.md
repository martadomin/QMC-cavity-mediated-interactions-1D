# Quantum Monte Carlo study of systems interacting via long-range interactions mediated by a cavity

Code accompanying the manuscript *"Quantum Monte Carlo study of systems interacting via
long-range interactions mediated by a cavity"* (arXiv:[2601.10301](https://arxiv.org/abs/2601.10301),
published in Physical Review A DOI: [10.1103/6jcl-c1gt](https://doi.org/10.1103/6jcl-c1gt)).

The code studies 1D quantum gases: an ideal Bose gas, bosons with combined short- and
long-range interactions, and an ideal Fermi gas; each of them subject to cavity-mediated,
infinite-range interactions in a periodic box. The methods used are: Variational and Diffusion Monte
Carlo (VMC/DMC). It computes ground-state energies, density profiles $n(x)$, pair correlations
$g^{(2)}$, and the superfluid fraction via the Leggett bound. The follow-up analysis compares the
QMC results with Gross–Pitaevskii, Bogoliubov, two-mode (LMG) and exact-diagonalisation theory
across the self-organisation threshold (one-body density matrix, depletion, critical window).

## Repository structure

The repository is organised by the role of each file in the workflow, not by language.

```
.
├── common/                   # shared code, used by everything else
│   ├── qmc_core/             #   Julia VMC/DMC core (VMCCore.jl includes utils, wavefunctions, fast_spline, moves, energy, sampler)
│   ├── gp.py                 #   Gross–Pitaevskii ground state: _ground, gp_energy, gp_orbital
│   ├── two_mode.py           #   two-mode models: LMG, GP-orbital two-mode, general two-mode solver
│   ├── exact_cell.py         #   exact diagonalisation in one cell (Cell)
│   ├── obdm.py               #   one-body density matrix helpers (load_raw, symmetrize, ...)
│   └── pump_axis.py          #   secondary pump-power axis for figures against V0
├── trials/                   # build the trial wavefunctions read by the QMC
│   ├── imaginary_time_evolution.py   # two-body pair function (default trial)
│   ├── cat_trial.py, branch_trial.py # Z2-symmetric cat and single-branch trials
│   └── two_mode_trial_dmc.py         # two-mode cat trial test
├── qmc/                      # run_vmc.jl, run_vmc_energy.jl, run_dmc.jl, dmc_core.jl, convergence_dmc.jl
├── theory/                   # results that need no QMC data
│   ├── gp_julia/             #   GP SCF, two-mode and split-energy calculations in Julia (see its README)
│   └── *.py                  #   exact N = 2, exact diagonalisation, finite-size scaling, critical window,
│                             #   two-mode branches, Bogoliubov vs N, Nagy et al. comparison
├── analysis/                 # read the raw QMC output: energies vs GP, OBDM and lambda's, Leggett bound,
│                             # thermodynamic limit, critical window, depletion
├── checks/                   # convergence and estimator tests (equilibration, exact-cell convergence, ...)
├── plots/                    # one script per figure
├── results/                  # small committed tables: gp/ (theory and energy tables), obdm/ (lambda's), mf/
├── figures/                  # output figures (PDF/PNG)
├── docs/                     # report_cavity_g0.md
├── archive/                  # plots.ipynb (notebook of the earlier thesis figures)
├── Project.toml              # Julia environment
└── requirements.txt          # Python environment
```

Every script is run **from the repository root**, e.g. `python analysis/obdm_eigs_vs_N.py` or
`julia --project=. qmc/run_dmc.jl`. Python scripts put the repository root on `sys.path` themselves, so
`from common.gp import gp_energy` works from any folder. Each script's docstring lists its inputs and outputs.

## Workflow

1. **Trial wavefunction.** `python trials/imaginary_time_evolution.py` for the desired `V0` writes the pair
   function to `numpy_arrays_VMC/wavefunction/V0=.../`; `cat_trial.py` and `branch_trial.py` write the
   alternative trials (`wavefunction_cat/`, `wavefunction_branch/`) in the same format.
2. **VMC / DMC.** `julia --project=. qmc/run_vmc.jl` and `julia --project=. qmc/run_dmc.jl` sample the trial and
   write energies, densities, pair correlations and one-body density matrices to `numpy_arrays_VMC/` and
   `numpy_arrays_DMC*/`.
3. **Theory.** `theory/` (and `theory/gp_julia/`) compute the GP, two-mode, Bogoliubov and exact-diagonalisation
   references and write them to `results/gp/`.
4. **Analysis.** `analysis/` reads the raw QMC output and writes the condensed tables to `results/obdm/` and
   `results/gp/` (and derived files next to the raw data).
5. **Figures.** `plots/` reads `results/` (and, for a few figures, the raw data) and writes to `figures/`.

## Where the data lives

Git holds the code, the small tables in `results/` and the figures. The raw QMC output (`numpy_arrays_VMC/`,
`numpy_arrays_DMC/`, `numpy_arrays_DMC_branch/`, `numpy_arrays_DMC_cat/`, `numpy_arrays_DMC_cat_modes/`), the
diagnostic figures (`imag_*/`) and the run logs (`logs/`) are gitignored; they live in a synced data folder
pointed to by the environment variable `CAVITY_DATA` and are linked into the repository root, so the scripts
find them at their usual relative paths.

Windows (PowerShell, from the repository root):

```powershell
foreach ($f in "numpy_arrays_VMC","numpy_arrays_DMC","numpy_arrays_DMC_branch","numpy_arrays_DMC_cat","numpy_arrays_DMC_cat_modes","imag_DMC","imag_MF","imag_OBDM","imag_VMC","logs") { New-Item -ItemType Junction -Path $f -Target "$env:CAVITY_DATA\$f" | Out-Null }
```

Linux / macOS:

```bash
for f in numpy_arrays_VMC numpy_arrays_DMC numpy_arrays_DMC_branch numpy_arrays_DMC_cat numpy_arrays_DMC_cat_modes imag_DMC imag_MF imag_OBDM imag_VMC logs; do ln -s "$CAVITY_DATA/$f" "$f"; done
```

Never delete a linked folder with a recursive delete: remove the link itself (`Remove-Item <name>` without
`-Recurse` on Windows, `rm <name>` on Linux).

## Environment setup

### Julia

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

`Project.toml` lists the packages (Dierckx, StatsBase, Plots, LaTeXStrings, ProgressMeter, Roots, NPZ and the
standard libraries); `Manifest.toml` is gitignored and created by `instantiate`. Run with threads, e.g.
`julia --project=. -t auto qmc/run_dmc.jl`.

### Python

```bash
pip install -r requirements.txt
```

The figure scripts use LaTeX text rendering (`text.usetex`), so a LaTeX installation is needed to produce them.

## Citation

If you use this code, please cite:

M. Domínguez-Navarro, A. Rojo-Francàs, B. Juliá-Díaz, and G. E. Astrakharchik,
"Quantum Monte Carlo study of systems interacting via long-range interactions mediated
by a cavity," Phys. Rev. A **114**, 033303 (2026).
https://doi.org/10.1103/6jcl-c1gt

## Authors

Marta Domínguez-Navarro (corresponding author, UPC), Grigori Astrakharchik
(UPC), Abel Rojo-Francàs (OIST), Bruno Juliá-Díaz (ICCUB & UB)
