[![Paper](https://img.shields.io/badge/Paper-10.1002%2Fesp4.70154-b31b1b)](https://doi.org/10.1002/esp4.70154)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.17524871-1082c3)](https://doi.org/10.5281/zenodo.17524871)
[![Windows Tests](https://github.com/GEMScienceTools/oq-vmtk/actions/workflows/windows_test.yml/badge.svg)](https://github.com/GEMScienceTools/oq-vmtk/actions/workflows/windows_test.yaml)
[![Linux Tests](https://github.com/GEMScienceTools/oq-vmtk/actions/workflows/linux_test.yml/badge.svg)](https://github.com/GEMScienceTools/oq-vmtk/actions/workflows/linux_test.yaml)

<a id="readme-top"></a>

[![Contributors][contributors-shield]][contributors-url]
[![Forks][forks-shield]][forks-url]
[![Stargazers][stars-shield]][stars-url]
[![Issues][issues-shield]][issues-url]
[![project_license][license-shield]][license-url]

<br />
<div align="center">
  <a href="https://github.com/GEMScienceTools/oq-vmtk">
    <img src="imgs/oq_vmtk_logo.png" alt="OQ-VMTK Logo">
  </a>

  <h3 align="center">Vulnerability Modeller's ToolKit (OQ-VMTK)</h3>

  <p align="center">
    An open-source Python toolkit for regional earthquake vulnerability modelling — developed by the Global Earthquake Model (GEM) Foundation.
    <br /><br />
    <a href="https://gemsciencetools.github.io/oq-vmtk/"><strong>Documentation »</strong></a>
    &nbsp;·&nbsp;
    <a href="https://github.com/GEMScienceTools/oq-vmtk/tree/main/demos">Demos</a>
    &nbsp;·&nbsp;
    <a href="https://github.com/GEMScienceTools/oq-vmtk/issues/new?labels=bug&template=bug-report---.md">Report a Bug</a>
    &nbsp;·&nbsp;
    <a href="https://github.com/GEMScienceTools/oq-vmtk/issues/new?labels=enhancement&template=feature-request---.md">Request a Feature</a>
  </p>
</div>

> [!NOTE]
> **The OQ-VMTK paper is now published in *Earthquake Spectra*!** If you use OQ-VMTK, please cite:
>
> Nafeh, A.M.B., Aljawhari, K., Ettorre, A., Silva, V., and Crowley, H. (2026). The OpenQuake Vulnerability Modeller's Toolkit: An Open-Source Toolkit for Earthquake Vulnerability Modelling Applications. *Earthquake Spectra*, 43, e70154. [https://doi.org/10.1002/esp4.70154](https://doi.org/10.1002/esp4.70154)
>
> See [Citation](#citation) for BibTeX entries.

---

## Overview

OQ-VMTK is a Python library for regional seismic vulnerability modelling. It provides a self-contained workflow — from compiling idealised structural models, running nonlinear analysis to fragility and vulnerability function derivation, powered by [OpenSeesPy](https://openseespydoc.readthedocs.io).

The toolkit is designed for earthquake engineers and model developers, who need a reproducible and standardised library of functions to integrate to their structural assessment workflows. 

---

## Modules

| Module | Description |
|--------|-------------|
| `calibration` | Calibrates storey-based force–deformation relationships for MDOF stick-and-mass models from SDOF capacity curves. |
| `modeller` | Compiles and runs idealised stick-and-mass structural models (SDOFs and MDOFs) in OpenSeesPy: gravity, modal analysis, static/cyclic pushover, and nonlinear time-history analysis (including incremental dynamic analyses). |
| `imcalculator` | Reads ground motion record files and computes a wide range of intensity measures (PGA, PGV, PGD, SA, AvgSA, Arias Intensity, CAV, D5–95, FIV3), including their RotD50/RotDxx versions from two horizontal components. |
| `imselection` | Evaluates and ranks intensity measure candidates for seismic demand modelling using Efficiency, Proficiency, Practicality, and the Relative Sufficiency Measure (RSM). |
| `postprocessor` | Derives probabilistic seismic demand models, fragility and vulnerability functions from nonlinear analysis results (Modified Cloud Analysis, Multiple Stripe Analysis, Incremental Dynamic Analysis). Supports lognormal CDFs, GLMs, ordinal CLMs, and MCMC methods. |
| `slfgenerator` | Generates storey loss functions (SLFs) from damageable component inventory data (structural, nonstructural, and contents) via Monte Carlo simulations. |
| `plotter` | Produces publication-quality figures for all stages of the workflow: model geometry, seismic demand profiles, fragility functions, vulnerability curves, SLFs, and more. |
| `utilities` | Helper functions for I/O, data format conversion, and interoperability with OpenQuake Engine outputs. |

---

## Key Features

### Structural Modelling
- Compile idealised SDOF and MDOF stick-and-mass models directly in Python via OpenSeesPy.
- Calibrate MDOF inter-storey force-deformation properties from SDOF capacity curves via a first-mode shape assumption and modal participation.
- Run gravity and modal analysis, static/cyclic pushover, and nonlinear time-history analysis.

### Ground Motion Processing
- Batch-process ground motion record files to extract scalar and spectral intensity measures.
- Compute response spectra and a full suite of IMs (SA, AvgSA, PGA, PGV, PGD, AI, CAV, D5–95, FIV3).
- Rank and select optimal IMs for seismic demand modelling.

### Fragility Assessment
- **Modified Cloud Analysis (MCA):** Fit probabilistic seismic demand models (log-linear regression) and derive fragility functions, with bootstrapped and Bayesian (MCMC) uncertainty quantification.
- **Incremental Dynamic Analysis (IDA):** Scale records to collapse using the Hunt, Trace and Fill algorithm and derive fragility functions by the Method of Moments.
- **Multiple Stripe Analysis (MSA):** Derive fragility functions from hazard-consistent ground motion suites via Maximum Likelihood Estimation.
- Nine fragility fitting approaches including lognormal CDF variants, GLM (logit/probit), ordinal CLMs (constant and variable dispersion), and MCMC.

### Vulnerability & Loss Assessment
- Combine fragility functions with consequence models (damage-to-loss ratios) to derive vulnerability functions with explicit uncertainty treatment (Beta distribution, law-of-total-variance COV method).
- Apply SLFs to derive component-level and system-level vulnerability models.
- Perform classical risk calculations to compute average annual damage probability (AADP) and average annual loss ratio (AALR) via a single `calculate_risk` method, by integrating fragility or vulnerability curves with site hazard curves to understand in a rapid manner the influence of fragility and vulnerability models on downstream analyses.

---

## Demo Notebooks

The `demos/` directory contains thirteen self-contained Jupyter notebooks covering the full vulnerability workflow:

| Demo | Description |
|------|-------------|
| `IntensityMeasureProcessing` | Ground motion record processing and intensity measure extraction |
| `IntensityMeasureSelection` | IM selection using the Relative Sufficiency Measure (MCA and IDA) |
| `ModelCompilation` | SDOF and MDOF model calibration and compilation |
| `ModalAnalysis` | Modal analysis and dynamic property verification |
| `PushoverAnalysis` | Monotonic and cyclic static pushover analysis |
| `NonlinearTimeHistoryAnalysis` | Nonlinear time-history analysis and demand profile extraction |
| `ModifiedCloudAnalysis` | End-to-end vulnerability assessment using Modified Cloud Analysis |
| `MultipleStripeAnalysis` | End-to-end vulnerability assessment using Multiple Stripe Analysis |
| `IncrementalDynamicAnalysis` | End-to-end vulnerability assessment using Incremental Dynamic Analysis |
| `FragilityAnalysis` | Comparison of all supported fragility fitting methods |
| `StoreyLossFunctionGeneration` | Generating storey loss functions from component inventory data |
| `StoreyLossFunctionApplication` | Deriving system-level vulnerability models using storey loss functions |
| `EQSpectraExample` | Illustrative case study accompanying the EQ Spectra paper (end-to-end workflow) |

---

## Installation

OQ-VMTK supports **Python 3.11, 3.12 and 3.13** on Linux, Windows and macOS (Apple Silicon). You will also need [Git](https://git-scm.com/downloads). Install OQ-VMTK inside a **virtual environment** so that its pinned dependencies (shared with the OpenQuake Engine) do not conflict with other Python projects on your system.

### 1. Clone the Repository

Open a terminal in the folder where you want to keep the code, then run:

```bash
git clone https://github.com/GEMScienceTools/oq-vmtk.git
cd oq-vmtk
```

All the following commands are run from inside this `oq-vmtk` folder.

### 2. Create and Activate a Virtual Environment

This creates a virtual environment folder inside the repository and activates it. In the commands below, `.venv` is the name of that folder: replace it with any name you like (e.g. `vmtk`), and use the same name in both the create and activate commands.

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (Command Prompt):**
```bat
python -m venv .venv
.venv\Scripts\activate
```

In Windows PowerShell, activate with `.venv\Scripts\Activate.ps1` instead.

Once activated, your prompt starts with the environment name in brackets, e.g. `(.venv)`. To leave the environment later, run `deactivate`.

<img src="imgs/install-venv.svg" alt="Terminal session: creating and activating a virtual environment with python3 -m venv .venv and source .venv/bin/activate">

### 3. Install Dependencies

With the virtual environment active, check your Python version:

```bash
python --version
```

Then install the requirements file that matches your Python version and operating system. Files are named `requirements-py<MAJOR><MINOR>-<os>.txt`; for example, with Python 3.12:

| Operating system | Command |
|------------------|---------|
| Linux | `pip install -r requirements-py312-linux.txt --timeout=100` |
| Windows | `pip install -r requirements-py312-win64.txt --timeout=100` |
| macOS (Apple Silicon) | `pip install -r requirements-py312-macos_arm64.txt --timeout=100` |

For Python 3.11 or 3.13, replace `py312` with `py311` or `py313`.

The `--timeout=100` option prevents slow downloads of the larger packages from failing. To avoid typing it every time, set it once globally:

```bash
pip config set global.timeout 100
```

<img src="imgs/install-requirements.svg" alt="Terminal session: installing the pinned dependencies with pip install -r requirements-py312-linux.txt">

### 4. Install OQ-VMTK

**Standard install (recommended):**
```bash
pip install .
```

**Editable install** (for contributors who modify the source code):
```bash
pip install -e .
```

### 5. Verify the Installation

```bash
python -c "import openquake.vmtk; print(openquake.vmtk.__version__)"
```

This should print the installed version, e.g. `1.2.0`.

<img src="imgs/install-package.svg" alt="Terminal session: installing OQ-VMTK with pip install . and printing version 1.2.0">

---

## Running the Demos

Jupyter Lab is installed automatically with OQ-VMTK.

```bash
# Activate your virtual environment first, then:
jupyter-lab
```

Navigate to the `demos/` folder and open any notebook. Each demo is fully self-contained with input data included.

---

## Documentation

Full API reference, module guides, and worked examples are available at:

**[https://gemsciencetools.github.io/oq-vmtk](https://gemsciencetools.github.io/oq-vmtk)**

---

## License

OQ-VMTK is released under the **GNU Affero General Public License v3.0 (AGPL-3.0)**.

[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)

You are free to use, modify, and distribute this software under the terms of the AGPL v3. Any modifications made to the source code must also be released under the same licence. See the [LICENSE](./LICENSE.txt) file for the full licence text.

---

## Citation

If you use OQ-VMTK in academic or professional work, please cite the following paper:

[![Paper](https://img.shields.io/badge/Paper-10.1002%2Fesp4.70154-b31b1b)](https://doi.org/10.1002/esp4.70154)

> Nafeh, A.M.B., Aljawhari, K., Ettorre, A., Silva, V., and Crowley, H. (2026). The OpenQuake Vulnerability Modeller's Toolkit: An Open-Source Toolkit for Earthquake Vulnerability Modelling Applications. *Earthquake Spectra*, 43, e70154. DOI: [10.1002/esp4.70154](https://doi.org/10.1002/esp4.70154)

```bibtex
@article{nafeh2026vmtk,
  author  = {Nafeh, Al Mouayed Bellah and Aljawhari, Karim and Ettorre, Antonio and Silva, Vitor and Crowley, Helen},
  title   = {The {OpenQuake} {Vulnerability} {Modeller's} {Toolkit}: An Open-Source Toolkit for Earthquake Vulnerability Modelling Applications},
  journal = {Earthquake Spectra},
  volume  = {43},
  number  = {1},
  pages   = {e70154},
  year    = {2026},
  doi     = {10.1002/esp4.70154},
  url     = {https://doi.org/10.1002/esp4.70154}
}
```

A `CITATION.cff` file is provided at the repository root; GitHub displays a **Cite this repository** widget automatically.

---

## References

- Nafeh, A.M.B., Aljawhari, K., Ettorre, A., Silva, V., and Crowley, H. (2026). The OpenQuake Vulnerability Modeller's Toolkit: An Open-Source Toolkit for Earthquake Vulnerability Modelling Applications. *Earthquake Spectra*, 43, e70154. DOI: [10.1002/esp4.70154](https://doi.org/10.1002/esp4.70154)

---

## Contributing

Contributions are welcome. Please read the [contributing guidelines](./contribute_guidelines.md) before opening a pull request.

---

## Contributors

<a href="https://github.com/GEMScienceTools/oq-vmtk/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=GEMScienceTools/oq-vmtk" alt="Contributors">
</a>

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- MARKDOWN LINKS & IMAGES -->
[contributors-shield]: https://img.shields.io/github/contributors/GEMScienceTools/oq-vmtk?style=for-the-badge
[contributors-url]: https://github.com/GEMScienceTools/oq-vmtk/graphs/contributors
[forks-shield]: https://img.shields.io/github/forks/GEMScienceTools/oq-vmtk?style=for-the-badge
[forks-url]: https://github.com/GEMScienceTools/oq-vmtk/network/members
[stars-shield]: https://img.shields.io/github/stars/GEMScienceTools/oq-vmtk?style=for-the-badge
[stars-url]: https://github.com/GEMScienceTools/oq-vmtk/stargazers
[issues-shield]: https://img.shields.io/github/issues/GEMScienceTools/oq-vmtk?style=for-the-badge
[issues-url]: https://github.com/GEMScienceTools/oq-vmtk/issues
[license-shield]: https://img.shields.io/github/license/GEMScienceTools/oq-vmtk?style=for-the-badge
[license-url]: https://github.com/GEMScienceTools/oq-vmtk/blob/main/LICENSE.txt
