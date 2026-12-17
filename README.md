# HAPO: Harmonic Adaptive Penalty Operator

Source code for the **Harmonic Adaptive Penalty Operator (HAPO)** regression method for time-series harmonic analysis.

**Reference:**  
Zhou, Q., Zhu, Z., Xian, G., & Li, C. (2022). A novel regression method for harmonic analysis of time series. *ISPRS Journal of Photogrammetry and Remote Sensing*, 185, 48–61. https://doi.org/10.1016/j.isprsjprs.2022.01.006

## Overview

HAPO introduces a new penalty function designed to suppress unnecessary fluctuations in harmonic regression models and reduce overfitting in time-series analysis.

### Updates
* **2026-12-16:** Improved code efficiency (assisted by ChatGPT).

### Graphical Abstract

![Comparison of HAPO, LASSO, OLS, and Ridge harmonic regression models on a Landsat NIR time series with a data gap](https://github.com/zhouqiang06/Harmonic-Adaptive-Penalty-Operator-HAPO-/blob/main/Graphical_abstract.png?raw=true)

This figure compares harmonic regression models from four methods—**HAPO** (Harmonic Adaptive Penalty Operator), **LASSO** (least absolute shrinkage and selection operator), **OLS** (ordinary least squares), and **Ridge** (Ridge regression)—on a Landsat near-infrared (NIR) surface reflectance time series containing a ~4-month data gap between March and August. HAPO remains unaffected by the gap compared to the other methods.

* **Data source:** [USGS EarthExplorer](https://earthexplorer.usgs.gov/) — Landsat Analysis Ready Data (ARD)
* **Study site:** Grassland near Montgomery, Alabama, USA (`32.408041° N, -86.272600° E`)

## Installation

Using an [Anaconda](https://www.anaconda.com/) virtual environment is strongly recommended for development and testing.

### System Requirements
* `python3-dev`
* `python-virtualenv`

### Python Dependencies
* `numpy >= 1.18.1`
* `scikit-learn >= 0.22.1`
* `scipy >= 1.4.1`

## Usage

Run `test.py` to reproduce the example output below:

```bash
python test.py
