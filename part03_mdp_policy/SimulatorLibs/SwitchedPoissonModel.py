"""
sp_switched_poisson.py
Parameter-estimation helpers for the two-state MMPP / PMPP models
described in Shah-Heydari & Le-Ngoc (CCECE 2003).

Author: <your-name>
Last updated: 2025-06-15
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import curve_fit, minimize_scalar
from scipy.stats import poisson
from typing import Sequence, Tuple

# --------------------------------------------------------------------- #
# Utility: IDC estimate from raw counts                                 #
# --------------------------------------------------------------------- #
def idc_curve(counts: Sequence[int], T: float,
              k_max: int | None = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Estimate the Index of Dispersion for Counts
        I(kT) = Var[ N_{kT} ] / E[ N_{kT} ]
    for aggregation factors k = 1 … k_max.

    Parameters
    ----------
    counts : array_like
        Packet counts collected over successive, *non-overlapping* intervals of length T.
    T : float
        Observation interval (seconds, ms, …).
    k_max : int, optional
        Largest multiple of T to consider.  Default = len(counts)//20.

    Returns
    -------
    t : ndarray
        The time points k*T.
    I : ndarray
        IDC values at those points.
    """
    x = np.asarray(counts, dtype=float)
    n = len(x)
    if k_max is None:
        k_max = max(2, n // 20)

    t_vals, idc_vals = [], []
    for k in range(1, k_max + 1):
        # windows of length k (overlapping is fine – increases sample size)
        win = np.lib.stride_tricks.sliding_window_view(x, k).sum(axis=1)
        if win.size < 2:
            break
        idc_vals.append(win.var(ddof=1) / win.mean())
        t_vals.append(k * T)
    return np.asarray(t_vals), np.asarray(idc_vals)


# --------------------------------------------------------------------- #
# Theoretical IDC of a 2-state MMPP                                     #
# --------------------------------------------------------------------- #
def _idc_mmpp(t: np.ndarray, r_sum: float, I_inf: float) -> np.ndarray:
    """
    IDC(t) for a 2-state MMPP when written in the reduced form given in
    the paper (eq. (3)):  all structure is absorbed into r_sum and I_inf.

        I(t) = 1 + (I_inf - 1) * ( r_sum*t - 1 + exp(-r_sum*t) ) / (r_sum*t)

    """
    z = r_sum * t
    f = (z - 1 + np.exp(-z)) / z
    return 1.0 + (I_inf - 1.0) * f


# --------------------------------------------------------------------- #
# Short-range-dependent traffic : MMPP                                  #
# --------------------------------------------------------------------- #
def estimate_mmpp(counts: Sequence[int],
                  T: float,
                  k_max: int | None = None
                  ) -> dict[str, float]:
    """
    Match a 2-state MMPP to the observed counting process using
    the Shah-Heydari & Le-Ngoc two-step method.

    Returns
    -------
    dict with keys: lambda1, lambda2, r1, r2, a, I_inf, r_sum
    """
    # 0. basic stats
    counts = np.asarray(counts, dtype=float)
    lam_bar = counts.mean() / T

    # 1. empirical IDC
    t, I_emp = idc_curve(counts, T, k_max)
    I_inf = I_emp[-1]     # use the largest horizon as plateau approx

    # 2. fit r_sum from early part of IDC
    early = slice(0, max(3, len(t)//3))          # first third of points
    popt, _ = curve_fit(lambda tt, rs: _idc_mmpp(tt, rs, I_inf),
                        t[early], I_emp[early],
                        p0=(1.0 / T))            # initial guess
    r_sum = float(popt[0])

    # 3. grid-search for 'a' via the pdf fit
    hist_k = np.bincount(counts.astype(int))
    k_vals = np.arange(hist_k.size)
    pdf_emp = hist_k / hist_k.sum()

    def nll(a: float) -> float:
        if a <= 0.0 or a >= 1.0:
            return np.inf
        # Δ from eq. (A)  — see derivation in answer text
        delta = np.sqrt(max(0.0, (I_inf - 1) * lam_bar * r_sum ** 2 / (2 * a * (1 - a))))
        lam1 = lam_bar + (1 - a) * delta
        lam2 = lam_bar - a * delta
        if min(lam1, lam2) <= 0:
            return np.inf
        pdf_model = a * poisson.pmf(k_vals, lam1 * T) + (1 - a) * poisson.pmf(k_vals, lam2 * T)
        # sum over only observed k to avoid −inf
        pdf_model = np.clip(pdf_model, 1e-12, 1)
        return -np.dot(hist_k, np.log(pdf_model))

    opt = minimize_scalar(nll, bounds=(1e-3, 1 - 1e-3), method='bounded')
    a_opt = float(opt.x)

    # 4. recover full parameters
    delta = np.sqrt((I_inf - 1) * lam_bar * r_sum ** 2 / (2 * a_opt * (1 - a_opt)))
    lam1 = lam_bar + (1 - a_opt) * delta
    lam2 = lam_bar - a_opt * delta
    r2 = a_opt * r_sum                      # eq. (5)
    r1 = (1 - a_opt) * r_sum

    return dict(lambda1=lam1, lambda2=lam2,
                r1=r1, r2=r2,
                a=a_opt, I_inf=I_inf, r_sum=r_sum)


# --------------------------------------------------------------------- #
# Long-range-dependent traffic : PMPP                                   #
# --------------------------------------------------------------------- #
def _slope(x: np.ndarray, y: np.ndarray) -> float:
    """OLS slope of log-y on log-x."""
    coef = np.polyfit(np.log(x), np.log(y), 1)
    return coef[0]

def estimate_pmpp(counts: Sequence[int],
                  T: float,
                  k_max: int | None = None
                  ) -> dict[str, float]:
    """
    Match the 2-state PMPP described in Section 4 of the paper.

    Returns
    -------
    dict with keys: lambda1, lambda2, p, H
    """
    # 0. basic stats
    counts = np.asarray(counts, dtype=float)
    lam_bar = counts.mean() / T

    # 1. empirical IDC
    t, I_emp = idc_curve(counts, T, k_max)

    # 2. Hurst parameter from slope of log-log IDC beyond the Poisson regime
    take = slice(max(1, len(t)//4), None)      # exclude the very first point
    slope = _slope(t[take], I_emp[take])
    H = (slope + 1) / 2.0
    p_shape = 3 - 2 * H                       # p = 3 − 2H   (Section 4)

    # 3. pdf fit with a ≃ 0.5  and  λ1 + λ2 = 2*lam_bar
    hist_k = np.bincount(counts.astype(int))
    k_vals = np.arange(hist_k.size)

    def nll(lam1: float) -> float:
        lam2 = 2 * lam_bar - lam1
        if min(lam1, lam2) <= 0:
            return np.inf
        pdf_model = 0.5 * poisson.pmf(k_vals, lam1 * T) + 0.5 * poisson.pmf(k_vals, lam2 * T)
        pdf_model = np.clip(pdf_model, 1e-12, 1)
        return -np.dot(hist_k, np.log(pdf_model))

    opt = minimize_scalar(nll, bounds=(1e-3, 2 * lam_bar - 1e-3), method='bounded')
    lam1 = float(opt.x)
    lam2 = 2 * lam_bar - lam1

    return dict(lambda1=lam1, lambda2=lam2, p=p_shape, H=H)


# --------------------------------------------------------------------- #
# Convenience wrapper                                                   #
# --------------------------------------------------------------------- #
def fit_switched_poisson(counts: Sequence[int], T: float,
                         long_range: bool | None = None,
                         k_max: int | None = None) -> dict:
    """
    Automatically choose the model by inspection of the IDC curve
    (monotone --> PMPP, finite plateau --> MMPP) unless `long_range`
    is forced by the caller.
    """
    t, I_emp = idc_curve(counts, T, k_max)
    monotone = np.all(np.diff(I_emp) > -1e-3)
    use_pmpp = long_range if long_range is not None else monotone and I_emp[-1] > 5

    if use_pmpp:
        return {"model": "PMPP", **estimate_pmpp(counts, T, k_max)}
    return {"model": "MMPP", **estimate_mmpp(counts, T, k_max)}
