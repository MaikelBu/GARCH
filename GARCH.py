import numpy as np
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize, fmin_slsqp
from scipy.special import gammaln
from scipy.stats import multivariate_normal
import math
import timeit
import numdifftools as nd # For computation of the numerical Hessian (for the standard errors)
from numpy.linalg import inv # For inverting the Hessian matrix, for computing -Hessian^{-1}:
from scipy import stats as spstats   # For kurtosis, skewness, JB



# =============================================================================
#  LOG-LIKELIHOOD FUNCTIONS
# =============================================================================

def fMinusLogLikelihoodGARCHNormaal(vTheta):
    dOmega = vTheta[0]
    dAlpha = vTheta[1]
    dBeta  = vTheta[2]

    iT    = len(g_vR)
    vH    = np.ones((iT, 1))
    vH[0] = np.var(g_vR)
    for t in range(1, iT):
        vH[t] = dOmega + dAlpha * g_vR[t-1]**2 + dBeta * vH[t-1]

    vLogPdf = -0.5 * np.log(2 * np.pi) - 0.5 * np.log(vH) \
              - 0.5 * g_vR**2 / vH

    return -np.sum(vLogPdf)


def fMinusLogLikelihoodGARCHStudentT(vTheta):
    dOmega = vTheta[0]
    dAlpha = vTheta[1]
    dBeta  = vTheta[2]
    dNu    = vTheta[3]

    iT    = len(g_vR)
    vH    = np.ones((iT, 1))
    vH[0] = np.var(g_vR)
    for t in range(1, iT):
        vH[t] = dOmega + dAlpha * g_vR[t-1]**2 + dBeta * vH[t-1]

    vLogPdf = gammaln((dNu + 1) / 2) - gammaln(dNu / 2)               \
              - 0.5 * np.log((dNu - 2) * np.pi * vH)                  \
              - 0.5 * (dNu + 1) * np.log(1 + (g_vR**2) / ((dNu - 2) * vH))

    return -np.sum(vLogPdf)


def _fHansenSkewedT_LogPdf(vZ, dNu, dLam):
    dLogC = gammaln((dNu + 1) / 2) - gammaln(dNu / 2) - 0.5 * np.log(np.pi * (dNu - 2))
    dC    = np.exp(dLogC)
    dA    = 4 * dLam * dC * (dNu - 2) / (dNu - 1)
    dB    = np.sqrt(1 + 3 * dLam**2 - dA**2)
    vU    = np.where(vZ < -dA / dB,
                     (dB * vZ + dA) / (1 - dLam),
                     (dB * vZ + dA) / (1 + dLam))
    return np.log(dB) + dLogC - 0.5 * (dNu + 1) * np.log(1 + vU**2 / (dNu - 2))


def fMinusLogLikelihoodGARCHSkewedT(vTheta):
    dOmega = vTheta[0]
    dAlpha = vTheta[1]
    dBeta  = vTheta[2]
    dNu    = vTheta[3]
    dLam   = vTheta[4]

    iT    = len(g_vR)
    vH    = np.ones((iT, 1))
    vH[0] = np.var(g_vR)
    for t in range(1, iT):
        vH[t] = dOmega + dAlpha * g_vR[t-1]**2 + dBeta * vH[t-1]

    vSqrtH  = np.sqrt(vH)
    vZ      = g_vR / vSqrtH
    vLogPdf = _fHansenSkewedT_LogPdf(vZ, dNu, dLam) - np.log(vSqrtH)

    return -np.sum(vLogPdf)


# =============================================================================
#  OUT-OF-SAMPLE FORECAST FUNCTION
# =============================================================================

def fForecastVariance_GARCH(vTheta, vR_in, vR_oos):
    """
    1-step-ahead OOS variance forecasts for GARCH(1,1).
    Estimates in-sample variance path first, then forecasts OOS
    using actual returns as they become available (rolling).
    Proxy for true variance: squared returns r^2.
    Returns: (vH_oos, dRMSE, dMAE)
    """
    dOmega = vTheta[0]
    dAlpha = vTheta[1]
    dBeta  = vTheta[2]

    iT_in = len(vR_in)

    # In-sample variance path (needed to get last sigma^2)
    vH_in    = np.ones((iT_in, 1))
    vH_in[0] = np.var(vR_in)
    for t in range(1, iT_in):
        vH_in[t] = dOmega + dAlpha * vR_in[t-1]**2 + dBeta * vH_in[t-1]

    # 1-step-ahead OOS forecasts
    iT_oos = len(vR_oos)
    vH_oos = np.ones((iT_oos, 1))

    for t in range(iT_oos):
        if t == 0:
            dR_prev = float(vR_in[-1])
            dH_prev = float(vH_in[-1])
        else:
            dR_prev = float(vR_oos[t-1])
            dH_prev = float(vH_oos[t-1])
        vH_oos[t] = dOmega + dAlpha * dR_prev**2 + dBeta * dH_prev

    # Proxy: squared returns
    vProxy = vR_oos**2
    dRMSE  = np.sqrt(np.mean((vH_oos - vProxy)**2))
    dMAE   = np.mean(np.abs(vH_oos - vProxy))

    return vH_oos, dRMSE, dMAE


def fEstimateGARCH(fLL, vTheta_ini, vTheta_bnds, T):
    """Helper: estimate + standard errors + AIC/BIC for one distribution."""
    vTheta_ML = fmin_slsqp(fLL, vTheta_ini, bounds=vTheta_bnds)

    mHess = nd.Hessian(fLL)(vTheta_ML)
    try:
        mCov = inv(mHess)
        if not np.all(np.isfinite(mCov)):
            raise ValueError
        np.linalg.cholesky(mCov)
    except:
        vScale = np.maximum(np.abs(vTheta_ML) * 0.02, 1e-4)
        mCov   = np.diag(vScale**2)
    vSE = np.sqrt(np.abs(np.diag(mCov)))

    logL = -fLL(vTheta_ML)
    iK   = len(vTheta_ML)
    dAIC = (2 * iK - 2 * logL) / T
    dBIC = (iK * np.log(T) - 2 * logL) / T

    return vTheta_ML, vSE, logL, dAIC, dBIC


# =============================================================================
#  MAIN
# =============================================================================

def main():

    global g_vR

    sDataDir = r"C:\Users\maike\OneDrive\Bureaublad\ThesisX\Data"
    lPeriods = [
      #  ("Full",       "SP500_Full.csv"),
       # ("Pre-Crisis", "SP500_PreCrisis.csv"),
        ("Crisis",     "SP500_Crisis2008.csv"),
    #    ("COVID",      "SP500_COVID.csv"),
      #  ("Recovery",   "SP500_Recovery.csv"),
    ]

    # -------------------------------------------------------------------------
    # Descriptive statistics
    # -------------------------------------------------------------------------
    data = {}
    desc = {}
    for sPeriodeNaam, sBestand in lPeriods:
        sIn        = sDataDir + "\\" + sBestand
        df         = pd.read_csv(sIn, index_col='Date', parse_dates=True)
        df.drop(['Open', 'High', 'Low', 'Close', 'Volume'], axis=1, inplace=True)
        vPrice     = df.values
        iNumPrices = len(vPrice)
        vReturns   = 100 * (np.log(vPrice[1:iNumPrices]) - np.log(vPrice[0:(iNumPrices-1)]))
        vReturns   = vReturns.reshape(-1, 1)
        data[sPeriodeNaam] = vReturns

        v = vReturns.ravel()
        desc[sPeriodeNaam] = (
            len(v),
            np.mean(v),
            np.min(v),
            np.max(v),
            np.std(v, ddof=1),
            spstats.kurtosis(v, fisher=False),
            spstats.skew(v),
            len(v) / 6.0 * (spstats.skew(v)**2
                             + (spstats.kurtosis(v, fisher=False) - 3.0)**2 / 4.0),
        )

    print(f"  {'Period':13} {'T':>6} {'Mean.':>8} {'Min':>9} {'Max':>9} {'SD':>8} {'Kurtosis':>10} {'Skew.':>9} {'JB':>10}")
    for nm, _ in lPeriods:
        n, avg, mn, mx, sd, k, s, jb = desc[nm]
        print(f"  {nm:13} {n:6} {avg:8.4f} {mn:9.4f} {mx:9.4f} {sd:8.4f} {k:10.4f} {s:9.4f} {jb:10.2f}")

    # -------------------------------------------------------------------------
    # Estimation + OOS evaluation per period
    # -------------------------------------------------------------------------
    NP_DIST = {'Normal': 3, 'Student-t': 4, 'Skewed-t': 5}
    PNAMES  = ['omega', 'alpha', 'beta', 'nu', 'lambda']
    dists   = ['Normal', 'Student-t', 'Skewed-t']
    W       = 14

    # OOS split ratio
    dSplitRatio = 0.80

    for sPeriodeNaam, sBestand in lPeriods:

        vAllReturns = data[sPeriodeNaam]
        T           = len(vAllReturns)
        iSplit      = int(dSplitRatio * T)
        vR_in       = vAllReturns[:iSplit]
        vR_oos      = vAllReturns[iSplit:]
        T_in        = len(vR_in)
        T_oos       = len(vR_oos)

        print(f"\n{'='*70}")
        print(f"  GARCH(1,1) — {sPeriodeNaam}  (T={T}, in-sample={T_in}, OOS={T_oos})")
        print(f"{'='*70}")

        # =================================================================
        # IN-SAMPLE estimation (full period for parameter table + AIC/BIC)
        # =================================================================
        g_vR = vAllReturns
        res  = {}

        # --- Normal ---
        res['Normal'] = fEstimateGARCH(
            fMinusLogLikelihoodGARCHNormaal,
            [0.1, 0.05, 0.90],
            [(1e-6, 1), (0, 1), (0, 1)],
            T
        )

        # --- Student-t ---
        res['Student-t'] = fEstimateGARCH(
            fMinusLogLikelihoodGARCHStudentT,
            [0.1, 0.05, 0.90, 6.0],
            [(1e-6, 1), (0, 1), (0, 1), (2.1, 30)],
            T
        )

        # --- Skewed-t ---
        res['Skewed-t'] = fEstimateGARCH(
            fMinusLogLikelihoodGARCHSkewedT,
            [0.1, 0.05, 0.90, 6.0, 0.0],
            [(1e-6, 1), (0, 1), (0, 1), (2.1, 30), (-0.999, 0.999)],
            T
        )

        # --- Print parameter table ---
        print(f"\n  [IN-SAMPLE — full period, T={T}]")
        print(f"  {'Parameter':<14}" + "".join(f"  {d:>{W}}" for d in dists))

        for pi, pn in enumerate(PNAMES):
            row_v = f"  {pn:<14}"
            row_s = f"  {'':14}"
            for d in dists:
                th, se, *_ = res[d]
                if pi < NP_DIST[d]:
                    row_v += f"  {th[pi]:>{W}.4f}"
                    row_s += f"  {'('+f'{se[pi]:.4f}'+')':>{W}}"
                else:
                    row_v += f"  {'---':>{W}}"
                    row_s += f"  {'':>{W}}"
            print(row_v)
            print(row_s)

        row = f"  {'alpha+beta':<14}"
        for d in dists:
            th = res[d][0]
            row += f"  {th[1]+th[2]:>{W}.4f}"
        print(row)

        for lbl, idx, fmt in [('Log-lik', 2, '.3f'),
                               ('AIC',    3, '.4f'),
                               ('BIC',    4, '.4f')]:
            row = f"  {lbl:<14}"
            for d in dists:
                row += f"  {res[d][idx]:>{W}{fmt}}"
            print(row)

        # =================================================================
        # OUT-OF-SAMPLE evaluation (80% in-sample → forecast 20%)
        # =================================================================
        print(f"\n  [OUT-OF-SAMPLE — estimated on T_in={T_in}, forecast T_oos={T_oos}]")
        print(f"  Proxy for true variance: squared returns (r^2)")

        # Re-estimate on in-sample portion only
        g_vR   = vR_in
        res_oos = {}

        # Normal
        vTheta_oos = fmin_slsqp(fMinusLogLikelihoodGARCHNormaal,
                                 [0.1, 0.05, 0.90],
                                 bounds=[(1e-6, 1), (0, 1), (0, 1)])
        _, dRMSE, dMAE = fForecastVariance_GARCH(vTheta_oos, vR_in, vR_oos)
        res_oos['Normal'] = (dRMSE, dMAE)

        # Student-t
        vTheta_oos = fmin_slsqp(fMinusLogLikelihoodGARCHStudentT,
                                 [0.1, 0.05, 0.90, 6.0],
                                 bounds=[(1e-6, 1), (0, 1), (0, 1), (2.1, 30)])
        _, dRMSE, dMAE = fForecastVariance_GARCH(vTheta_oos, vR_in, vR_oos)
        res_oos['Student-t'] = (dRMSE, dMAE)

        # Skewed-t
        vTheta_oos = fmin_slsqp(fMinusLogLikelihoodGARCHSkewedT,
                                 [0.1, 0.05, 0.90, 6.0, 0.0],
                                 bounds=[(1e-6, 1), (0, 1), (0, 1), (2.1, 30), (-0.999, 0.999)])
        _, dRMSE, dMAE = fForecastVariance_GARCH(vTheta_oos, vR_in, vR_oos)
        res_oos['Skewed-t'] = (dRMSE, dMAE)

        # Restore g_vR to full data
        g_vR = vAllReturns

        # Print OOS table
        print(f"  {'Metric':<14}" + "".join(f"  {d:>{W}}" for d in dists))
        for metric_name, metric_idx in [('RMSE', 0), ('MAE', 1)]:
            row = f"  {metric_name:<14}"
            for d in dists:
                row += f"  {res_oos[d][metric_idx]:>{W}.4f}"
            print(row)

    print()


if __name__ == "__main__":
    main()
