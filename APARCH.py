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
import numdifftools as nd
from numpy.linalg import inv
from scipy import stats as spstats   # For kurtosis, skewness, JB



def fMinusLogLikelihoodAPARCHNormaal(vTheta):
    dOmega = vTheta[0]
    dAlpha = vTheta[1]
    dGamma = vTheta[2]
    dBeta  = vTheta[3]
    dDelta = vTheta[4]

    iT             = len(g_vR)
    vSigmaDelta    = np.ones((iT, 1))
    vSigmaDelta[0] = np.var(g_vR) ** (dDelta / 2)
    for t in range(1, iT):
        dInner         = np.maximum(np.abs(g_vR[t-1]) - dGamma * g_vR[t-1], 1e-8)
        vSigmaDelta[t] = dOmega + dAlpha * dInner**dDelta + dBeta * vSigmaDelta[t-1]
    vH = np.maximum(vSigmaDelta ** (2 / dDelta), 1e-8)

    vLogPdf = -0.5 * np.log(2 * np.pi) - 0.5 * np.log(vH) \
              - 0.5 * g_vR**2 / vH
    return -np.sum(vLogPdf)


def fMinusLogLikelihoodAPARCHStudentT(vTheta):
    dOmega = vTheta[0]
    dAlpha = vTheta[1]
    dGamma = vTheta[2]
    dBeta  = vTheta[3]
    dDelta = vTheta[4]
    dNu    = vTheta[5]

    iT             = len(g_vR)
    vSigmaDelta    = np.ones((iT, 1))
    vSigmaDelta[0] = np.var(g_vR) ** (dDelta / 2)
    for t in range(1, iT):
        dInner         = np.maximum(np.abs(g_vR[t-1]) - dGamma * g_vR[t-1], 1e-8)
        vSigmaDelta[t] = dOmega + dAlpha * dInner**dDelta + dBeta * vSigmaDelta[t-1]
    vH = np.maximum(vSigmaDelta ** (2 / dDelta), 1e-8)

    vLogPdf = gammaln((dNu + 1) / 2) - gammaln(dNu / 2) \
              - 0.5 * np.log((dNu - 2) * np.pi * vH) \
              - 0.5 * (dNu + 1) * np.log(1 + g_vR**2 / ((dNu - 2) * vH))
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


def fMinusLogLikelihoodAPARCHSkewedT(vTheta):
    dOmega = vTheta[0]
    dAlpha = vTheta[1]
    dGamma = vTheta[2]
    dBeta  = vTheta[3]
    dDelta = vTheta[4]
    dNu    = vTheta[5]
    dLam   = vTheta[6]

    iT             = len(g_vR)
    vSigmaDelta    = np.ones((iT, 1))
    vSigmaDelta[0] = np.var(g_vR) ** (dDelta / 2)
    for t in range(1, iT):
        dInner         = np.maximum(np.abs(g_vR[t-1]) - dGamma * g_vR[t-1], 1e-8)
        vSigmaDelta[t] = dOmega + dAlpha * dInner**dDelta + dBeta * vSigmaDelta[t-1]
    vH = np.maximum(vSigmaDelta ** (2 / dDelta), 1e-8)

    vSqrtH  = np.sqrt(vH)
    vZ      = g_vR / vSqrtH
    vLogPdf = _fHansenSkewedT_LogPdf(vZ, dNu, dLam) - np.log(vSqrtH)
    return -np.sum(vLogPdf)


def main():

    global g_vR

    sDataDir = r"C:\Users\maike\OneDrive\Bureaublad\ThesisX\Data"
    lPeriods = [
       # ("Full",       "SP500_Full.csv"),
        #("Pre-Crisis", "SP500_PreCrisis.csv"),
        ("Crisis",     "SP500_Crisis2008.csv"),
       # ("COVID",      "SP500_COVID.csv"),
       # ("Recovery",   "SP500_Recovery.csv"),
    ]

# descriptive stats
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

    # Tabel descriptive stats
    print(f"  {'Period':13} {'T':>6} {'Mean.':>8} {'Min':>9} {'Max':>9} {'SD':>8} {'Kurtosis':>10} {'Skew.':>9} {'JB':>10}")
    for nm, _ in lPeriods:
        n, avg, mn, mx, sd, k, s, jb = desc[nm]
        print(f"  {nm:13} {n:6} {avg:8.4f} {mn:9.4f} {mx:9.4f} {sd:8.4f} {k:10.4f} {s:9.4f} {jb:10.2f}")


    #  Estimate each period

    NP_DIST = {'Normal': 5, 'Student-t': 6, 'Skewed-t': 7}
    PNAMES  = ['omega', 'alpha', 'gamma', 'beta', 'delta', 'nu', 'lambda']
    dists   = ['Normal', 'Student-t', 'Skewed-t']
    W       = 14

    for sPeriodeNaam, sBestand in lPeriods:

        iNumInSampleObservations = len(data[sPeriodeNaam])
        g_vR = data[sPeriodeNaam][0:iNumInSampleObservations]
        T    = len(g_vR)
        res  = {}


        # NORMAL

        vTheta_ini  = [0.1, 0.05, 0.05, 0.85, 2.0]
        vTheta_bnds = [(1e-6, 5), (0, 1), (-0.999, 0.999), (0, 1), (0.1, 5)]

        vTheta_ML = fmin_slsqp(fMinusLogLikelihoodAPARCHNormaal, vTheta_ini,
                                bounds=vTheta_bnds)

        mHessianofMinusLogL = nd.Hessian(fMinusLogLikelihoodAPARCHNormaal)(vTheta_ML)
        try:
            mCovariance_MLE = inv(mHessianofMinusLogL)
            if not np.all(np.isfinite(mCovariance_MLE)):
                raise ValueError
            np.linalg.cholesky(mCovariance_MLE)
        except:
            vScale          = np.maximum(np.abs(vTheta_ML) * 0.02, 1e-4)
            mCovariance_MLE = np.diag(vScale**2)
        vStandardErrors = np.sqrt(np.abs(np.diag(mCovariance_MLE)))

        logL  = -fMinusLogLikelihoodAPARCHNormaal(vTheta_ML)
        iK    = len(vTheta_ML)
        res['Normal'] = (vTheta_ML, vStandardErrors, logL,
                         (2*iK - 2*logL) / T,
                         (iK * np.log(T) - 2*logL) / T)


        # dTimeStart     = timeit.default_timer()
        # iNdraws        = 200
        # iBurnIn        = 50
        # iNumAcceptance = 0
        # mTheta         = np.zeros((iNdraws, len(vTheta_ML)))
        # mTheta[0]      = vTheta_ML
        # for i in range(1, iNdraws):
        #     vTheta_candidate = multivariate_normal.rvs(mTheta[i-1], mCovariance_MLE)
        #     if (vTheta_candidate[0] < 0) or (vTheta_candidate[1] < 0) \
        #        or (vTheta_candidate[2] <= -1) or (vTheta_candidate[2] >= 1) \
        #        or (vTheta_candidate[3] < 0) or (vTheta_candidate[4] <= 0):
        #         mTheta[i] = mTheta[i-1]
        #     else:
        #         dAccProb = min(np.exp(-fMinusLogLikelihoodAPARCHNormaal(vTheta_candidate)
        #                               + fMinusLogLikelihoodAPARCHNormaal(mTheta[i-1])), 1)
        #         dU = np.random.uniform(0, 1)
        #         if dU < dAccProb:
        #             mTheta[i]      = vTheta_candidate
        #             iNumAcceptance = iNumAcceptance + 1
        #         else:
        #             mTheta[i] = mTheta[i-1]
        # dAcceptancePercentage = 100 * iNumAcceptance / iNdraws
        # vTheta_posterior_mean  = np.mean(mTheta[iBurnIn:], axis=0)
        # vTheta_posterior_stdev = np.std( mTheta[iBurnIn:], axis=0)


        #STUDENT-T

        vTheta_ini  = [0.1, 0.05, 0.05, 0.85, 2.0, 6.0]
        vTheta_bnds = [(1e-6, 5), (0, 1), (-0.999, 0.999), (0, 1), (0.1, 5), (2.1, 30)]

        vTheta_ML = fmin_slsqp(fMinusLogLikelihoodAPARCHStudentT, vTheta_ini,
                                bounds=vTheta_bnds)

        mHessianofMinusLogL = nd.Hessian(fMinusLogLikelihoodAPARCHStudentT)(vTheta_ML)
        try:
            mCovariance_MLE = inv(mHessianofMinusLogL)
            if not np.all(np.isfinite(mCovariance_MLE)):
                raise ValueError
            np.linalg.cholesky(mCovariance_MLE)
        except:
            vScale          = np.maximum(np.abs(vTheta_ML) * 0.02, 1e-4)
            mCovariance_MLE = np.diag(vScale**2)
        vStandardErrors = np.sqrt(np.abs(np.diag(mCovariance_MLE)))

        logL  = -fMinusLogLikelihoodAPARCHStudentT(vTheta_ML)
        iK    = len(vTheta_ML)
        res['Student-t'] = (vTheta_ML, vStandardErrors, logL,
                            (2*iK - 2*logL) / T,
                            (iK * np.log(T) - 2*logL) / T)


        # dTimeStart     = timeit.default_timer()
        # iNdraws        = 200
        # iBurnIn        = 50
        # iNumAcceptance = 0
        # mTheta         = np.zeros((iNdraws, len(vTheta_ML)))
        # mTheta[0]      = vTheta_ML
        # for i in range(1, iNdraws):
        #     vTheta_candidate = multivariate_normal.rvs(mTheta[i-1], mCovariance_MLE)
        #     if (vTheta_candidate[0] < 0) or (vTheta_candidate[1] < 0) \
        #        or (vTheta_candidate[2] <= -1) or (vTheta_candidate[2] >= 1) \
        #        or (vTheta_candidate[3] < 0) or (vTheta_candidate[4] <= 0) \
        #        or (vTheta_candidate[5] < 2) or (vTheta_candidate[5] > 30):
        #         mTheta[i] = mTheta[i-1]
        #     else:
        #         dAccProb = min(np.exp(-fMinusLogLikelihoodAPARCHStudentT(vTheta_candidate)
        #                               + fMinusLogLikelihoodAPARCHStudentT(mTheta[i-1])), 1)
        #         dU = np.random.uniform(0, 1)
        #         if dU < dAccProb:
        #             mTheta[i]      = vTheta_candidate
        #             iNumAcceptance = iNumAcceptance + 1
        #         else:
        #             mTheta[i] = mTheta[i-1]
        # dAcceptancePercentage = 100 * iNumAcceptance / iNdraws
        # vTheta_posterior_mean  = np.mean(mTheta[iBurnIn:], axis=0)
        # vTheta_posterior_stdev = np.std( mTheta[iBurnIn:], axis=0)


        #SKEWED STUDENT-T

        vTheta_ini  = [0.1, 0.05, 0.05, 0.85, 2.0, 6.0, 0.0]
        vTheta_bnds = [(1e-6, 5), (0, 1), (-0.999, 0.999), (0, 1),
                       (0.1, 5), (2.1, 30), (-0.999, 0.999)]

        vTheta_ML = fmin_slsqp(fMinusLogLikelihoodAPARCHSkewedT, vTheta_ini,
                                bounds=vTheta_bnds)

        mHessianofMinusLogL = nd.Hessian(fMinusLogLikelihoodAPARCHSkewedT)(vTheta_ML)
        try:
            mCovariance_MLE = inv(mHessianofMinusLogL)
            if not np.all(np.isfinite(mCovariance_MLE)):
                raise ValueError
            np.linalg.cholesky(mCovariance_MLE)
        except:
            vScale          = np.maximum(np.abs(vTheta_ML) * 0.02, 1e-4)
            mCovariance_MLE = np.diag(vScale**2)
        vStandardErrors = np.sqrt(np.abs(np.diag(mCovariance_MLE)))

        logL  = -fMinusLogLikelihoodAPARCHSkewedT(vTheta_ML)
        iK    = len(vTheta_ML)
        res['Skewed-t'] = (vTheta_ML, vStandardErrors, logL,
                           (2*iK - 2*logL) / T,
                           (iK * np.log(T) - 2*logL) / T)


        # dTimeStart     = timeit.default_timer()
        # iNdraws        = 200
        # iBurnIn        = 50
        # iNumAcceptance = 0
        # mTheta         = np.zeros((iNdraws, len(vTheta_ML)))
        # mTheta[0]      = vTheta_ML
        # for i in range(1, iNdraws):
        #     vTheta_candidate = multivariate_normal.rvs(mTheta[i-1], mCovariance_MLE)
        #     if (vTheta_candidate[0] < 0) or (vTheta_candidate[1] < 0) \
        #        or (vTheta_candidate[2] <= -1) or (vTheta_candidate[2] >= 1) \
        #        or (vTheta_candidate[3] < 0) or (vTheta_candidate[4] <= 0) \
        #        or (vTheta_candidate[5] < 2) or (vTheta_candidate[5] > 30) \
        #        or (vTheta_candidate[6] <= -1) or (vTheta_candidate[6] >= 1):
        #         mTheta[i] = mTheta[i-1]
        #     else:
        #         dAccProb = min(np.exp(-fMinusLogLikelihoodAPARCHSkewedT(vTheta_candidate)
        #                               + fMinusLogLikelihoodAPARCHSkewedT(mTheta[i-1])), 1)
        #         dU = np.random.uniform(0, 1)
        #         if dU < dAccProb:
        #             mTheta[i]      = vTheta_candidate
        #             iNumAcceptance = iNumAcceptance + 1
        #         else:
        #             mTheta[i] = mTheta[i-1]
        # dAcceptancePercentage = 100 * iNumAcceptance / iNdraws
        # vTheta_posterior_mean  = np.mean(mTheta[iBurnIn:], axis=0)
        # vTheta_posterior_stdev = np.std( mTheta[iBurnIn:], axis=0)


        #Table 2 print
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

        row = f"  {'beta':<14}"
        for d in dists:
            th = res[d][0]
            row += f"  {th[3]:>{W}.4f}"
        print(row)

        for lbl, idx, fmt in [('Log-lik', 2, '.3f'),
                               ('AIC',    3, '.4f'),
                               ('BIC',    4, '.4f')]:
            row = f"  {lbl:<14}"
            for d in dists:
                row += f"  {res[d][idx]:>{W}{fmt}}"
            print(row)

    print()


if __name__ == "__main__":
    main()
