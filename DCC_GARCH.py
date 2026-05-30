import numpy as np
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.optimize import fmin_slsqp
from scipy.special import gammaln
from scipy import stats as spstats
import numdifftools as nd
from numpy.linalg import inv

# =============================================================================
#  INSTELLINGEN
#  Verander hier de tickers en periodes naar wens
# =============================================================================

# Sector ETF tickers (Yahoo Finance)
TICKER_1   = "XLF"   # Financial sector
TICKER_2   = "XLK"   # Technology sector
LABEL_1    = "Financials (XLF)"
LABEL_2    = "Technology (XLK)"

# Volledige steekproef
FULL_START  = "2002-01-01"
FULL_END    = "2023-12-31"

# Periodes voor arcering in de plot
PERIODS = {
    "Pre-Crisis"       : ("2003-01-01", "2007-12-31"),
    "Financial Crisis" : ("2008-01-01", "2009-12-31"),
    "Recovery"         : ("2010-01-01", "2019-12-31"),
    "COVID-19"         : ("2020-01-01", "2021-12-31"),
}

PERIOD_COLORS = {
    "Pre-Crisis"       : ("lightblue",   0.25),
    "Financial Crisis" : ("salmon",      0.40),
    "Recovery"         : ("lightgreen",  0.20),
    "COVID-19"         : ("orange",      0.40),
}

# =============================================================================
#  DATA LADEN  (via yfinance of vanuit CSV)
# =============================================================================

def fLoadData(sTicker, sStart, sEnd):
    """
    Probeer yfinance; als dat niet werkt, lees CSV uit de Data-map.
    CSV moet kolommen hebben: Date, Adj Close  (of Close).
    """
    try:
        import yfinance as yf
        df = yf.download(sTicker, start=sStart, end=sEnd, progress=False)
        col = "Adj Close" if "Adj Close" in df.columns else "Close"
        vPrice = df[col].dropna().values
        vDates = df[col].dropna().index
        print(f"  {sTicker}: {len(vPrice)} prijzen geladen via yfinance")
        return vDates, vPrice
    except Exception:
        # Fallback: CSV in Data-map
        sPath = rf"C:\Users\maike\OneDrive\Bureaublad\ThesisX\Data\{sTicker}.csv"
        df    = pd.read_csv(sPath, index_col="Date", parse_dates=True)
        col   = "Adj Close" if "Adj Close" in df.columns else "Close"
        df    = df.loc[sStart:sEnd, [col]].dropna()
        vPrice = df[col].values
        vDates = df.index
        print(f"  {sTicker}: {len(vPrice)} prijzen geladen via CSV")
        return vDates, vPrice


def fComputeReturns(vDates, vPrice):
    """Log-returns in procenten."""
    vR     = 100 * np.diff(np.log(vPrice))
    vDates = vDates[1:]
    return vDates, vR.reshape(-1, 1)


# =============================================================================
#  STAP 1 — UNIVARIATE GARCH(1,1) NORMAL
#  (schat sigma_t per serie, geeft gestandaardiseerde residuen)
# =============================================================================

g_vR = None   # global gebruikt door likelihood functies

def fMinusLogLikelihoodGARCH_Normal(vTheta):
    dOmega = vTheta[0]
    dAlpha = vTheta[1]
    dBeta  = vTheta[2]
    iT     = len(g_vR)
    vH     = np.ones((iT, 1))
    vH[0]  = np.var(g_vR)
    for t in range(1, iT):
        vH[t] = dOmega + dAlpha * g_vR[t-1]**2 + dBeta * vH[t-1]
    vLogPdf = (-0.5 * np.log(2 * np.pi)
               - 0.5 * np.log(vH)
               - 0.5 * g_vR**2 / vH)
    return -np.sum(vLogPdf)


def fEstimateGARCH(vReturns):
    """
    Schat GARCH(1,1)-Normal op vReturns.
    Geeft terug: geschatte parameters, variantiereeks vH, gestandaardiseerde residuen vZ.
    """
    global g_vR
    g_vR = vReturns

    vTheta_ini  = [0.05, 0.05, 0.90]
    vTheta_bnds = [(1e-6, 1), (0, 0.5), (0, 0.9999)]

    vTheta_ML = fmin_slsqp(fMinusLogLikelihoodGARCH_Normal,
                            vTheta_ini, bounds=vTheta_bnds)

    iT     = len(g_vR)
    vH     = np.ones((iT, 1))
    vH[0]  = np.var(g_vR)
    dOmega, dAlpha, dBeta = vTheta_ML
    for t in range(1, iT):
        vH[t] = dOmega + dAlpha * g_vR[t-1]**2 + dBeta * vH[t-1]

    vSigma = np.sqrt(vH).ravel()
    vZ     = g_vR.ravel() / vSigma

    print(f"    omega={dOmega:.5f}  alpha={dAlpha:.4f}  beta={dBeta:.4f}"
          f"  (alpha+beta={dAlpha+dBeta:.4f})")
    return vTheta_ML, vH.ravel(), vZ


# =============================================================================
#  STAP 2 — DCC LOG-LIKELIHOOD EN SCHATTING
#  Model: Q_t = (1-a-b)*Qbar + a*z_{t-1}z'_{t-1} + b*Q_{t-1}
#         R_t = diag(Q_t)^{-1/2} * Q_t * diag(Q_t)^{-1/2}
# =============================================================================

def fDCC_LogLikelihood(vTheta, vZ1, vZ2):
    """Negatieve DCC log-likelihood voor parameters [a, b]."""
    dA = vTheta[0]
    dB = vTheta[1]

    if dA <= 0 or dB <= 0 or dA + dB >= 1:
        return 1e10

    iT   = len(vZ1)
    mZ   = np.column_stack([vZ1, vZ2])

    # Onvoorwaardelijke covariantiematrix van gestandaardiseerde residuen
    mQbar = np.cov(mZ.T)

    mQ    = mQbar.copy()
    dLogL = 0.0

    for t in range(1, iT):
        mQ = ((1 - dA - dB) * mQbar
              + dA * np.outer(mZ[t-1], mZ[t-1])
              + dB * mQ)

        # Correlatiematrix R_t
        vD   = np.sqrt(np.diag(mQ))
        dRho = mQ[0, 1] / (vD[0] * vD[1])
        dRho = np.clip(dRho, -0.9999, 0.9999)

        # Log-likelihood bijdrage (bivariate Normal DCC)
        dLogL += (-0.5 * np.log(1 - dRho**2)
                  - 0.5 / (1 - dRho**2) * (
                      vZ1[t]**2 + vZ2[t]**2 - 2 * dRho * vZ1[t] * vZ2[t])
                  + 0.5 * (vZ1[t]**2 + vZ2[t]**2))

    return -dLogL


def fEstimateDCC(vZ1, vZ2):
    """Schat DCC parameters a en b via MLE."""
    vTheta_ini  = [0.05, 0.90]
    vTheta_bnds = [(1e-6, 0.5), (1e-6, 0.9999)]

    vTheta_ML = fmin_slsqp(fDCC_LogLikelihood, vTheta_ini,
                            bounds=vTheta_bnds,
                            args=(vZ1, vZ2))
    dA, dB = vTheta_ML
    print(f"    DCC:  a={dA:.4f}  b={dB:.4f}  (a+b={dA+dB:.4f})")
    return dA, dB


def fGetDCC_Correlations(dA, dB, vZ1, vZ2):
    """Geeft tijdreeks van dynamische correlaties rho_t terug."""
    iT   = len(vZ1)
    mZ   = np.column_stack([vZ1, vZ2])
    mQbar = np.cov(mZ.T)
    mQ   = mQbar.copy()
    vRho = np.zeros(iT)

    for t in range(1, iT):
        mQ = ((1 - dA - dB) * mQbar
              + dA * np.outer(mZ[t-1], mZ[t-1])
              + dB * mQ)
        vD       = np.sqrt(np.diag(mQ))
        vRho[t]  = np.clip(mQ[0, 1] / (vD[0] * vD[1]), -0.9999, 0.9999)

    vRho[0] = vRho[1]   # initialisatie gelijkstellen aan t=1
    return vRho


# =============================================================================
#  ANALYSE PER PERIODE — gemiddelde correlatie per subperiode
# =============================================================================

def fPeriodStats(vDates, vRho):
    """Print gemiddelde en std van rho per gedefinieerde periode."""
    print(f"\n  {'Periode':<22} {'T':>5} {'Gem. rho':>10} {'Std rho':>10} {'Min rho':>10} {'Max rho':>10}")
    print(f"  {'-'*62}")
    for sNaam, (sStart, sEnd) in PERIODS.items():
        mask = (vDates >= pd.Timestamp(sStart)) & (vDates <= pd.Timestamp(sEnd))
        vRho_sub = vRho[mask]
        if len(vRho_sub) == 0:
            continue
        print(f"  {sNaam:<22} {len(vRho_sub):>5} "
              f"{np.mean(vRho_sub):>10.4f} "
              f"{np.std(vRho_sub):>10.4f} "
              f"{np.min(vRho_sub):>10.4f} "
              f"{np.max(vRho_sub):>10.4f}")


# =============================================================================
#  PLOT — dynamische correlatie met periodearcering
# =============================================================================

def fPlotCorrelations(vDates, vRho, vR1, vR2):
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

    # Kleurenlegenda voor periodes
    def fShadePeriods(ax):
        for sNaam, (sStart, sEnd) in PERIODS.items():
            dClr, dAlpha = PERIOD_COLORS[sNaam]
            ax.axvspan(pd.Timestamp(sStart), pd.Timestamp(sEnd),
                       alpha=dAlpha, color=dClr, label=sNaam)

    # --- Subplot 1: returns serie 1 ---
    axes[0].plot(vDates, vR1, color='steelblue', linewidth=0.6, alpha=0.8)
    fShadePeriods(axes[0])
    axes[0].set_ylabel("Log-return (%)", fontsize=10)
    axes[0].set_title(f"Log-returns {LABEL_1}", fontsize=11)
    axes[0].grid(True, alpha=0.3)

    # --- Subplot 2: returns serie 2 ---
    axes[1].plot(vDates, vR2, color='darkorange', linewidth=0.6, alpha=0.8)
    fShadePeriods(axes[1])
    axes[1].set_ylabel("Log-return (%)", fontsize=10)
    axes[1].set_title(f"Log-returns {LABEL_2}", fontsize=11)
    axes[1].grid(True, alpha=0.3)

    # --- Subplot 3: DCC correlatie ---
    axes[2].plot(vDates, vRho, color='darkred', linewidth=0.8, label='DCC correlatie ρ_t')
    axes[2].axhline(np.mean(vRho), color='black', linestyle='--',
                    linewidth=1, label=f'Gemiddeld ρ = {np.mean(vRho):.3f}')
    fShadePeriods(axes[2])
    axes[2].set_ylabel("Correlatie ρ_t", fontsize=10)
    axes[2].set_title(f"Dynamische correlatie: {LABEL_1} vs {LABEL_2}", fontsize=11)
    axes[2].set_ylim(-0.1, 1.05)
    axes[2].grid(True, alpha=0.3)

    # Legenda
    handles, labels = axes[2].get_legend_handles_labels()
    axes[2].legend(handles, labels, loc='upper left', fontsize=8, ncol=3)

    axes[2].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    axes[2].xaxis.set_major_locator(mdates.YearLocator(2))
    plt.xticks(rotation=45)

    plt.tight_layout()
    sFigPath = r"C:\Users\maike\OneDrive\Bureaublad\ThesisX\DCC_correlatie.png"
    plt.savefig(sFigPath, dpi=150, bbox_inches='tight')
    print(f"\n  Plot opgeslagen als: {sFigPath}")
    plt.show()


# =============================================================================
#  MAIN
# =============================================================================

def main():

    print("=" * 60)
    print("  DCC-GARCH: Dynamische correlatie tussen sectoren")
    print(f"  {LABEL_1}  vs  {LABEL_2}")
    print("=" * 60)

    # --- Data laden ---
    print(f"\n[1] Data laden ({FULL_START} t/m {FULL_END})")
    vDates1, vPrice1 = fLoadData(TICKER_1, FULL_START, FULL_END)
    vDates2, vPrice2 = fLoadData(TICKER_2, FULL_START, FULL_END)

    # Gemeenschappelijke datums (inner join)
    vDates1r, vR1 = fComputeReturns(vDates1, vPrice1)
    vDates2r, vR2 = fComputeReturns(vDates2, vPrice2)

    dfR1 = pd.Series(vR1.ravel(), index=vDates1r)
    dfR2 = pd.Series(vR2.ravel(), index=vDates2r)
    dfJoint = pd.concat([dfR1, dfR2], axis=1, join='inner').dropna()
    dfJoint.columns = [TICKER_1, TICKER_2]

    vDates = dfJoint.index
    vR1    = dfJoint[TICKER_1].values.reshape(-1, 1)
    vR2    = dfJoint[TICKER_2].values.reshape(-1, 1)
    print(f"  Gemeenschappelijke observaties: T = {len(vDates)}")

    # Beschrijvende statistieken
    print(f"\n  {'':15} {'Mean':>8} {'SD':>8} {'Skew':>8} {'Kurt':>8}")
    for lbl, vR in [(TICKER_1, vR1.ravel()), (TICKER_2, vR2.ravel())]:
        print(f"  {lbl:<15} {np.mean(vR):>8.4f} {np.std(vR):>8.4f} "
              f"{spstats.skew(vR):>8.4f} {spstats.kurtosis(vR, fisher=False):>8.4f}")

    # --- Stap 1: Univariate GARCH per serie ---
    print(f"\n[2] Stap 1 — Univariate GARCH(1,1) per serie")
    print(f"  {TICKER_1}:")
    _, vH1, vZ1 = fEstimateGARCH(vR1)
    print(f"  {TICKER_2}:")
    _, vH2, vZ2 = fEstimateGARCH(vR2)

    # --- Stap 2: DCC parameters schatten ---
    print(f"\n[3] Stap 2 — DCC parameter schatting")
    dA, dB = fEstimateDCC(vZ1, vZ2)

    # --- Dynamische correlaties berekenen ---
    print(f"\n[4] Dynamische correlaties berekenen")
    vRho = fGetDCC_Correlations(dA, dB, vZ1, vZ2)
    print(f"  Gemiddelde correlatie (volledig): {np.mean(vRho):.4f}")

    # --- Periodestatistieken ---
    print(f"\n[5] Gemiddelde correlatie per periode")
    fPeriodStats(vDates, vRho)

    # --- Plot ---
    print(f"\n[6] Plot maken")
    fPlotCorrelations(vDates, vRho, vR1.ravel(), vR2.ravel())

    print("\nKlaar.")


if __name__ == "__main__":
    main()
