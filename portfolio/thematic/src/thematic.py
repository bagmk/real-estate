"""Thematic (AI + cybersecurity) taxable-account portfolio optimization.

Data: Yahoo Finance daily adjusted close (dividends reinvested), fetched by fetch_data.sh.
Main estimation window: 2019-10 .. 2026-11 (limited by NET/CRWD listing dates).
ANT (IPO 2026-11-19) has ~13 trading days of history: it is NOT optimized; it is held at a
policy weight and its risk is modeled by assumption (see ANT_* constants).

Run: python3 thematic.py   (writes ../output/tables, ../output/figures)
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "..", "output")
TAB = os.path.join(OUT, "tables")
FIG = os.path.join(OUT, "figures")
os.makedirs(TAB, exist_ok=True)
os.makedirs(FIG, exist_ok=True)
SEED = 20261209
RF = 0.04          # cash yield assumption (annual)
ERP = 0.05         # equity risk premium vs VTI used for the CAPM prior
ANT_W = 0.10       # policy weight for ANT
ANT_VOL = 0.60     # assumed annual vol of ANT (newly listed, single AI-model company)
ANT_BETA_AI = 1.3  # assumed loading on the AI-platform basket

THEMES = {
    "Core": ["VTI", "BRK-B"],
    "AI compute": ["NVDA", "SMH", "MTSI"],
    "AI platform": ["GOOGL", "AMZN", "MSFT"],
    "Security": ["CIBR", "PANW", "CRWD", "NET", "ZS", "FTNT"],
    "Power infra": ["PWR", "VRT", "ETN"],
}
UNIV = [t for v in THEMES.values() for t in v]
THEME_OF = {t: k for k, v in THEMES.items() for t in v}
ETFS = {"VTI", "SMH", "CIBR"}
ER = {"VTI": 0.0003, "SMH": 0.0035, "CIBR": 0.0060}  # expense ratios (approx.)
# Actual holdings ($) from the Robinhood screenshot of 2026-12-09 (BRK.B is 0.2665 sh, not $577)
HOLD = {"NVDA": 396.33, "NET": 361.73, "PANW": 463.77, "ANT": 231.68, "MTSI": 154.68,
        "GOOGL": 285.18, "PWR": 27.00, "BRK-B": 153.71}


def load(t):
    with open(os.path.join(RAW, f"{t}.json")) as f:
        r = json.load(f)["chart"]["result"][0]
    s = pd.Series(r["indicators"]["adjclose"][0]["adjclose"],
                  index=pd.to_datetime(r["timestamp"], unit="s").normalize(), dtype=float).dropna()
    return s[~s.index.duplicated(keep="last")]


def panel(tickers, start="2019-10-01", end="2026-11-30", freq="ME"):
    P = pd.concat({t: load(t) for t in tickers}, axis=1, sort=True)
    P = P.resample(freq).last().loc[:end]
    R = P.pct_change().loc[start:]
    return R


# ----------------------------------------------------------------------------- metrics
def metrics(r, freq=12):
    r = pd.Series(r).dropna()
    w = (1 + r).cumprod()
    yrs = len(r) / freq
    cagr = w.iloc[-1] ** (1 / yrs) - 1
    vol = r.std() * np.sqrt(freq)
    mdd = (w / w.cummax() - 1).min()
    ex = r - RF / freq
    sharpe = ex.mean() / r.std() * np.sqrt(freq)
    dd = np.sqrt((np.minimum(ex, 0) ** 2).mean()) * np.sqrt(freq)
    k = max(1, int(np.ceil(0.05 * len(r))))
    return {"CAGR": cagr, "Vol": vol, "MaxDD": mdd, "Sharpe": sharpe, "Sortino": ex.mean() * freq / dd,
            "Calmar": cagr / abs(mdd), "CVaR95_m": np.sort(r.values)[:k].mean()}


def port_ret(R, w):
    """Monthly-rebalanced portfolio returns (weights dict or Series)."""
    w = pd.Series(w, dtype=float)
    cols = [c for c in w.index if c in R.columns]
    return (R[cols] * w[cols]).sum(1) / w[cols].sum()


# ----------------------------------------------------------------------------- covariance
def shrink_cov(X):
    """Ledoit-Wolf shrinkage toward constant-correlation target (annualized from X freq)."""
    X = np.asarray(X)
    T, N = X.shape
    Xc = X - X.mean(0)
    S = Xc.T @ Xc / T
    sd = np.sqrt(np.diag(S))
    corr = S / np.outer(sd, sd)
    rbar = (corr.sum() - N) / (N * (N - 1))
    F = rbar * np.outer(sd, sd)
    np.fill_diagonal(F, np.diag(S))
    # shrinkage intensity (Ledoit-Wolf 2004 constant-correlation; simplified pi/rho)
    Y = Xc ** 2
    pi_mat = (Y.T @ Y) / T - S ** 2
    pi_hat = pi_mat.sum()
    gamma = np.linalg.norm(S - F, "fro") ** 2
    kappa = pi_hat / gamma if gamma > 0 else 1
    delta = max(0.0, min(1.0, kappa / T))
    return delta * F + (1 - delta) * S, delta


# ----------------------------------------------------------------------------- optimizers
def bounds_for(names, single_cap=0.12, etf_cap=0.35):
    return [(0.0, etf_cap if n in ETFS else single_cap) for n in names]


def theme_cons(names, theme_bounds, total):
    cons = [{"type": "eq", "fun": lambda w: w.sum() - total}]
    for th, (lo, hi) in theme_bounds.items():
        idx = np.array([THEME_OF[n] == th for n in names])
        if idx.any():
            cons.append({"type": "ineq", "fun": lambda w, i=idx, l=lo: w[i].sum() - l})
            cons.append({"type": "ineq", "fun": lambda w, i=idx, h=hi: h - w[i].sum()})
    return cons


def solve(obj, names, Sigma, mu, theme_bounds, total, single_cap=0.12, etf_cap=0.35, x0=None):
    n = len(names)
    x0 = np.full(n, total / n) if x0 is None else x0
    res = minimize(lambda w: obj(w, Sigma, mu), x0, method="SLSQP",
                   bounds=bounds_for(names, single_cap, etf_cap),
                   constraints=theme_cons(names, theme_bounds, total),
                   options={"maxiter": 500, "ftol": 1e-12})
    return pd.Series(np.clip(res.x, 0, None), index=names), res.success


def obj_minvar(w, S, mu):
    return w @ S @ w


def obj_maxsharpe(w, S, mu):
    return -(w @ mu) / np.sqrt(w @ S @ w)


def obj_maxdiv(w, S, mu):
    return -(w @ np.sqrt(np.diag(S))) / np.sqrt(w @ S @ w)


def obj_erc(w, S, mu):
    pv = w @ S @ w
    rc = w * (S @ w) / pv
    tgt = w.sum() / len(w)
    return ((rc - rc.mean()) ** 2).sum() * 1e3 + 0 * tgt


def capm_prior(R, Sigma_ann, names, mkt="VTI"):
    """Expected returns = rf + beta_vs_VTI * ERP (a return-agnostic, look-ahead-free prior)."""
    i = names.index(mkt)
    beta = Sigma_ann[:, i] / Sigma_ann[i, i]
    return RF + beta * ERP, beta


# ----------------------------------------------------------------------------- main
def main():
    res = {}
    Rm = panel(UNIV + ["QQQ", "ARKK", "BUG", "IHAK", "HACK", "IBM", "VT"])
    Rw = panel(UNIV, freq="W-FRI")
    print("monthly window", Rm.index[0].date(), Rm.index[-1].date(), len(Rm))

    # ---- 1. single-asset stats (2019-10 .. 2026-11) and 2022 / Nov-2026 stress
    rows = {}
    for t in Rm.columns:
        m = metrics(Rm[t])
        m["2022"] = (1 + Rm[t].loc["2022"]).prod() - 1
        rows[t] = m
    A = pd.DataFrame(rows).T
    P = pd.concat({t: load(t) for t in Rm.columns}, axis=1, sort=True)
    A["Nov-2026 (10/31-11/30)"] = P.loc[:"2026-11-30"].iloc[-1] / P.loc[:"2026-10-31"].iloc[-1] - 1
    A["Peak-to-now DD"] = P.iloc[-1] / P.loc["2025-01-01":].max() - 1
    A.to_csv(os.path.join(TAB, "asset_stats.csv"))
    res["asset_stats"] = A.round(4).to_dict()

    # ---- 2. cybersecurity: CIBR vs single-name basket
    sec = ["PANW", "CRWD", "NET", "ZS", "FTNT"]
    ew = Rm[sec].mean(1)
    cmp_ = pd.DataFrame({"CIBR": metrics(Rm.CIBR), "EW 5 names": metrics(ew), "BUG": metrics(Rm.BUG),
                         "IHAK": metrics(Rm.IHAK), "HACK": metrics(Rm.HACK)}).T
    cmp_["corr_to_CIBR"] = [1, ew.corr(Rm.CIBR), Rm.BUG.corr(Rm.CIBR), Rm.IHAK.corr(Rm.CIBR), Rm.HACK.corr(Rm.CIBR)]
    cmp_.to_csv(os.path.join(TAB, "security_etf_vs_basket.csv"))
    res["security"] = cmp_.round(4).to_dict()
    C = Rm[UNIV].corr()
    C.to_csv(os.path.join(TAB, "correlation_monthly.csv"))

    # ---- 3. full-sample optimization (non-ANT sleeve = 1 - ANT_W)
    names = UNIV
    S_w, delta = shrink_cov(Rw[names].dropna().values)
    Sigma = S_w * 52
    mu_hist = (Rm[names].mean() * 12).values
    mu_capm, beta = capm_prior(Rm, Sigma, names)
    total = 1 - ANT_W
    TB = {"Core": (0.10, 0.35), "AI compute": (0.10, 0.25), "AI platform": (0.10, 0.25),
          "Security": (0.20, 0.35), "Power infra": (0.0, 0.10)}
    res["shrink_delta"] = delta
    sols = {}
    for k, obj, mu in [("Min variance", obj_minvar, mu_capm), ("Max diversification", obj_maxdiv, mu_capm),
                       ("Risk parity (ERC)", obj_erc, mu_capm), ("Max Sharpe, CAPM prior", obj_maxsharpe, mu_capm),
                       ("Max Sharpe, historical mean (biased)", obj_maxsharpe, mu_hist)]:
        w, ok = solve(obj, names, Sigma, mu, TB, total)
        sols[k] = w
    W = pd.DataFrame(sols).T.round(4)
    W.to_csv(os.path.join(TAB, "optimized_weights_ex_ANT.csv"))
    res["opt_weights"] = W.to_dict()

    # ---- 4. walk-forward OOS (train 24m weekly cov, rebalance quarterly), 2021-10 .. 2026-11
    rules = ["Equal weight", "Inverse vol", "Min variance", "Max diversification", "Risk parity (ERC)",
             "Max Sharpe, CAPM prior", "Max Sharpe, historical mean"]
    oos = {k: [] for k in rules}
    dates = Rm.loc["2021-10-01":].index
    wts_hist = {k: {} for k in rules}
    cur = None
    for i, d in enumerate(dates):
        if i % 3 == 0:
            tr_end = d - pd.offsets.MonthEnd(1)
            Xw = Rw.loc[tr_end - pd.DateOffset(months=24): tr_end, names].dropna()
            Sw, _ = shrink_cov(Xw.values)
            Sg = Sw * 52
            muc, _ = capm_prior(None, Sg, names)
            muh = Rm.loc[tr_end - pd.DateOffset(months=24): tr_end, names].mean().values * 12
            vol = np.sqrt(np.diag(Sg))
            cur = {"Equal weight": pd.Series(total / len(names), index=names),
                   "Inverse vol": pd.Series((1 / vol) / (1 / vol).sum() * total, index=names)}
            for k, obj, mu in [("Min variance", obj_minvar, muc), ("Max diversification", obj_maxdiv, muc),
                               ("Risk parity (ERC)", obj_erc, muc), ("Max Sharpe, CAPM prior", obj_maxsharpe, muc),
                               ("Max Sharpe, historical mean", obj_maxsharpe, muh)]:
                cur[k], _ = solve(obj, names, Sg, mu, TB, total)
            for k in rules:
                wts_hist[k][d] = cur[k]
        for k in rules:
            oos[k].append(port_ret(Rm.loc[[d]], cur[k]).iloc[0])
    O = pd.DataFrame(oos, index=dates)
    bench = {"VTI": Rm.VTI, "QQQ": Rm.QQQ, "CIBR": Rm.CIBR, "ARKK": Rm.ARKK, "SMH": Rm.SMH}
    cur_port = {k: v for k, v in HOLD.items() if k != "ANT"}  # port_ret renormalizes
    paste = {"BRK-B": .23, "VTI": .17, "CIBR": .20, "NET": .08, "NVDA": .10, "GOOGL": .10}
    for k, s in bench.items():
        O[k] = s.loc[dates]
    O["Current (ex-ANT)"] = port_ret(Rm.loc[dates], cur_port)
    O["Pasted proposal (ex-ANT)"] = port_ret(Rm.loc[dates], paste)
    WF = pd.DataFrame({k: metrics(O[k]) for k in O}).T
    WF.to_csv(os.path.join(TAB, "walkforward_oos_2021q4_2026.csv"))
    res["walkforward"] = WF.round(4).to_dict()

    # ---- 5. candidate portfolios (with ANT) evaluated on full history (ANT sleeve excluded) + stress
    cands = {
        "Current": {k: v / sum(HOLD.values()) for k, v in HOLD.items()},
        "Pasted proposal": {"BRK-B": .23, "VTI": .17, "CIBR": .20, "NET": .08, "ANT": .12, "NVDA": .10, "GOOGL": .10},
    }
    res["cands_pre"] = cands
    return res, Rm, Rw, W, WF, O, Sigma, names, mu_capm, beta, TB


if __name__ == "__main__":
    res, *_ = main()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    for f in ["asset_stats", "security_etf_vs_basket", "optimized_weights_ex_ANT", "walkforward_oos_2021q4_2026"]:
        print(f)
        print(pd.read_csv(os.path.join(TAB, f + ".csv"), index_col=0).round(3).to_string())
    print("shrink delta", res["shrink_delta"])


# ============================================================================= part 2: candidates
CANDS = {
    "Current": {k: v / sum(HOLD.values()) for k, v in HOLD.items()},
    "Pasted proposal": {"BRK-B": .23, "VTI": .17, "CIBR": .20, "NET": .08, "ANT": .12, "NVDA": .10, "GOOGL": .10},
    # Risk-parity (ERC) solutions with ANT fixed at 10%, rounded to whole percents (see part3)
    "ERC VTI-core (v1)": {"VTI": .14, "GOOGL": .10, "AMZN": .09, "ANT": .10, "NVDA": .06, "SMH": .08,
                                       "MTSI": .07, "CIBR": .10, "PANW": .08, "CRWD": .06, "NET": .05, "PWR": .07},
    "Recommended: ERC VTI+BRK": {"VTI": .12, "BRK-B": .10, "GOOGL": .09, "AMZN": .08, "ANT": .10, "NVDA": .05,
                                 "SMH": .07, "MTSI": .06, "CIBR": .09, "PANW": .07, "CRWD": .05, "NET": .04, "PWR": .08},
    "Simpler ETF-heavy": {"VTI": .20, "SMH": .15, "CIBR": .30, "GOOGL": .10, "ANT": .10, "NET": .08, "PANW": .07},
}
SCEN = {  # hypothetical theme shocks (not forecasts)
    "AI bust": {"Core": -.20, "AI compute": -.50, "AI platform": -.35, "Security": -.30, "Power infra": -.40, "ANT": -.65},
    "Security de-rating": {"Core": -.08, "AI compute": -.10, "AI platform": -.10, "Security": -.40, "Power infra": -.10, "ANT": -.15},
    "Rate shock (2022-like)": {"Core": -.20, "AI compute": -.35, "AI platform": -.35, "Security": -.40, "Power infra": -.05, "ANT": -.55},
    "Broad recession": {"Core": -.30, "AI compute": -.45, "AI platform": -.35, "Security": -.35, "Power infra": -.35, "ANT": -.50},
}


def ant_model(Rw, Sigma, names):
    """Append ANT to the covariance: ANT = b * EW(GOOGL,AMZN,MSFT) + idio, total vol = ANT_VOL."""
    ai = Rw[["GOOGL", "AMZN", "MSFT"]].mean(1)
    cov_ai = np.array([Rw[n].cov(ai) for n in names]) * 52
    var_ai = ai.var() * 52
    var_ant = ANT_VOL ** 2
    S = np.zeros((len(names) + 1,) * 2)
    S[:-1, :-1] = Sigma
    S[-1, :-1] = S[:-1, -1] = ANT_BETA_AI * cov_ai
    S[-1, -1] = max(var_ant, (ANT_BETA_AI ** 2) * var_ai * 1.05)
    return S, names + ["ANT"]


def part2():
    Rw = panel(UNIV, freq="W-FRI")
    Rm = panel(UNIV + ["QQQ", "ARKK"])
    S_w, _ = shrink_cov(Rw[UNIV].dropna().values)
    S, nm = ant_model(Rw[UNIV].dropna(), S_w * 52, UNIV)
    mu, beta = capm_prior(None, S, nm)
    THEME_OF["ANT"] = "ANT"
    rows, rc_rows, st_rows = {}, {}, {}
    for k, w in CANDS.items():
        wv = np.array([w.get(n, 0.0) for n in nm])
        pv = wv @ S @ wv
        rc = wv * (S @ wv) / pv
        th_rc = pd.Series(rc, index=nm).groupby(lambda n: THEME_OF[n]).sum()
        er = sum(w.get(n, 0) * ER.get(n, 0) for n in nm)
        # history (ANT sleeve excluded, rest renormalized): full window and 2022
        wx = {n: v for n, v in w.items() if n != "ANT"}
        hist = port_ret(Rm, wx)
        mh = metrics(hist)
        rows[k] = {"Holdings": len(w), "Fwd vol (model)": np.sqrt(pv), "Beta vs VTI": wv @ beta,
                   "CAPM exp. return": wv @ mu, "Top-1 risk share": rc.max(), "Top-1 name": nm[int(np.argmax(rc))],
                   "ETF fee drag": er, "Hist CAGR 19-26 ex-ANT": mh["CAGR"], "Hist MaxDD ex-ANT": mh["MaxDD"],
                   "2022 ex-ANT": (1 + hist.loc["2022"]).prod() - 1}
        rc_rows[k] = th_rc
        st_rows[k] = {s: sum(v * sh[THEME_OF[n]] for n, v in w.items()) for s, sh in SCEN.items()}
    T = pd.DataFrame(rows).T
    RC = pd.DataFrame(rc_rows).T.fillna(0)
    ST = pd.DataFrame(st_rows).T
    T.to_csv(os.path.join(TAB, "candidates_summary.csv"))
    RC.to_csv(os.path.join(TAB, "candidates_theme_risk_contrib.csv"))
    ST.to_csv(os.path.join(TAB, "candidates_stress.csv"))

    # ---- Monte Carlo, 5 years, monthly, multivariate t(df=4), CAPM-prior means (no hindsight)
    rng = np.random.default_rng(SEED)
    n, Tm, df = 20000, 60, 4
    L = np.linalg.cholesky(S / 12 + 1e-12 * np.eye(len(nm)))
    z = rng.standard_normal((n, Tm, len(nm)))
    chi = rng.chisquare(df, (n, Tm, 1))
    eps = (z / np.sqrt(chi / df) * np.sqrt((df - 2) / df)) @ L.T
    mu_path = mu + rng.standard_normal((n, len(nm))) * 0.03  # +-3%/yr parameter uncertainty
    X = np.expm1(np.log1p(mu_path)[:, None, :] / 12 - 0.5 * np.diag(S) / 12 + eps)
    mc = {}
    for k, w in CANDS.items():
        wv = np.array([w.get(n, 0.0) for n in nm])
        rp = X @ wv  # monthly-rebalanced
        wealth = np.cumprod(1 + rp, 1)
        dd = (wealth / np.maximum.accumulate(np.maximum(wealth, 1), 1) - 1).min(1)
        fin = wealth[:, -1]
        mc[k] = {"Median 5y multiple": np.median(fin), "P10": np.quantile(fin, .1), "P90": np.quantile(fin, .9),
                 "P(loss after 5y)": (fin < 1).mean(), "P(MDD>40%)": (dd < -.4).mean(), "P(MDD>50%)": (dd < -.5).mean(),
                 "E[MDD]": dd.mean()}
    MC = pd.DataFrame(mc).T
    MC.to_csv(os.path.join(TAB, "candidates_montecarlo_5y.csv"))

    # ---- trades from current to recommended ($)
    tot = sum(HOLD.values())
    tr = []
    for k in ["Pasted proposal", "ERC VTI-core (v1)", "Recommended: ERC VTI+BRK", "Simpler ETF-heavy"]:
        allt = sorted(set(HOLD) | set(CANDS[k]))
        for t in allt:
            tgt = CANDS[k].get(t, 0) * tot
            tr.append({"Portfolio": k, "Ticker": t, "Now $": HOLD.get(t, 0), "Target $": round(tgt, 2),
                       "Trade $": round(tgt - HOLD.get(t, 0), 2)})
    TR = pd.DataFrame(tr)
    TR.to_csv(os.path.join(TAB, "trades.csv"), index=False)
    return T, RC, ST, MC, TR


if __name__ == "__main__":
    T, RC, ST, MC, TR = part2()
    for x in [T, RC, ST, MC]:
        print(x.round(3).to_string())
    print(TR[TR.Portfolio == "Recommended: ERC VTI+BRK"].to_string())


# ---------------------------------------------------------------------------
# Part 3: ERC with ANT held at its 10% policy weight inside the objective.
# Compares core choices (VTI only / BRK only / VTI+BRK) under the same theme budgets.
# The rounded results are the "ERC VTI-core (v1)" and "Recommended: ERC VTI+BRK" weights in CANDS.
# ---------------------------------------------------------------------------
REC_BASE = ["NVDA", "SMH", "MTSI", "GOOGL", "AMZN", "CIBR", "PANW", "CRWD", "NET", "PWR"]
REC_TB = {"Core": (0.0, 0.15), "AI compute": (0.10, 0.25), "AI platform": (0.15, 0.30),
          "Security": (0.25, 0.40), "Power infra": (0.0, 0.08)}


def part3():
    Rw = panel(UNIV, freq="W-FRI").dropna()
    S_w, _ = shrink_cov(Rw.values)
    S, nm = ant_model(Rw, S_w * 52, UNIV)
    ia = nm.index("ANT")
    _, beta = capm_prior(None, S, nm)

    def run(keep, tb, kind, single_cap=0.10):
        idx = [nm.index(k) for k in keep]

        def full(w):
            v = np.zeros(len(nm))
            v[idx] = w
            v[ia] = ANT_W
            return v

        def o_erc(w, _S, _m):
            # equalize risk contributions of the optimized names, ANT included in total risk
            v = full(w)
            pv = v @ S @ v
            rc = (v * (S @ v) / pv)[idx]
            return ((rc - rc.mean()) ** 2).sum() * 1e3

        def o_div(w, _S, _m):
            v = full(w)
            return -(v @ np.sqrt(np.diag(S))) / np.sqrt(v @ S @ v)

        w, ok = solve(o_erc if kind == "ERC" else o_div, keep, S[np.ix_(idx, idx)], None, tb, 1 - ANT_W,
                      single_cap=single_cap, etf_cap=0.30)
        v = full(w.values)
        pv = v @ S @ v
        rc = v * (S @ v) / pv
        stats = {"Converged": ok, "Vol": np.sqrt(pv), "Beta vs VTI": v @ beta, "Top-1 risk share": rc.max(),
                 "Top-1 name": nm[int(np.argmax(rc))], "Diversification ratio": v @ np.sqrt(np.diag(S)) / np.sqrt(pv)}
        return pd.Series(v, index=nm), stats

    tb_both = dict(REC_TB, Core=(0.0, 0.25))
    runs = {
        "ERC VTI-core": (["VTI"] + REC_BASE, REC_TB, "ERC"),
        "ERC BRK-core": (["BRK-B"] + REC_BASE, REC_TB, "ERC"),
        "ERC VTI+BRK (core<=25%)": (["VTI", "BRK-B"] + REC_BASE, tb_both, "ERC"),
        "Max diversification VTI-core": (["VTI"] + REC_BASE, REC_TB, "MaxDiv"),
    }
    wts, rows = {}, {}
    for k, (keep, tb, kind) in runs.items():
        wts[k], rows[k] = run(keep, tb, kind)
    order = ["VTI", "BRK-B"] + REC_BASE + ["ANT"]
    W = pd.DataFrame(wts).loc[order]
    for k in ["ERC VTI-core (v1)", "Recommended: ERC VTI+BRK"]:
        W[k + " rounded"] = pd.Series(CANDS[k]).reindex(W.index).fillna(0)
    SUM = pd.DataFrame(rows).T
    W.to_csv(os.path.join(TAB, "erc_with_ANT_weights.csv"))
    SUM.to_csv(os.path.join(TAB, "erc_with_ANT_summary.csv"))

    # How each core candidate co-moves with the AI x Security sleeve (weekly, equal-weight sleeve)
    sleeve = Rw[["NVDA", "SMH", "MTSI", "GOOGL", "AMZN", "MSFT", "CIBR", "PANW", "CRWD", "NET", "PWR"]].mean(1)
    bad = sleeve <= sleeve.quantile(0.10)
    CORE = pd.DataFrame({c: {"Corr to sleeve": Rw[c].corr(sleeve), "Beta to sleeve": Rw[c].cov(sleeve) / sleeve.var(),
                             "Avg weekly ret, sleeve worst-10% weeks": Rw[c][bad].mean()}
                         for c in ["VTI", "BRK-B"]}).T
    CORE.loc["Sleeve (EW)"] = [1.0, 1.0, sleeve[bad].mean()]
    CORE.to_csv(os.path.join(TAB, "core_vs_sleeve.csv"))
    return W, SUM, CORE


if __name__ == "__main__":
    W, SUM, CORE = part3()
    print(W.round(3).to_string())
    print(SUM.round(3).to_string())
    print(CORE.round(4).to_string())
