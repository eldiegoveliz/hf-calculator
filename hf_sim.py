"""
HF Simulator — Institutional-Grade Market-Neutral Engine
=========================================================
Módulos:
  DataHandler  → cache SQLite + descarga Yahoo Finance + limpieza
  AlphaModel   → Black-Litterman + Mean Reversion Z-Scores + combinación
  RiskModel    → Ledoit-Wolf shrinkage, PCA factor decomposition, betas, sector map
  Optimizer    → CVXPY convex optimizer con turnover penalty + TCA
  Backtester   → Walk-Forward Analysis out-of-sample
  ReportEngine → generación HTML del reporte
"""

import os
import time
import sqlite3
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

# Covarianza robusta
from sklearn.covariance import LedoitWolf
# PCA
from sklearn.decomposition import PCA

# CVXPY para optimización convexa
import cvxpy as cp

# ──────────────────────────────────────────────────────────────────
# CONSTANTES
# ──────────────────────────────────────────────────────────────────
DB_FILE = "cache_financiero.db"
CACHE_EXPIRY = 86400  # 24 h

# Mapeo de sectores para neutralidad sectorial (puedes expandir)
SECTOR_MAP = {
    # Biotech / Pharma
    'XBI': 'Biotech', 'BLNE': 'Biotech', 'ABVX': 'Biotech', 'SRPT': 'Biotech',
    'KOD': 'Biotech', 'OCUL': 'Biotech', 'SPRB': 'Biotech', 'QURE': 'Biotech',
    'NKTR': 'Biotech', 'SLNO': 'Biotech', 'CAPR': 'Biotech', 'ALDX': 'Biotech',
    'SLS': 'Biotech',
    # Tech / Quantum
    'PLTR': 'Tech', 'TSLA': 'Tech', 'NVDA': 'Tech', 'IONQ': 'Tech',
    'RGTI': 'Tech', 'QBTS': 'Tech', 'BTQ': 'Tech', 'QCLS': 'Tech',
    'RDDT': 'Tech',
    # Financials / Alt Managers
    'APO': 'Financials', 'KKR': 'Financials', 'OWL': 'Financials',
    # Commodities / Fixed Income
    'GLD': 'Commodities', 'SLV': 'Commodities',
    'GOVZ': 'FixedIncome', 'TIP': 'FixedIncome',
}

# Costos de transacción estimados (bps)
DEFAULT_TCA_BPS = 15  # 15 bps por lado


# ══════════════════════════════════════════════════════════════════
#  1. DATA HANDLER
# ══════════════════════════════════════════════════════════════════
class DataHandler:
    """Cache SQLite + descarga Yahoo Finance + limpieza de outliers."""

    def __init__(self, db_file: str = DB_FILE, cache_expiry: int = CACHE_EXPIRY):
        self.db_file = db_file
        self.cache_expiry = cache_expiry

    @staticmethod
    def clean_outliers(series: pd.Series, z_threshold: float = 3.5) -> pd.Series:
        mu, sigma = series.mean(), series.std()
        if sigma < 1e-12:
            return series
        return series.clip(lower=mu - z_threshold * sigma,
                           upper=mu + z_threshold * sigma)

    @staticmethod
    def obtener_rf_actual() -> float:
        try:
            ticker = yf.Ticker("^TNX")
            rf_pct = ticker.history(period="1d")['Close'].iloc[-1]
            return rf_pct / 100.0
        except Exception:
            return 0.041

    def fetch_prices(self, tickers: list, benchmark: str) -> pd.DataFrame:
        """Descarga / cache precios → DataFrame pivotado Date × Ticker."""
        conn = sqlite3.connect(self.db_file)
        cur = conn.cursor()
        cur.execute("CREATE TABLE IF NOT EXISTS meta (ticker TEXT PRIMARY KEY, updated_at REAL)")
        cur.execute("CREATE TABLE IF NOT EXISTS precios (ticker TEXT, Date TIMESTAMP, Close REAL)")
        conn.commit()

        all_assets = list(dict.fromkeys(tickers + [benchmark]))
        now = time.time()
        stale = []
        for t in all_assets:
            cur.execute("SELECT updated_at FROM meta WHERE ticker=?", (t,))
            row = cur.fetchone()
            if not row or (now - row[0]) > self.cache_expiry:
                stale.append(t)

        if stale:
            try:
                raw = yf.download(stale, period="5y", progress=False)['Close']
                if isinstance(raw, pd.Series):
                    raw = raw.to_frame(name=stale[0])
                for t in stale:
                    if t in raw.columns:
                        df_t = raw[[t]].dropna().reset_index()
                        df_t.columns = ['Date', 'Close']
                        df_t['ticker'] = t
                        cur.execute("DELETE FROM precios WHERE ticker=?", (t,))
                        df_t.to_sql('precios', conn, if_exists='append', index=False)
                        cur.execute("REPLACE INTO meta (ticker, updated_at) VALUES (?, ?)", (t, now))
                conn.commit()
            except Exception as e:
                print(f"[DataHandler] Download failed for {stale}: {e}")

        placeholders = ','.join('?' * len(all_assets))
        query = f"SELECT Date, ticker, Close FROM precios WHERE ticker IN ({placeholders})"
        df = pd.read_sql(query, conn, params=tuple(all_assets), parse_dates=['Date'])
        conn.close()

        if df.empty:
            raise ValueError("Database empty and download failed.")
        return df.pivot(index='Date', columns='ticker', values='Close')

    def prepare_returns(self, data: pd.DataFrame, tickers: list, benchmark: str):
        """
        Returns
        -------
        returns : DataFrame (daily returns, limpiados)
        bench_ret : Series (benchmark daily returns)
        valid_tickers : list
        current_prices : Series
        """
        if benchmark not in data.columns:
            raise ValueError(f"Benchmark {benchmark} not in data.")

        bench_ret = self.clean_outliers(
            data[benchmark].pct_change(fill_method=None).fillna(0).squeeze()
        )
        present = [t for t in tickers if t in data.columns]
        raw = data[present].pct_change(fill_method=None)

        valid, cleaned = [], pd.DataFrame()
        for t in present:
            if not raw[t].isnull().all():
                s = raw[t].fillna(bench_ret)
                cleaned[t] = self.clean_outliers(s)
                valid.append(t)

        if not valid:
            raise ValueError("No valid tickers after cleaning.")

        returns = cleaned.dropna()
        current_prices = data[valid].ffill().iloc[-1]
        return returns, bench_ret, valid, current_prices


# ══════════════════════════════════════════════════════════════════
#  2. RISK MODEL
# ══════════════════════════════════════════════════════════════════
class RiskModel:
    """Ledoit-Wolf covariance, betas, PCA factor decomposition, sector exposure."""

    def __init__(self, returns: pd.DataFrame, bench_ret: pd.Series,
                 valid_tickers: list, n_factors: int = 5):
        self.returns = returns
        self.bench_ret = bench_ret
        self.valid_tickers = valid_tickers
        self.n_factors = min(n_factors, len(valid_tickers), len(returns) - 1)

        # Ledoit-Wolf shrinkage covariance (anualizada)
        lw = LedoitWolf().fit(returns.values)
        self.cov_daily = pd.DataFrame(lw.covariance_,
                                      index=valid_tickers, columns=valid_tickers)
        self.cov_ann = self.cov_daily * 252
        self.shrinkage_coef = lw.shrinkage_

        # Betas vs benchmark
        aligned_bench = bench_ret.loc[returns.index].values
        bench_var = np.var(aligned_bench)
        self.betas = np.array([
            np.cov(returns[t].values, aligned_bench)[0, 1] / bench_var
            if bench_var > 1e-12 else 0.0
            for t in valid_tickers
        ])

        # PCA factor decomposition
        self._fit_pca()

        # Sector map
        self.sector_exposure = self._build_sector_map()

    def _fit_pca(self):
        """PCA sobre retornos estandarizados."""
        std_ret = (self.returns - self.returns.mean()) / self.returns.std()
        std_ret = std_ret.fillna(0)
        pca = PCA(n_components=self.n_factors)
        pca.fit(std_ret.values)
        self.pca = pca
        self.factor_loadings = pd.DataFrame(
            pca.components_.T,
            index=self.valid_tickers,
            columns=[f'PC{i+1}' for i in range(self.n_factors)]
        )
        self.explained_variance = pca.explained_variance_ratio_
        self.cumulative_variance = np.cumsum(self.explained_variance)

    def _build_sector_map(self) -> dict:
        """Construye exposure matrix por sector."""
        sectors = {}
        for t in self.valid_tickers:
            sec = SECTOR_MAP.get(t, 'Other')
            if sec not in sectors:
                sectors[sec] = []
            sectors[sec].append(t)
        return sectors

    def sector_net_exposure(self, weights: np.ndarray) -> dict:
        """Net exposure por sector dado un vector de weights."""
        result = {}
        for sec, tickers in self.sector_exposure.items():
            idxs = [self.valid_tickers.index(t) for t in tickers if t in self.valid_tickers]
            result[sec] = float(np.sum(weights[idxs])) if idxs else 0.0
        return result

    def factor_exposure(self, weights: np.ndarray) -> np.ndarray:
        """Exposición del portafolio a cada factor PCA."""
        return self.factor_loadings.values.T @ weights

    def portfolio_vol(self, weights: np.ndarray) -> float:
        return float(np.sqrt(weights @ self.cov_ann.values @ weights))


# ══════════════════════════════════════════════════════════════════
#  3. ALPHA MODEL
# ══════════════════════════════════════════════════════════════════
class AlphaModel:
    """Black-Litterman posterior + Mean Reversion Z-Scores + combinación."""

    def __init__(self, risk_model: RiskModel, valid_tickers: list,
                 current_prices: pd.Series, returns: pd.DataFrame,
                 positions: dict, target_prices: dict,
                 tau: float = 0.2, rf_rate: float = 0.04,
                 zscore_lookback: int = 60, zscore_weight: float = 0.3):
        self.risk_model = risk_model
        self.valid_tickers = valid_tickers
        self.current_prices = current_prices
        self.returns = returns
        self.positions = positions
        self.target_prices = target_prices
        self.tau = tau
        self.rf_rate = rf_rate
        self.zscore_lookback = zscore_lookback
        self.zscore_weight = zscore_weight

        # Market caps para equilibrium weights
        self.mkt_caps = self._fetch_market_caps()
        total = sum(self.mkt_caps)
        self.w_mkt = np.array([v / total for v in self.mkt_caps])

        # Compute alpha signals
        self.pi = self._equilibrium_returns()
        self.er_bl, self.view_lookup = self._black_litterman()
        self.zscores = self._mean_reversion_zscores()
        self.er_combined = self._combine_alphas()

    def _fetch_market_caps(self) -> list:
        caps = []
        for t in self.valid_tickers:
            try:
                mc = yf.Ticker(t).fast_info.get('market_cap', 1e9)
                caps.append(mc if mc and mc > 0 else 1e9)
            except Exception:
                caps.append(1e9)
        return caps

    def _equilibrium_returns(self) -> np.ndarray:
        """CAPM equilibrium returns (pi)."""
        cov = self.risk_model.cov_ann.values
        w = self.w_mkt
        excess_ret = np.dot(w, self.returns.mean().values * 252) - self.rf_rate
        denom = w.T @ cov @ w
        delta = excess_ret / denom if denom > 1e-12 else 2.5
        return delta * cov @ w

    def _black_litterman(self):
        """BL posterior con views de target prices."""
        cov = self.risk_model.cov_ann.values
        n = len(self.valid_tickers)
        P_rows, Q_list = [], []
        view_lookup = {}

        for i, t in enumerate(self.valid_tickers):
            if t in self.target_prices and self.target_prices[t] > 0:
                row = np.zeros(n)
                row[i] = 1
                P_rows.append(row)
                q_val = (self.target_prices[t] / self.current_prices[t]) - 1
                Q_list.append(q_val)
                view_lookup[t] = {'target': self.target_prices[t], 'q': q_val}

        if P_rows:
            P = np.array(P_rows)
            Q = np.array(Q_list)
            tau_cov = self.tau * cov
            omega = np.diag(np.diag(P @ tau_cov @ P.T))
            tau_cov_inv = np.linalg.inv(tau_cov)
            omega_inv = np.linalg.inv(omega)
            er = np.linalg.inv(tau_cov_inv + P.T @ omega_inv @ P) @ \
                 (tau_cov_inv @ self.pi + P.T @ omega_inv @ Q)
        else:
            er = self.pi.copy()

        return er, view_lookup

    def _mean_reversion_zscores(self) -> np.ndarray:
        """
        Z-Score de mean reversion: mide cuánto se ha desviado el precio
        respecto a su media móvil. Señal cuantitativa complementaria a BL.
        """
        zscores = np.zeros(len(self.valid_tickers))
        for i, t in enumerate(self.valid_tickers):
            col = self.returns[t]
            if len(col) < self.zscore_lookback:
                continue
            # Retorno acumulado rolling
            cum_ret = (1 + col).cumprod()
            ma = cum_ret.rolling(self.zscore_lookback).mean()
            std = cum_ret.rolling(self.zscore_lookback).std()
            if std.iloc[-1] > 1e-12:
                z = (cum_ret.iloc[-1] - ma.iloc[-1]) / std.iloc[-1]
                # Invertir: z negativo → sobrevendido → alpha positivo
                zscores[i] = -z
        return zscores

    def _combine_alphas(self) -> np.ndarray:
        """Combina BL posterior con Z-Score signal."""
        # Normalizar z-scores a escala comparable con BL returns
        z_std = np.std(self.zscores)
        bl_std = np.std(self.er_bl)
        if z_std > 1e-12 and bl_std > 1e-12:
            z_scaled = self.zscores * (bl_std / z_std)
        else:
            z_scaled = self.zscores * 0

        w_bl = 1.0 - self.zscore_weight
        w_z = self.zscore_weight
        return w_bl * self.er_bl + w_z * z_scaled


# ══════════════════════════════════════════════════════════════════
#  4. OPTIMIZER (CVXPY)
# ══════════════════════════════════════════════════════════════════
class PortfolioOptimizer:
    """
    Convex optimizer via CVXPY — Two-stage × Two-leverage approach:

      For each leverage level L ∈ {1.0, user_target}:
        Stage 1: Minimize variance at gross = L  →  σ_min(L)
        Stage 2: For each slack s:
                   Maximize α'w  subject to  w'Σw ≤ (σ_min(L) + s)²

    Gross leverage model:
      sum(w_i for longs) + sum(|w_i| for shorts) == L
      The split between long/short is FREE — the optimizer decides the
      allocation that maximizes Sharpe within the vol budget.

    Constraints:
      - Per-ticker bounds: 0 ≤ w_long ≤ max_long, -max_short ≤ w_short ≤ 0
      - Beta neutrality: |β_port| ≤ beta_tolerance
      - Sector neutrality: |net_sector| ≤ sector_tolerance per sector
      - Turnover penalty + TCA in objective (Stage 2 only)
    """

    def __init__(self, risk_model: RiskModel, alpha_model: AlphaModel,
                 positions: dict, beta_tolerance: float = 0.1,
                 max_long: float = 0.30, max_short: float = 0.05,
                 sector_tolerance: float = 0.10,
                 turnover_penalty: float = 0.001,
                 tca_bps: float = DEFAULT_TCA_BPS,
                 leverage_target: float = 1.3,
                 prev_weights: Optional[np.ndarray] = None):
        self.risk_model = risk_model
        self.alpha_model = alpha_model
        self.positions = positions
        self.valid_tickers = risk_model.valid_tickers
        self.n = len(self.valid_tickers)
        self.beta_tol = beta_tolerance
        self.max_long = max_long
        self.max_short = max_short
        self.sector_tol = sector_tolerance
        self.turnover_penalty = turnover_penalty
        self.tca_bps = tca_bps / 10000.0
        self.leverage_target = leverage_target
        self.prev_weights = prev_weights if prev_weights is not None else np.zeros(self.n)

        # Precompute index masks
        self.long_idx = [i for i, t in enumerate(self.valid_tickers)
                         if self.positions.get(t, 'L') == 'L']
        self.short_idx = [i for i, t in enumerate(self.valid_tickers)
                          if self.positions.get(t, 'L') == 'S']

    def _build_bounds(self, gross_leverage: float):
        """
        Per-ticker bounds scaled to leverage.
        At higher leverage, per-ticker caps scale proportionally so the
        optimizer has room to fill the gross exposure budget.
        """
        scale = gross_leverage  # at 1.0x bounds are as-is, at 1.3x they widen
        lb, ub = np.zeros(self.n), np.zeros(self.n)
        for i, t in enumerate(self.valid_tickers):
            if self.positions.get(t) == 'S':
                lb[i] = -self.max_short * scale
                ub[i] = 0.0
            else:
                lb[i] = 0.0
                ub[i] = self.max_long * scale
        return lb, ub

    def _base_constraints(self, w, gross_leverage: float):
        """
        Structural constraints parametrized by gross leverage.

        Gross exposure:
          sum(longs) + sum(|shorts|) == gross_leverage
          The split between L and S is free — optimizer decides.

        Implementation:
          For CVXPY, we express this as:
            sum(w_i for i in long_idx) - sum(w_i for i in short_idx) == gross_leverage
          Since w_i ≥ 0 for longs and w_i ≤ 0 for shorts,
          sum(longs) = sum(w_i for long_idx)  and  sum(|shorts|) = -sum(w_i for short_idx)
          So:  sum_long + sum_|short| = sum(w_long) - sum(w_short) = gross_leverage  ✓
        """
        lb, ub = self._build_bounds(gross_leverage)
        betas = self.risk_model.betas

        constraints = [
            w >= lb,
            w <= ub,
        ]

        # ── Gross exposure = leverage ──
        if self.long_idx and self.short_idx:
            long_sum = sum(w[i] for i in self.long_idx)
            short_sum = sum(w[i] for i in self.short_idx)  # negative values
            # long_sum + |short_sum| = long_sum - short_sum = gross_leverage
            constraints.append(long_sum - short_sum == gross_leverage)
        elif self.long_idx:
            long_sum = sum(w[i] for i in self.long_idx)
            constraints.append(long_sum == gross_leverage)
        elif self.short_idx:
            short_sum = sum(w[i] for i in self.short_idx)
            constraints.append(-short_sum == gross_leverage)

        # ── Beta neutrality ──
        constraints += [
            betas @ w <= self.beta_tol,
            betas @ w >= -self.beta_tol,
        ]

        # ── Sector neutrality ──
        for sec, tickers in self.risk_model.sector_exposure.items():
            idxs = [self.valid_tickers.index(t) for t in tickers
                    if t in self.valid_tickers]
            if len(idxs) >= 2:
                sector_w = sum(w[i] for i in idxs)
                constraints += [
                    sector_w <= self.sector_tol,
                    sector_w >= -self.sector_tol,
                ]

        return constraints

    def _min_variance(self, gross_leverage: float):
        """
        Stage 1: Minimum-variance portfolio at a given gross leverage.
        Returns (weights, objective_value) or (None, None).
        """
        w = cp.Variable(self.n)
        cov = self.risk_model.cov_ann.values

        objective = cp.Minimize(cp.quad_form(w, cov))
        constraints = self._base_constraints(w, gross_leverage)

        prob = cp.Problem(objective, constraints)
        try:
            prob.solve(solver=cp.SCS, verbose=False, max_iters=15000, eps=1e-8)
            if prob.status in ['optimal', 'optimal_inaccurate']:
                return w.value, float(prob.value)
        except Exception as e:
            print(f"[Optimizer] Min-variance at {gross_leverage:.2f}x failed: {e}")

        return None, None

    def _max_sharpe_at_vol_ceiling(self, vol_ceiling: float, gross_leverage: float):
        """
        Stage 2: Maximize expected return subject to hard vol ceiling
        and gross leverage constraint.
        """
        w = cp.Variable(self.n)
        cov = self.risk_model.cov_ann.values
        er = self.alpha_model.er_combined

        # Transaction costs in objective
        turnover = cp.norm1(w - self.prev_weights)
        costs = (self.turnover_penalty + self.tca_bps) * turnover

        objective = cp.Maximize(er @ w - costs)

        constraints = self._base_constraints(w, gross_leverage)
        constraints.append(cp.quad_form(w, cov) <= vol_ceiling ** 2)

        prob = cp.Problem(objective, constraints)
        try:
            prob.solve(solver=cp.SCS, verbose=False, max_iters=15000, eps=1e-8)
            if prob.status in ['optimal', 'optimal_inaccurate']:
                return w.value, float(prob.value)
        except Exception as e:
            print(f"[Optimizer] Max-Sharpe σ≤{vol_ceiling:.4f} @ {gross_leverage:.2f}x: {e}")

        return None, None

    def run_scenarios(self, slacks=(0.0, 0.005, 0.015)):
        """
        Full scenario matrix: 3 vol slacks × 2 leverage levels = 6 portfolios.

        Leverage levels:
          - 1.0x (unlevered baseline)
          - user target (e.g. 1.3x)

        For each leverage L:
          1) min-variance at L → σ_min(L)
          2) for each slack s:  max Sharpe s.t. σ ≤ σ_min(L) + s, gross = L
        """
        leverage_levels = [1.0]
        if abs(self.leverage_target - 1.0) > 0.01:
            leverage_levels.append(self.leverage_target)

        results = []

        for lev in leverage_levels:
            lev_label = f"{lev:.1f}x"
            print(f"\n[Optimizer] ═══ Leverage {lev_label} ═══")

            # Stage 1: min variance at this leverage
            w_mv, _ = self._min_variance(lev)
            if w_mv is not None:
                min_vol = self.risk_model.portfolio_vol(w_mv)
                print(f"[Optimizer] Min-variance vol @ {lev_label}: {min_vol*100:.2f}%")
            else:
                print(f"[Optimizer] Min-variance failed @ {lev_label}, using fallback")
                min_vol = 0.08
                w_mv = self._equal_weight_fallback(lev)

            for s in slacks:
                vol_ceiling = min_vol + s

                if s == 0.0:
                    w_opt = w_mv
                else:
                    w_opt, _ = self._max_sharpe_at_vol_ceiling(vol_ceiling, lev)
                    if w_opt is None:
                        w_opt = w_mv

                vol = self.risk_model.portfolio_vol(w_opt)
                ret = float(self.alpha_model.er_combined @ w_opt)
                rf = self.alpha_model.rf_rate
                sharpe = (ret - rf) / vol if vol > 1e-6 else 0.0
                turnover = float(np.sum(np.abs(w_opt - self.prev_weights)))
                tca_total = turnover * self.tca_bps

                long_gross = float(np.sum(w_opt[w_opt > 0]))
                short_gross = float(np.sum(np.abs(w_opt[w_opt < 0])))

                results.append({
                    'slack': s, 'leverage': lev, 'w': w_opt,
                    'vol': vol, 'ret': ret, 's': sharpe,
                    'vol_ceiling': vol_ceiling,
                    'min_vol': min_vol,
                    'turnover': turnover, 'tca': tca_total,
                    'long_gross': long_gross,
                    'short_gross': short_gross,
                    'total_gross': long_gross + short_gross,
                    'net_exposure': long_gross - short_gross,
                })

                print(f"  Slack +{s*100:.1f}%: "
                      f"σ={vol*100:.2f}% (ceil {vol_ceiling*100:.2f}%), "
                      f"Sharpe={sharpe:.4f}, "
                      f"Gross={long_gross+short_gross:.2f}x "
                      f"(L={long_gross*100:.1f}%/S={short_gross*100:.1f}%), "
                      f"β={float(np.dot(w_opt, self.risk_model.betas)):.4f}")

        return results

    def _equal_weight_fallback(self, gross_leverage: float = 1.0):
        """Último recurso: equal weight respetando sides, scaled to leverage."""
        w = np.zeros(self.n)
        n_long = len(self.long_idx)
        n_short = len(self.short_idx)
        if n_long > 0 and n_short > 0:
            # Split leverage: longs get 60%, shorts get 40% of gross
            long_total = gross_leverage * 0.6
            short_total = gross_leverage * 0.4
            for i in self.long_idx:
                w[i] = long_total / n_long
            for i in self.short_idx:
                w[i] = -short_total / n_short
        elif n_long > 0:
            for i in self.long_idx:
                w[i] = gross_leverage / n_long
        elif n_short > 0:
            for i in self.short_idx:
                w[i] = -gross_leverage / n_short
        return w


# ══════════════════════════════════════════════════════════════════
#  5. BACKTESTER — Walk-Forward Analysis
# ══════════════════════════════════════════════════════════════════
class Backtester:
    """
    Walk-Forward: divide datos en ventanas train/test,
    re-optimiza en cada ventana y mide performance OOS.
    """

    def __init__(self, returns: pd.DataFrame, bench_ret: pd.Series,
                 valid_tickers: list, positions: dict, target_prices: dict,
                 train_days: int = 504, test_days: int = 63,
                 n_walks: int = 4, **opt_kwargs):
        self.returns = returns
        self.bench_ret = bench_ret
        self.valid_tickers = valid_tickers
        self.positions = positions
        self.target_prices = target_prices
        self.train_days = train_days
        self.test_days = test_days
        self.n_walks = n_walks
        self.opt_kwargs = opt_kwargs

    def run(self) -> dict:
        """Ejecuta walk-forward y retorna métricas OOS."""
        total_len = len(self.returns)
        window = self.train_days + self.test_days

        # Calcular walks posibles
        max_walks = (total_len - self.train_days) // self.test_days
        n = min(self.n_walks, max_walks)
        if n < 1:
            return {'oos_sharpe': np.nan, 'oos_returns': [],
                    'oos_vol': np.nan, 'n_walks': 0, 'walk_details': []}

        oos_returns_all = []
        walk_details = []
        start_offset = total_len - n * self.test_days - self.train_days

        prev_w = np.zeros(len(self.valid_tickers))

        for i in range(n):
            train_start = start_offset + i * self.test_days
            train_end = train_start + self.train_days
            test_end = train_end + self.test_days

            train_ret = self.returns.iloc[train_start:train_end]
            test_ret = self.returns.iloc[train_end:test_end]
            train_bench = self.bench_ret.iloc[train_start:train_end]

            if len(train_ret) < 60 or len(test_ret) < 5:
                continue

            try:
                rm = RiskModel(train_ret, train_bench, self.valid_tickers,
                               n_factors=min(5, len(self.valid_tickers)))

                # Alpha model simplificado para backtest (sin yf calls)
                er_simple = train_ret.mean().values * 252

                # Mini optimizer
                w_var = cp.Variable(len(self.valid_tickers))
                lb, ub = np.zeros(len(self.valid_tickers)), np.zeros(len(self.valid_tickers))
                for j, t in enumerate(self.valid_tickers):
                    if self.positions.get(t) == 'S':
                        lb[j] = -self.opt_kwargs.get('max_short', 0.05)
                    else:
                        ub[j] = self.opt_kwargs.get('max_long', 0.30)

                cov = rm.cov_ann.values
                turnover = cp.norm1(w_var - prev_w)
                obj = cp.Maximize(er_simple @ w_var - 0.5 * cp.quad_form(w_var, cov)
                                  - 0.001 * turnover)
                cons = [w_var >= lb, w_var <= ub, cp.norm1(w_var) <= 1.0]
                prob = cp.Problem(obj, cons)
                prob.solve(solver=cp.SCS, verbose=False, max_iters=5000)

                if prob.status in ['optimal', 'optimal_inaccurate']:
                    w_opt = w_var.value
                else:
                    w_opt = prev_w
            except Exception:
                w_opt = prev_w

            # OOS returns
            oos_daily = (test_ret.values * w_opt).sum(axis=1)
            oos_returns_all.extend(oos_daily.tolist())

            walk_details.append({
                'walk': i + 1,
                'train_period': f"{train_ret.index[0].date()} → {train_ret.index[-1].date()}",
                'test_period': f"{test_ret.index[0].date()} → {test_ret.index[-1].date()}",
                'oos_ret': float(np.mean(oos_daily) * 252),
                'oos_vol': float(np.std(oos_daily) * np.sqrt(252)),
                'oos_sharpe': float(np.mean(oos_daily) / np.std(oos_daily) * np.sqrt(252))
                              if np.std(oos_daily) > 1e-8 else 0.0,
            })
            prev_w = w_opt

        oos_arr = np.array(oos_returns_all)
        oos_vol = float(np.std(oos_arr) * np.sqrt(252)) if len(oos_arr) > 1 else np.nan
        oos_sharpe = float(np.mean(oos_arr) / np.std(oos_arr) * np.sqrt(252)) \
            if len(oos_arr) > 1 and np.std(oos_arr) > 1e-8 else np.nan

        # Max drawdown OOS
        if len(oos_arr) > 0:
            cum = np.cumprod(1 + oos_arr)
            peak = np.maximum.accumulate(cum)
            dd = ((cum - peak) / peak)
            max_dd = float(dd.min())
        else:
            max_dd = np.nan

        return {
            'oos_sharpe': oos_sharpe,
            'oos_vol': oos_vol,
            'oos_returns': oos_arr.tolist(),
            'oos_max_dd': max_dd,
            'n_walks': len(walk_details),
            'walk_details': walk_details,
        }


# ══════════════════════════════════════════════════════════════════
#  6. METRICS HELPER
# ══════════════════════════════════════════════════════════════════
class MetricsHelper:
    """Funciones de métricas del portafolio."""

    def __init__(self, returns: pd.DataFrame, bench_ret: pd.Series,
                 risk_model: RiskModel, alpha_model: AlphaModel):
        self.returns = returns
        self.bench_ret = bench_ret
        self.risk_model = risk_model
        self.alpha_model = alpha_model

    def port_hist_returns(self, w):
        return (self.returns.values * w).sum(axis=1)

    def sortino_ratio(self, w):
        pr = self.port_hist_returns(w)
        mar = self.alpha_model.rf_rate / 252
        dd = np.sqrt(np.mean(np.minimum(pr - mar, 0) ** 2) * 252)
        ret = float(self.alpha_model.er_combined @ w)
        return (ret - self.alpha_model.rf_rate) / dd if dd > 1e-6 else np.nan

    def max_drawdown(self, w):
        pr = self.port_hist_returns(w)
        cum = (1 + pr).cumprod()
        peak = np.maximum.accumulate(cum)
        return float(((cum - peak) / peak).min())

    def hist_var_cvar(self, w, alpha=0.05):
        pr = self.port_hist_returns(w)
        var_ = np.percentile(pr, alpha * 100)
        return float(var_), float(pr[pr <= var_].mean()) if len(pr[pr <= var_]) > 0 else float(var_)

    def tracking_error_ir(self, w):
        active = self.port_hist_returns(w) - self.bench_ret.loc[self.returns.index].values
        te = float(active.std() * np.sqrt(252))
        if te > 1e-6:
            ir = (float(self.alpha_model.er_combined @ w) - float(self.bench_ret.mean() * 252)) / te
        else:
            ir = np.nan
        return te, float(ir)

    def risk_contributions(self, w):
        cov = self.risk_model.cov_ann.values
        vol2 = w @ cov @ w
        if vol2 < 1e-12:
            return np.zeros_like(w)
        return (cov @ w) * w / vol2

    def concentration_stats(self, w):
        abs_w = np.abs(w)
        s = abs_w.sum()
        norm_w = abs_w / s if s > 0 else abs_w
        hhi = float(np.sum(norm_w ** 2))
        return hhi, 1 / hhi if hhi > 0 else 0

    def ls_breakdown(self, w):
        long_mask = w > 1e-6
        short_mask = w < -1e-6
        return (float(w[long_mask].sum()), float(np.abs(w[short_mask]).sum()),
                float(w.sum()), int(long_mask.sum()), int(short_mask.sum()))

    def calmar_ratio(self, w):
        ret = float(self.alpha_model.er_combined @ w)
        dd = abs(self.max_drawdown(w))
        return ret / dd if dd > 1e-6 else np.nan


# ══════════════════════════════════════════════════════════════════
#  7. REPORT ENGINE
# ══════════════════════════════════════════════════════════════════
class ReportEngine:
    """Genera el HTML del reporte institucional."""

    @staticmethod
    def pct(v, decimals=2, sign=False):
        if np.isnan(v):
            return "N/A"
        fmt = f"{{:+.{decimals}f}}%" if sign else f"{{:.{decimals}f}}%"
        return fmt.format(v * 100)

    @staticmethod
    def mrc_bar(v, max_val=0.25):
        pct_fill = min(abs(v) / max_val * 100, 100)
        color = "#e05252" if v >= 0 else "#4faaff"
        pct_str = ReportEngine.pct(v, 2, sign=True)
        return (f'<div class="mrc-bar-wrap"><div class="mrc-bar" '
                f'style="width:{pct_fill:.1f}%;background:{color}"></div>'
                f'<span>{pct_str}</span></div>')

    @staticmethod
    def fmt(v, decimals=4):
        if np.isnan(v):
            return "N/A"
        return f"{v:.{decimals}f}"

    def generate(self, valid_tickers, current_prices, positions, target_prices,
                 alpha_model, risk_model, metrics, results, backtest_result,
                 returns, bench_ret, rf_rate):

        pct = self.pct
        fmt = self.fmt

        run_date = datetime.now().strftime("%Y-%m-%d %H:%M")
        date_start = returns.index[0].date()
        date_end = returns.index[-1].date()
        n_obs = len(returns)
        best_r = max(results, key=lambda r: r['s']) if results else None

        if not results or best_r is None:
            return "<h1>Error</h1><p>Optimizer found no viable solutions.</p>"

        er = alpha_model.er_combined
        pi = alpha_model.pi
        betas = risk_model.betas

        # ── 1. BL TABLE ──
        rows_bl = ""
        for i, t in enumerate(valid_tickers):
            price = current_prices[t]
            vl = alpha_model.view_lookup
            target = f"${vl[t]['target']:.2f}" if t in vl else "—"
            q_val = pct(vl[t]['q'], sign=True) if t in vl else "—"
            delta = er[i] - pi[i]
            side = positions.get(t, 'L')
            zscore = alpha_model.zscores[i]
            rows_bl += (
                f"<tr><td>{t}{' ◀' if t in vl else ''}</td>"
                f"<td>${price:.2f}</td><td>{target}</td>"
                f"<td>{pct(pi[i], sign=True)}</td>"
                f"<td class='{'pos' if er[i]>=0 else 'neg'}'>{pct(er[i], sign=True)}</td>"
                f"<td>{q_val}</td>"
                f"<td class='{'pos' if delta>=0 else 'neg'}'>{pct(delta, sign=True)}</td>"
                f"<td>{zscore:+.2f}</td>"
                f"<td><span class='{'long-tag' if side=='L' else 'short-tag'}'>"
                f"{'LONG' if side=='L' else 'SHORT'}</span></td></tr>"
            )
        bl_html = (
            "<table><thead><tr><th>Ticker</th><th>Precio</th><th>Target</th>"
            "<th>Prior (π)</th><th>Posterior</th><th>View (Q)</th><th>Δ</th>"
            "<th>Z-Score</th><th>Side</th></tr></thead>"
            f"<tbody>{rows_bl}</tbody></table>"
        )

        # ── 2. SCENARIO CARDS (grouped by leverage) ──
        # Group results by leverage
        leverage_groups = {}
        for r in results:
            lev = r.get('leverage', 1.0)
            if lev not in leverage_groups:
                leverage_groups[lev] = []
            leverage_groups[lev].append(r)

        scenarios_html = ""
        for lev in sorted(leverage_groups.keys()):
            group = leverage_groups[lev]
            lev_label = f"{lev:.1f}x" if lev != 1.0 else "1.0x (Unlevered)"
            scenarios_html += f'<h3 style="text-align:center;">Leverage {lev_label}</h3>'
            scenarios_html += '<div class="scenario-tabs">'

            for r in group:
                gl, gs, net_exp, nl, ns = metrics.ls_breakdown(r['w'])
                te, ir = metrics.tracking_error_ir(r['w'])
                var_, cv = metrics.hist_var_cvar(r['w'])
                hhi, eff = metrics.concentration_stats(r['w'])
                total_gross = gl + gs
                port_beta = float(np.dot(r['w'], betas))
                vol_ceil = r.get('vol_ceiling', r['vol'])
                slack_label = "Min-Var" if r['slack'] == 0.0 else f"+{r['slack']*100:.1f}%"
                scenarios_html += f"""
                <div class="tab-card">
                  <div class="scenario-label">{slack_label} | σ ceil {pct(vol_ceil)} | Gross {total_gross:.2f}x</div>
                  <div class="metrics-grid">
                    <div class="metric-row"><span class="k">Retorno (BL+MR)</span>
                      <span class="v {'pos' if r['ret']>0 else 'neg'}">{pct(r['ret'], sign=True)}</span></div>
                    <div class="metric-row"><span class="k">Volatilidad</span>
                      <span class="v">{pct(r['vol'])}</span></div>
                    <div class="metric-row"><span class="k">σ Ceiling</span>
                      <span class="v">{pct(vol_ceil)}</span></div>
                    <div class="metric-row"><span class="k">Sharpe</span>
                      <span class="v {'pos' if r['s']>0 else 'neg'}">{fmt(r['s'])}</span></div>
                    <div class="metric-row"><span class="k">Sortino</span>
                      <span class="v">{fmt(metrics.sortino_ratio(r['w']))}</span></div>
                    <div class="metric-row"><span class="k">Max Drawdown</span>
                      <span class="v neg">{pct(metrics.max_drawdown(r['w']))}</span></div>
                    <div class="metric-row"><span class="k">VaR 95%</span>
                      <span class="v neg">{pct(var_)}</span></div>
                    <div class="metric-row"><span class="k">CVaR 95%</span>
                      <span class="v neg">{pct(cv)}</span></div>
                    <div class="metric-row"><span class="k">β Port</span>
                      <span class="v">{fmt(port_beta)}</span></div>
                    <div class="metric-row"><span class="k">Tracking Error</span>
                      <span class="v">{pct(te)}</span></div>
                    <div class="metric-row"><span class="k">Info Ratio</span>
                      <span class="v">{fmt(ir)}</span></div>
                    <div class="metric-row"><span class="k">Calmar</span>
                      <span class="v">{fmt(metrics.calmar_ratio(r['w']))}</span></div>
                    <div class="metric-row"><span class="k">Turnover</span>
                      <span class="v">{pct(r.get('turnover',0))}</span></div>
                    <div class="metric-row"><span class="k">TCA Cost</span>
                      <span class="v neg">{pct(r.get('tca',0))}</span></div>
                    <div class="metric-row"><span class="k">Gross Long</span>
                      <span class="v pos">{pct(gl)}</span></div>
                    <div class="metric-row"><span class="k">Gross Short</span>
                      <span class="v neg">{pct(gs)}</span></div>
                    <div class="metric-row"><span class="k">Total Gross</span>
                      <span class="v">{total_gross:.2f}x</span></div>
                    <div class="metric-row"><span class="k">Net Exposure</span>
                      <span class="v">{pct(net_exp, sign=True)}</span></div>
                    <div class="metric-row"><span class="k">Longs / Shorts</span>
                      <span class="v">{nl} / {ns}</span></div>
                    <div class="metric-row"><span class="k">HHI</span>
                      <span class="v">{fmt(hhi)}</span></div>
                  </div>
                </div>"""

            scenarios_html += '</div>'

        # ── 3. FACTOR DECOMPOSITION ──
        factor_html = "<table><thead><tr><th>Factor</th><th>Var Explicada</th><th>Cum Var</th>"
        factor_html += "<th>Exposición (Best)</th></tr></thead><tbody>"
        best_fac = risk_model.factor_exposure(best_r['w'])
        for j in range(risk_model.n_factors):
            factor_html += (
                f"<tr><td>PC{j+1}</td>"
                f"<td>{pct(risk_model.explained_variance[j])}</td>"
                f"<td>{pct(risk_model.cumulative_variance[j])}</td>"
                f"<td>{best_fac[j]:+.4f}</td></tr>"
            )
        factor_html += "</tbody></table>"

        # Sector exposure table
        sec_html = "<table><thead><tr><th>Sector</th><th>Net Exp (Best)</th><th># Tickers</th></tr></thead><tbody>"
        best_sec = risk_model.sector_net_exposure(best_r['w'])
        for sec, exp in sorted(best_sec.items(), key=lambda x: -abs(x[1])):
            n_t = len(risk_model.sector_exposure.get(sec, []))
            cls = 'pos' if exp >= 0 else 'neg'
            sec_html += f"<tr><td>{sec}</td><td class='{cls}'>{pct(exp, sign=True)}</td><td>{n_t}</td></tr>"
        sec_html += "</tbody></table>"

        # ── 4. POSITIONS TABLE (best Sharpe per leverage level) ──
        pos_html = ""
        # Show positions for best Sharpe in each leverage group
        for lev in sorted(leverage_groups.keys()):
            group = leverage_groups[lev]
            best_in_group = max(group, key=lambda r: r['s'])
            lev_label = f"{lev:.1f}x" if lev != 1.0 else "1.0x (Unlevered)"

            r = best_in_group
            w, mrc, beta_c = r['w'], metrics.risk_contributions(r['w']), r['w'] * betas
            longs = sorted([(i, t) for i, t in enumerate(valid_tickers) if w[i] > 1e-6],
                           key=lambda x: -w[x[0]])
            shorts = sorted([(i, t) for i, t in enumerate(valid_tickers) if w[i] < -1e-6],
                            key=lambda x: w[x[0]])

            def build_row(i, t):
                target_str = f"${target_prices[t]:.2f}" if t in target_prices and target_prices[t] > 0 else "—"
                sec = SECTOR_MAP.get(t, 'Other')
                flags = []
                if t in alpha_model.view_lookup:
                    flags.append('<span class="badge view">VIEW</span>')
                if abs(mrc[i]) > 0.10:
                    flags.append('<span class="badge highrisk">HIGH-RISK</span>')
                if abs(w[i]) >= 0.10:
                    flags.append('<span class="badge conc">CONC</span>')
                return (
                    f"<tr><td>{t}</td>"
                    f"<td class='{'long-tag' if w[i]>=0 else 'short-tag'}'>"
                    f"{'LONG' if w[i]>=0 else 'SHORT'}</td>"
                    f"<td class='{'pos' if w[i]>=0 else 'neg'}'>{pct(w[i], sign=True)}</td>"
                    f"<td class='{'pos' if er[i]>=0 else 'neg'}'>{pct(er[i], sign=True)}</td>"
                    f"<td>{betas[i]:.2f}</td><td>{pct(beta_c[i], sign=True)}</td>"
                    f"<td>{self.mrc_bar(mrc[i])}</td>"
                    f"<td>${current_prices[t]:.2f}</td><td>{target_str}</td>"
                    f"<td>{sec}</td><td>{' '.join(flags)}</td></tr>"
                )

            gl, gs, net_e, nl, ns = metrics.ls_breakdown(w)
            long_rows = "".join(build_row(i, t) for i, t in longs)
            short_rows = "".join(build_row(i, t) for i, t in shorts)
            pos_html += (
                f"<h3>Best Sharpe @ {lev_label} | "
                f"Slack +{r['slack']*100:.1f}% | Sharpe {fmt(r['s'])} | "
                f"Gross {gl+gs:.2f}x</h3>"
                "<table><thead><tr><th>Ticker</th><th>Side</th><th>Weight</th>"
                "<th>Alpha</th><th>Beta</th><th>β-Contrib</th><th>MRC%</th>"
                "<th>Precio</th><th>Target</th><th>Sector</th><th>Flags</th></tr></thead>"
                f"<tbody><tr class='section-header'><td colspan='11'>▲ LONGS ({nl})</td></tr>"
                f"{long_rows}<tr class='section-header'><td colspan='11'>▼ SHORTS ({ns})</td></tr>"
                f"{short_rows}</tbody></table>"
            )

        # ── 5. BACKTEST SECTION ──
        bt = backtest_result
        bt_html = ""
        if bt and bt.get('n_walks', 0) > 0:
            bt_html += f"""
            <div class="kpi-row">
              <div class="kpi"><div class="label">OOS Sharpe</div>
                <div class="value {'pos' if bt['oos_sharpe']>0 else 'neg'}">{fmt(bt['oos_sharpe'])}</div></div>
              <div class="kpi"><div class="label">OOS Vol</div>
                <div class="value">{pct(bt['oos_vol'])}</div></div>
              <div class="kpi"><div class="label">OOS Max DD</div>
                <div class="value neg">{pct(bt['oos_max_dd'])}</div></div>
              <div class="kpi"><div class="label">Walks</div>
                <div class="value">{bt['n_walks']}</div></div>
            </div>
            <table><thead><tr><th>Walk</th><th>Train</th><th>Test</th>
            <th>Ret (ann)</th><th>Vol (ann)</th><th>Sharpe</th></tr></thead><tbody>"""
            for wd in bt['walk_details']:
                bt_html += (
                    f"<tr><td>{wd['walk']}</td><td>{wd['train_period']}</td>"
                    f"<td>{wd['test_period']}</td>"
                    f"<td class='{'pos' if wd['oos_ret']>0 else 'neg'}'>{pct(wd['oos_ret'], sign=True)}</td>"
                    f"<td>{pct(wd['oos_vol'])}</td>"
                    f"<td class='{'pos' if wd['oos_sharpe']>0 else 'neg'}'>{fmt(wd['oos_sharpe'])}</td></tr>"
                )
            bt_html += "</tbody></table>"
        else:
            bt_html = "<p style='color:var(--text-soft);font-size:0.75rem;text-align:center;'>Insufficient data for walk-forward analysis.</p>"

        # ── 6. RISK MODEL INFO ──
        risk_info = (
            f"<div class='kpi-row'>"
            f"<div class='kpi'><div class='label'>Shrinkage (LW)</div>"
            f"<div class='value'>{risk_model.shrinkage_coef:.4f}</div></div>"
            f"<div class='kpi'><div class='label'>PCA Factors</div>"
            f"<div class='value'>{risk_model.n_factors}</div></div>"
            f"<div class='kpi'><div class='label'>Var Explained (cum)</div>"
            f"<div class='value'>{pct(risk_model.cumulative_variance[-1])}</div></div>"
            f"<div class='kpi'><div class='label'>Rf Rate</div>"
            f"<div class='value'>{pct(rf_rate)}</div></div>"
            f"</div>"
        )

        # ── ASSEMBLE HTML ──
        css = self._css()
        final_html = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>HF Simulator — Portfolio Report</title>
<link rel="icon" type="image/png" href="https://diegoveliz.xyz/logo-pag.png">
<style>{css}</style>
</head>
<body>
<div class="report-shell">
  <div class="report-header">
    <div class="report-title">Portfolio Report</div>
    <div class="report-meta">
      Gen: {run_date} | Período: {date_start} → {date_end} | N obs: {n_obs} | Tickers: {len(valid_tickers)}
      | Cov: Ledoit-Wolf | Opt: CVXPY-SCS | Alpha: BL + MeanRev
    </div>
  </div>

  <div class="kpi-row">
    <div class="kpi"><div class="label">Best Sharpe</div>
      <div class="value pos">{fmt(best_r['s'])}</div></div>
    <div class="kpi"><div class="label">Retorno (Combined α)</div>
      <div class="value {'pos' if best_r['ret']>0 else 'neg'}">{pct(best_r['ret'], sign=True)}</div></div>
    <div class="kpi"><div class="label">Volatilidad</div>
      <div class="value">{pct(best_r['vol'])}</div></div>
    <div class="kpi"><div class="label">β Portfolio</div>
      <div class="value">{fmt(float(np.dot(best_r['w'], betas)))}</div></div>
    <div class="kpi"><div class="label">Max Drawdown</div>
      <div class="value neg">{pct(metrics.max_drawdown(best_r['w']))}</div></div>
  </div>

  <h2>01 — Risk Model</h2>
  {risk_info}

  <h2>02 — Black-Litterman + Mean Reversion</h2>
  {bl_html}

  <h2>03 — Factor Decomposition (PCA)</h2>
  {factor_html}

  <h2>04 — Sector Exposure</h2>
  {sec_html}

  <h2>05 — Optimization Scenarios</h2>
  {scenarios_html}

  <h2>06 — Position Detail</h2>
  {pos_html}

  <h2>07 — Walk-Forward Backtest (OOS)</h2>
  {bt_html}

</div>
</body>
</html>"""

        # Save local copy
        try:
            with open("portfolio_report_test.html", "w", encoding="utf-8") as f:
                f.write(final_html)
        except Exception:
            pass

        return final_html

    def _css(self):
        return """@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600&display=swap');
:root{--bg:#050505;--text:#f5f5f5;--text-soft:#a3a3a3;--border:#1a1a1a;--surface:#0d0d0d;--surface2:#111;--font-main:"Space Grotesk",system-ui,sans-serif;--lime:#88ff00;--red:#ff4f4f;--yellow:#f5c518;}
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0;}
html,body{font-family:var(--font-main);background:var(--bg);color:var(--text);-webkit-font-smoothing:antialiased;}
body{min-height:100vh;display:flex;justify-content:center;}
.report-shell{width:100%;max-width:1040px;padding:3.5rem 1.5rem 6rem;}
.report-header{text-align:center;margin-bottom:3.5rem;padding-bottom:2rem;border-bottom:1px solid var(--border);}
.report-title{font-size:1.8rem;letter-spacing:0.26em;text-transform:uppercase;font-weight:500;margin-bottom:0.5rem;}
.report-meta{font-size:0.6rem;letter-spacing:0.12em;text-transform:uppercase;color:var(--text-soft);line-height:1.6;}
h2{font-size:0.72rem;letter-spacing:0.3em;text-transform:uppercase;color:var(--text-soft);text-align:center;margin:3.5rem 0 1.5rem;font-weight:400;}
h3{font-size:0.68rem;letter-spacing:0.2em;text-transform:uppercase;color:var(--text-soft);margin:2rem 0 0.75rem;font-weight:400;}
.kpi-row{display:flex;gap:1px;flex-wrap:wrap;margin-bottom:0.5rem;border:1px solid var(--border);}
.kpi{flex:1;min-width:120px;padding:1.1rem 1.2rem;border-right:1px solid var(--border);}
.kpi:last-child{border-right:none;}
.kpi .label{font-size:0.55rem;letter-spacing:0.18em;text-transform:uppercase;color:var(--text-soft);margin-bottom:0.3rem;}
.kpi .value{font-size:1.3rem;font-weight:600;}
.pos{color:var(--lime);}.neg{color:var(--red);}
table{width:100%;border-collapse:collapse;font-size:0.75rem;margin-bottom:0.5rem;}
thead th{font-size:0.55rem;letter-spacing:0.16em;text-transform:uppercase;color:var(--text-soft);font-weight:400;padding:0.55rem 0.6rem;border-bottom:1px solid var(--border);text-align:right;}
thead th:first-child{text-align:left;}
tbody td{padding:0.45rem 0.6rem;border-bottom:1px solid #0a0a0a;text-align:right;}
tbody td:first-child{text-align:left;}
tbody tr:hover td{background:var(--surface);}
.long-tag,.short-tag{font-size:0.52rem;letter-spacing:0.14em;text-transform:uppercase;padding:0.12rem 0.45rem;border:1px solid;}
.long-tag{color:var(--lime);border-color:var(--lime);}
.short-tag{color:var(--red);border-color:var(--red);}
.mrc-bar-wrap{display:flex;align-items:center;gap:6px;white-space:nowrap;}
.mrc-bar{height:3px;border-radius:0;}
.scenario-tabs{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:1px;border:1px solid var(--border);margin-bottom:0.5rem;}
.tab-card{background:var(--surface);padding:1.1rem 1.3rem;}
.scenario-label{font-size:0.58rem;letter-spacing:0.2em;text-transform:uppercase;color:var(--text-soft);margin-bottom:0.6rem;}
.metrics-grid{display:grid;grid-template-columns:1fr 1fr;gap:1px 14px;}
.metric-row{display:flex;justify-content:space-between;font-size:0.7rem;padding:0.18rem 0;border-bottom:1px solid #0a0a0a;}
.metric-row .k{color:var(--text-soft);font-size:0.62rem;}.metric-row .v{font-weight:500;}
.badge{font-size:0.5rem;letter-spacing:0.1em;text-transform:uppercase;padding:0.08rem 0.35rem;border:1px solid;margin-left:3px;}
.view{color:#4f8bff;border-color:#4f8bff;}.highrisk{color:var(--red);border-color:var(--red);}.conc{color:var(--yellow);border-color:var(--yellow);}
.section-header td{border-top:1px solid var(--border)!important;text-align:left!important;background:var(--surface);}
@media(max-width:640px){.kpi-row{flex-direction:column;}.scenario-tabs{grid-template-columns:1fr;}}"""


# ══════════════════════════════════════════════════════════════════
#  8. MAIN ENTRY POINT
# ══════════════════════════════════════════════════════════════════
def generar_reporte(tickers, positions, target_prices, benchmark='SPY',
                    beta_tolerance=0.1, max_long=0.30, max_short=0.05,
                    tau=0.2, rf_rate=None, sector_tolerance=0.10,
                    turnover_penalty=0.001, tca_bps=15,
                    leverage_target=1.3,
                    run_backtest=True, n_walks=4):
    """
    Entry point principal — orquesta todos los módulos.
    """
    # 1. Data
    dh = DataHandler()
    if rf_rate is None:
        rf_rate = dh.obtener_rf_actual()

    try:
        data = dh.fetch_prices(tickers, benchmark)
    except Exception as e:
        return f"<h1>Error crítico</h1><p>{e}</p>"

    try:
        returns, bench_ret, valid_tickers, current_prices = \
            dh.prepare_returns(data, tickers, benchmark)
    except Exception as e:
        return f"<h1>Error</h1><p>{e}</p>"

    if not valid_tickers:
        return "<h1>Error</h1><p>No valid tickers found.</p>"

    # 2. Risk Model
    risk_model = RiskModel(returns, bench_ret, valid_tickers, n_factors=5)

    # 3. Alpha Model
    alpha_model = AlphaModel(
        risk_model=risk_model,
        valid_tickers=valid_tickers,
        current_prices=current_prices,
        returns=returns,
        positions=positions,
        target_prices=target_prices,
        tau=tau,
        rf_rate=rf_rate,
    )

    # 4. Optimizer
    optimizer = PortfolioOptimizer(
        risk_model=risk_model,
        alpha_model=alpha_model,
        positions=positions,
        beta_tolerance=beta_tolerance,
        max_long=max_long,
        max_short=max_short,
        sector_tolerance=sector_tolerance,
        turnover_penalty=turnover_penalty,
        tca_bps=tca_bps,
        leverage_target=leverage_target,
    )
    results = optimizer.run_scenarios(slacks=(0.0, 0.005, 0.015))

    if not results:
        return "<h1>Error</h1><p>Optimizer found no viable solutions.</p>"

    # 5. Metrics
    metrics = MetricsHelper(returns, bench_ret, risk_model, alpha_model)

    # 6. Backtest (optional)
    backtest_result = None
    if run_backtest:
        try:
            bt = Backtester(
                returns=returns, bench_ret=bench_ret,
                valid_tickers=valid_tickers,
                positions=positions, target_prices=target_prices,
                max_long=max_long, max_short=max_short,
                n_walks=n_walks,
            )
            backtest_result = bt.run()
        except Exception as e:
            print(f"[Backtest] Failed: {e}")
            backtest_result = {'n_walks': 0, 'oos_sharpe': np.nan,
                               'oos_vol': np.nan, 'oos_max_dd': np.nan,
                               'walk_details': []}

    # 7. Report
    engine = ReportEngine()
    return engine.generate(
        valid_tickers=valid_tickers,
        current_prices=current_prices,
        positions=positions,
        target_prices=target_prices,
        alpha_model=alpha_model,
        risk_model=risk_model,
        metrics=metrics,
        results=results,
        backtest_result=backtest_result,
        returns=returns,
        bench_ret=bench_ret,
        rf_rate=rf_rate,
    )


# ── LOCAL EXECUTION ──
if __name__ == "__main__":
    import config

    print("Running institutional-grade HF Simulator...")
    html = generar_reporte(
        tickers=config.TICKERS,
        positions=config.POSITIONS,
        target_prices=config.TARGET_PRICES,
        benchmark=config.BENCHMARK,
        beta_tolerance=0.1,
        max_long=0.10,
        max_short=0.05,
        tau=config.TAU,
        leverage_target=1.3,
        run_backtest=True,
        n_walks=4,
    )

    if "<h1>Error" in html:
        print(f"\nFailed:\n{html}")
    else:
        print("\nSuccess — report saved to portfolio_report_test.html")
