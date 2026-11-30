"""Delta-hedged CB arbitrage backtest on the FTSE Global Focus (USD) index (UCBINDEX0204 files).

Usage: python backtest.py <panel.csv.gz from parse_ucbindex.py> <out_dir> [leverage=4]

Each period runs from one file to the next. Per bond, in its own currency, per unit of CB price P0:
  long 1 CB, short delta0 x parity0 of stock (delta and parity from the start file), rehedged each file,
  CB funded at local cash, short proceeds earning local cash less the stock borrow fee.
  excess return over local cash X = price_hedged + coupon + dividends + borrow + cash
    price_hedged = (P1 - P0 - d0 * Par0 * rS) / P0      CB move net of the hedge (gamma, vol, credit)
    coupon       = coupon% * dt / P0                      clean prices: coupon accrues
    dividends    = -d0 * Par0 * equity yield * dt / P0    paid on the short
    borrow       = -d0 * Par0 * borrow fee * dt / P0
    cash         = -(1 - d0 * Par0 / P0) * cash * dt      CB funded, short rebate credited
  rS is the parity return, or the equity price return when the two differ by > 5 pts (split or ratio reset:
  the smaller move is kept). Bond-periods with |X| > 20% are treated as data errors and dropped.
Index = start-file index weights, renormalised over bonds present in both files. No transaction costs.
USD-hedged unlevered return = X + USD cash; levered at L: USD cash + L * X (PB funding at cash, no spread).
"""
import json, sys
import numpy as np, pandas as pd

# Approximate monthly overnight rates in % (SOFR, ESTR, TONA, SONIA, SARON). Others use USD.
RATES = {
 'USD': {2021: [.05]*12, 2022: [.05,.05,.2,.3,.8,1.2,1.8,2.3,2.6,3.05,3.8,4.3], 2023: [4.3,4.55,4.6,4.8,5.05,5.06,5.1,5.3,5.31,5.31,5.31,5.31],
         2024: [5.31]*8+[5.0,4.85,4.6,4.4], 2025: [4.33]*8+[4.2,4.15,3.95,3.75], 2026: [3.7]*6+[3.85]*6},
 'EUR': {2021: [-.58]*12, 2022: [-.58]*7+[-.09,.35,.66,1.4,1.65], 2023: [1.9,2.4,2.75,2.9,3.15,3.3,3.5,3.65,3.8,3.9,3.9,3.9],
         2024: [3.9]*5+[3.75,3.65,3.65,3.5,3.25,3.15,3.0], 2025: [2.9,2.7,2.6,2.4,2.15,2.0]+[1.92]*6, 2026: [1.92]*12},
 'JPY': {2021: [-.03]*12, 2022: [-.03]*12, 2023: [-.03]*12, 2024: [-.03]*3+[.08]*4+[.23]*5, 2025: [.23]+[.48]*11, 2026: [.73]*12},
 'GBP': {2021: [.2]*12, 2022: [.25,.45,.6,.7,.95,1.1,1.2,1.7,1.95,2.2,2.95,3.4], 2023: [3.45,3.95,4.15,4.2,4.45,4.7,4.95]+[5.2]*5,
         2024: [5.2]*7+[4.95]*3+[4.7]*2, 2025: [4.7]+[4.45]*3+[4.2]*3+[3.97]*4+[3.72], 2026: [3.72]*12},
 'CHF': {2021: [-.7]*12, 2022: [-.7]*6+[-.25]*3+[.45]*3, 2023: [.95]*3+[1.45]*3+[1.7]*6, 2024: [1.7]*3+[1.45]*3+[1.2]*3+[.95]*3,
         2025: [.45]*3+[.2]*3+[0]*6, 2026: [0]*12},
}
def rate(ccy, d):
    t = RATES.get(ccy, RATES['USD']); return t[d.year][d.month - 1] / 100

def main(panel, out, L=4.0):
    p = pd.read_csv(panel, parse_dates=['date'])
    p = p[p.price > 0].drop_duplicates(['date', 'isin'])
    # Stock Borrow is blank (0) in every 2026 file: carry each name's last published fee, else the 0.85% GC level.
    blank = p.groupby('date').borrow.transform('mean') < .05
    p = p.sort_values('date'); p['borrow'] = p.borrow.mask(blank)
    p['borrow'] = p.groupby('isin').borrow.ffill().fillna(.85)
    dates = sorted(p.date.unique()); by = {d: g.set_index('isin') for d, g in p.groupby('date')}
    recs, drops = [], []
    for d0, d1 in zip(dates[:-1], dates[1:]):
        a, b = by[d0], by[d1]; j = a.index.intersection(b.index); a, b = a.loc[j], b.loc[j]
        dt = (d1 - d0).days / 365; d = a.delta.fillna(0) / 100; P0 = a.price
        rp = b.parity / a.parity - 1; re_ = b['eq'] / a['eq'] - 1
        rS = np.where((rp - re_).abs() > .05, np.where(rp.abs() < re_.abs(), rp, re_), rp)
        h = d * a.parity  # hedge notional in price points
        cash = np.array([rate(c, d0) for c in a.ccy]); usd = rate('USD', d0)
        comp = pd.DataFrame({
            'price_hedged': (b.price - P0 - h * rS) / P0,
            'coupon': a.coupon / 100 * 100 * dt / P0,   # coupon % of 100 par, per P0 points
            'dividends': -h * a.eqy / 100 * dt / P0,
            'borrow': -h * a.borrow / 100 * dt / P0,
            'cash': -(1 - h / P0) * cash * dt,
        }, index=j)
        X = comp.sum(axis=1); lo = (b.price + a.coupon * dt) / P0 - 1
        bad = (X.abs() > .2) | ~np.isfinite(X)
        w = a.w.where(~bad, 0); wa = w / w.sum()
        for i in j[bad]:
            drops.append({'date': str(d1.date()), 'isin': i, 'issue': a.issue[i], 'X': float(X[i]) if np.isfinite(X[i]) else None})
        r = {'date': d1, 'start': d0, 'dt': dt, 'n': int((~bad).sum()), 'n_start': len(by[d0]), 'w_cov': float(a.w.sum() / by[d0].w.sum()),
             'w_drop': float(a.w[bad].sum() / by[d0].w.sum()), 'usd': usd, 'X': float((wa * X.where(~bad, 0)).sum()),
             'cb_long': float((wa * lo.where(~bad, 0)).sum()), 'delta': float((wa * d).sum()),
             'cs': float((wa * a.cs).sum()), 'ivol': float((wa * a.ivol).sum())}
        r.update({k: float((wa * comp[k].where(~bad, 0)).sum()) for k in comp})
        recs.append(r)
    s = pd.DataFrame(recs).set_index('date')
    s['unlev'] = s.X + s.usd * s.dt; s['lev'] = s.usd * s.dt + L * s.X; s['cash_usd'] = s.usd * s.dt
    s['cb_long_usd'] = s.cb_long + (s.usd - 0) * 0  # local CB total return, unhedged, for reference
    for k in ['unlev', 'lev', 'cash_usd', 'X']:
        s['cum_' + k] = (1 + s[k]).cumprod()
    s.to_csv(f'{out}/backtest_periods.csv')
    pd.DataFrame(drops).to_csv(f'{out}/dropped.csv', index=False)
    yrs = (s.index[-1] - s.start.iloc[0]).days / 365.25
    def stats(col):
        r = s[col]; c = (1 + r).cumprod(); ex = r - s.cash_usd
        vol = ex.std() * np.sqrt(len(r) / yrs)
        return {'cagr': c.iloc[-1] ** (1 / yrs) - 1, 'vol': vol, 'sharpe': (ex.mean() * len(r) / yrs) / vol if vol else None,
                'maxdd': float((c / c.cummax() - 1).min()), 'total': c.iloc[-1] - 1}
    ann = {k: float(s[k].sum() / yrs) for k in ['X', 'price_hedged', 'coupon', 'dividends', 'borrow', 'cash']}
    yearly = s.groupby(s.index.year).apply(lambda g: pd.Series({
        'unlev': (1 + g.unlev).prod() - 1, 'lev': (1 + g.lev).prod() - 1, 'cash': (1 + g.cash_usd).prod() - 1,
        'X': (1 + g.X).prod() - 1, 'price_hedged': g.price_hedged.sum(), 'coupon': g.coupon.sum(),
        'dividends': g.dividends.sum(), 'borrow': g.borrow.sum(), 'cash_leg': g.cash.sum(), 'periods': len(g)}))
    summary = {'start': str(s.start.iloc[0].date()), 'end': str(s.index[-1].date()), 'years': yrs, 'periods': len(s), 'L': L,
               'unlev': stats('unlev'), 'lev': stats('lev'), 'cash': stats('cash_usd'), 'ann_components': ann,
               'avg_w_drop': float(s.w_drop.mean()), 'n_drops': len(drops), 'avg_cov': float(s.w_cov.mean()),
               'max_gap_days': int(s.dt.max() * 365), 'yearly': yearly.reset_index().rename(columns={'date': 'year'}).to_dict('records')}
    json.dump(summary, open(f'{out}/summary.json', 'w'), indent=1, default=float)
    print(json.dumps({k: v for k, v in summary.items() if k != 'yearly'}, indent=1, default=float))
    print(yearly.round(4).to_string())

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 4.0)
