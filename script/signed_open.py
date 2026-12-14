"""Sunday event rules and inference, from the original signed-opening analysis."""
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy import stats

ET = ZoneInfo('America/New_York')
HORIZONS = (1, 5, 15, 30, 60)
BPS = 10_000


def et_timestamp(day, hour, minute=0):
    """Build local wall-clock times, rather than adding hours across a DST change."""
    return pd.Timestamp(datetime.combine(day, time(hour, minute), ET)).tz_convert('UTC')


def log_bps(end, start):
    if not (np.isfinite(end) and np.isfinite(start) and end > 0 and start > 0):
        return np.nan
    return float(np.log(end / start) * BPS)


def staleness_minutes(active_times, timestamp):
    last = active_times.searchsorted(timestamp, side='right') - 1
    return (timestamp - active_times[last]).total_seconds() / 60 if last >= 0 else np.nan


def collect_events(asset, cme, hl, horizons=HORIZONS):
    """Separate unconditional eligibility from Friday-gap eligibility.

    CME gap uses the first trade ('open') of the exact 18:00 bar and Friday's
    last positive-volume close in 16:55--16:59 ET, on the SAME instrument ID.
    HL response uses the exact 17:59 close and 18:(h-1) close, with no new fills.
    A second gap uses the 18:00 close, for comparability with the old exhibit.
    """
    start = max(cme.index.min(), hl.index.min()).tz_convert(ET).date()
    end = min(cme.index.max(), hl.index.max()).tz_convert(ET).date()
    active_times = hl.index[(hl.volume > 0) & np.isfinite(hl.close)]
    rows, exclusions = [], []
    day = start
    while day <= end:
        if day.weekday() != 6:
            day += timedelta(days=1)
            continue
        event = et_timestamp(day, 18)
        pre = event - pd.Timedelta(minutes=1)
        reason = None
        if event not in cme.index:
            reason = 'missing exact CME 18:00 bar'
        elif cme.at[event, 'volume'] <= 0:
            reason = 'no CME opening trades'
        elif not np.isfinite(log_bps(cme.at[event, 'close'], cme.at[event, 'open'])):
            reason = 'invalid CME opening price'
        elif pre not in hl.index or event not in hl.index:
            reason = 'missing exact HL baseline/opening bar'
        elif not np.isfinite(log_bps(hl.at[event, 'close'], hl.at[pre, 'close'])):
            reason = 'invalid HL baseline/opening price'
        elif len(cme.loc[event:event + pd.Timedelta(minutes=5)]) < 3:
            reason = 'fewer than 3 CME bars in first 6 minutes'
        elif len(hl.loc[event:event + pd.Timedelta(minutes=5)]) < 3:
            reason = 'fewer than 3 HL bars in first 6 minutes'
        if reason:
            exclusions.append({'asset': asset, 'event_date': str(day), 'test': 'all', 'reason': reason})
            day += timedelta(days=1)
            continue

        friday = et_timestamp(day - timedelta(days=2), 16, 59)
        friday_bars = cme.loc[friday - pd.Timedelta(minutes=4):friday]
        friday_bars = friday_bars[(friday_bars['volume'] > 0)
                                  & np.isfinite(friday_bars['close']) & (friday_bars['close'] > 0)]
        gap_open = gap_close = hl_weekend = np.nan
        friday_time = pd.NaT
        friday_price = np.nan
        friday_id = np.nan
        conditional_reason = ''
        if friday_bars.empty:
            conditional_reason = 'no Friday close within 16:55--16:59 ET (holiday or missing data)'
        else:
            friday_time = friday_bars.index[-1]
            friday_row = friday_bars.iloc[-1]
            friday_price = float(friday_row['close'])
            friday_id = int(friday_row['instrument_id'])
            if friday_id != int(cme.at[event, 'instrument_id']):
                conditional_reason = 'CME instrument changed between Friday and Sunday'
            else:
                gap_open = log_bps(cme.at[event, 'open'], friday_price)
                gap_close = log_bps(cme.at[event, 'close'], friday_price)
                # This is descriptive: HL and CME need not share a price level/reference tenor.
                if friday_time in hl.index:
                    hl_weekend = log_bps(hl.at[pre, 'close'], hl.at[friday_time, 'close'])
        if conditional_reason:
            exclusions.append({'asset': asset, 'event_date': str(day), 'test': 'conditional',
                               'reason': conditional_reason})

        for horizon in horizons:
            target = event + pd.Timedelta(minutes=horizon - 1)
            expected = pd.date_range(pre, target, freq='min').as_unit(hl.index.unit)
            window = hl.reindex(expected)['close']
            valid = window.notna().all() and np.isfinite(window).all() and (window > 0).all()
            if not valid:
                exclusions.append({'asset': asset, 'event_date': str(day),
                                   'test': f'{horizon}m', 'reason': 'incomplete HL response window'})
                continue
            response = log_bps(float(window.iloc[-1]), float(window.iloc[0]))
            rows.append({
                'asset': asset, 'event_date': str(day), 'event_utc': event.isoformat(),
                'horizon_min': horizon, 'hl_baseline_utc': pre.isoformat(),
                'hl_target_utc': target.isoformat(), 'hl_pre_close': float(window.iloc[0]),
                'hl_post_close': float(window.iloc[-1]), 'hl_response_bps': response,
                'cme_friday_bar_utc': str(friday_time), 'cme_friday_close': friday_price,
                'cme_friday_instrument_id': friday_id,
                'cme_sunday_instrument_id': int(cme.at[event, 'instrument_id']),
                'cme_sunday_open': float(cme.at[event, 'open']),
                'cme_sunday_first_minute_close': float(cme.at[event, 'close']),
                'cme_gap_open_bps': gap_open, 'cme_gap_close_bps': gap_close,
                'cme_first_min_bps': log_bps(float(cme.at[event, 'close']),
                                            float(cme.at[event, 'open'])),
                'conditional_exclusion': conditional_reason,
                'hl_weekend_bps': hl_weekend,
                'hl_pre_staleness_min': staleness_minutes(active_times, pre),
                'hl_post_staleness_min': staleness_minutes(active_times, target),
            })
        day += timedelta(days=1)
    return pd.DataFrame(rows), pd.DataFrame(exclusions)


def mean_stats(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    result = dict(n=n, mean_bps=np.nan, median_bps=np.nan, se_bps=np.nan,
                  ci95_low_bps=np.nan, ci95_high_bps=np.nan, t_pvalue=np.nan,
                  positive_n=0, negative_n=0, zero_n=0, sign_pvalue=np.nan,
                  loo_mean_min_bps=np.nan, loo_mean_max_bps=np.nan)
    if not n:
        return result
    mean = values.mean()
    positive, negative = int((values > 0).sum()), int((values < 0).sum())
    result.update(mean_bps=mean, median_bps=np.median(values), positive_n=positive,
                  negative_n=negative, zero_n=int((values == 0).sum()))
    if positive + negative:
        result['sign_pvalue'] = stats.binomtest(positive, positive + negative, 0.5).pvalue
    if n > 1:
        se = values.std(ddof=1) / np.sqrt(n)
        width = stats.t.ppf(0.975, n - 1) * se
        pvalue = (2 * stats.t.sf(abs(mean / se), n - 1) if se > 0
                  else (1.0 if mean == 0 else 0.0))
        loo = (values.sum() - values) / (n - 1)
        result.update(se_bps=se, ci95_low_bps=mean - width, ci95_high_bps=mean + width,
                      t_pvalue=pvalue, loo_mean_min_bps=loo.min(), loo_mean_max_bps=loo.max())
    return result


def regression_stats(x, y):
    """OLS intercept/slope, HC3 SEs; t-reference inference is approximate."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    n = len(x)
    result = dict(n=n, intercept_bps=np.nan, beta=np.nan, beta_hc3_se=np.nan,
                  beta_ci95_low=np.nan, beta_ci95_high=np.nan, beta_pvalue=np.nan,
                  r_squared=np.nan, max_leverage=np.nan, loo_beta_min=np.nan,
                  loo_beta_max=np.nan)
    if n < 3 or np.ptp(x) == 0:
        return result
    design = np.column_stack([np.ones(n), x])
    inverse = np.linalg.inv(design.T @ design)
    beta = inverse @ design.T @ y
    residual = y - design @ beta
    leverage = np.einsum('ij,jk,ik->i', design, inverse, design)
    result.update(intercept_bps=beta[0], beta=beta[1], max_leverage=leverage.max())
    sst = ((y - y.mean()) ** 2).sum()
    result['r_squared'] = 1 - (residual ** 2).sum() / sst if sst > 0 else np.nan
    if np.all(leverage < 1 - 1e-12):
        scaled = residual / (1 - leverage)
        covariance = inverse @ (design.T @ ((scaled ** 2)[:, None] * design)) @ inverse
        se = np.sqrt(max(covariance[1, 1], 0))
        width = stats.t.ppf(0.975, n - 2) * se
        result.update(beta_hc3_se=se, beta_ci95_low=beta[1] - width,
                      beta_ci95_high=beta[1] + width,
                      beta_pvalue=2 * stats.t.sf(abs(beta[1] / se), n - 2) if se > 0 else np.nan)
    slopes = []
    for i in range(n):
        keep = np.arange(n) != i
        if np.ptp(x[keep]) > 0:
            slopes.append(np.linalg.lstsq(design[keep], y[keep], rcond=None)[0][1])
    if slopes:
        result.update(loo_beta_min=min(slopes), loo_beta_max=max(slopes))
    return result


def summarize(events):
    means, regressions = [], []
    for (asset, horizon), sub in events.groupby(['asset', 'horizon_min'], sort=False):
        means.append(dict(asset=asset, horizon_min=horizon, gap_definition='none',
                          group='unconditional', **mean_stats(sub.hl_response_bps)))
        for definition in ['open', 'close']:
            col = f'cme_gap_{definition}_bps'
            cond = sub[np.isfinite(sub[col])].copy()
            for label, selected in [('gap_up', cond[cond[col] > 0]),
                                    ('gap_down', cond[cond[col] < 0]),
                                    ('gap_zero', cond[cond[col] == 0])]:
                means.append(dict(asset=asset, horizon_min=horizon, gap_definition=definition,
                                  group=label, **mean_stats(selected.hl_response_bps)))
            nonzero = cond[cond[col] != 0]
            aligned = np.sign(nonzero[col]) * nonzero.hl_response_bps
            means.append(dict(asset=asset, horizon_min=horizon, gap_definition=definition,
                              group='gap_aligned', **mean_stats(aligned)))
            regressions.append(dict(asset=asset, horizon_min=horizon, gap_definition=definition,
                                    sample='all_eligible',
                                    **regression_stats(cond[col], cond.hl_response_bps)))
            fresh = cond[(cond.hl_pre_staleness_min <= 5) & (cond.hl_post_staleness_min <= 5)]
            regressions.append(dict(asset=asset, horizon_min=horizon, gap_definition=definition,
                                    sample='fresh_within_5m',
                                    **regression_stats(fresh[col], fresh.hl_response_bps)))
    return pd.DataFrame(means), pd.DataFrame(regressions)


BENCHMARK_SERIES = [
    ('cme_weekend_gap', 'cme_gap_open_bps', 'CME Friday close -> Sunday 18:00 first trade'),
    ('cme_first_minute', 'cme_first_min_bps', 'CME 18:00 bar open -> close'),
    ('hl_weekend', 'hl_weekend_bps', 'HL Friday 16:55-16:59 close -> Sunday 17:59 close'),
    ('hl_first_minute', 'hl_response_bps', 'HL 17:59 close -> 18:00 close'),
]


def benchmark_summary(events):
    """Compare the weekend-gap scale with each venue's own opening move.

    Uses the same eligible Sundays for every series so the rows are directly
    comparable. HL and CME price levels and reference tenors can differ, so
    only returns, never price differences, are compared.
    """
    base = events[events.horizon_min == events.horizon_min.min()]
    rows = []
    for asset, sub in base.groupby('asset', sort=False):
        for name, column, definition in BENCHMARK_SERIES:
            series = sub[column]
            rows.append(dict(asset=asset, series=name, definition=definition,
                             **mean_stats(series)))
        paired = sub[np.isfinite(sub.cme_first_min_bps) & np.isfinite(sub.hl_response_bps)]
        ratio = mean_stats(paired.hl_response_bps)['mean_bps'] / mean_stats(paired.cme_first_min_bps)['mean_bps'] \
            if len(paired) and mean_stats(paired.cme_first_min_bps)['mean_bps'] else np.nan
        rows.append(dict(asset=asset, series='hl_over_cme_first_minute',
                         definition='Ratio of mean opening-minute moves (same Sundays)',
                         **mean_stats(pd.Series([ratio]))))
    return pd.DataFrame(rows)
