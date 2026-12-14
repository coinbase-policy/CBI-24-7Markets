"""BIT calibration and Figure 2, adapted from the full trading-day projection."""
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd

from common import CME_STOP, CONTRACTS, ET, FIGURES, INTERIM, PROCESSED, RAW, START, clock

COLORS = {'Estimated weekend': '#195c8e', 'Historical weekday': '#676a70'}


def price_label(x):
    return f'${x / 1e9:,.2f}B' if x >= 1e9 else f'${x / 1e6:,.0f}M'


def figure_points(table):
    reference = pd.read_csv(RAW / 'reference/weekday_benchmarks.csv').assign(series='Historical weekday')
    projected = pd.DataFrame({'contract': table.contract + ' weekend',
                              'usd_per_day': table.estimated_weekend_usd_per_day,
                              'series': 'Estimated weekend'})
    return pd.concat([reference, projected], ignore_index=True).sort_values('usd_per_day')


ORDER = ['Session', 'Evening', 'Overnight', 'Weekend']


def bit_stats(volume):
    et = volume.index.tz_convert(ET)
    weekend, _, _ = clock(volume.index)
    session = (et.day_of_week < 5) & (et.hour >= 9) & (et.hour < 16)
    evening = et.hour >= 16
    bucket = np.select([weekend, session, evening], ['Weekend', 'Session', 'Evening'], 'Overnight')
    filled = volume.fillna(0)
    grouped = filled.groupby(bucket)
    table = grouped.agg(hours='size', contracts='sum', contracts_per_hour='mean').reindex(ORDER)
    table['btc_equivalent_per_hour'] = table.contracts_per_hour * 0.01
    maintenance = (et.day_of_week < 4) & (et.hour == 17)
    cme_hours = ~(weekend | maintenance)
    weekend_rate, cme_rate = filled[weekend].mean(), filled[cme_hours].mean()
    ratio = weekend_rate / cme_rate
    calibration = dict(weekend_hours=int(weekend.sum()), cme_schedule_hours=int(cme_hours.sum()),
                       weekday_break_hours=int(maintenance.sum()), weekend_contracts_per_hour=weekend_rate,
                       weekday_contracts_per_hour=cme_rate, weekend_over_weekday_hourly_ratio=ratio,
                       weekday_over_weekend_hourly_ratio=1 / ratio, daily_scaling_factor=ratio * 24 / 23,
                       weekend_over_nonweekend_calendar_ratio=weekend_rate / filled[~weekend].mean(),
                       weekend_over_weekday_omit_blank_ratio=volume[weekend].mean() / volume[cme_hours].mean())
    assert int(table.hours.sum()) == len(volume) and table.contracts.sum() == filled.sum()
    return table, calibration


def commodity_stats(ratio, matched_ratio):
    rows = []
    for name, spec in CONTRACTS.items():
        bars = pd.read_parquet(INTERIM / f"cme_{spec['ticker']}.parquet", columns=['volume', 'close']).sort_index()
        bars.index = pd.to_datetime(bars.index, utc=True)
        bars = bars[(bars.index >= START) & (bars.index < CME_STOP)]
        et = bars.index.tz_convert(ET)
        weekend, _, _ = clock(bars.index)
        if (bars.empty or not bars.index.is_unique or not np.isfinite(bars).all().all()
                or bars.volume.lt(0).any() or weekend.any() or (et.hour == 17).any()):
            raise ValueError(f'Unexpected {name} minute bars')
        trade_date = et.tz_localize(None).normalize() + pd.to_timedelta((et.hour >= 18).astype(int), unit='D')
        usd = bars.volume * bars.close * spec['size']
        daily = usd.groupby(trade_date).sum().iloc[1:]  # first trade date starts before START
        if (daily.index.day_of_week >= 5).any() or daily.empty:
            raise ValueError(f'Unexpected {name} trade dates')
        mean = daily.mean()
        rows.append(dict(contract=name, first_trade_date=daily.index[0].date(), last_trade_date=daily.index[-1].date(),
                         trading_days=len(daily), contract_size=spec['size'],
                         observed_weekday_usd_per_day=mean, weekend_over_weekday_hourly_ratio=ratio,
                         estimated_weekend_usd_per_day=mean * ratio * 24 / 23,
                         matched_bit_sample_estimated_weekend_usd_per_day=mean * matched_ratio * 24 / 23))
    return pd.DataFrame(rows)


def draw_figure2(table):
    points = figure_points(table)
    wk = points.series.eq('Estimated weekend')
    points.loc[wk, 'sample'] = 'CME trade dates 2025-08-04 to 2026-10-30; BIT UTC 2025-08-01 to 2026-11-05'
    points.to_csv(PROCESSED / 'figure_2_points.csv', index=False)
    fig, ax = plt.subplots(figsize=(9.3, 7.5))
    y = np.arange(len(points))
    for mask, label, marker in ((~wk, 'Historical weekday', 'o'), (wk, 'Estimated weekend', 'D')):
        ax.scatter(points.loc[mask, 'usd_per_day'], y[mask], color=COLORS[label], marker=marker,
                   s=42 if marker == 'D' else 22, zorder=3)
    for x, i in zip(points.loc[wk, 'usd_per_day'], y[wk]):
        ax.annotate(price_label(x), (x, i), xytext=(8, 0), textcoords='offset points',
                    va='center', color=COLORS['Estimated weekend'], fontsize=9)
    ax.set_yticks(y, points.contract, fontsize=9)
    for tick, is_weekend in zip(ax.get_yticklabels(), wk):
        if is_weekend:
            tick.set_color(COLORS['Estimated weekend'])
            tick.set_fontweight('bold')
    ax.set(xscale='log', xlim=(3.8e6, 6.7e11), xlabel='Average daily notional volume (USD, log scale)')
    ax.set_xticks([1e7, 1e8, 1e9, 1e10, 1e11], ['$10M', '$100M', '$1B', '$10B', '$100B'])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.tick_params(axis='y', length=0)
    ax.grid(axis='x', color='#e2e3e5')
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.legend(handles=[Line2D([], [], marker=m, color=COLORS[s], linestyle='', label=s)
                       for s, m in [('Estimated weekend', 'D'), ('Historical weekday', 'o')]],
              loc='lower right', frameon=False, fontsize=9)
    fig.text(.035, .027, 'Weekend projections: average CME daily notional × CDE BIT hourly weekend/weekday ratio × 24/23.\n'
             'CME data: Aug 2025–Oct 2026. BIT data: Aug 2025–Nov 2026.',
             color='#51545a', fontsize=8.2)
    fig.subplots_adjust(left=.275, bottom=.13, right=.98, top=.925)
    fig.savefig(FIGURES / 'figure_2_commodity_weekend_notional.png', dpi=200)
    plt.close(fig)
