"""Produce the empirical exhibits not covered by the commodity turnover projection."""
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

from common import ASSETS, DAYS, ET, FIGURES, INTERIM, LABELS, PROCESSED, TABLES, clock
from signed_open import BPS, benchmark_summary, collect_events, regression_stats, summarize

BLUE, ORANGE = '#195c8e', '#9e4a19'
HEAT = LinearSegmentedColormap.from_list('paper', ['#ffffff', '#d6e5f2', '#5890bc', '#154775'])


def heatmap(fig, ax, grid, label, step):
    pic = ax.pcolormesh(range(8), range(len(grid) + 1), grid, cmap=HEAT, vmin=0,
                        vmax=float(np.nanmax(grid.to_numpy())), shading='flat')
    ax.set_xticks(np.arange(7) + .5, DAYS)
    for hour in (17, 18):
        ax.axhline(hour * step, color=ORANGE, linestyle='--', linewidth=.8)
    hours = np.arange(0, 24, 2)
    ax.set_yticks(hours * step + .5, [f'{h:02d}:00' for h in hours])
    ax.set_ylim(len(grid), 0)
    ax.set_ylabel('Eastern Time')
    fig.colorbar(pic, ax=ax, label=label, shrink=.86)


def figure_1(bit):
    et = bit.index.tz_convert(ET)
    hours = bit.fillna(0).rename('contracts').to_frame().assign(hour=et.hour, day_of_week=et.day_of_week)
    slots = hours.groupby(['hour', 'day_of_week']).contracts.agg(['mean', 'size'])
    slots = slots.rename(columns={'mean': 'contracts_per_hour', 'size': 'n_hours'})
    slots['contracts_per_minute'] = slots['contracts_per_hour'] / 60
    slots.to_csv(PROCESSED / 'figure_1_bit_hourly_grid.csv')
    grid = slots.contracts_per_minute.unstack().reindex(index=range(24), columns=range(7))
    fig, ax = plt.subplots(figsize=(8, 6.4), layout='constrained')
    heatmap(fig, ax, grid, 'Average contracts per minute within the hour', step=1)
    ax.set_title('CDE nano Bitcoin futures', loc='left')
    fig.savefig(FIGURES / 'figure_1_bit_volume_heatmap.png', dpi=180)
    plt.close(fig)


def volatility_slots(hl):
    # Legacy Table 1: std of minute log changes within each half-hour; mask ET date boundaries.
    local_dates = pd.Series(hl.index.tz_convert(ET).date, index=hl.index)
    returns = np.log(hl.close / hl.close.shift()).where(local_dates.eq(local_dates.shift()))
    slots = returns.groupby(hl.index.floor('30min')).std().dropna().rename('slot_sd').to_frame()
    slots['weekend'] = clock(slots.index)[0]
    return slots


def figure_3(all_slots):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 10), layout='constrained')
    rows, grids = [], []
    for ax, (asset, slots) in zip(axes.flat, all_slots.items()):
        et = slots.index.tz_convert(ET)
        grid = (slots.assign(day=et.day_of_week, half_hour=2 * et.hour + et.minute // 30)
                .groupby(['half_hour', 'day']).slot_sd.mean().unstack()
                .reindex(index=range(48), columns=range(7)))
        grids.append(grid.stack().rename('mean_slot_sd').to_frame().assign(asset=asset))
        heatmap(fig, ax, grid * 100, 'Mean 30-minute slot volatility (%)', step=2)
        ax.set_title(LABELS[asset], loc='left')
        wk = slots.loc[slots.weekend, 'slot_sd']
        wd = slots.loc[~slots.weekend, 'slot_sd']
        rows.append(dict(asset=asset, weekday_slots=len(wd), weekend_slots=len(wk),
                         weekday_mean_slot_sd=wd.mean(), weekend_mean_slot_sd=wk.mean(),
                         weekend_over_weekday=wk.mean() / wd.mean()))
    fig.savefig(FIGURES / 'figure_3_commodity_volatility_heatmaps.png', dpi=180)
    plt.close(fig)
    pd.concat(grids).reset_index().to_csv(PROCESSED / 'figure_3_volatility_grids.csv', index=False)
    pd.DataFrame(rows).to_csv(TABLES / 'table_1_weekend_volatility.csv', index=False)


def liquidation_statistics(liqs):
    """Conditional liquidation size: median notional per occupied 30-minute interval."""
    slots = liqs.groupby(liqs.utc_ts.dt.floor('30min')).usd.sum().rename('liquidation_usd').to_frame()
    # Only intervals that actually contain a liquidation enter the median; the estimator is conditional.
    slots['weekend'] = clock(slots.index)[0]
    wk, wd = slots.loc[slots.weekend, 'liquidation_usd'], slots.loc[~slots.weekend, 'liquidation_usd']
    # Simple calendar-day sensitivity: zero-fill days without liquidations, then take daily medians.
    hourly = liqs.groupby(liqs.utc_ts.dt.floor('h')).usd.sum()
    grid = hourly.reindex(pd.date_range(hourly.index.min(), hourly.index.max(), freq='h'), fill_value=0.0)
    days = grid.groupby(pd.Series(grid.index.tz_convert(ET).date, index=grid.index)).sum()
    weekend_day = np.array([d.weekday() >= 5 for d in days.index])
    stats = dict(weekday_occupied_slots=len(wd), weekend_occupied_slots=len(wk),
                 weekday_median_occupied_slot_usd=wd.median(), weekend_median_occupied_slot_usd=wk.median(),
                 weekend_over_weekday=wk.median() / wd.median(),
                 calendar_weekend_days=int(weekend_day.sum()), calendar_weekday_days=int((~weekend_day).sum()),
                 calendar_weekend_daily_median_usd=days[weekend_day].median(),
                 calendar_weekday_daily_median_usd=days[~weekend_day].median(),
                 calendar_daily_median_ratio=(days[weekend_day].median() / days[~weekend_day].median()
                                              if days[~weekend_day].median() else np.nan),
                 weekday_hours=len(grid),
                 weekday_hours_with_liquidations=int((grid > 0).sum()),
                 weekday_mean_usd_per_occupied_hour=grid[grid > 0].mean(),
                 sample_start_utc=grid.index.min(), sample_end_utc=grid.index.max())
    return slots, stats


def abs_paths(cme, hl, events):
    """Minute absolute moves around the reopen, plus CME's within-bar open-to-close move."""
    sunday = pd.DatetimeIndex(pd.to_datetime(events.event_utc, utc=True))
    closest = np.log(cme.close / cme.close.shift()).abs() * BPS
    opening = np.log(cme.close / cme.open).abs() * BPS
    cme_rows = []
    for minute in range(-30, 31):
        stamps = (sunday + pd.Timedelta(minutes=minute)).as_unit(cme.index.unit)
        vals = closest.reindex(stamps).to_numpy()
        cme_rows.append(pd.DataFrame({'venue': 'CME (minute close-to-close)', 'minutes_from_open': minute,
                                      'event_date': events.event_date.to_numpy(), 'abs_return_bps': vals}))
    stamps = sunday.as_unit(cme.index.unit)
    cme_rows.append(pd.DataFrame({'venue': 'CME (18:00 open-to-close)', 'minutes_from_open': 0,
                                  'event_date': events.event_date.to_numpy(),
                                  'abs_return_bps': opening.reindex(stamps).to_numpy()}))
    hl_close = np.log(hl.close / hl.close.shift()).abs() * BPS
    hl_rows = [pd.DataFrame({'venue': 'Hyperliquid', 'minutes_from_open': minute,
                             'event_date': events.event_date.to_numpy(),
                             'abs_return_bps': hl_close.reindex(
                                 (sunday + pd.Timedelta(minutes=minute)).as_unit(hl.index.unit)).to_numpy()})
               for minute in range(-30, 31)]
    return pd.concat(cme_rows + hl_rows, ignore_index=True)


def figure_4(all_paths):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.5), layout='constrained')
    rows = []
    style = [('CME (minute close-to-close)', BLUE, 1.5), ('CME (18:00 open-to-close)', BLUE, 0),
             ('Hyperliquid', ORANGE, 1.5)]
    for ax, (asset, paths) in zip(axes.flat, all_paths.items()):
        summaries = paths.groupby(['venue', 'minutes_from_open']).abs_return_bps.agg(['median', 'mean', 'count'])
        for venue, color, width in style:
            if width:
                v = summaries.loc[venue, 'median']
                ax.plot(v.index, v, color=color, label=venue, lw=width)
        c = summaries.loc['CME (minute close-to-close)', 0]
        bar = summaries.loc['CME (18:00 open-to-close)', 0]
        h = summaries.loc['Hyperliquid', 0]
        ax.scatter([0], [bar['median']], color=BLUE, marker='D', s=34, zorder=4, label='CME open-to-close')
        ax.axvline(0, color='0.4', linestyle='--', lw=.8)
        ax.legend(frameon=False, fontsize=7.5)
        ax.set(xlim=(-30, 30), xlabel='Minutes from Sunday 18:00 ET',
               ylabel='Median absolute log return (bps)', title=LABELS[asset])
        rows.append(dict(asset=asset, paired_events=int(c['count']), cme_median_bps=c['median'],
                         hl_median_bps=h['median'], hl_over_cme=h['median'] / c['median'],
                         cme_mean_bps=c['mean'], hl_mean_bps=h['mean'],
                         cme_open_to_close_median_bps=bar['median'],
                         hl_over_cme_open_to_close=h['median'] / bar['median']))
    fig.savefig(FIGURES / 'figure_4_sunday_open_absolute_moves.png', dpi=180)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(TABLES / 'table_3_reopening_moves.csv', index=False)



def event_summary(events):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.5), layout='constrained')
    rows = []
    for ax, asset in zip(axes.flat, ASSETS):
        first = events.loc[(events.asset == asset) & (events.horizon_min == 1)]
        sub = first.dropna(subset=['cme_gap_open_bps', 'hl_weekend_bps'])
        x, y, w = sub.cme_gap_open_bps, sub.hl_response_bps, sub.hl_weekend_bps
        before = regression_stats(x, w)
        response = regression_stats(x, y)
        same = int((np.sign(x) == np.sign(w)).sum())
        rows.append(dict(asset=asset, eligible_reopens=len(first), paired_weekends=len(sub),
                         same_direction_events=same, same_direction_share=same / len(sub),
                         weekend_move_beta=before['beta'], weekend_move_beta_hc3_se=before['beta_hc3_se'],
                         weekend_move_correlation=x.corr(w), weekend_move_r_squared=before['r_squared'],
                         reopening_beta=response['beta'], reopening_beta_hc3_se=response['beta_hc3_se'],
                         reopening_beta_pvalue=response['beta_pvalue'],
                         reopening_beta_ci95_low=response['beta_ci95_low'], reopening_beta_ci95_high=response['beta_ci95_high']))
        ax.scatter(x, y, color=BLUE, s=23, alpha=.85)
        grid = np.linspace(x.min(), x.max(), 100)
        ax.plot(grid, response['intercept_bps'] + response['beta'] * grid, color=BLUE, lw=1)
        ax.axvline(0, color='0.7', lw=.7)
        ax.axhline(0, color='0.7', lw=.7)
        ax.set(xlabel='CME Friday close → Sunday first trade (bps)', ylabel='Hyperliquid first-minute move (bps)',
               title=f"{LABELS[asset]} (n={len(sub)}, slope={response['beta']:.2f})")
    fig.savefig(FIGURES / 'figure_5_signed_sunday_open.png', dpi=180)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(TABLES / 'table_4_weekend_direction_and_reopening.csv', index=False)
    means, regressions = summarize(events)
    for name, frame in [('signed_sunday_open_summary', means), ('signed_sunday_open_regressions', regressions),
                        ('signed_sunday_open_benchmarks', benchmark_summary(events))]:
        frame.to_csv(PROCESSED / f'{name}.csv', index=False)


def commodity_exhibits():
    vols, paths = {}, {}
    events, exclusions, liq_rows = [], [], []
    for asset, symbol in ASSETS.items():
        cme = pd.read_parquet(INTERIM / f'cme_{symbol}.parquet')
        hl = pd.read_parquet(INTERIM / f'hl_{symbol}.parquet')
        vols[asset] = volatility_slots(hl)
        vols[asset].to_parquet(PROCESSED / f'volatility_slots_{symbol}.parquet')
        slots, liq_stats = liquidation_statistics(pd.read_parquet(INTERIM / f'liquidations_{symbol}.parquet'))
        slots.to_parquet(PROCESSED / f'liquidation_occupied_slots_{symbol}.parquet')
        liq_rows.append(dict(asset=asset, **liq_stats))
        included, excluded = collect_events(asset, cme, hl)
        events.append(included)
        exclusions.append(excluded)
        paths[asset] = abs_paths(cme, hl, included[included.horizon_min == 1])
    pd.DataFrame(liq_rows).to_csv(TABLES / 'table_2_forced_liquidations.csv', index=False)
    figure_3(vols)
    pd.concat(paths, names=['asset']).reset_index(level=0).to_parquet(PROCESSED / 'figure_4_sunday_open_paths.parquet', index=False)
    figure_4(paths)
    all_events = pd.concat(events, ignore_index=True)
    all_events.to_csv(PROCESSED / 'signed_sunday_open_events.csv', index=False)
    pd.concat(exclusions, ignore_index=True).to_csv(PROCESSED / 'signed_sunday_open_exclusions.csv', index=False)
    event_summary(all_events)
