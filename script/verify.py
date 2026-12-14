"""Check published targets, provenance of Figure 2 and documented discrepancies."""
import numpy as np
import pandas as pd

from common import FIGURES, PROCESSED, RAW, TABLES


def take(folder, name):
    return pd.read_csv(folder / f'{name}.csv')


def verify():
    expected_figures = ['bit_volume_heatmap', 'commodity_weekend_notional', 'commodity_volatility_heatmaps',
                        'sunday_open_absolute_moves', 'signed_sunday_open']
    for i, f in enumerate(expected_figures, start=1):
        assert (FIGURES / f'figure_{i}_{f}.png').stat().st_size > 0, f

    calibration = take(PROCESSED, 'bit_weekend_calibration').iloc[0]
    buckets = take(PROCESSED, 'bit_four_time_buckets')
    assert buckets.hours.tolist() == [2310, 2573, 2970, 3235]
    np.testing.assert_allclose(calibration.weekend_over_weekday_hourly_ratio, 0.098848587, atol=1e-8)
    assert calibration.weekday_break_hours == 264
    projections = take(TABLES, 'figure_2_weekend_volume_projections')
    assert projections.trading_days.eq(322).all()
    np.testing.assert_allclose(projections.estimated_weekend_usd_per_day,
                               [7.220501e9, 2.020654e9, 1.527864e9, 3.586371e8], rtol=5e-7)
    points = take(PROCESSED, 'figure_2_points')
    refs = take(RAW / 'reference', 'weekday_benchmarks')
    observed = points.loc[points.series.eq('Historical weekday'), refs.columns]
    pd.testing.assert_frame_equal(observed.sort_values('contract').reset_index(drop=True),
                                  refs.sort_values('contract').reset_index(drop=True), check_dtype=False)
    np.testing.assert_allclose(points.loc[points.series.eq('Estimated weekend'), 'usd_per_day'],
                               np.sort(projections.estimated_weekend_usd_per_day))

    vol = take(TABLES, 'table_1_weekend_volatility')
    liq = take(TABLES, 'table_2_forced_liquidations')
    absolute = take(TABLES, 'table_3_reopening_moves')
    signed = take(TABLES, 'table_4_weekend_direction_and_reopening')
    np.testing.assert_array_equal(np.round(vol.weekend_over_weekday * 100), [22, 19, 55, 60])
    np.testing.assert_array_equal(np.round(liq.weekend_over_weekday * 100), [46, 40, 64, 72])
    # Conditional on an occupied interval: these are medians of liquidation notional, not daily totals.
    np.testing.assert_array_equal(absolute.paired_events, [40, 40, 34, 39])
    # Match to one bp; the linked prose rounds WTI 174.5 to 175 and HL NatGas 78.85 is written as 78.
    np.testing.assert_allclose(absolute.cme_median_bps, [31, 60, 175, 121], atol=1, rtol=0)
    np.testing.assert_allclose(absolute.hl_median_bps.iloc[:3], [19, 37, 53], atol=1, rtol=0)
    np.testing.assert_allclose(absolute.hl_median_bps.iloc[3], 78.845, atol=.01, rtol=0)
    paths = pd.read_parquet(PROCESSED / 'figure_4_sunday_open_paths.parquet')
    np.testing.assert_array_equal(signed.paired_weekends, [37, 36, 28, 33])
    # The paper's reopening cells mix two definitions: a Friday-close-to-Sunday-open gap and
    # a 17:59->18:00 HL move. The open-to-close comparison is the like-for-like alternative.
    pre = paths[paths.venue.eq('CME (minute close-to-close)') & paths.minutes_from_open.lt(0)]
    assert pre.abs_return_bps.isna().all() and absolute.cme_open_to_close_median_bps.notna().all()
    assert (absolute.hl_over_cme_open_to_close > absolute.hl_over_cme).all()
    np.testing.assert_array_equal(np.round(signed.same_direction_share * 100), [76, 86, 100, 73])
    np.testing.assert_allclose(signed.weekend_move_beta, [.94, 1.26, .97, .65], atol=.005, rtol=0)
    np.testing.assert_allclose(signed.reopening_beta, [.116, .082, .238, .332], atol=.001, rtol=0)
    np.testing.assert_array_equal(signed.reopening_beta_pvalue < .05, [False, False, True, False])
    return ('Verified 5 figures, the Figure 2 projections, 4 tables and the signed-opening estimates. '
            'Known paper discrepancies, including the Figure 4 threshold definitions, are documented in '
            'README.md and output/replication_checks.md.')


if __name__ == '__main__':
    print(verify())
