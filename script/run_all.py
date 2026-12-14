"""Offline entry point: rebuild all five white-paper figures and four tables."""
import matplotlib

matplotlib.use('Agg')
import pandas as pd

from common import BIT_STOP, CME_STOP, FIGURES, INTERIM, PROCESSED, START, TABLES
from market_exhibits import commodity_exhibits, figure_1
from prepare_data import prepare
from verify import verify
from volume import bit_stats, commodity_stats, draw_figure2


def main():
    for directory in (INTERIM, PROCESSED, FIGURES, TABLES):
        directory.mkdir(parents=True, exist_ok=True)
    prepare()
    bit = pd.read_parquet(INTERIM / 'bit_hourly.parquet').volume
    figure_1(bit)
    buckets, calibration = bit_stats(bit)
    _, matched = bit_stats(bit[bit.index < CME_STOP])
    calibration.update(sample_start_utc=START, sample_end_utc=BIT_STOP - pd.Timedelta(hours=1),
                       matched_bit_sample_ratio=matched['weekend_over_weekday_hourly_ratio'])
    pd.DataFrame([calibration]).to_csv(PROCESSED / 'bit_weekend_calibration.csv', index=False)
    buckets.to_csv(PROCESSED / 'bit_four_time_buckets.csv')
    projections = commodity_stats(calibration['weekend_over_weekday_hourly_ratio'], calibration['matched_bit_sample_ratio'])
    projections.to_csv(TABLES / 'figure_2_weekend_volume_projections.csv', index=False)
    draw_figure2(projections)
    commodity_exhibits()
    print(verify())
    print(f'Figures: {FIGURES}\nTables: {TABLES}')


if __name__ == '__main__':
    main()
