"""Normalize the packaged source caches into UTC-indexed analysis inputs."""
from hashlib import sha256

import numpy as np
import pandas as pd

from common import ASSETS, BIT_STOP, HL_FILES, INTERIM, RAW, START


def manifest():
    rows = []
    for path in sorted(RAW.rglob('*')):
        if path.is_file() and not path.name.startswith('.'):
            with path.open('rb') as f:
                digest = sha256()
                while chunk := f.read(1024 ** 2):
                    digest.update(chunk)
            rows.append((path.relative_to(RAW).as_posix(), path.stat().st_size, digest.hexdigest()))
    return pd.DataFrame(rows, columns=['file_under_raw', 'bytes', 'sha256'])


def time_index(frame, name=None):
    time = frame.pop(name) if name else frame.index
    if pd.api.types.is_numeric_dtype(time):
        time = pd.to_datetime(time, unit='ms', utc=True)
    frame.index = pd.DatetimeIndex(pd.to_datetime(time, utc=True), name='utc_ts')
    frame = frame.sort_index()
    if frame.index.hasnans or not frame.index.is_unique:
        raise ValueError('Invalid or duplicate timestamps in price or volume cache')
    return frame


def numeric_bars(frame, allow_empty_price=False):
    frame = frame.astype(float)
    prices = frame[['open', 'close']]
    valid_prices = (np.isfinite(prices) & prices.gt(0)).all(axis=1)
    if allow_empty_price:
        # The Hyperliquid minute cache can contain explicit no-fill rows with no usable price.
        valid_prices |= frame.volume.eq(0) & prices.isna().all(axis=1)
    if not valid_prices.all() or not np.isfinite(frame.volume).all() or frame.volume.lt(0).any():
        raise ValueError('Invalid OHLCV cache')
    return frame


def load_hl(paths):
    parts = []
    for path in paths:
        part = pd.read_parquet(path, columns=['utc_ts', 'open', 'close', 'volume'])
        parts.append(time_index(part, 'utc_ts'))
    return numeric_bars(pd.concat(parts, verify_integrity=True).sort_index(), allow_empty_price=True)


def prepare():
    INTERIM.mkdir(parents=True, exist_ok=True)
    manifest().to_csv(INTERIM / 'input_manifest.csv', index=False)
    frame = pd.read_csv(RAW / 'cde/bit_front_month_hourly_with_volume.csv',
                        usecols=['START_TIME', 'INSTRUMENT_TYPE', 'CONTRACT_SIZE', 'FUTURES_VOLUME_CONTRACTS'])
    frame = time_index(frame, 'START_TIME')
    expected = pd.date_range(START, BIT_STOP, inclusive='left', freq='h')
    if not frame.index.equals(expected) or not frame.INSTRUMENT_TYPE.eq('DATED_FUTURE').all() or not frame.CONTRACT_SIZE.eq(.01).all():
        raise ValueError('Expected a complete hourly time grid for the dated 0.01 BTC BIT chain')
    volume = pd.to_numeric(frame.FUTURES_VOLUME_CONTRACTS, errors='raise')
    if not np.isfinite(volume.dropna()).all() or volume.lt(0).any():
        raise ValueError('Invalid BIT volume')
    volume.to_frame('volume').to_parquet(INTERIM / 'bit_hourly.parquet')
    for asset, ticker in ASSETS.items():
        src = RAW / f'cme/{ticker}_1m_volume.parquet'
        cme = time_index(pd.read_parquet(src, columns=['instrument_id', 'open', 'close', 'volume']))
        for name in ('open', 'close', 'volume'):
            cme[name] = pd.to_numeric(cme[name], errors='raise')
        numeric_bars(cme[['open', 'close', 'volume']])
        cme.to_parquet(INTERIM / f'cme_{ticker}.parquet')
        hl_name = HL_FILES[asset]
        paths = sorted((RAW / 'hyperliquid/wti_daily').glob('*.parquet')) if asset == 'WTI' else [RAW / f'hyperliquid/{hl_name}_1m_raw.parquet']
        load_hl(paths).to_parquet(INTERIM / f'hl_{ticker}.parquet')
        src = RAW / f'hyperliquid/liquidations/{hl_name}_liqs.parquet'
        liqs = pd.read_parquet(src, columns=['time_ms', 'usd'])
        # Many separate liquidations can have the same millisecond timestamp.
        liqs['utc_ts'] = pd.to_datetime(liqs.pop('time_ms'), unit='ms', utc=True)
        liqs['usd'] = liqs.usd.abs()
        if liqs.utc_ts.isna().any() or not np.isfinite(liqs.usd).all():
            raise ValueError(f'Invalid liquidation payload: {src.name}')
        liqs.sort_values('utc_ts').to_parquet(INTERIM / f'liquidations_{ticker}.parquet', index=False)


if __name__ == '__main__':
    prepare()
