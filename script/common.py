"""Paths, symbols and New York session rules shared by the replication."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw'
INTERIM = ROOT / 'data/interim'
PROCESSED = ROOT / 'data/processed'
FIGURES = ROOT / 'output/figures'
TABLES = ROOT / 'output/tables'
ET = 'America/New_York'
START = pd.Timestamp('2025-08-01', tz='UTC')
BIT_STOP = pd.Timestamp('2026-11-06', tz='UTC')
CME_STOP = pd.Timestamp('2026-11-01', tz='UTC')
ASSETS = {'Gold': 'gc', 'Silver': 'si', 'WTI': 'cl', 'NatGas': 'ng'}
LABELS = {'Gold': 'Gold', 'Silver': 'Silver', 'WTI': 'WTI crude oil', 'NatGas': 'Natural gas'}
HL_FILES = {'Gold': 'gold', 'Silver': 'silver', 'WTI': 'wti', 'NatGas': 'natgas'}
CONTRACTS = {'Gold (GC)': {'ticker': 'gc', 'size': 100}, 'Silver (SI)': {'ticker': 'si', 'size': 5000},
             'WTI (CL)': {'ticker': 'cl', 'size': 1000}, 'Nat Gas (NG)': {'ticker': 'ng', 'size': 10000}}
DAYS = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']


def clock(index):
    et = index.tz_convert(ET)
    d, h = et.day_of_week, et.hour
    weekend = (d == 5) | ((d == 4) & (h >= 17)) | ((d == 6) & (h < 18))
    night = ~weekend & ((h >= 18) | (h < 6))
    off_hours = ~weekend & ~((d < 5) & (h >= 9) & (h < 16)) & (h != 17)
    return weekend, night, off_hours
