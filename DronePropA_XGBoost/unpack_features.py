"""Unpack the team's precomputed 112-feature CSV for reproducibility."""
import gzip
from pathlib import Path
from shutil import copyfileobj
src=Path(__file__).parent/'features.csv.gz'
dst=Path(__file__).parent/'features.csv'
with gzip.open(src, 'rb') as fin, dst.open('wb') as fout:
    copyfileobj(fin, fout)
print(f'Unpacked: {dst} ({dst.stat().st_size:,} bytes)')
