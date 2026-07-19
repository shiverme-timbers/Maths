"""Loading and cutting the Pantheon+SH0ES catalog and covariance.

Every function here works from the raw downloaded files; nothing is
simulated.  Byte counts are asserted so a truncated download fails loudly.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DAT_PATH = DATA_DIR / "PantheonPlusSH0ES.dat"
COV_PATH = DATA_DIR / "PantheonPlusSH0ES_STATSYS.cov"

DAT_BYTES = 579_283
COV_BYTES = 33_284_960
N_ROWS = 1701


def load_catalog(path: Path = DAT_PATH) -> pd.DataFrame:
    """Read the whitespace-separated catalog, verifying size and row count."""
    size = path.stat().st_size
    if size != DAT_BYTES:
        raise IOError(f"{path} is {size} bytes, expected {DAT_BYTES}")
    df = pd.read_csv(path, sep=r"\s+")
    if len(df) != N_ROWS:
        raise IOError(f"catalog has {len(df)} rows, expected {N_ROWS}")
    return df


def load_covariance(path: Path = COV_PATH) -> np.ndarray:
    """Read the STAT+SYS covariance and symmetrize it.

    File format: first token is the dimension (1701), followed by 1701^2
    values row-major.  ASCII truncation leaves asymmetries of order 3e-8
    mag^2, which we remove by averaging with the transpose.
    """
    size = path.stat().st_size
    if size != COV_BYTES:
        raise IOError(f"{path} is {size} bytes, expected {COV_BYTES}")
    vals = np.loadtxt(path)
    n = int(vals[0])
    if n != N_ROWS:
        raise IOError(f"covariance header says {n}, expected {N_ROWS}")
    cov = vals[1:].reshape(n, n)
    asym = np.max(np.abs(cov - cov.T))
    if asym > 1e-6:
        raise IOError(f"covariance asymmetry {asym:.2e} too large to be truncation noise")
    return 0.5 * (cov + cov.T)


def hubble_flow_cut(df: pd.DataFrame) -> np.ndarray:
    """Boolean mask for the Hubble-flow sample: no calibrators, zHD > 0.023."""
    return ((df["IS_CALIBRATOR"] == 0) & (df["zHD"] > 0.023)).to_numpy()


def load_cut_sample(dat_path: Path = DAT_PATH, cov_path: Path = COV_PATH):
    """Return (dataframe, covariance submatrix) for the 1371-SN sample."""
    df = load_catalog(dat_path)
    cov = load_covariance(cov_path)
    mask = hubble_flow_cut(df)
    idx = np.flatnonzero(mask)
    if len(idx) != 1371:
        raise RuntimeError(f"cut selects {len(idx)} SNe, expected 1371")
    return df.iloc[idx].reset_index(drop=True), cov[np.ix_(idx, idx)]
