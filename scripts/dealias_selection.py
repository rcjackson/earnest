"""Choose which dealiasing algorithm to use for each radar scan from a QC CSV.

The CSV is the ``dealias_summary.csv`` written by the dealiasing QC tool. It needs
three columns:

    radar      e.g. KVNX
    timestamp  e.g. 20220809T000150Z   (scan start, UTC)
    best       the recommended algorithm (see LABEL_TO_METHOD)

A radar file is matched by the ``<RADAR><YYYYMMDD>_<HHMMSS>`` part of its name,
e.g. ``KBOX20240213_180355_V06.nc`` -> ("KBOX", "20240213T180355Z").
"""
import os
import re
import warnings

import pandas as pd

# method key -> field name that dealias_data.py writes into the radar object
METHOD_FIELDS = {
    "region": "corrected_velocity_region_based",
    "unravel": "corrected_velocity_unravel",
}

# CSV `best` label -> method key.  None means "no usable dealiasing: skip the scan".
LABEL_TO_METHOD = {
    "region": "region",
    "r": "region",
    "unravel": "unravel",
    "u": "unravel",
    "either": "unravel",      # both fine -> default to UNRAVEL
    "uncertain": None,        # unresolved disagreement between algorithms -> skip
    "none": None,             # both algorithms flagged bad
    "neither": None,
    "no_data": None,
}

_NAME = re.compile(r"([A-Z]{4})(\d{8})_(\d{6})")


def scan_key(filename):
    """('KBOX', '20240213T180355Z') from a radar/grid file name, or None."""
    m = _NAME.search(os.path.basename(filename))
    if m is None:
        return None
    radar, date, tm = m.groups()
    return radar, f"{date}T{tm}Z"


class DealiasTable:
    """Lookup of recommended dealiasing method per (radar, scan time).

    missing : what to do for a scan that is not in the CSV (or has an unrecognised
              label): 'unravel' (default) or 'skip'.
    """

    def __init__(self, csv_path, missing="unravel"):
        if missing not in ("unravel", "skip"):
            raise ValueError("missing must be 'unravel' or 'skip'")
        self.missing = missing
        df = pd.read_csv(csv_path, dtype=str)
        need = {"radar", "timestamp", "best"}
        if not need.issubset(df.columns):
            raise ValueError(
                f"{csv_path} needs columns {sorted(need)}; found {list(df.columns)}")
        df["best"] = df["best"].str.strip().str.lower()
        df = df.drop_duplicates(["radar", "timestamp"], keep="last")
        unknown = sorted(set(df["best"].dropna()) - set(LABEL_TO_METHOD))
        if unknown:
            warnings.warn(
                f"{csv_path}: unrecognised labels {unknown}; treated as missing "
                f"(missing={missing!r})")
        self._table = {(r, t): b for r, t, b in
                       zip(df["radar"], df["timestamp"], df["best"])}
        self.radars = sorted(set(df["radar"]))
        self._warned = set()

    def choose(self, filename):
        """Return (method, label) for a radar file.

        method : 'region', 'unravel', or None (= skip this scan)
        label  : the raw CSV label, or 'missing'/'unrecognised' if there was none
        """
        key = scan_key(filename)
        label = self._table.get(key) if key else None
        if label is None or label not in LABEL_TO_METHOD:
            label = "missing" if label is None else "unrecognised"
            radar = key[0] if key else os.path.basename(filename)
            if radar not in self._warned:   # one warning per radar, not per scan
                self._warned.add(radar)
                note = "" if radar in self.radars else " (radar not in CSV at all)"
                print(f"WARNING: no usable dealias label for {radar} scans{note}; "
                      f"using missing={self.missing!r}")
            return (None if self.missing == "skip" else "unravel"), label
        return LABEL_TO_METHOD[label], label
