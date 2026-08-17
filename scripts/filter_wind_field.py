#!/usr/bin/env python
"""Batch Gaussian low-pass filter the wind fields in grid_*.nc files.

Applies a 2-D (horizontal) Gaussian low-pass filter to the u/v/w wind
components of every ``grid_*.nc`` file in a directory and writes the smoothed
copies to a ``filtered/`` subdirectory of that directory. Every matched file is
written out so the ``filtered/`` directory is a complete, drop-in replacement
that ``animate_reflectivity_quivers.py`` can be pointed at directly; files with
no wind variables (e.g. the reflectivity-only ``_1`` grids) are copied through
unchanged.

The filter is applied slice-by-slice over the trailing (y, x) axes, so it works
for arrays shaped (time, z, y, x), (z, y, x), or (y, x). NaNs are handled with
normalized convolution (see :func:`lowpass_field`), so missing points neither
contribute to nor bleed into their neighbours.

Example::

    python filter_wind_field.py --grid_dir /path/to/grids --sigma 1.5

    # then animate the smoothed winds
    python animate_reflectivity_quivers.py \
        --grid_dir /path/to/grids/filtered --output smoothed.gif
"""

import argparse
import glob
import os

import numpy as np
import xarray as xr

# Reuse the NaN-aware Gaussian low-pass filter so the batch and plotting paths
# stay identical.
from animate_reflectivity_quivers import lowpass_field


def lowpass_nd(arr, sigma):
    """Low-pass filter each horizontal (y, x) slice of an N-D array.

    Iterates over every leading index (e.g. time and z) and filters the
    trailing two axes with :func:`lowpass_field`. Returns ``arr`` unchanged when
    ``sigma`` is 0/None or the array has fewer than two dimensions.
    """
    if not sigma or sigma <= 0 or np.ndim(arr) < 2:
        return arr
    out = np.array(arr, dtype=float, copy=True)
    for idx in np.ndindex(*out.shape[:-2]):
        out[idx] = lowpass_field(out[idx], sigma)
    return out


def filter_file(src, dst, wind_vars, sigma):
    """Filter the wind variables of one file and write the result to ``dst``.

    All variables and coordinates are preserved; only the members of
    ``wind_vars`` that are present are replaced with their smoothed values (dims,
    attrs, and on-disk encoding are kept via in-place assignment). Returns the
    list of variable names that were actually filtered.
    """
    ds = xr.open_dataset(src).load()
    try:
        filtered = []
        for name in wind_vars:
            if name not in ds.variables:
                continue
            da = ds[name]
            da.values[...] = lowpass_nd(da.values, sigma)
            filtered.append(name)
        # Record provenance so smoothed files are self-describing.
        ds.attrs['lowpass_filter'] = 'gaussian'
        ds.attrs['lowpass_sigma_cells'] = float(sigma)
        ds.attrs['lowpass_vars'] = ' '.join(filtered)
        ds.to_netcdf(dst)
        return filtered
    finally:
        ds.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Batch Gaussian low-pass filter the u/v/w wind fields in '
                    'grid_*.nc files, writing smoothed copies to a filtered/ '
                    'subdirectory.')
    parser.add_argument('--grid_dir', type=str, required=True,
                        help='Directory containing grid_*.nc files')
    parser.add_argument('--sigma', type=float, required=True,
                        help='Gaussian standard deviation in grid cells '
                             '(e.g. 1.5); larger = smoother')
    parser.add_argument('--out_dir', type=str, default=None,
                        help='Output directory (default: <grid_dir>/filtered)')
    parser.add_argument('--pattern', type=str, default='grid_*.nc',
                        help='Glob pattern for input files (default: grid_*.nc)')
    parser.add_argument('--u_var', type=str, default='u',
                        help='U-wind variable name (default: u)')
    parser.add_argument('--v_var', type=str, default='v',
                        help='V-wind variable name (default: v)')
    parser.add_argument('--w_var', type=str, default='w',
                        help='W-wind (vertical) variable name (default: w)')
    parser.add_argument('--overwrite', action='store_true',
                        help='Re-filter files whose output already exists '
                             '(default: skip them)')

    args = parser.parse_args()

    if args.sigma <= 0:
        raise SystemExit(f"--sigma must be > 0 (got {args.sigma})")

    out_dir = args.out_dir or os.path.join(args.grid_dir, 'filtered')
    os.makedirs(out_dir, exist_ok=True)
    wind_vars = [args.u_var, args.v_var, args.w_var]

    files = sorted(glob.glob(os.path.join(args.grid_dir, args.pattern)))
    # Never treat previously-written outputs as inputs.
    out_dir_abs = os.path.abspath(out_dir)
    files = [f for f in files
             if os.path.dirname(os.path.abspath(f)) != out_dir_abs]
    if not files:
        raise SystemExit(
            f"No files matching '{args.pattern}' in {args.grid_dir}")

    print(f"Filtering {len(files)} file(s) with sigma={args.sigma} cells")
    print(f"Output: {out_dir}")

    n_written = n_skipped = 0
    for i, src in enumerate(files, 1):
        base = os.path.basename(src)
        dst = os.path.join(out_dir, base)
        if os.path.exists(dst) and not args.overwrite:
            print(f"  [{i}/{len(files)}] SKIP {base} (exists)")
            n_skipped += 1
            continue
        filtered = filter_file(src, dst, wind_vars, args.sigma)
        tag = f"filtered {', '.join(filtered)}" if filtered else "copied (no wind vars)"
        print(f"  [{i}/{len(files)}] {base} — {tag}")
        n_written += 1

    print(f"Done: {n_written} written, {n_skipped} skipped -> {out_dir}")
