"""Mask PyDDA dual-Doppler grid files by beam-crossing angle (BCA).

This dataset (grid_*.nc, KBOX + KOKX dual-Doppler synthesis) ships with
u/v/w/spd/dir masked only to a loose 30-150 degree BCA range. Near those
edges the two radar beams are nearly parallel, so the cross-beam wind
component is poorly constrained; mass-continuity integration then amplifies
that error into spurious vertical velocity (|w| up to ~86 m/s in a
3.5-6.5 km bulge, seen consistently across this case's 22 timesteps).

Sweeping the BCA threshold against all 22 files and picking the tightest
cut needed to fully eliminate |w| > 20 m/s (a bound based on this dataset's
own well-behaved <2500 m layer, where |w| never exceeded ~13 m/s) gives
55/125 degrees: max |w| drops from 86.4 to 20.0 m/s while retaining 47% of
the originally-delivered valid w points. That's the default threshold here;
override with --bca-min/--bca-max to use a different cut (e.g. 45/135
trades more coverage for less complete artifact removal).

KOKX isn't recorded in these files' own metadata (their global attrs only
describe KBOX, the grid's origin/template radar), so its position must be
supplied; it defaults to KOKX's real coordinates for this campaign and can
be overridden via --radar2-lat/--radar2-lon for a different radar pair.

Usage:
    python apply_bca_mask.py <input_dir> <output_dir>
    python apply_bca_mask.py <input_dir> <output_dir> --bca-min 45 --bca-max 135
    python apply_bca_mask.py <input_dir> <output_dir> --vars w u v
"""

import argparse
import glob
import os

import numpy as np
import pyproj
import xarray as xr

DEFAULT_BCA_MIN = 55.0
DEFAULT_BCA_MAX = 125.0
DEFAULT_MASK_VARS = ["w"]
DEFAULT_UV_BCA_MIN = 0
DEFAULT_UV_BCA_MAX = 150
DEFAULT_REFL_MIN = -10
# KOKX (Upton, NY), the second radar in this KBOX-centered dual-Doppler
# synthesis; not present in the grid files' own metadata.
DEFAULT_RADAR2_LAT = 40.86553
DEFAULT_RADAR2_LON = -72.86412
# Py-ART's default sphere radius for its azimuthal-equidistant grid
# projection; used only if a file's projection metadata omits it.
DEFAULT_EARTH_RADIUS_M = 6370997.0
DEFAULT_XMIN = -300000.
DEFAULT_XMAX = 200000.
DEFAULT_YMIN = -300000.
DEFAULT_YMAX = 200000.


def get_projection_params(ds):
    if "ProjectionCoordinateSystem" in ds and "longitude_of_projection_origin" in ds["ProjectionCoordinateSystem"].attrs:
        attrs = ds["ProjectionCoordinateSystem"].attrs
        lon_0 = attrs["longitude_of_projection_origin"]
        lat_0 = attrs["latitude_of_projection_origin"]
        radius = attrs.get("semi_major_axis", DEFAULT_EARTH_RADIUS_M)
    else:
        lon_0 = float(np.asarray(ds["origin_longitude"].values).flat[0])
        lat_0 = float(np.asarray(ds["origin_latitude"].values).flat[0])
        radius = DEFAULT_EARTH_RADIUS_M
    return lon_0, lat_0, radius


def compute_bca(ds, radar2_lat, radar2_lon):
    """2D (y, x) beam-crossing-angle field between the grid's origin radar and a second radar."""
    lon_0, lat_0, radius = get_projection_params(ds)
    proj = pyproj.Proj(proj="aeqd", lon_0=lon_0, lat_0=lat_0, R=radius)
    x2, y2 = proj(radar2_lon, radar2_lat)

    x = ds["x"].values
    y = ds["y"].values
    xx, yy = np.meshgrid(x, y, indexing="xy")

    az1 = np.arctan2(yy, xx)
    az2 = np.arctan2(yy - y2, xx - x2)
    bca = np.degrees(np.abs(az1 - az2))
    bca = np.where(bca > 180, 360 - bca, bca)
    return bca


def apply_mask(ds, bca, bca_min, bca_max, mask_vars):
    keep = (bca >= bca_min) & (bca <= bca_max)
    spatial_dims = ds["w"].dims[-2:]
    keep_da = xr.DataArray(keep, dims=spatial_dims)

    for name in mask_vars:
        if name not in ds:
            continue
        ds[name] = ds[name].where(keep_da)

    ds["beam_crossing_angle"] = (spatial_dims, bca.astype(np.float32))
    ds["beam_crossing_angle"].attrs = {
        "long_name": "Beam crossing angle between the grid's origin radar and the second radar",
        "units": "degrees",
    }
    ds.attrs["bca_mask_min"] = bca_min
    ds.attrs["bca_mask_max"] = bca_max
    ds.attrs["bca_mask_vars"] = ",".join(mask_vars)
    return ds


def process_file(path, out_path, bca_min, bca_max, mask_vars, radar2_lat, radar2_lon):
    ds = xr.open_dataset(path)
    bca = compute_bca(ds, radar2_lat, radar2_lon)

    n_before = {name: int((~np.isnan(ds[name].values)).sum()) for name in mask_vars if name in ds}
    ds = apply_mask(ds, bca, bca_min, bca_max, mask_vars)
    # Filter u, v, spd in regions > 150 bc
    ds = apply_mask(ds, bca, DEFAULT_UV_BCA_MIN, DEFAULT_UV_BCA_MAX, "u")
    ds = apply_mask(ds, bca, DEFAULT_UV_BCA_MIN, DEFAULT_UV_BCA_MAX, "v")
    ds = apply_mask(ds, bca, DEFAULT_UV_BCA_MIN, DEFAULT_UV_BCA_MAX, "spd")
    ds = apply_mask(ds, bca, DEFAULT_UV_BCA_MIN, DEFAULT_UV_BCA_MAX, "dir")
    n_after = {name: int((~np.isnan(ds[name].values)).sum()) for name in mask_vars if name in ds}
    print("Applying reflectivity mask")
    refl_mask = ds["reflectivity"] > DEFAULT_REFL_MIN
    for output_vars in ["u", "v", "w", "spd", "dir"]:
        print("Applying reflectivity mask")
        ds[output_vars] = ds[output_vars].where(refl_mask)
    print("Cropping grid.")
    ds = ds.sel(x=slice(DEFAULT_XMIN, DEFAULT_XMAX))
    ds = ds.sel(y=slice(DEFAULT_YMIN, DEFAULT_YMAX))
    encoding = {name: {"zlib": True, "complevel": 4} for name in ds.data_vars}
    ds.to_netcdf(out_path, encoding=encoding)
    ds.close()
    return n_before, n_after


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input_dir", help="Directory containing grid_*.nc files")
    parser.add_argument("output_dir", help="Directory to write masked copies into")
    parser.add_argument("--pattern", default="grid_*.nc", help="Glob pattern for input files (default: grid_*.nc)")
    parser.add_argument("--bca-min", type=float, default=DEFAULT_BCA_MIN, help=f"Minimum BCA to keep, degrees (default: {DEFAULT_BCA_MIN:g})")
    parser.add_argument("--bca-max", type=float, default=DEFAULT_BCA_MAX, help=f"Maximum BCA to keep, degrees (default: {DEFAULT_BCA_MAX:g})")
    parser.add_argument("--radar2-lat", type=float, default=DEFAULT_RADAR2_LAT, help="Second radar's latitude (default: KOKX)")
    parser.add_argument("--radar2-lon", type=float, default=DEFAULT_RADAR2_LON, help="Second radar's longitude (default: KOKX)")
    parser.add_argument("--vars", nargs="+", default=DEFAULT_MASK_VARS, help=f"Variables to mask (default: {DEFAULT_MASK_VARS})")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.input_dir, args.pattern)))
    if not files:
        raise FileNotFoundError(f"No files matching {args.pattern} in {args.input_dir}")

    print(f"BCA mask: keep [{args.bca_min:g}, {args.bca_max:g}] degrees, masking {args.vars}")
    for i, path in enumerate(files, 1):
        out_path = os.path.join(args.output_dir, os.path.basename(path))
        n_before, n_after = process_file(path, out_path, args.bca_min, args.bca_max, args.vars, args.radar2_lat, args.radar2_lon)
        summary = ", ".join(f"{name}: {n_before[name]} -> {n_after[name]}" for name in n_before)
        print(f"[{i}/{len(files)}] {os.path.basename(path)}: {summary}")


if __name__ == "__main__":
    main()
