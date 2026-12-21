import pydda
import pyart
import xarray as xr
import numpy as np
import cmweather
import jax
import pandas as pd
import sys
import argparse
import os
import glob
import matplotlib
import pickle
import itertools
from datetime import datetime, timedelta

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from scipy.ndimage import gaussian_filter
from herbie import Herbie
from dealias_selection import DealiasTable, METHOD_FIELDS

grid_out_path = '/projects/oracle/rjackson/wfip3/multidoppler_grids/grids'
quicklook_out_path = '/projects/oracle/rjackson/wfip3/multidoppler_grids/quicklooks'
radar_dir_template_default = '/projects/oracle/rjackson/wfip3/nexrad/nexrad_dealiased/filter0x0/{radar}'
sounding_dir_default = '/projects/oracle/rjackson/wfip3/soundings'

# Grid presets (--grid_config). Ranges are in metres; the x/y ranges are relative to the
# grid origin. origin=None puts the origin at the first radar in --radars.
GRID_CONFIGS = {
    # WFIP3 grid: 500 km wide (-300 to +200 km), 0-10 km, 1 km horizontal / 500 m vertical,
    # relative to the first radar (KBOX by default)
    'wfip3': dict(
        z_range=(0., 10000.), y_range=(-300000., 200000.), x_range=(-300000., 200000.),
        res_h=1000., res_v=500., origin=None,
        plot_levels=(1, 2, 5), plot_labels=('0.5 km', '1 km', '3 km')),
    # ARM SGP Central Facility (C1): 300 km wide, 1 km horizontal / 250 m vertical
    # origin = (latitude, longitude, altitude m MSL), C1 = 36 36'18"N 97 29'6"W, ~320 m
    'sgp_c1': dict(
        z_range=(0., 15000.), y_range=(-150000., 150000.), x_range=(-150000., 150000.),
        res_h=1000., res_v=250., origin=(36.605, -97.485, 320.),
        plot_levels=(2, 4, 12), plot_labels=('0.5 km', '1 km', '3 km')),
}


def calculate_grid_points(grid_limits, resolution):
    nx = int((grid_limits[1] - grid_limits[0]) / resolution) + 1
    return nx


def calculate_average_kernel(size):
    return 1 / (size ** 3) * np.ones((1, size, size, size))


def find_nearest_radar_file(radar_dir, radar_name, target_time, tolerance_minutes=15):
    """Return the radar file whose timestamp is closest to target_time."""
    date_str = target_time.strftime('%Y%m%d')
    pattern = os.path.join(radar_dir, f'{radar_name}{date_str}_*_V06.nc')
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(
            f"No {radar_name} files found for {date_str} in {radar_dir}")

    best_file = None
    best_delta = timedelta(minutes=tolerance_minutes + 1)
    prefix_len = len(radar_name)
    for f in files:
        fname = os.path.basename(f)
        # filename format: KBOX20240213_180355_V06.nc
        time_part = fname[prefix_len:prefix_len + 15]  # YYYYMMDD_HHMMSS
        try:
            file_time = datetime.strptime(time_part, '%Y%m%d_%H%M%S')
        except ValueError:
            continue
        delta = abs(file_time - target_time)
        if delta < best_delta:
            best_delta = delta
            best_file = f

    if best_delta > timedelta(minutes=tolerance_minutes):
        raise FileNotFoundError(
            f"No {radar_name} file within {tolerance_minutes} min of {target_time}; "
            f"closest was {best_delta} away.")
    return best_file


def find_sounding_file(sounding_dir, target_time, prefix='okx_sounding'):
    """Return the sounding CSV closest in time for the target date."""
    date_str = target_time.strftime('%Y%m%d')
    pattern = os.path.join(sounding_dir, f'{prefix}_{date_str}*.csv')
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(
            f"No sounding file found for {date_str} in {sounding_dir}")
    # Prefer the sounding whose time is closest to target_time
    best_file = None
    best_delta = timedelta.max
    for f in files:
        fname = os.path.basename(f)
        # expected format: okx_sounding_YYYYMMDD.HHMMSS.csv
        try:
            ts_part = fname.split('_')[-1].replace('.csv', '')  # YYYYMMDD.HHMMSS
            file_time = datetime.strptime(ts_part, '%Y%m%d.%H%M%S')
        except ValueError:
            continue
        delta = abs(file_time - target_time)
        if delta < best_delta:
            best_delta = delta
            best_file = f
    return best_file if best_file else files[0]


def rotate_hrrr_winds_to_earth_relative(grid, u_name="U_hrrr", v_name="V_hrrr",
                                        center_lon=-97.5, true_lat=38.5):
    """HRRR (and other WRF-ARW) u/v output is grid-relative — relative to
    the Lambert Conformal Conic grid's x/y axes, not true north/east.
    Rotate to earth-relative components using the standard WRF/NCL uvmet
    transform, based on HRRR's native grid definition (Lov=-97.5 deg,
    Latin1=Latin2=38.5 deg -> cone constant = sin(38.5 deg))."""
    cone = np.sin(np.deg2rad(true_lat))
    dlon = grid["point_longitude"] - center_lon
    dlon = xr.where(dlon > 180, dlon - 360, dlon)
    dlon = xr.where(dlon < -180, dlon + 360, dlon)
    alpha = np.deg2rad(dlon) * cone

    u_grid = grid[u_name]
    v_grid = grid[v_name]
    u_attrs, v_attrs = u_grid.attrs, v_grid.attrs
    grid[u_name] = v_grid * np.sin(alpha) + u_grid * np.cos(alpha)
    grid[v_name] = v_grid * np.cos(alpha) - u_grid * np.sin(alpha)
    grid[u_name].attrs.update(u_attrs)
    grid[v_name].attrs.update(v_attrs)
    return grid


def make_grid(radar, origin_latitude, origin_longitude, origin_altitude,
              grid_z_range, grid_y_range, grid_x_range, grid_spec):
    gatefilter = pyart.filters.GateFilter(radar)
    gatefilter.exclude_invalid('velocity')
    g = pyart.map.grid_from_radars(
        [radar], grid_spec,
        (grid_z_range, grid_y_range, grid_x_range),
        gatefilters=[gatefilter],
        grid_origin=(origin_latitude, origin_longitude),
        grid_origin_alt=origin_altitude,
        roi_func='dist',
        min_radius=500.,
        z_factor=0.02,
        xy_factor=0.008,
        weighting_function='Cressman')
    for field in ('velocity', 'corrected_velocity_unravel', 'corrected_velocity_region_based'):
        g.fields[field]['data'] = np.ma.masked_where(
            ~np.isfinite(g.fields[field]['data']),
            g.fields[field]['data'])
    return g


class SkipTimeStep(Exception):
    """Raised when a time step can't be processed (too few radars, no usable dealiasing)."""


def choose_dealiasing(args, radar_file):
    """Dealiasing method ('region'/'unravel') the dealias CSV picks for this scan, or None
    when no CSV is in use. Raises SkipTimeStep if the CSV says it has no usable dealiasing."""
    if args.dealias_table is None:
        return None
    method, label = args.dealias_table.choose(radar_file)
    name = os.path.basename(radar_file)
    if method is None:
        raise SkipTimeStep(f"{name}: dealias label {label!r}, no usable dealiasing")
    print(f"  {name}: dealias label {label!r} -> {method}")
    return method


def build_weights(grids, radars, weight_field, get_bca, args, bca=30):
    """Observation weights for each radar grid.

    Each radar is weighted by where it has data, boosted where at least two radars see
    the same point with a beam-crossing angle between `bca` and 180-`bca` degrees.
    Points close to every baseline (angle > 180-bca) are zeroed. The crossing geometry
    comes from the NEXRADs only (radar ids starting with 'T' are TDWRs) when there are at
    least two of them, otherwise from all radars. Radars in args.phaze_radars have their
    130-150 km "purple haze" ring down-weighted."""
    valid = [np.isfinite(g[weight_field].values).squeeze() for g in grids]
    weights = [v.astype(float) for v in valid]
    nz = grids[0].sizes["z"]
    geom = [i for i, r in enumerate(radars) if not r.startswith('T')]
    if len(geom) < 2:
        geom = list(range(len(radars)))
    both_covered = np.zeros(valid[0].shape, dtype=bool)
    near_baseline = None
    for i, j in itertools.combinations(geom, 2):
        bca0 = np.tile(get_bca(grids[i], grids[j]), (nz, 1, 1))
        in_lobes = np.logical_and(bca0 >= np.deg2rad(bca), bca0 <= np.deg2rad(180 - bca))
        both_covered |= np.logical_and(in_lobes, np.logical_and(valid[i], valid[j]))
        close = bca0 > np.deg2rad(180 - bca)
        near_baseline = close if near_baseline is None else np.logical_and(near_baseline, close)

    for k, w in enumerate(weights):
        w += both_covered.astype(float)
        weights[k] = w / w.max()
        weights[k][~np.isfinite(weights[k])] = 0
        # No radar data from baseline
        if near_baseline is not None:
            weights[k][near_baseline] = 0

    # Lower importance of winds in the purple haze ring (130-150 km)
    for k, r in enumerate(radars):
        if r in args.phaze_radars:
            dist = np.sqrt(grids[k].point_x ** 2 + grids[k].point_y ** 2).values.squeeze()
            ring = np.logical_and(dist > args.phaze_min, dist < args.phaze_max)
            weights[k][ring] /= args.phaze_factor
    return weights


def process_time_step(target_time, args, config, grid_spec):
    print(f"\n{'=' * 60}")
    print(f"Processing: {target_time.strftime('%Y-%m-%d %H:%M UTC')}")
    print(f"{'=' * 60}")

    # --- Radar files and dealiasing choice, for each requested radar ---
    available = {}      # radar -> (file, dealias method), in --radars order
    unavailable = []
    for r in args.radars:
        try:
            f = find_nearest_radar_file(args.radar_dirs[r], r, target_time, args.radar_tolerance)
            available[r] = (f, choose_dealiasing(args, f))
            print(f"{r}: {f}")
        except (FileNotFoundError, SkipTimeStep) as e:
            unavailable.append(f"{r}: {e}")
    if len(available) < args.min_radars:
        raise SkipTimeStep(
            f"only {len(available)}/{len(args.radars)} radars usable (need {args.min_radars}): "
            + "; ".join(unavailable))
    if unavailable:
        print(f"Continuing without: {'; '.join(unavailable)}")
    radars = list(available)

    # --- Grid origin ---
    origin = config['origin']
    if origin is None and args.radars[0] not in available:
        raise SkipTimeStep(f"grid is centred on {args.radars[0]}, which is not available")

    # --- Load, grid and convert each radar ---
    grids = []
    for r in radars:
        print(f"Loading and gridding {r}")
        ds = pyart.io.read(available[r][0])
        if origin is None:   # centre on the first requested radar
            origin = (ds.latitude["data"][0], ds.longitude["data"][0], ds.altitude["data"][0])
        print(f"  {r} VCP: {ds.metadata.get('vcp_pattern')}")
        g = make_grid(ds, origin[0], origin[1], origin[2],
                      config['z_range'], config['y_range'], config['x_range'], grid_spec)
        grids.append(g)
    print("Initializing retrieval")
    grids = [pydda.io.read_from_pyart_grid(g) for g in grids]

    # --- Which dealiasing algorithm for each radar ---
    # pydda takes one vel_name for all grids, so with a dealias CSV each grid gets a
    # 'corrected_velocity' field copied from its own chosen method.
    # Without a CSV the original behaviour is kept (weights from UNRAVEL, retrieval
    # on region-based).
    dealias_methods = {}
    if args.dealias_table is not None:
        for r, g in zip(radars, grids):
            dealias_methods[r] = available[r][1]
            g["corrected_velocity"] = g[METHOD_FIELDS[dealias_methods[r]]]
        weight_field = vel_name = "corrected_velocity"
    else:
        weight_field = "corrected_velocity_unravel"
        vel_name = "corrected_velocity_region_based"

    # --- Observation weights ---
    weights = build_weights(grids, radars, weight_field, pydda.retrieval.get_bca, args)

    # --- Sounding and IEM observations ---
    u_wind = v_wind = z = None
    if not args.no_sounding:
        print("Loading sounding")
        sounding_file = find_sounding_file(args.sounding_dir, target_time, args.sounding_prefix)
        print(f"  Sounding: {sounding_file}")
        sounding = pd.read_csv(sounding_file)
        u_wind = sounding["SPED"] * -np.sin(np.deg2rad(sounding["DRCT"]))
        v_wind = sounding["SPED"] * -np.cos(np.deg2rad(sounding["DRCT"]))
        z = sounding["HGHT"]
        valid = np.isfinite(u_wind.values)
        u_wind = u_wind[valid].values
        v_wind = v_wind[valid].values
        z = z[valid].values

        time_str_cache = target_time.strftime('%Y%m%d_%H%M')
        iem_cache_file = f'iem_obs_{time_str_cache}.pkl'
        if not os.path.exists(iem_cache_file):
            iem_obs = pydda.constraints.get_iem_obs(grids[0])
            with open(iem_cache_file, 'wb') as p:
                pickle.dump(iem_obs, p)
        else:
            with open(iem_cache_file, 'rb') as p:
                iem_obs = pickle.load(p)
    else:
        print("Skipping sounding and IEM obs (--no_sounding)")

    # --- HRRR background ---
    # Round retrieval time down to the nearest hour for a valid HRRR output time,
    # then step back by fxx hours to get the run hour.
    hrrr_valid_time = target_time.replace(minute=0, second=0, microsecond=0)
    hrrr_run_time = hrrr_valid_time - timedelta(hours=args.fxx)
    print(f"HRRR run: {hrrr_run_time.strftime('%Y-%m-%d %H:%M')} UTC  fxx={args.fxx} "
          f"(valid ~{hrrr_valid_time.strftime('%H:%M')} UTC)")
    H = Herbie(hrrr_run_time.strftime('%Y-%m-%d %H:%M'), model="hrrr", product="prs", fxx=args.fxx)
    H.download()
      
    grids[0] = pydda.constraints.add_hrrr_constraint_to_grid(grids[0], H.grib)
    grids[0] = rotate_hrrr_winds_to_earth_relative(grids[0])
    u_mean = grids[0]["U_hrrr"].mean(dim=("y", "x"))   # -> (time, z)
    v_mean = grids[0]["V_hrrr"].mean(dim=("y", "x"))

    grids[0]["u"] = u_mean.broadcast_like(grids[0]["U_hrrr"]).copy()
    grids[0]["v"] = v_mean.broadcast_like(grids[0]["V_hrrr"]).copy()
    grids[0]["w"] = 0 * v_mean.broadcast_like(grids[0]["V_hrrr"]).copy()
    bg_weights = np.where(np.any([w > 0 for w in weights], axis=0), 0, 1)

    print(f"Running retrieval: Co={args.Co} Cm={args.Cm} Cb={args.Cb} "
          f"Cx={args.Cx} Cy={args.Cy} Cz={args.Cz} "
          f"tol={args.tolerance} max_iter={args.max_iterations}")

    iterations = 0
    time_str = grids[0]["time"].dt.strftime('%Y%m%d_%H%M%S').values[0]    
    if os.path.exists(os.path.join(args.output_dir, f"grid_{time_str}_0.nc")):
        return
    while iterations < args.max_iterations:
        grids, parameters = pydda.retrieval.get_dd_wind_field(
            grids,
            vel_name=vel_name,
            Co=args.Co, Cm=args.Cm, engine="jax", mask_outside_opt=False,
            u_back=u_wind, v_back=v_wind, z_back=z, frz=args.melting,
            model_fields=["hrrr"], 
            Cmod=args.Cb, tolerance=args.tolerance, max_iterations=args.filter_iterations,
            Cx=args.Cx, Cy=args.Cy, Cz=args.Cz, filter_type="leise",
            weights_obs=weights, weights_bg=bg_weights)
        iterations += args.filter_iterations
        grids, parameters = pydda.retrieval.get_dd_wind_field(
            grids,
            vel_name=vel_name,
            Co=args.Co, Cm=args.Cm, engine="jax", mask_outside_opt=False,
            u_back=u_wind, v_back=v_wind, z_back=z, frz=args.melting,
            model_fields=["hrrr"],
            Cmod=args.Cb, tolerance=args.tolerance, 
            max_iterations=(args.max_iterations-args.filter_iterations),
            Cx=args.Cx, Cy=args.Cy, Cz=args.Cz, low_pass_filter=False,
            weights_obs=weights, weights_bg=bg_weights, upper_bc=2)

    grids[0]["spd"] = np.sqrt(grids[0]["u"] ** 2 + grids[0]["v"] ** 2)
    grids[0]["spd"].attrs["long_name"] = "Wind speed"
    grids[0]["spd"].attrs["units"] = 'm s-1'

    retrieval_attrs = {
        "Co": args.Co, "Cm": args.Cm, "Cb": args.Cb,
        "Cx": args.Cx, "Cy": args.Cy, "Cz": args.Cz,
        "Cp": args.Cp, "tolerance": args.tolerance,
        "max_iterations": args.max_iterations,
        "filter_iterations": args.filter_iterations,
        "kernel_size": args.kernel_size,
        "hrrr_fxx": args.fxx,
        "no_sounding": int(args.no_sounding),
        "radars": ",".join(radars),
        "grid_config": args.grid_config,
    }
    for radar_name, method in dealias_methods.items():
        retrieval_attrs[f"dealias_method_{radar_name}"] = method

    # --- Save grids ---
    for i, g in enumerate(grids):
        del g["time"].attrs["units"]
        g.drop(["AZ", "EL", "clutter_filter_power_removed", "point_x", "point_y", "point_z", "point_longitude", "point_latitude"])
        g.attrs.update(retrieval_attrs)
        out_file = os.path.join(args.output_dir, f"grid_{time_str}_{i}.nc")
        g.to_netcdf(out_file)
        print(f"Saved grid: {out_file}")

    # --- Quicklook: reflectivity background ---
    plot_levels = list(config['plot_levels'])
    level_labels = list(config['plot_labels'])

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, level, label in zip(axes, plot_levels, level_labels):
        pydda.vis.plot_horiz_xsection_quiver(
            grids, background_field='reflectivity', level=level,
            quiver_spacing_x_km=30.0, quiver_spacing_y_km=30.0, ax=ax)
        ax.set_title(f'{label} (~{grids[0]["z"].values[level]:.0f} m MSL)')
        c = ax.contour(grids[0]["x"] * 1e-3, grids[0]["y"] * 1e-3,
                       grids[0]["spd"].isel(z=level, time=0).values,
                       levels=np.arange(0, 40, 5), cmap='Reds', linewidth=2)
        plt.clabel(c)
    fig.suptitle(f'Retrieved winds — {time_str} UTC', fontsize=13)
    plt.tight_layout()
    ql_file = os.path.join(args.quicklook_dir, f"quicklook_{time_str}.png")
    fig.savefig(ql_file, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved quicklook: {ql_file}")

    # --- Quicklook: wind speed background ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, level, label in zip(axes, plot_levels, level_labels):
        pydda.vis.plot_horiz_xsection_quiver(
            grids, background_field='spd', cmap='Spectral_r', vmin=0, vmax=30,
            level=level, quiver_spacing_x_km=30.0, quiver_spacing_y_km=30.0, ax=ax)
        ax.set_title(f'{label} (~{grids[0]["z"].values[level]:.0f} m MSL)')
        c = ax.contour(grids[0]["x"] * 1e-3, grids[0]["y"] * 1e-3,
                       grids[0]["spd"].isel(z=level, time=0).values,
                       levels=np.arange(0, 40, 5), cmap='Reds', linewidth=2)
        plt.clabel(c)
    fig.suptitle(f'Retrieved winds — {time_str} UTC', fontsize=13)
    plt.tight_layout()
    ql_file = os.path.join(args.quicklook_dir, f"quicklook_{time_str}_spd.png")
    fig.savefig(ql_file, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved quicklook: {ql_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='PyDDA dual-Doppler wind retrieval with sounding/HRRR background — serial time-period mode')

    # Time period
    parser.add_argument('--start_time', type=str, required=True,
                        help='Start of processing window, UTC (YYYY-MM-DD HH:MM)')
    parser.add_argument('--end_time', type=str, required=True,
                        help='End of processing window, UTC (YYYY-MM-DD HH:MM)')
    parser.add_argument('--time_step', type=int, default=10,
                        help='Minutes between retrieval targets (default: 10)')

    # HRRR
    parser.add_argument('--fxx', type=int, default=2,
                        help='HRRR forecast hour (default: 2). '
                             'Run hour = retrieval hour - fxx hours.')

    # Radars and grid
    parser.add_argument('--radars', nargs='+', default=['KBOX', 'KOKX'], metavar='RADAR',
                        help='Radars to include in the retrieval (default: KBOX KOKX). '
                             'The first one is the grid centre for --grid_config wfip3 and '
                             'the one HRRR/IEM backgrounds are set up on. '
                             'e.g. --radars KVNX KICT KINX KTLX')
    parser.add_argument('--min_radars', type=int, default=None,
                        help='Minimum radars that must have a usable scan for a time step to run '
                             '(default: all of --radars; lower it to run with the radars available)')
    parser.add_argument('--grid_config', choices=sorted(GRID_CONFIGS), default='wfip3',
                        help='Grid preset (default: wfip3 = 500 km, 1 km / 500 m, 0-10 km, relative to '
                             'the first radar; sgp_c1 = 300 km, 1 km / 250 m, 0-15 km, centred on the '
                             'ARM SGP C1 site)')

    # Data paths
    parser.add_argument('--radar_dir_template', type=str, default=radar_dir_template_default,
                        help='Radar file directory, with {radar} replaced by the radar id '
                             f'(default: {radar_dir_template_default})')
    parser.add_argument('--radar_dir', action='append', default=[], metavar='RADAR=DIR',
                        help='Directory for one radar, overriding the template; repeatable')
    parser.add_argument('--kbox_dir', type=str, default=None,
                        help='Deprecated, same as --radar_dir KBOX=DIR')
    parser.add_argument('--kokx_dir', type=str, default=None,
                        help='Deprecated, same as --radar_dir KOKX=DIR')
    parser.add_argument('--sounding_dir', type=str, default=sounding_dir_default,
                        help=f'Directory of sounding CSV files (default: {sounding_dir_default})')
    parser.add_argument('--sounding_prefix', type=str, default='okx_sounding',
                        help='Sounding files are <prefix>_YYYYMMDD*.csv (default: okx_sounding)')
    parser.add_argument('--radar_tolerance', type=int, default=15,
                        help='Max minutes between target time and radar file timestamp (default: 15)')
    parser.add_argument('--no_sounding', action='store_true',
                        help='Skip sounding CSV and IEM obs downloads; use only HRRR as background')

    # Retrieval weights
    parser.add_argument('--Co', type=float, default=8.0,
                        help='Observation constraint weight (default: 8.0)')
    parser.add_argument('--Cm', type=float, default=1024.0,
                        help='Mass continuity constraint weight (default: 1024.0)')
    parser.add_argument('--Cb', type=float, default=1e-2,
                        help='Background constraint weight (default: 0.01)')
    parser.add_argument('--Cx', type=float, default=1000.0,
                        help='X-direction smoothness weight (default: 1000.0)')
    parser.add_argument('--Cy', type=float, default=1000.0,
                        help='Y-direction smoothness weight (default: 1000.0)')
    parser.add_argument('--Cz', type=float, default=1000.0,
                        help='Z-direction smoothness weight (default: 1000.0)')
    parser.add_argument('--Cp', type=float, default=1000.0,
                        help='Point obs weight (default: 1000.0)')
    parser.add_argument('--tolerance', type=float, default=1e-3,
                        help='Convergence tolerance (default: 1e-3)')
    parser.add_argument('--max_iterations', type=int, default=100,
                        help='Maximum total iterations (default: 100)')
    parser.add_argument('--filter_iterations', type=int, default=10,
                        help='Iterations between low-pass filter applications (default: 10)')
    parser.add_argument('--kernel_size', type=int, default=3,
                        help='Convolutional averaging kernel size (default: 3)')

    # Purple haze
    parser.add_argument('--phaze_min', type=float, default=130000,
                        help='Inner range of purple haze suppression (m, default: 130000)')
    parser.add_argument('--phaze_max', type=float, default=150000,
                        help='Outer range of purple haze suppression (m, default: 150000)')
    parser.add_argument('--phaze_radars', nargs='*', default=['KBOX'],
                        help='Radars whose purple haze ring is down-weighted (default: KBOX)')
    parser.add_argument('--phaze_factor', type=float, default=2,
                        help='Purple haze weight suppression factor (default: 2)')
    parser.add_argument('--melting', type=float, default=500.,
            help="Melting layer height")

    # Dealiasing selection
    parser.add_argument('--dealias_csv', type=str, default=None,
                        help='Dealiasing QC CSV (columns radar,timestamp,best). Chooses '
                             'region-based vs UNRAVEL per radar scan; "either" -> unravel, '
                             '"uncertain"/"none"/"neither"/"no_data" -> skip the time step. '
                             'Default: unset (original behaviour).')
    parser.add_argument('--dealias_missing', choices=['unravel', 'skip'], default='unravel',
                        help='Scans absent from --dealias_csv: use unravel (default) or skip')

    # TDWR
    parser.add_argument('--tdwr', action="store_true",
            help="Shortcut for adding TBOS to --radars")
    # Output
    parser.add_argument('--output_dir', type=str, default=grid_out_path,
                        help=f'Output directory for retrieved grids (default: {grid_out_path})')
    parser.add_argument('--quicklook_dir', type=str, default=quicklook_out_path,
                        help=f'Output directory for quicklook plots (default: {quicklook_out_path})')

    args = parser.parse_args()
    if args.tdwr and 'TBOS' not in args.radars:
        args.radars.append('TBOS')
    args.radars = [r.upper() for r in args.radars]
    if len(set(args.radars)) != len(args.radars):
        parser.error(f"--radars has duplicates: {args.radars}")
    args.radar_dirs = {r: args.radar_dir_template.format(radar=r) for r in args.radars}
    for k, v in (('KBOX', args.kbox_dir), ('KOKX', args.kokx_dir)):
        if v:
            args.radar_dirs[k] = v
    for item in args.radar_dir:
        if '=' not in item:
            parser.error(f"--radar_dir expects RADAR=DIR, got {item!r}")
        k, v = item.split('=', 1)
        args.radar_dirs[k.upper()] = v
    if args.min_radars is None:
        args.min_radars = len(args.radars)
    if not 1 <= args.min_radars <= len(args.radars):
        parser.error("--min_radars must be between 1 and the number of --radars")
    args.dealias_table = (DealiasTable(args.dealias_csv, missing=args.dealias_missing)
                          if args.dealias_csv else None)

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.quicklook_dir, exist_ok=True)

    # Build time series
    start_time = datetime.strptime(args.start_time, '%Y-%m-%d %H:%M')
    end_time = datetime.strptime(args.end_time, '%Y-%m-%d %H:%M')
    time_steps = []
    t = start_time
    while t <= end_time:
        time_steps.append(t)
        t += timedelta(minutes=args.time_step)

    print(f"Processing {len(time_steps)} time steps from {start_time} to {end_time} "
          f"(every {args.time_step} min, HRRR fxx={args.fxx})")

    # Grid geometry (constant across all time steps)
    config = GRID_CONFIGS[args.grid_config]
    grid_spec = (
        calculate_grid_points(config['z_range'], config['res_v']),
        calculate_grid_points(config['y_range'], config['res_h']),
        calculate_grid_points(config['x_range'], config['res_h']))
    print(f"Radars: {', '.join(args.radars)} (need {args.min_radars})")
    print(f"Grid config '{args.grid_config}': {config['res_h']:.0f} m horizontal, "
          f"{config['res_v']:.0f} m vertical, origin "
          f"{config['origin'] if config['origin'] else 'first radar'}")
    print(f"Grid spec (nz, ny, nx): {grid_spec}")

    failed = []
    for i, target_time in enumerate(time_steps):
        print(f"\n[{i + 1}/{len(time_steps)}]", end=" ")
        try:
            process_time_step(target_time, args, config, grid_spec)
        except (FileNotFoundError, SkipTimeStep) as e:
            print(f"SKIP — {e}")
            failed.append((target_time, str(e)))
        #except Exception as e:
        #    print(f"ERROR at {target_time}: {e}")
        #    failed.append((target_time, str(e)))

    print(f"\nDone. {len(time_steps) - len(failed)}/{len(time_steps)} time steps completed.")
    if failed:
        print("Skipped/failed time steps:")
        for t, reason in failed:
            print(f"  {t.strftime('%Y-%m-%d %H:%M')}: {reason}")
