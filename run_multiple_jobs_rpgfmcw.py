

from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from concurrent.futures.process import BrokenProcessPool
import csv
import os
import re
import resource
import time
from datetime import datetime, timezone
import traceback
import gc

from pathlib import Path
import dask
import xarray as xr
import netCDF4
import numpy as np

import sys
#sys.path.append('../peakTree')
import peakTree


def peak_rss_gib():
    """peak resident memory of this (worker) process in GiB"""
    # ru_maxrss is in KiB on Linux
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def run_peakTree(filename):
    """process one file

    The input stays lazy (dask) and ``ds_to_tree``
    loads it block by block along time, so a whole file can be processed
    with bounded memory and written to a single output file.
    """

    start = time.perf_counter()
    started = f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%S}"
    print(f"Starting job {filename} (PID={os.getpid()})")
    # DataTree with one node per chirp (chirp1, chirp2, ...), each a Dataset
    # with Z, Zcx, noise on its own range and doppler grid
    dt_input = peakTree.load_rpgbinary(filename)

    min_time_steps = 5
    n_time = min(node.sizes['time'] for node in dt_input.subtree if node.has_data)
    if n_time < min_time_steps:
        # broken/aborted recordings
        print(f"Skipping {filename}: only {n_time} time steps "
              f"(< {min_time_steps})")
        dt_input.close()
        return {
            "filename": filename,
            "pid": os.getpid(),
            "seconds": time.perf_counter() - start,
            "skipped": True,
            "start": started,
            "max_rss_gib": peak_rss_gib(),
        }

    # All per-chirp steps are mapped with map_over_dataset_nested_args. A
    # config dict is applied to every chirp; for per-chirp settings pass
    # {'chirp1': {...}, 'chirp2': {...}, ...} instead.

    # === some spectra preprocessing ==================
    dt_rolled = peakTree.map_over_dataset_nested_args(
        dt_input, peakTree.roll_velocity_dataset, {'roll_velocity': 4})

    # trained preprocessing (PEAKO training per chirp on 2026-11-08, P03 chirp
    # program, scored on the averaged spectrum): no time x range average, then
    # smoothing along doppler in the log domain (see help(peakTree.smooth_doppler))
    #   chirp1: 95 spectra, 93.6 %;  chirp2: 96 spectra, 95.3 %
    #   chirp3: only single-peak spectra marked, not trainable -> chirp2 values
    preprocessing = {
        't_avg': 0, 'h_avg': 0,  # neighbours on each side -> windows of 2*n+1
        'smooth': dict(kernel='savgol', window=5, polyorder=2, domain='log', fill=1.0),
    }
    noise_factor = 0.3
    # prominence threshold per chirp (nested dict, one entry per chirp node)
    peak_finding_params = {
        'chirp1': {'width_thres': 0.0, 'prom_thres': 1.0},
        'chirp2': {'width_thres': 0.0, 'prom_thres': 0.5},
        'chirp3': {'width_thres': 0.0, 'prom_thres': 0.5}}

    def smoothing(ds, config):
        # average Z, Zcx and the noise levels the same way (linear, noise
        # subtracted); min_periods=1: fewer neighbours at the edges;
        # no dask here: read_rpg loads the whole file anyway, so rolling and
        # smoothing are computed once on numpy (a dask chunk spanning the
        # file would be recomputed for every time_block in ds_to_tree)
        ds = ds.rolling(
            time=2*config['t_avg'] + 1, range=2*config['h_avg'] + 1,
            center=True, min_periods=1).mean()
        ds['Z'] = peakTree.smooth_doppler(ds['Z'], ds['noise'], **config['smooth'])
        return ds
    dt_smoothed = peakTree.map_over_dataset_nested_args(dt_rolled, smoothing, preprocessing)
    # =================================================

    def noise_thresholding(ds, config):
        ds = ds.copy()
        ds['noise_mask'] = ds['Z'] < ds['noise']*config['Q']
        return ds
    dt_input = peakTree.map_over_dataset_nested_args(
        dt_smoothed, noise_thresholding, {'Q': noise_factor})

    meta={
        'Z': ['M0', 'M1', 'M2', 'M3', 'P'],
        'Zcx': ['M0', 'P'],
        }

    def to_tree(ds, params, meta):
        return peakTree.ds_to_tree(ds, params, meta, time_block=600)
    dt_rect = peakTree.map_over_dataset_nested_args(
        dt_input, to_tree, peak_finding_params, meta)

    # merge the chirps along range into one dataset; bounds_left/right are
    # bin indices of the respective chirp's doppler grid -> keep the chirp no.
    ds_rect = xr.concat([
        dt_rect[child].to_dataset().assign(range_chirp=xr.DataArray(
            np.full(dt_rect[child].sizes['range'], i + 1, dtype='int16'), dims='range',
            attrs={'long_name': 'Chirp number of the range gate (see coordinate chirp)'}))
        for i, child in enumerate(dt_rect.keys())], dim='range')
    ds_rect.attrs['title'] = 'peakTree RPG FMCW94'
    # radar settings (scalars per chirp node) along a chirp dimension
    ds_rect = ds_rect.merge(xr.concat(
        [dt_input[child].to_dataset()[list(peakTree.RADAR_PARAMS)] for child in dt_input.keys()],
        dim='chirp').assign_coords(chirp=np.arange(1, len(dt_input.children) + 1)).load())
    dt_input.close()
    del dt_input, dt_rolled, dt_smoothed, dt_rect
    gc.collect()

    ds_rect['LDR'] = xr.where(
        ds_rect['Zcx_M0'] < 10**(-49/10), -999, ds_rect['Zcx_M0'] / ds_rect['Z_M0'])

    dt = ds_rect.time.values[0].astype('datetime64[us]').astype('O')
    basepath = Path(f"/data/level1b/peakTree_rev/{dt:%Y}/{dt:%Y%m%d}")
    basepath.mkdir(exist_ok=True, parents=True)
    # integers: values fit int16 (bounds <= nfft, ids < 15, fill -999)
    # (only the time dependent ones, the radar settings stay as they are)
    for name, v in ds_rect.data_vars.items():
        if v.dtype.kind == 'i' and 'time' in v.dims:
            ds_rect[name] = v.astype('int16')

    encoding = {}
    for name, v in ds_rect.data_vars.items():
        encoding[name] = {
            "_FillValue": -999,
            "zlib": True,
            "complevel": 5,
            "shuffle": True,
        }
        if name == 'range_chirp':
            # never missing -> no _FillValue, stays an integer when read
            del encoding[name]["_FillValue"]
        if v.dtype.kind == 'b':
            # -999 cast to bool is True -> _FillValue=1 would mark every
            # True as missing in readers other than xarray
            del encoding[name]["_FillValue"]
        if v.dtype.kind == 'f' and 'time' in v.dims:
            # lossy: keep 4 significant digits (max rel. error 5e-4), the
            # zeroed low bits compress much better; still plain netCDF4
            encoding[name].update(
                quantize_mode="GranularBitRound", significant_digits=4)
    outfile =basepath / f'{dt:%Y%m%d_%H%M%S}_rpgfmcw94_peakTree.nc4'
    ds_rect.to_netcdf(
        path= outfile,
        format="NETCDF4", engine="netcdf4", encoding=encoding,
    )
    print(f"Finished job {filename} > {outfile} (PID={os.getpid()})")
    ds_rect.close()
    del ds_rect
    gc.collect()
    elapsed = time.perf_counter() - start

    return {
        "filename": filename,
        "pid": os.getpid(),
        "seconds": elapsed,
        "skipped": False,
        "start": started,
        "max_rss_gib": peak_rss_gib(),
    }

def filterfunc(path, firstdate, lastdate):
    dt = datetime.strptime(
        re.search(r"(\d{6}_\d{6})", str(path.name)).group(1),
        '%y%m%d_%H%M%S')
    if firstdate <= dt and dt <= lastdate:
        #print(path.name, ' is fine')
        return True
    else:
        return False

# the part on restarting tasks can live on top level
def write_result(info):
    writer.writerow({
        "filename": info["filename"],
        "seconds": f"{info['seconds']:.6f}",
        "pid": info["pid"],
        "success": info["success"],
        "skipped": info.get("skipped", False),
        "start": info.get("start", ""),
        "max_rss_gib": f"{info.get('max_rss_gib', -1):.2f}",
        "attempts": attempts[info["filename"]],
        "error": info.get("error", ""),
    })
    csv_file.flush()

def failed(filename, error):
    return {"filename": filename, "pid": -1, "seconds": -1,
            "success": False, "skipped": False, "error": error}

def run_pool(batch, n_workers):
    """run the jobs of batch, return the set of finished jobs"""
    finished = set()
    # max_tasks_per_child=1: a fresh process per job. Long-lived workers keep
    # the peak RSS of their largest job (the allocator rarely returns freed
    # memory to the OS), so memory would ratchet up over many jobs.
    with ProcessPoolExecutor(max_workers=n_workers, max_tasks_per_child=1) as executor:
        # Submit all jobs. The executor only runs n_workers at once.
        jobs = {}
        for j in batch:
            print('submit', j)
            jobs[executor.submit(run_peakTree, j)] = j

        # Results are handled as each job finishes, not submission order.
        not_done = set(jobs)
        while not_done:
            # jobs handed to a worker (at most max_workers + 1) before waiting
            running = {f for f in not_done if f.running()}
            done, not_done = wait(not_done, return_when=FIRST_COMPLETED)
            for future in done:
                filename = jobs[future]
                print('return from ', filename)
                try:
                    result = future.result()
                    result['success'] = True
                    print(f"Result received from job: {result}")
                except BrokenProcessPool as exc:
                    if future not in running and len(batch) > 1:
                        continue  # never started, rerun in the new pool
                    attempts[filename] += 1
                    print(f"Worker died while running {filename} "
                          f"(attempt {attempts[filename]}): {exc}")
                    if attempts[filename] < max_attempts:
                        continue  # rerun in the new pool
                    result = failed(filename, f"BrokenProcessPool after "
                                              f"{attempts[filename]} attempts: {exc}")
                except Exception as exc:
                    print(f"A job failed: {exc}")
                    print(traceback.format_exc())
                    result = failed(filename, f"{type(exc).__name__}: {exc}")
                write_result(result)
                finished.add(filename)
    return finished


if __name__ == "__main__":

    #files = sorted(list(Path('/data/level0/mira35/NMRA/mom/2026/').glob('2026*.znc')))
    #files = sorted(list(Path('/data/level0/mira35/NMRA/mom/2025/').glob('2025*.znc')))

    files = sorted(Path('/data/level0/rpg94/rpg94_lacros/Y2026').glob('M??/D??/261108_*LV0'))
    print(files[:3])

    firstdate = datetime(2025,8,27,0,0)
    lastdate = datetime(2026,1,1,0,0)
    firstdate = datetime(2026,1,1,0,0)
    # #lastdate = datetime(2025,8,27,0,0)
    lastdate = datetime(2026,11,25,0,0)


    firstdate = datetime(2026,11,8,0,0)
    lastdate = datetime(2026,11,9,0,0)


    files = [e for e in files if filterfunc(e, firstdate, lastdate)]
    print(files[:3])
    #files = [files[1]]


    print(len(files))
    jobs_list = [str(f) for f in files]
    print(len(jobs_list), jobs_list)
    #jobs_list = [jobs_list[0]]

    #max_workers = min(10, os.cpu_count() or 1)
    max_workers = min(8, os.cpu_count() or 1)
    #max_workers = min(1, os.cpu_count() or 1)

    #print(max_workers)

    # A worker that dies (e.g. killed by the OOM killer) breaks the whole
    # pool: all unfinished jobs then fail with BrokenProcessPool. In that case
    # a new pool is started for the jobs that did not finish. The jobs that
    # were running when the pool broke count a failed attempt and are rerun
    # one by one, each in a pool of its own, so a file that kills its worker
    # cannot take other jobs down with it.
    #
    # max_attempts: per job. How often a single job may be running when its
    #   worker dies before that job is given up (recorded as failed).
    # max_restarts: for the whole run. How often the multi-worker pool may
    #   break and be restarted in total, whichever jobs were involved; if
    #   exceeded, all remaining jobs are recorded as "not run". A safety stop
    #   for a machine that keeps running out of memory.
    max_attempts = 2
    max_restarts = 20
    attempts = {j: 0 for j in jobs_list}
    pending = list(jobs_list)
    n_restarts = 0

    # the CSV is written row by row, so the results survive a crash
    fname_writer = f"job_timings_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}.csv"
    csv_file = open(fname_writer, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(
        csv_file,
        fieldnames=["filename", "seconds", "pid", "success", "skipped",
                    "start", "max_rss_gib", "attempts", "error"],
    )
    writer.writeheader()


    while pending:
        retry = [j for j in pending if attempts[j] > 0]
        if retry:
            # running when a worker died: one by one, each in its own pool
            finished = set()
            for j in retry:
                finished |= run_pool([j], 1)
            pending = [j for j in pending if j not in finished]
            continue
        finished = run_pool(pending, max_workers)
        pending = [j for j in pending if j not in finished]
        if pending:
            n_restarts += 1
            print(f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%S} process pool "
                  f"broke, restart {n_restarts}/{max_restarts} with "
                  f"{len(pending)} remaining jobs")
            if n_restarts > max_restarts:
                for j in pending:
                    write_result(failed(j, "not run: too many pool restarts"))
                break
    csv_file.close()
