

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

    With ``pre_chunk=None`` the input stays lazy (dask) and ``ds_to_tree``
    loads it block by block along time, so a whole file can be processed
    with bounded memory and written to a single output file.
    """

    start = time.perf_counter()
    started = f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%S}"
    print(f"Starting job {filename} (PID={os.getpid()})")
    ds_input = peakTree.load_znc(filename, global_attrs=True)

    min_time_steps = 5
    if ds_input.sizes['time'] < min_time_steps:
        # broken/aborted recordings, e.g. 2025-08-27: several 1-step files
        # with an identical stale profile (normal files have ~3500 steps)
        print(f"Skipping {filename}: only {ds_input.sizes['time']} time steps "
              f"(< {min_time_steps})")
        ds_input.close()
        return {
            "filename": filename,
            "pid": os.getpid(),
            "seconds": time.perf_counter() - start,
            "skipped": True,
            "start": started,
            "max_rss_gib": peak_rss_gib(),
        }

    # === some spectra preprocessing ==================
    ds_rolled = peakTree.roll_velocity_dataset(ds_input, {'roll_velocity': 4})
    ds_input = ds_rolled
    
    t_step = np.diff(ds_input.time)
    if t_step.size > 0:  # files with a single time step exist
        print(np.median(t_step).astype('timedelta64[ms]'), np.max(t_step).astype('timedelta64[ms]'))


    # trained preprocessing (training.ipynb): 3 x 3 time x range average, then
    # smoothing along doppler in the log domain (see help(peakTree.smooth_doppler))
    t_avg, h_avg = 1, 1          # neighbours on each side -> windows of 2*n+1
    smooth = dict(kernel='savgol', window=11, polyorder=2, domain='log', fill=1.0)
    noise_factor = 0.3
    peak_finding_params = {'width_thres': 0.0, 'prom_thres': 0.2}

    # average Z, Zcx and the noise levels the same way (linear, noise subtracted);
    # min_periods=1: fewer neighbours at the edges of the file;
    # smooth_doppler needs doppler in a single dask chunk (split by the roll above)
    ds_smoothed = ds_rolled.rolling(
        time=2*t_avg + 1, range=2*h_avg + 1, center=True, min_periods=1).mean().chunk(doppler=-1)
    ds_smoothed['Z'] = peakTree.smooth_doppler(ds_smoothed['Z'], ds_smoothed['noise'], **smooth)
    #ds_smoothed['Zcx'] = peakTree.smooth_doppler(ds_smoothed['Zcx'], ds_smoothed['noise_cx'], **smooth)
    ds_smoothed['noise_mask'] = ds_smoothed['Z'] < ds_smoothed['noise'] * noise_factor

    ds_input = ds_smoothed
    # =================================================

    ds_input['noise_mask'] = ds_input['Z'] < ds_input['noise']*0.3

    meta={
        'Z': ['M0', 'M1', 'M2', 'M3', 'P'],
        'Zcx': ['M0', 'P'],
        }

    ds_rect = peakTree.ds_to_tree(
        ds_input,
        {'width_thres': 0.1, 'prom_thres': 1},
        meta,
        time_block=600, 
    )
    # global attributes of the znc file incl. prf, nfft, nave
    ds_rect.attrs.update(ds_input.attrs)
    ds_rect.attrs['title'] = 'peakTree MIRA'
    # radar settings (scalars): nfft, nyquist_velocity, ...
    for v in peakTree.RADAR_PARAMS:
        ds_rect[v] = ds_input[v].load()
    ds_input.close()
    del ds_input
    gc.collect()

    ds_rect['LDR'] = xr.where(
        ds_rect['Zcx_M0'] < 10**(-49/10), -999, ds_rect['Zcx_M0'] / ds_rect['Z_M0'])
    # time as unix timestamp; float64 keeps the microseconds. units 's' instead
    # of 'seconds since 1970-01-01' so that xarray does not decode it again
    ds_rect['timestamp'] = xr.DataArray(
        ds_rect['time'].values.astype('datetime64[us]').astype('int64') / 1e6,
        dims='time',
        attrs={'long_name': 'Unix timestamp (seconds since 1970-01-01 00:00:00 UTC)',
               'units': 's'})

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
        if v.dtype.kind == 'b':
            # -999 cast to bool is True -> _FillValue=1 would mark every
            # True as missing in readers other than xarray
            del encoding[name]["_FillValue"]
        if name == 'timestamp':
            # never missing, and must not be quantized
            del encoding[name]["_FillValue"]
            continue
        if v.dtype.kind == 'f' and 'time' in v.dims:
            # lossy: keep 4 significant digits (max rel. error 5e-4), the
            # zeroed low bits compress much better; still plain netCDF4
            encoding[name].update(
                quantize_mode="GranularBitRound", significant_digits=4)
    outfile =basepath / f'{dt:%Y%m%d_%H%M%S}_mira_peakTree.nc4'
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

    files = sorted(list(Path('/data/level0/mira35/NMRA/mom/2026/').glob('2026*.znc')))
    #files = sorted(list(Path('/data/level0/mira35/NMRA/mom/2025/').glob('M??/D??/261108_*LV0'))
    files = sorted(list(Path('/data/level0/mira35/NMRA/mom/').glob('????/*.znc')))
    print(len(files), files[:3])

    firstdate = datetime(2025,8,27,0,0)
    #lastdate = datetime(2026,1,1,0,0)
    #firstdate = datetime(2026,1,1,0,0)
    # #lastdate = datetime(2025,8,27,0,0)
    firstdate = datetime(2025,10,23,0,0)
    firstdate = datetime(2026,4,5,0,0)
    lastdate = datetime(2026,11,25,0,0)

    #firstdate = datetime(2026,11,8,0,0)
    #lastdate = datetime(2026,11,9,0,0)

    files = [e for e in files if filterfunc(e, firstdate, lastdate)]
    print(len(files), files[:3])
    #files = [files[1]]

    print(len(files))
    jobs_list = [str(f) for f in files]
    print(len(jobs_list), jobs_list)
    #jobs_list = [jobs_list[0]]

    #max_workers = min(10, os.cpu_count() or 1)
    max_workers = min(8, os.cpu_count() or 1)
    max_workers = min(4, os.cpu_count() or 1)
    #max_workers = min(2, os.cpu_count() or 1)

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
