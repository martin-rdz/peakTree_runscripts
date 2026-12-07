

from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import re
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


def run_peakTree(filename):
    """process one file

    With ``pre_chunk=None`` the input stays lazy (dask) and ``ds_to_tree``
    loads it block by block along time, so a whole file can be processed
    with bounded memory and written to a single output file.
    """

    start = time.perf_counter()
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


if __name__ == "__main__":

    files = sorted(list(Path('/data/level0/mira35/NMRA/mom/2026/').glob('2026*.znc')))
    #files = sorted(list(Path('/data/level0/mira35/NMRA/mom/2025/').glob('2025*.znc')))
    print(files[:3])

    firstdate = datetime(2025,8,27,0,0)
    lastdate = datetime(2026,1,1,0,0)
    #firstdate = datetime(2026,1,1,0,0)
    # #lastdate = datetime(2025,8,27,0,0)
    #lastdate = datetime(2026,11,25,0,0)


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
    #max_workers = min(2, os.cpu_count() or 1)

    #print(max_workers)

    jobs = {}
    # max_tasks_per_child=1: a fresh process per job. Long-lived workers keep
    # the peak RSS of their largest job (the allocator rarely returns freed
    # memory to the OS), so memory would ratchet up over many jobs.
    with ProcessPoolExecutor(max_workers=max_workers, max_tasks_per_child=1) as executor:
        # Submit all jobs. The executor only runs max_workers at once.
        #futures = [executor.submit(do_work, filen) for filen in files]
        for j in jobs_list:
            print('submit', j)
            future = executor.submit(run_peakTree, j)
            jobs[future] = {
                'filename': str(j)
            }

        # Results are handled as each job finishes, not submission order.
        results = []
        for future in as_completed(jobs):
            print('return from ', jobs[future])
            filename = jobs[future]['filename']
            try:
                result = future.result()
                result['success'] = True
                print(f"Result received from job: {result}")
            except Exception as exc:
                print(f"A job failed: {exc}")
                print(traceback.format_exc())
                result = {
                    "filename": filename,
                    "pid": -1,
                    "seconds": -1,
                    "success": False,
                    "skipped": False,
                }
            results.append(result)
                
    import csv

    fname_writer = f"job_timings_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}.csv"
    with open(fname_writer, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=["filename", "seconds", "pid", "success", "skipped"],
        )
        writer.writeheader()

        for info in results:
            writer.writerow({
                "filename": info["filename"],
                "seconds": f"{info['seconds']:.6f}",
                "pid": info["pid"],
                "success": info["success"],
                "skipped": info.get("skipped", False),
            })
