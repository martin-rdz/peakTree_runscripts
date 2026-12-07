


import re
from pathlib import Path
import dask
import xarray as xr
import netCDF4

from datetime import datetime, timezone

import sys
#sys.path.append('../peakTree')
import peakTree

import numpy as np


OUTPUT_DIR = Path(__file__).resolve().parent / 'extracted_spectra'


def extract_spectra(filename, radar='mira35', **kwargs):
    """extract random spectra slices from one file of the given radar
    ('mira35': znc file, 'rpgfmcw94': LV0 file, extracted per chirp), see
    ``extract_from_dataset`` for the keyword arguments

    Returns
    -------
    list of Path
        written files
    """
    filename = Path(filename)
    if radar == 'mira35':
        # global attributes of the znc file (incl. radar settings and prf,
        # nfft, nave) are kept in each slice
        return extract_from_dataset(peakTree.load_znc(filename, global_attrs=True),
                                    filename, **kwargs)
    if radar == 'rpgfmcw94':
        # one node per chirp (chirp1, chirp2, ...) with its own range and
        # doppler grid; the radar settings are scalar variables of each node
        dt_input = peakTree.load_rpgbinary(filename)
        written = []
        for chirp in range(1, len(dt_input.children) + 1):
            written += extract_from_dataset(dt_input[f'chirp{chirp}'].to_dataset(),
                                            filename, chirp=chirp, **kwargs)
        return written
    raise ValueError(f'unknown radar {radar}')


def extract_from_dataset(ds_input, filename, chirp=None, per_hour=8, n_spectra=None,
                         half_width=2, min_signal_bins=3, outdir=OUTPUT_DIR, rng=None,
                         max_tries_factor=50):
    """extract random (2*half_width+1) x (2*half_width+1) (time x range)
    spectra slices from one dataset (of one file and chirp) and store each
    as a standalone netcdf file

    Parameters
    ----------
    ds_input : xr.Dataset
        Z, Zcx (linear, noise subtracted) and noise (time, range, doppler)
    filename : Path
        source file
    chirp : int, optional
        chirp number, added to the file name and the global attributes
    per_hour : float
        number of slices per hour of measurement time (time span of the
        file), rounded to the nearest integer
    n_spectra : int, optional
        fixed number of slices to extract, overrides ``per_hour``
    half_width : int
        slice extends half_width indices in each direction (2 -> 5 x 5)
    min_signal_bins : int
        minimum number of doppler bins with signal (Z > 0 after noise
        subtraction in ``load_znc``) in the center spectrum
    outdir : Path
        target directory
    rng : np.random.Generator, optional
    max_tries_factor : int
        give up after ``n_spectra * max_tries_factor`` random draws

    Returns
    -------
    list of Path
        written files
    """

    filename = Path(filename)
    rng = np.random.default_rng() if rng is None else rng
    outdir = Path(outdir)
    outdir.mkdir(exist_ok=True, parents=True)
    chirp_tag = f'_chirp{chirp}' if chirp is not None else ''

    n_time = ds_input.sizes['time']
    n_range = ds_input.sizes['range']
    if n_time < 2*half_width+1 or n_range < 2*half_width+1:
        print(f'{filename.name} too small for slicing ({n_time} x {n_range})')
        return []
    if n_spectra is None:
        hours = np.ptp(ds_input['time'].values) / np.timedelta64(1, 'h')
        n_spectra = int(round(per_hour * hours))
        print(f'{filename.name}{chirp_tag}: {hours:.2f} h -> {n_spectra} spectra')

    written = []
    tried = set()
    max_tries = n_spectra * max_tries_factor
    n_tries = 0
    while len(written) < n_spectra and n_tries < max_tries:
        n_tries += 1
        # select a random timestep and range gate
        # (keep away from the edges so that the full slice fits)
        it = int(rng.integers(half_width, n_time - half_width))
        ir = int(rng.integers(half_width, n_range - half_width))
        if (it, ir) in tried:
            continue
        tried.add((it, ir))

        # only continue if there are measurements in that one
        center = ds_input['Z'].isel(time=it, range=ir).values
        if np.count_nonzero(np.isfinite(center) & (center > 0)) < min_signal_bins:
            continue

        # store it as a standalone netcdf file with the filename based on the
        # center spectrum yyyymmdd_hhmmss_range[_chirpN]_spectrum.nc; never
        # overwrite an existing (possibly already marked) slice
        dt = ds_input['time'].values[it].astype('datetime64[us]').astype('O')
        rg = float(ds_input['range'].values[ir])
        outfile = outdir / f'{dt:%Y%m%d_%H%M%S}_{rg:.0f}{chirp_tag}_spectrum.nc'
        if outfile.exists():
            continue

        # take a 5 x 5 (time x range) slice around that random rangegate
        ds_slice = ds_input.isel(
            time=slice(it - half_width, it + half_width + 1),
            range=slice(ir - half_width, ir + half_width + 1),
        ).load()

        # add the original filename and storage location to global attributes
        # add the index of time and range as global attributes
        ds_slice.attrs.update({
            'source_file': filename.name,
            'source_path': str(filename.resolve().parent),
            'center_time_index': it,
            'center_range_index': ir,
            'time_index_start': it - half_width,
            'range_index_start': ir - half_width,
            'slice_index_in_file': f'center at [{half_width}, {half_width}] of (time, range)',
            'created': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        })
        if chirp is not None:
            ds_slice.attrs['chirp'] = chirp

        ds_slice.to_netcdf(outfile, format='NETCDF4', engine='netcdf4')
        ds_slice.close()
        written.append(outfile)
        print(f'[{len(written)}/{n_spectra}] {outfile.name} (it={it}, ir={ir})')

    if len(written) < n_spectra:
        print(f'only found {len(written)} of {n_spectra} spectra with signal '
              f'in {filename.name}{chirp_tag} after {n_tries} tries')
    ds_input.close()
    return written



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

    
    ## TODO somehow the radar type, the chirp and potentially the settings have to be stored
    
    radar = 'rpgfmcw94'   # 'mira35' or 'rpgfmcw94'
    if radar == 'mira35':
        files = sorted(list(Path('/data/level0/mira35/NMRA/mom/2026/').glob('2026*.znc')))
        #files = sorted(list(Path('/data/level0/mira35/NMRA/mom/2025/').glob('2025*.znc')))
        outdir = OUTPUT_DIR
    else:
        files = sorted(Path('/data/level0/rpg94/rpg94_lacros/Y2026').glob('M??/D??/*.LV0'))
        # separate folder: other radar, and each chirp has its own doppler grid
        outdir = OUTPUT_DIR.parent / 'extracted_spectra_rpgfmcw94'
    print(files[:3])
    firstdate = datetime(2025,8,1,0,0)
    lastdate = datetime(2026,1,1,0,0)
    lastdate = datetime(2025,8,27,0,0)
    # firstdate = datetime(2026,1,1,0,0)
    # lastdate = datetime(2026,3,17,0,0)
    # #lastdate = datetime(2025,8,27,0,0)

    firstdate = datetime(2026,11,8,0,0)
    lastdate = datetime(2026,11,9,0,0)


    files = [e for e in files if filterfunc(e, firstdate, lastdate)]
    # extract 8 spectra per hour of measurement time from each file (and chirp)
    rng = np.random.default_rng()
    written = []
    for f in files:
        written += extract_spectra(f, radar=radar, per_hour=8, rng=rng, outdir=outdir)
    print(f'extracted {len(written)} spectra to {outdir}')