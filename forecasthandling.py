import numpy as np
import pandas as pd
from ecmwf.opendata import Client
import xarray as xr
import wget
import os

from datetime import timedelta

import fileopening_processing as fo

global client

def prepare_forecast_input(output_filenames, init_time):

    ds = fo.process_data(output_filenames, initial=False)
    ds_climo = fo.process_data(['Climodata/era5_climodata_geopotential.grib',
                                'Climodata/era5_climodata_u_component_of_wind.grib'], initial=False)

    print("\n\n\nError pos 0") # I've put these here to do debugging, may assist developers making any modifications.

    # Debugging, checking data before working with it
    z500_raw = ds['gh'].isel(isobaricInhPa=1)
    print(f"After isel shape: {z500_raw.shape}")
    print(f"After isel dims: {z500_raw.dims}")

    print("Error pos 1")

    print(ds['gh'].dims)
    print(ds['gh'].coords)
    print(ds['gh'].shape)
    for coord in ds['gh'].coords:
        print(f"{coord}: {ds['gh'][coord].values}")

    # index 1 is 500hPa, index 0 is 850hPa, attempting to correct shape size misalignment by removing the unnecessary coords
    z500 = ds['gh'].isel(isobaricInhPa=1).mean(dim='step').reset_coords(drop=True).squeeze(drop=True)
    u850 = ds['u'].isel(isobaricInhPa=0).mean(dim='step').reset_coords(drop=True).squeeze(drop=True)

    # Convert longitude from -180:180 to 0:360 to match climatology
    z500 = z500.assign_coords(longitude=(z500.longitude % 360)).sortby('longitude')
    u850 = u850.assign_coords(longitude=(u850.longitude % 360)).sortby('longitude')

    print("Error pos 2")

    z500_climo = ds_climo['z'].groupby('time.month').mean(dim='time').reset_coords(drop=True).squeeze(drop=True)
    u850_climo = ds_climo['u'].groupby('time.month').mean(dim='time').reset_coords(drop=True).squeeze(drop=True)

    print("Error pos 3")

    climo_month = int(init_time.month)
    if init_time.day > 24 and init_time.month != 12: # If init time results in week 2 forecast being in the next month, adjusts month to ensure the correct climo
        climo_month = init_time.month + 1
    elif init_time.day > 24 and init_time.month == 12: # same as above
        climo_month = 1
    z500_month = z500_climo.sel(month=climo_month).drop_vars('month', errors='ignore').squeeze(drop=True) # filters for desired climo
    u850_month = u850_climo.sel(month=climo_month).drop_vars('month', errors='ignore').squeeze(drop=True)

    z500 = z500 - z500_month # finds anomalies
    u850 = u850 - u850_month

    print("Error pos 4")

    temp_time = init_time - timedelta(days=1) # To be used if OISST data cannot be found for the current day.
    print(temp_time)

    print("Error pos 5")

    # Latest OISST SST data
    def downloadOISST(init_time):
        url = f'https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/v2.1/access/avhrr/{init_time.year}{init_time.month:02d}/oisst-avhrr-v02r01.{init_time.year}{init_time.month:02d}{init_time.day:02d}_preliminary.nc'
        print(f"Attempting download from: {url}")

        filename = os.path.join('SSTfiles', f'oisst_{init_time.year}{init_time.month:02d}{init_time.day:02d}.nc')

        try:
            wget.download(url, out=filename)
        except Exception as e:
            print(f"wget failed: {e}")
            import traceback
            traceback.print_exc()
            return None, False

        if not os.path.exists(filename):
            print("Download failed — file not found")
            return None, False

        if os.path.getsize(filename) < 10000:
            print(f"Downloaded file suspiciously small: {os.path.getsize(filename)} bytes")
            return None, False

        ds_SST, result = fo.process_OISST(filename)
        return ds_SST, result

    ds_SST, result = downloadOISST(init_time)

    print("Error pos 6")

    # Retry with previous day if failed
    if not result:
        print("Trying previous day...")
        try:
            ds_SST, result = downloadOISST(init_time - timedelta(days=1))
        except Exception as e:
            print(f"Retry also failed: {e}")
            ds_SST, result = None, False
        if not result: # trying another day back
            print("Trying previous day...")
            try:
                ds_SST, result = downloadOISST(init_time - timedelta(days=2))
            except Exception as e:
                print(f"Retry also failed: {e}")
                ds_SST, result = None, False

    sst_anom = ds_SST['anom'].squeeze().drop_vars(['time', 'zlev'], errors='ignore')
    sst = ds_SST['sst'].squeeze().drop_vars(['time', 'zlev'], errors='ignore') # dropping unnecessary variables to match with ECMWF forecasts

    print("Error pos 7")

    # ---------
    print(f"dims: {sst.dims}")
    print(f"coords: {list(sst.coords)}")
    print(f"dims: {sst_anom.dims}")
    print(f"coords: {list(sst_anom.coords)}")

    # aligning coordinates
    lat_vals = sst.lat.values
    lon_vals = sst.lon.values

    # Data alignment
    sst = xr.DataArray(
        sst.values,
        dims=['latitude', 'longitude'],
        coords={
            'latitude': lat_vals,
            'longitude': lon_vals
        }
    )

    sst_anom = xr.DataArray(
        sst_anom.values,
        dims=['latitude', 'longitude'],
        coords={
            'latitude': lat_vals,
            'longitude': lon_vals
        }
    )

    sst = sst.interp(
        latitude=z500.latitude,
        longitude=z500.longitude,
        method='linear'
    )
    sst_anom = sst_anom.interp(
        latitude=z500.latitude,
        longitude=z500.longitude,
        method='linear'
    )

    s = np.squeeze(sst.values)
    sa = np.squeeze(sst_anom.values)

    if z500.ndim == 3:
        print("Fixing z500 extra dimension")
        z500 = z500.isel(time=0) if 'time' in z500.dims else z500.isel(step=0)

    if u850.ndim == 3:
        print("Fixing u850 extra dimension")
        u850 = u850.isel(time=0) if 'time' in u850.dims else u850.isel(step=0)
    z = z500.values
    u = u850.values

    lat_array = z500.latitude.values
    lon_array = z500.longitude.values

    # More debugging, checking if shapes are aligned
    print(f"s shape: {s.shape}")
    print(f"sa shape: {sa.shape}")
    print(f"z shape: {z.shape}")
    print(f"u shape: {u.shape}")

    print("Error pos 8")

    X_list = []

    # normalises data for prediction, as training data was normalised
    z = (z - np.nanmean(z)) / np.nanstd(z)
    u = (u - np.nanmean(u)) / np.nanstd(u)
    sa = (sa - np.nanmean(sa)) / np.nanstd(sa)
    s = (s - np.nanmean(s)) / np.nanstd(s)

    # nans are 0 for model to see values everywhere
    z = np.nan_to_num(z, nan=0.0)
    u = np.nan_to_num(u, nan=0.0)
    sa = np.nan_to_num(sa, nan=0.0)
    s = np.nan_to_num(s, nan=0.0)

    print("Error pos 9")

    X_list.append(np.stack([sa, z, u], axis=-1))
    X = np.array(X_list, dtype=np.float32)

    print("Error pos 10")

    # applies same preprocessing as training
    X = np.clip(X, -5, 5)
    X = X[:, :360, :, :]
    X = X[:, ::3, ::3, :]

    print(f"Final X shape: {X.shape}")
    print("Error pos 11")

    return X, lat_array, lon_array, init_time

def download_forecast_data(init_time): # Downloads ECMWF forecast data which will be used for as a base for predicting probabilities.

    print(init_time)

    client = Client(source="ecmwf") # using ECMWF open-data

    output_filenames = []
    for i in range(168, 337, 24): # Hours 168 through 336 (Week-2), 24-hourly points averaged
        request = {
            "date": f'{init_time}',
            "stream": "oper", # hres model
            "type": "fc", #deterministic forecast
            "step": [i], # 7-14 day range
            "param": ["gh", "u"], #geopotential height and zonal wind
            "levelist": [850, 500], #850mb for zonal wind, 500mb for geopotential height
        }

        output_filename = os.path.join(f"forecastfiles", f"forecast_{init_time.year}{init_time.month:02d}{init_time.day:02d}{init_time.hour:02d}_step{i}.grib2")
        output_filenames.append(output_filename)

        if os.path.exists(output_filename): # checks if filename for init time exists. If not, download takes place, if yes, skip download
            print("Forecast file already exists, skipping download")
        else:
            # for attempt in range(max_retries):
            try:
                client.retrieve(request, output_filename)
                print(f"Downloaded forecast: {output_filename}")
                break
            except Exception as e:
                print(f"Attempt failed: {e}")

    X, lat_array, lon_array, init_time = prepare_forecast_input(output_filenames, init_time) # Prepares inputs in the above function
    return X, lat_array, lon_array, init_time # returns inputs to UI file which direct the inputs to probabilityprediction