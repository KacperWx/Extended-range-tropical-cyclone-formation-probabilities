import numpy as np
import xarray as xr
import netCDF4 as nc
import subprocess
import os
import zipfile
import pandas as pd

def diagnose_file(filename):
    # Diagnose file format and content
    print(f"\nFile Diagnostics for {filename}")

    if not os.path.exists(filename):
        print("File does not exist!")
        return False

    file_size = os.path.getsize(filename)
    print(f"File size: {file_size} bytes")

    if file_size == 0:
        print("File is empty!")
        return False

    try:
        with open(filename, 'rb') as f:
            header = f.read(16)
            print(f"First 16 bytes: {header}")
            print(f"As hex: {header.hex()}")

            if header.startswith(b'GRIB'):
                print("Looks like a GRIB file")
                return 'grib'
            elif header.startswith(b'\x89HDF') or header.startswith(b'CDF'):
                print("Looks like a NetCDF/HDF file")
                return 'netcdf'
            elif header.startswith(b'PK\x03\x04') or header.startswith(b'PK\x05\x06'):
                print("Looks like a ZIP file")
                return 'zip'
            else:
                print("Unknown file format")
                f.seek(0)
                try:
                    text_content = f.read(500).decode('utf-8', errors='ignore')
                    if 'error' in text_content.lower() or 'exception' in text_content.lower():
                        print("File appears to contain an error message:")
                        print(text_content[:200])
                except:
                    pass
                return False

    except Exception as e:
        print(f"Error reading file: {e}")
        return False

def extract_from_zip(zip_filename, extract_dir):
    # Extract files from ZIP archive and return the data file path.
    try:
        with zipfile.ZipFile(zip_filename, 'r') as zip_ref:
            file_list = zip_ref.namelist()
            print(f"ZIP contents: {file_list}")

            # Extract all files
            zip_ref.extractall(extract_dir)

            for filename in file_list:
                file_path = os.path.join(extract_dir, filename)
                if filename.lower().endswith(('.grib', '.grb', '.nc', '.netcdf')):
                    print(f"Found data file: {filename}")
                    return file_path

            largest_file = max(file_list, key=lambda x: os.path.getsize(os.path.join(extract_dir, x)))
            print(f"Using largest file: {largest_file}")
            return os.path.join(extract_dir, largest_file)

    except Exception as e:
        print(f"Error extracting ZIP: {e}")
        return None

def find_best_variable(ds, preferred_variables=None):
    # Find the best variable to use from the dataset.
    available_vars = list(ds.data_vars.keys())
    print(f"Available variables: {available_vars}")

    if not available_vars:
        raise ValueError("No data variables found in dataset")

    if preferred_variables:
        for pref_var in preferred_variables:
            for var in available_vars:
                if pref_var.lower() in var.lower() or var.lower() in pref_var.lower():
                    print(f"Found matching variable: '{var}' for preference '{pref_var}'")
                    return var

    selected_var = available_vars[0]
    print(f"Using first available variable: '{selected_var}'")
    return selected_var

def process_data(filenames, initial):
    # Process ERA5 data

    for filename in filenames:

        file_format = diagnose_file(filename)
        if not file_format:
            return None, None, None

    actual_data_files = filenames
    if file_format == 'zip':
        print("Extracting ZIP file...")
        extract_dir = os.path.dirname(filenames)
        actual_data_file = extract_from_zip(filenames, extract_dir)
        if actual_data_file is None:
            print("Failed to extract data from ZIP file")
            return None, None, None

        file_format = diagnose_file(actual_data_file)
        if not file_format:
            return None, None, None

    print("Opening dataset...")

    engine = 'cfgrib' # to open grib files

    print(f"File before opening dataset: {actual_data_files}")

    ds = None
    try:
        print(f"Trying engine: {engine}")
        if engine == 'cfgrib':
            ds = xr.open_mfdataset(actual_data_files, engine=engine,
                                   combine='nested',
                                   concat_dim='step',
                                 backend_kwargs={'errors': 'raise', 'indexpath': ''},
                                 decode_times=False,)
        else:
            ds = xr.open_mfdataset(actual_data_files, engine=engine,
                                   combine='nested',
                                   concat_dim='step',
                                 decode_times=False,)
        print(f"Successfully opened and loaded with {engine} engine")
    except Exception as e:
        print(f"Failed with {engine}: {str(e)[:150]}...")

    if ds is None:
        print("Engines failed. Trying without specifying engine...")
        try:
            ds = xr.open_dataset(actual_data_files)
        except Exception as e:
            print(f"Final attempt failed: {e}")
            return None, None, None

    if 'time' in ds.coords or 'time' in ds.dims:
        time_val_raw = ds['time'].values
        print(f"Time dtype: {ds['time'].dtype}")
        print(f"Time attrs: {ds['time'].attrs}")
        print(f"Time ndim: {time_val_raw.ndim}")
        print(f"Time sample: {time_val_raw if time_val_raw.ndim == 0 else time_val_raw[:5]}")

        # Decodes times
        try:
            units = ds['time'].attrs.get('units', 'seconds since 1970-01-01T00:00:00')
            raw = ds['time'].values
            if 'seconds since' in units:
                epoch = pd.Timestamp(units.replace('seconds since ', '').strip())
                decoded = epoch + pd.Timedelta(seconds=int(raw)) if raw.ndim == 0 else pd.DatetimeIndex(
                    [epoch + pd.Timedelta(seconds=int(v)) for v in raw.flat])
            elif 'hours since' in units:
                epoch = pd.Timestamp(units.replace('hours since ', '').strip())
                decoded = epoch + pd.Timedelta(hours=int(raw)) if raw.ndim == 0 else pd.DatetimeIndex(
                    [epoch + pd.Timedelta(hours=int(v)) for v in raw.flat])
            else:
                decoded = pd.to_datetime(raw)
            ds = ds.assign_coords(time=decoded)
            print(f"Decoded time: {decoded}")
        except Exception as e:
            print(f"Time decoding failed: {e}")
    else:
        print("No time coordinate found in dataset")

    print(f"Successfully opened and loaded with {engine} engine")
    print(f"Variables: {list(ds.data_vars.keys())}")
    print(f"Coords: {list(ds.coords.keys())}")
    print(f"Dims: {dict(ds.dims)}")

    ds = ds.isel(latitude=slice(None, None, 2), longitude=slice(None, None, 2))
    print(ds.values)

    # Find best variable for initial data
    if initial == True:
        var_name = find_best_variable(ds,)
        dataReady = ds[var_name]
        print(f"Data range in process_data: {float(dataReady.min()):.2f} to {float(dataReady.max()):.2f}")
    else:
        dataReady = ds

    return dataReady

def process_OISST(filename): # Opens SST data, called in forecasthandling
    try:
        ds_SST = xr.open_dataset(filename)
        # To support programming later
        print(f"OISST variables: {list(ds_SST.data_vars)}")
        print(f"OISST dims: {dict(ds_SST.dims)}")
        print(f"OISST sample: {ds_SST}")
    except Exception as e:
        print(f"Direct open failed: {e}")
        import traceback
        traceback.print_exc()
        return None, False

    ds_SST = ds_SST.isel(lat=slice(None, None, 2), lon=slice(None, None, 2)) # downscaling by half like with ERA5 training data and real-time ECMWF forecast data

    # analysing format and patterns to check for issues
    print(f"SST dataset: {ds_SST}")
    print(f"ds_SST type: {type(ds_SST)}")
    print(f"SST dims: {dict(ds_SST.dims)}")

    return ds_SST, True
