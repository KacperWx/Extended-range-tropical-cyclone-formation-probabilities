import cdsapi
from ecmwf.datastores import Client
import xarray as xr
import dask
import eccodes
import cfgrib
import scipy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import subprocess
import time
import yaml
import zipfile
from pathlib import Path
from scipy.ndimage import maximum_filter, minimum_filter

import fileopening_processing as fo
import modeltrain as mtrain
import UI as ui
import forecasthandling as fh
import probabilityprediction as pp

global pressurelevel
global windspeedrequest
global anomalyrequest
global client

anomalyrequest = 'Yes' # Signal to use climo download request when prompted

# Preparing credentials to use the CDS API -----------
with open(f'CDScredentials.txt', 'r') as f:
    credentials = yaml.safe_load(f) # loading file with my credentials

url = credentials['url'] # assigning dict keys to standard variables
key = credentials['key']

print("Your connection details are available!\n")

# ----------------------------------------------
# Preparing client to use the CDS API -----------
def setup_cds_api():

    try:
        client = Client( #client setup
            url=os.getenv("ECMWF_DATASTORES_URL"),
            key=os.getenv("ECMWF_DATASTORES_KEY"),
        )
        client.check_authentication()
        print("Authentication with CDS Client successful")
    except Exception as e:
        print(e)
        print("Authentication with CDS Client not successful")
    return client

# ----------------------------------------------

def download_era5_data(filestosend, genesis_times, variable, is_climo=False, max_retries=3):
    # Download ERA5 data
    print("download_era5_data function started")


    print(f"Filestosend list check {filestosend}")

    def variablecheck(variable): # When looping through variables, specific pressure level and required dataset to access this variable at specific level is noted.
        if variable == 'geopotential':
            print("Variable: geopotential")
            pressurelevel = ["500"]
            dataset = "reanalysis-era5-pressure-levels"
        elif variable == 'u_component_of_wind':
            print("Variable: u_component_of_wind")
            pressurelevel = ["850"]
            dataset = "reanalysis-era5-pressure-levels"
        elif variable == 'sea_surface_temperature':
            print("Variable: SST")
            pressurelevel = None
            dataset = "reanalysis-era5-single-levels"

        return pressurelevel, dataset


    def requestfunction(dataset, variable, pressurelevel, years, months, days, times): # sets up the request with parameters for each variable; some entries are conditional based on the noted dataset.
        print("requestfunction function started")
        request = {
            "variable": variable,
            "year": years,
            "month": months,
            "data_format": "grib"
        }

        if dataset == "reanalysis-era5-land-monthly-means":
            request["product_type"] = "monthly_averaged_reanalysis"
            request["time"] = times

        elif dataset == "reanalysis-era5-land" or dataset == "reanalysis-era5-single-levels":
            request["product_type"] = "reanalysis"
            request["day"] = days
            request["time"] = times

        elif dataset == "reanalysis-era5-pressure-levels":
            request["product_type"] = "reanalysis"
            request["day"] = days
            request["time"] = times
            request["pressure_level"] = pressurelevel

        return request

    def downloadERA5final(dataset, request, output_filename, max_retries): # Attempts download data up to 3 tries, and performs file verification for every attempt.

        # Retry loop for downloading
        for attempt in range(max_retries):
            print("download 'for' loop started")
            try:
                print(f"Attempt {attempt + 1}: Downloading data...")

                if os.path.exists(output_filename):
                    os.remove(output_filename)
                    return

                # Download
                client.retrieve(dataset, request, output_filename)
                print("File retrieved?")

                if os.path.exists(output_filename) and os.path.getsize(output_filename) > 1000:
                    print(f"Successfully downloaded {os.path.getsize(output_filename)} bytes")

                    try:
                        with open(output_filename, 'rb') as f:
                            header = f.read(4)
                            print(f"File header: {header}")
                        return request
                    except Exception as e:
                        print(f"File verification failed: {e}")
                        continue
                else:
                    print(f"Download failed or file too small")
                    time.sleep(5)

            except Exception as e:
                print(f"Error on attempt {attempt + 1}: {e}")
                # time.sleep(5)

    # -----------------------------------

    request = {}

    if not is_climo: # Main analysis data
        # Organising and submitting timestamps by month
        for month in genesis_times.month.unique():
            output_filename = os.path.join("maindata", f"era5_data2_{variable}_{month}.grib")
            if output_filename not in filestosend: # if files are missing for a variable
                pressurelevel, dataset = variablecheck(variable) # get download parameters for this variable
                # print(f"genesis_times data in loop: {genesis_times}")

                mask = (genesis_times.month == month)
                filtered_times = genesis_times[mask] # gets time for the month being looped through

                years = sorted(filtered_times.year.unique().astype(str).tolist())
                months = sorted([f"{month:02d}"])
                days = sorted([f"{d:02d}" for d in filtered_times.day.unique()])
                time_str = sorted([f"{h:02d}:00" for h in filtered_times.hour.unique()])
                print("Timestamp Loop Inputs:")
                print(f"To verify: years are: {years}")
                print(f"To verify: months are: {months}")
                print(f"To verify: days are: {days}")
                print(f"To verify: hours are: {time_str}")
                request = requestfunction(dataset, variable, pressurelevel, years, months, days, time_str) # building request structure
                downloadERA5final(dataset, request, output_filename, max_retries) # client request sent and data retrieved
                filestosend.append(output_filename) # filename list builds ready for use when files are to be processed.
            else:
                print("All files exist!")
                pass

    # requesting climo values for variables 1991-2020
    if is_climo: # if data is not main analysis data
        output_filename = f'era5_climodata_{variable}' # files aren't as big so use of single file per variable is fine wrt to memory
        if anomalyrequest == 'Yes': #signal for climo download
            request = { #building request structure for climo request
                "variable": variable,
                "product_type": "monthly_averaged_reanalysis",
                "year": [
                    "1991", "1992", "1993",
                    "1994", "1995", "1996",
                    "1997", "1998", "1999",
                    "2000", "2001", "2002",
                    "2003", "2004", "2005",
                    "2006", "2007", "2008",
                    "2009", "2010", "2011",
                    "2012", "2013", "2014",
                    "2015", "2016", "2017",
                    "2018", "2019", "2020"],
                "month": [
                    "01", "02", "03",
                    "04", "05", "06",
                    "07", "08", "09",
                    "10", "11", "12"
                ],
                "time": ["00:00"],
                "data_format": "grib"
            }

            if dataset == "reanalysis-era5-pressure-levels": # conditional application of parameters based on dataset
                dataset = "reanalysis-era5-pressure-levels-monthly-means"
                request["pressure_level"] = pressurelevel
            elif dataset == "reanalysis-era5-land":
                dataset = "reanalysis-era5-land-monthly-means"
            elif dataset == "reanalysis-era5-single-levels":
                dataset = "reanalysis-era5-single-levels-monthly-means"

            downloadERA5final(dataset, request, output_filename, max_retries) #downloads data

    # --------------------------------------------

    return filestosend

# -----------------------------------
# ------------------------------------

# Data selection ---------------------

def ibtracs_prep(lon_min, lat_min, lon_max, lat_max):
        # IBTRACS preparation -----------------------

        df_ibtracs = pd.read_csv('ibtracs.ALL.list.v04r01.csv') # open csv file

        # Data formatting, ensuring consistent and easily accessible format
        df_ibtracs["LON"] = pd.to_numeric(df_ibtracs["LON"], errors='coerce')
        df_ibtracs["LAT"] = pd.to_numeric(df_ibtracs["LAT"], errors='coerce')
        df_ibtracs["USA_WIND"] = pd.to_numeric(df_ibtracs["USA_WIND"], errors='coerce')
        df_ibtracs["ISO_TIME"] = pd.to_datetime(df_ibtracs["ISO_TIME"], errors='coerce')

        df_ibtracs = df_ibtracs[
            (df_ibtracs["LON"] >= lon_min) & (df_ibtracs["LON"] <= lon_max) &
            (df_ibtracs["LAT"] >= lat_min) & (df_ibtracs["LAT"] <= lat_max) &
            (df_ibtracs["ISO_TIME"].notna()) &
            (df_ibtracs["ISO_TIME"].dt.hour.isin([0, 6, 12, 18])) &
            (df_ibtracs["ISO_TIME"].dt.year.isin([2024])) &
            (df_ibtracs["USA_AGENCY"].notna()) &
            (df_ibtracs["USA_WIND"].notna()) &
            (~df_ibtracs["USA_STATUS"].isin(['EX', 'MD', 'WV', 'LO', 'DB']))
            ].copy() # filtering for tropical cyclones

        genesis = (
            df_ibtracs.sort_values("ISO_TIME")
            .groupby("USA_ATCF_ID", as_index=False)
            .first()[["LAT", "LON", "USA_ATCF_ID", "ISO_TIME", "SEASON"]] # "ISO_TIME"
        ) # all of the above filters for the data of the first timestamp of each TC

        genesis = genesis.sort_values("ISO_TIME") # times are sorted in order
        genesis_times = pd.DatetimeIndex(genesis["ISO_TIME"].values) #times put in pandas datetime form for easier accessibility.

        print(f"genesis vars: {genesis.var}")
        print(f"genesis times: {genesis_times}")

        genesis_points = list(zip(genesis["LAT"], genesis["LON"], genesis["ISO_TIME"])) #zipped to be kept together and organised

        return genesis_points, genesis_times

    # Mass data download ---------

def datadownload(genesis_times, variables):

        dataReady_store = {}

        climoData_store = {}

        for variable in variables: # for each variable

            months = np.arange(1,13)
            filestosend = []

            for month in months:
                existingmaindatafile = os.path.join("maindata", f"era5_data2_{variable}_{month}.grib")
                if os.path.isfile(existingmaindatafile):
                    print(f"{variable} file for {month} exists.")

                    if fo.diagnose_file(existingmaindatafile) != 'grib':
                        print("File invalid. Deleting and redownloading")
                        os.remove(existingmaindatafile)
                    else:
                        filestosend.append(existingmaindatafile)

            filestosend = download_era5_data(filestosend, genesis_times, variable, is_climo=False)

            print("Heading into process_data")
            print("Validating files before opening...")
            valid_files = []
            corrupt_files = []
            print(f"Files in filestosend: {filestosend}")
            for f in filestosend:
                try:
                    test_ds = xr.open_dataset(
                        f,
                        engine='cfgrib',
                        backend_kwargs={'errors': 'raise', 'indexpath': ''},
                        decode_times=False
                    )
                    test_ds.close()
                    valid_files.append(f)
                    print(f"Valid: {f}")
                except Exception as e:
                    print(f"CORRUPT - removing: {f}, error: {e}")
                    corrupt_files.append(f)

                # Deletes corrupt files only after all are closed
                for f in corrupt_files:
                    try:
                        os.remove(f)
                        print(f"Deleted: {f}")
                    except PermissionError as e:
                        print(f"Could not delete {f}: {e} — delete manually and rerun")

                filestosend = valid_files
                print(f"Valid files to process: {len(filestosend)}")

            filestosend = valid_files
            print(f"Valid files to process: {len(filestosend)}")

            dataReady = fo.process_data(filestosend, initial=True)

            dataReady_store[variable] = dataReady

            if dataReady is None:
                print("Failed to process main data.")
                return

            if anomalyrequest == 'Yes':
                existingclimofile = os.path.join("Climodata", f"era5_climodata_{variable}.grib")
                if os.path.isfile(existingclimofile):
                    print(f"{variable} Climo file is already saved and will be reused")
                    climo_file = existingclimofile
                    pass
                else:
                    output_dir = "Climodata" if os.path.exists("Climodata") else "."
                    climo_file = os.path.join(output_dir, f"era5_climodata_{variable}.grib")

                    # Download climo data
                    download_era5_data(climo_file, genesis_times, variable, is_climo=True)

                climoData = fo.process_data([climo_file], initial=True)

                climoData_store[variable] = climoData

                if climoData is None:
                    print("Failed to process climatology data.")
                    return
                else:
                    print(f"Data range0: {float(dataReady.min()):.2f} to {float(dataReady.max()):.2f}")

            else:
                pass

        return dataReady_store,climoData_store

def dataHandling(dataReady_store,climoData_store,genesis_points):

        print("Handling Data")

        print(dataReady_store)
        print(f"Climo Data Store: {climoData_store}")

        z500_raw = dataReady_store["geopotential"]
        u850_raw = dataReady_store["u_component_of_wind"]
        sst_raw = dataReady_store["sea_surface_temperature"]

        z500_climo = climoData_store["geopotential"]
        u850_climo = climoData_store["u_component_of_wind"]
        sst_climo = climoData_store["sea_surface_temperature"]

        # Compute 30-year monthly mean for each calendar month with intended (shape: 12, 361, 720)
        z500_climo_monthly = z500_climo.groupby('time.month').mean(dim='time')
        u850_climo_monthly = u850_climo.groupby('time.month').mean(dim='time')
        sst_climo_monthly = sst_climo.groupby('time.month').mean(dim='time')

        # Subtracting the appropriate monthly mean from each timestep
        z500 = z500_raw.groupby('time.month') - z500_climo_monthly
        u850 = u850_raw.groupby('time.month') - u850_climo_monthly
        sst = sst_raw.groupby('time.month') - sst_climo_monthly

        print("Variable values after climo subtraction:")
        print(z500.values)
        print(u850.values)
        print(sst.values)

        print(f"Shapes: {sst.shape}, {z500.shape}, {u850.shape}")
        print(f'Data time example: {dataReady_store["geopotential"].time.values[0]}')

        # Diagnosing time, lat and lon alignments to solve previous assertion error below
        print("z500 times:", z500.time.values[:10])
        print("u850 times:", u850.time.values[:10])
        print("sst times:", sst.time.values[:10])

        print("z500 len:", len(z500.time))
        print("u850 len:", len(u850.time))
        print("sst len:", len(sst.time))

        # print("z500 longitude range:", z500.longitude.values[[0, -1]])
        # print("sst longitude range:", sst.longitude.values[[0, -1]])
        # print("z500 latitude range:", z500.latitude.values[[0, -1]])
        # print("sst latitude range:", sst.latitude.values[[0, -1]])
        # print("z500 longitude size:", z500.longitude.size)
        # print("sst longitude size:", sst.longitude.size)

        sst = sst.assign_coords(
            latitude=z500.latitude,
            longitude=z500.longitude
        )

        z500 = z500.assign_coords(time=z500.time.values.astype('datetime64[ns]'))
        u850 = u850.assign_coords(time=u850.time.values.astype('datetime64[ns]'))
        sst = sst.assign_coords(time=sst.time.values.astype('datetime64[ns]'))

        z500, u850, sst = xr.align(z500, u850, sst, join='inner') # to ensure same shape
        print("Times aligned via xr.align")

        print(f"z500 size after align: {z500.time.size}")
        print(f"u850 size after align: {u850.time.size}")
        print(f"sst size after align: {sst.time.size}")

        # Convert genesis times to numpy datetime64[ns] for consistency
        genesis_times_np = [(lat, lon, np.datetime64(g_time, 'ns'))
                            for lat, lon, g_time in genesis_points]

        print(f"ERA5 time values: {z500.time.values[:10]}")
        print(f"Genesis time values sample: {genesis_times_np[:5]}")

        X_list = []
        y_list = []

        times = np.unique(z500.time.values)
        times = np.sort(times)
        lat_array = z500.latitude.values
        lon_array = z500.longitude.values

        genesis_points = list(set(genesis_points))
        genesis_points = sorted(genesis_points, key=lambda x: x[2])

        print(f"\nNumber of unique times: {len(times)}")
        print(f"Number of genesis points: {len(genesis_points)}")

        def latlon_to_index(lat, lon, lat_array, lon_array):

            iy = np.abs(lat_array - lat).argmin()
            ix = np.abs(lon_array - lon).argmin()
            return iy, ix

        def add_gaussian(label, iy, ix, sigma=2): # to identify genesis areas in training
            y, x = np.meshgrid(np.arange(label.shape[0]), np.arange(label.shape[1]), indexing='ij')
            gaussian = np.exp(-((x - ix) ** 2 + (y - iy) ** 2) / (2 * sigma ** 2))
            return label + gaussian

        matching_genesis = []

        from collections import defaultdict
        genesis_time_dict = defaultdict(list)
        for lat, lon, g_time in genesis_points:
            genesis_time_dict[np.datetime64(g_time, 'ns')].append((lat, lon))

        for t in times:
            t_ns = t.astype('datetime64[ns]')

            z = z500.sel(time=t).values
            u = u850.sel(time=t).values
            s = sst.sel(time=t).values

            # normalise
            z = (z - np.nanmean(z)) / np.nanstd(z)
            u = (u - np.nanmean(u)) / np.nanstd(u)
            s = (s - np.nanmean(s)) / np.nanstd(s)

            # Assign values to NaNs
            s = np.nan_to_num(s, nan=0.0)

            X_t = np.stack([s, z, u], axis=-1)
            label = np.zeros(z.shape)

            if t_ns in genesis_time_dict:
                for lat, lon in genesis_time_dict[t_ns]:
                    lon_converted = lon + 180
                    iy, ix = latlon_to_index(lat, lon_converted, lat_array, lon_array)
                    print(f"    Grid indices: iy={iy}, ix={ix}")
                    print(f"    Grid values at that point: lat={lat_array[iy]:.1f}, lon={lon_array[ix]:.1f}")
                    label = add_gaussian(label, iy, ix)

                print(f"    Label max value after adding Gaussians: {label.max():.6f}")
                print(f"    Label min value: {label.min():.6f}")
                print(f"    Label sum: {label.sum():.6f}")

            y_t = np.expand_dims(label, axis=-1)

            X_list.append(X_t)
            y_list.append(y_t)

        X = np.array(X_list)
        y = np.array(y_list)

        print(f"X array: {X}")
        print(f"Y array: {y}")
        print(matching_genesis)

        print(f"\nMain debug section:")
        print(f"X shape: {X.shape}")
        print(f"y shape: {y.shape}")
        print(f"x min/x max: {np.min(X)}, {np.max(X)}")
        print(f"y min/y max: {np.min(y)}, {np.max(y)}")
        print(f"Number of matching genesis events: {len(matching_genesis)}")
        print(f"Matching events: {matching_genesis}")

        X = X.astype(np.float32)
        y = y.astype(np.float32)

        output_dir = "Numpy arrays (data for training)" if os.path.exists("Numpy arrays (data for training)") else "."
        np.save(os.path.join(output_dir, f"era5_array_X.npy"), X)
        np.save(os.path.join(output_dir, f"era5_array_y.npy"), y)

        return X, y

# ----------------------
# ----------------------

def main():
    # Main function

    global var_name
    global anomalyrequest

    ui.main(loadingcheck=True)

    lat_min = -90
    lat_max = 90
    lon_min = -180
    lon_max = 179

    variables = ["u_component_of_wind", "geopotential", "sea_surface_temperature"] # variables model to be trained on

    X_file = os.path.join("Numpy arrays (data for training)", "era5_array_X.npy")
    y_file = os.path.join("Numpy arrays (data for training)", "era5_array_y.npy")

    if not os.path.isfile(X_file) and not os.path.isfile(y_file): # If numpy file of processed data already exists
        # TC formation data
        genesis_points, genesis_times = ibtracs_prep(lon_min, lat_min, lon_max, lat_max)

        # Data download
        dataReady_store, climoData_store = datadownload(genesis_times, variables)

        # Data handling
        X, y = dataHandling(dataReady_store,climoData_store,genesis_points)
    else:
        print("Training data already exists, now moving to training...")

    model_file = os.path.join("Saved Model", "tc_genesis_model.keras")
    if os.path.isfile(model_file):
        print("Model file already exists, now activating UI...")
    else:
        if not os.path.isfile(X_file) and not os.path.isfile(y_file):
            mtrain.modelprep(X, y)
        else:
            mtrain.modelprep(X=np.load(X_file, mmap_mode='r'), y=np.load(y_file, mmap_mode='r'))

    ui.main(loadingcheck=False)

if __name__ == "__main__":
    client = setup_cds_api()
    main()
