from modeltrain import weighted_bce
from tensorflow.keras.models import load_model
from datetime import timedelta

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from shapely.geometry import Point
from shapely.prepared import prep

def createprobabilities(X_forecast, times, lat_array, lon_array):
    from scipy.ndimage import gaussian_filter
    import numpy as np

    def postprocess_genesis(pred, lat_array):
        pred = pred.copy()

        # latitude filter
        lat_mask = (np.abs(lat_array) >= 5) & (np.abs(lat_array) <= 25)
        print(pred.shape, lat_array.shape)

        # normalise
        pred = (pred - pred.min()) / (pred.max() - pred.min() + 1e-6)

        # applies mask
        pred[~lat_mask, :] = 0

        # renormalises inside valid region
        if np.any(lat_mask):
            valid = pred[lat_mask, :]
            min_val = valid.min()
            max_val = valid.max()
            pred[lat_mask, :] = (valid - min_val) / (max_val - min_val + 1e-6)

        return pred

    def get_basin_masks(lat, lon):
        LAT, LON = np.meshgrid(lat, lon, indexing='ij')

        basins = {}

        # North Atlantic
        basins["atlantic"] = (
                (LAT >= 0) & (LAT <= 30) &
                (LON >= -100) & (LON <= -10)
        )

        # East Pacific
        basins["east_pacific"] = (
                (LAT >= 0) & (LAT <= 30) &
                (LON >= -140) & (LON <= -80)
        )
        basins["central_pacific"] = (
                (LAT >= 0) & (LAT <= 30) &
                (LON >= -180) & (LON <= -140)
        )

        # West Pacific
        basins["west_pacific"] = (
                (LAT >= 0) & (LAT <= 30) &
                (LON >= 100) & (LON <= 180)
        )

        # North Indian
        basins["arabian_sea"] = (
                (LAT >= 0) & (LAT <= 25) &
                (LON >= 40) & (LON <= 80)
        )
        basins["bay_of_bengal"] = (
                (LAT >= 0) & (LAT <= 25) &
                (LON >= 80) & (LON <= 100)
        )

        # southern hemisphere
        basins["shem"] = (
                (LAT >= -30) & (LAT <= 0) &
                (LON > -180) & (LON <= -120) &
                (LON >= 30) & (LON <= 180)
        )

        return basins

    def create_land_mask(lat_array, lon_array): # Filters out probability values overland, as tropical cyclones do not typically form over land
        land_feature = cfeature.NaturalEarthFeature( # collecting land
            'physical', 'land', '110m'
        )

        land_geoms = list(land_feature.geometries())
        prepared_land = [prep(geom) for geom in land_geoms] # all land

        mask = np.zeros((len(lat_array), len(lon_array)), dtype=bool)

        for i, lat in enumerate(lat_array):
            for j, lon in enumerate(lon_array):
                point = Point(lon, lat)
                if any(geom.intersects(point) for geom in prepared_land):
                    mask[i, j] = True # masks for every latitude/longitude point that is over land shapes

        return mask

    def get_seasonal_weights(month):
        weights = { # standard weights for when not specified again
            "atlantic": 0.5,
            "east_pacific": 0.5,
            "west_pacific": 0.3,
            "arabian sea": 0.2,
            "bay_of_bengal": 0.3,
        }

        if month in [1, 2, 3, 4, 11, 12]: # southern hemisphere season
            weights["shem"] = 1.0
        elif month in [5, 6, 7, 8, 9, 10]:
            weights["shem"] = 0.05

        if month in [1, 2, 3, 4, 5, 12]: # off-season northern hemisphere
            weights["atlantic"] = 0.05
            weights["central_pacific"] = 0.05
            weights["east_pacific"] = 0.05

        if month in [8, 9, 10]:  # peak Atlantic
            weights["atlantic"] = 0.8
            weights["east_pacific"] = 1.0
            weights["central_pacific"] = 0.3

        if month in [5]:  # pre-monsoon India and start of east pacific season
            weights["arabian_sea"] = 0.75
            weights["bay_of_bengal"] = 1.0
            weights["west_pacific"] = 0.9
            weights["east_pacific"] = 0.6

        if month in [10, 11]:  # post-monsoon India
            weights["arabian_sea"] = 0.7
            weights["bay_of_bengal"] = 1.0
            weights["west_pacific"] = 0.9

        if month in [6, 7, 8, 9]:  # WPAC active season
            weights["west_pacific"] = 1.0

        return weights

    def apply_basin_weighting(pred, lat_array, lon_array, month):
        basins = get_basin_masks(lat_array, lon_array) # Applies boundaries for each basin to provide weighting locally
        weights = get_seasonal_weights(month) # manual post-processing weights of probabilities to amplify or deamplify signals where necessary depending on time of year

        weighted = np.zeros_like(pred)

        for name, mask in basins.items():
            weighted += pred * mask * weights[name] # calculated weighted probs looped across each basin

        return weighted

    # Load model
    model = load_model("Saved Model/tc_genesis_model.keras", custom_objects={'weighted_bce': weighted_bce}) # load model for prediction

    # Predict
    y_pred = model.predict(X_forecast) # get probabilities

    lat_array_ds = lat_array[:360:3]
    lon_array_ds = lon_array[::3]

    print(f"Prediction shape: {y_pred.shape}")
    print(f"Range: {y_pred.min():.4f} to {y_pred.max():.4f}")

    times = times + timedelta(weeks=2) # valid time

    threshold = 0.3
    processed_all = np.zeros_like(y_pred[..., 0])

    land_mask = create_land_mask(lat_array_ds, lon_array_ds - 180) # mask applied to probabilities

    for i in range(y_pred.shape[0]): #looped through all lats/lon in prediction grid, applying manual post-processing
        pred_map = y_pred[i,:,:,0]

        processed_map = postprocess_genesis(pred_map, lat_array_ds)

        # Smoothing
        processed_map = apply_basin_weighting(processed_map, lat_array_ds, lon_array_ds - 180, times.month) # applies manual weights
        processed_map = gaussian_filter(processed_map, sigma=2.5) # smoothens to depict uncertainty

        processed_map[land_mask] = 0

        if processed_map.max() > threshold:
            iy, ix = np.unravel_index(processed_map.argmax(), processed_map.shape)

            lat_idx = int(iy * len(lat_array) / processed_map.shape[0])
            lon_idx = int(ix * len(lon_array) / processed_map.shape[1])

            lat = lat_array[lat_idx]
            lon = lon_array[lon_idx]

            processed_all[i] = processed_map

            print(f"{times}: peak {processed_map.max():.3f} at lat={lat:.1f}, lon={lon:.1f}") # info on results

    # Normalising for final time to prepare reasonable values
    clipped_pred_map = np.clip(processed_all, 0.0, 0.5)
    clipped_pred_map = (processed_all - 0.0) / (0.5 - 0.0)

    return X_forecast, y_pred, clipped_pred_map, lat_array_ds, lon_array_ds

def prediction_init(X, init_time, lat_array, lon_array):
    times = init_time

    X_forecast, y_pred, processed, lat_array_ds, lon_array_ds = createprobabilities(X, times, lat_array, lon_array)

    return X, y_pred, times, processed, lat_array_ds, lon_array_ds
