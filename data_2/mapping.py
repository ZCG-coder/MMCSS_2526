import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
from rasterio.features import rasterize
from rasterio.transform import from_origin
from scipy.spatial import cKDTree

elev_gml_path = "data_2/gml/ELEVSYMBOL.gml"  # spot heights
rfz_path = "data_2/rfz.geojson"
buildings_path = "data_2/buildings.geojson"

# ---------------------------
# 1) Read inputs
# ---------------------------
buildings = gpd.read_file(buildings_path)
elev = gpd.read_file(elev_gml_path)
rfz = gpd.read_file(rfz_path)

# ---------------------------
# 2) Harmonize CRS
# ---------------------------
working_crs = elev.crs if elev.crs is not None else buildings.crs
if working_crs is None:
    raise ValueError("No CRS found in elevation or buildings data.")

elev = elev.to_crs(working_crs)
rfz = rfz.to_crs(working_crs)
buildings = buildings.to_crs(working_crs)

# ---------------------------
# 3) Building obstacle MSL (TopHeight is already absolute MSL)
# ---------------------------
TOPCOL = "TopHeight"
if TOPCOL not in buildings.columns:
    raise ValueError(
        f"Expected '{TOPCOL}' in buildings columns: {list(buildings.columns)}"
    )

buildings[TOPCOL] = gpd.pd.to_numeric(buildings[TOPCOL], errors="coerce")
buildings_ok = buildings[buildings[TOPCOL].notnull()].copy()

C_build = 10.0  # extra conservative margin above building tops (meters)
buildings_ok["obs_msl"] = buildings_ok[TOPCOL] + C_build

# ---------------------------
# 4) Spot heights (ground) preparation
# ---------------------------
ZCOL = "HEIGHT"  # your ELEVSYMBOL.gml attribute
if ZCOL not in elev.columns:
    raise ValueError(f"Expected '{ZCOL}' in elev columns: {list(elev.columns)}")

elev[ZCOL] = gpd.pd.to_numeric(elev[ZCOL], errors="coerce")
spots = elev[elev[ZCOL].notnull()].copy()
spots = spots[spots.geometry.notnull()].copy()
spots = spots.explode(ignore_index=True)

if len(spots) < 1:
    raise ValueError("Need at least 1 spot height point to interpolate.")

# ---------------------------
# 5) Define raster grid
# ---------------------------
res = 30.0  # meters per pixel (your initial DEM-like resolution)

# Cover both spots and buildings
minx1, miny1, maxx1, maxy1 = spots.total_bounds
if len(buildings_ok):
    minx2, miny2, maxx2, maxy2 = buildings_ok.total_bounds
else:
    minx2, miny2, maxx2, maxy2 = minx1, miny1, maxx1, maxy1

minx = min(minx1, minx2)
miny = min(miny1, miny2)
maxx = max(maxx1, maxx2)
maxy = max(maxy1, maxy2)

pad = 0.0
minx -= pad
miny -= pad
maxx += pad
maxy += pad

width = int(np.ceil((maxx - minx) / res))
height = int(np.ceil((maxy - miny) / res))
transform = from_origin(minx, maxy, res, res)

# Grid cell centers
xs = minx + (np.arange(width) + 0.5) * res
ys = maxy - (np.arange(height) + 0.5) * res
xx, yy = np.meshgrid(xs, ys)
grid_pts = np.c_[xx.ravel(), yy.ravel()]

# ---------------------------
# 6) Nearest-neighbor interpolation (conservative, blocky)
# ---------------------------
xy = np.c_[spots.geometry.x.values, spots.geometry.y.values]
z = spots[ZCOL].astype("float64").values
tree = cKDTree(xy)

# For each grid cell, take nearest spot height
dist, idx = tree.query(grid_pts, k=1, workers=-1)
ground_raster = z[idx].reshape((height, width)).astype("float32")

# Optional: add a global conservative margin to ground surface
# (this is your "we treat mountains as walls / upper envelope-ish" knob)
M_ground = 10.0  # meters; set e.g. 50.0 / 100.0 if you want to be conservative
ground_raster = ground_raster + np.float32(M_ground)

from rasterio.features import rasterize

try:
    from rasterio.enums import MergeAlg

    merge_alg = MergeAlg.max
except Exception:
    merge_alg = None

if len(buildings_ok):
    shapes = [
        (geom, float(val))
        for geom, val in zip(buildings_ok.geometry, buildings_ok["obs_msl"])
    ]

    if merge_alg is not None:
        building_raster = rasterize(
            shapes=shapes,
            out_shape=(height, width),
            transform=transform,
            fill=np.nan,
            all_touched=True,
            dtype="float32",
            merge_alg=merge_alg,  # key: take max when overlaps happen
        )
    else:
        # Fallback: still one pass, but overlaps may be "last one wins"
        building_raster = rasterize(
            shapes=shapes,
            out_shape=(height, width),
            transform=transform,
            fill=np.nan,
            all_touched=True,
            dtype="float32",
        )
else:
    building_raster = np.full((height, width), np.nan, dtype="float32")
# ---------------------------
# 8) Final obstacle elevation map
# ---------------------------
obstacle_raster = np.fmax(ground_raster, building_raster)

# ---------------------------
# 9) RFZ mask on cells + apply mask
#     rfz_mask == 1  => cell is inside RFZ (forbidden)
# ---------------------------
if len(rfz):
    rfz_shapes = [(geom, 1) for geom in rfz.geometry if geom is not None]
    rfz_mask = rasterize(
        shapes=rfz_shapes,
        out_shape=(height, width),
        transform=transform,
        fill=0,
        all_touched=True,  # conservative: any touched pixel is considered inside RFZ
        dtype="uint8",
        # merge_alg removed: not available in your rasterio
    ).astype(bool)
else:
    rfz_mask = np.zeros((height, width), dtype=bool)

# Apply the mask: set forbidden cells to NaN (so they won't be used / can be shown as blank)
obstacle_masked = obstacle_raster.copy()
obstacle_masked[rfz_mask] = np.nan

# ---------------------------
# 10) Visualize: obstacle map before/after masking + show mask
# ---------------------------

plt.figure()
plt.imshow(obstacle_raster, cmap="terrain")
plt.title("Obstacle elevation (unmasked)")
plt.colorbar(fraction=0.046, pad=0.04, label="Elevation from HKPD (m)")

plt.savefig("data_2/export/obstacleel.svg")

plt.figure()
plt.imshow(obstacle_masked, cmap="terrain")
plt.title("Obstacle elevation (RFZ masked to NaN)")
plt.colorbar(fraction=0.046, pad=0.04, label="Elevation from HKPD (m)")

plt.savefig("data_2/export/obstacleel_masked.svg")

# ---------------------------------------------------------------------
# After you have computed:
#   obstacle_raster (max of ground + buildings)
#   rfz_mask        (True inside RFZ)
# create ONE final map where RFZ cells are set to a huge "wall" height.
# ---------------------------------------------------------------------

RFZ_WALL_M = np.float32(1e6)  # "infinite" height in meters MSL

# Single final map for routing (ground/buildings everywhere, RFZ = wall)
final_obstacle_map = obstacle_raster.copy().astype("float32")
final_obstacle_map[rfz_mask] = RFZ_WALL_M

# ---------------------------------------------------------------------
# Export this single final map (compute once, reuse later)
# ---------------------------------------------------------------------
import os

import rasterio

out_dir = "data_2/derived"
os.makedirs(out_dir, exist_ok=True)

final_tif = os.path.join(out_dir, f"final_obstacle_with_rfz_wall_res{int(res)}m.tif")

profile = {
    "driver": "GTiff",
    "height": height,
    "width": width,
    "count": 1,
    "dtype": "float32",
    "crs": working_crs,
    "transform": transform,
    "compress": "deflate",
    "predictor": 2,
    "tiled": True,
    "blockxsize": 256,
    "blockysize": 256,
    # keep nodata as NaN for any future optional masking; not used for RFZ now
    "nodata": np.float32(np.nan),
}

with rasterio.open(final_tif, "w", **profile) as dst:
    dst.write(final_obstacle_map, 1)

print("Saved single final routing surface:")
print(" -", final_tif)
