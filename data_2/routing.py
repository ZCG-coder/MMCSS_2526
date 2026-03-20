import glob
import os

import geopandas as gpd
import matplotlib.patheffects as PathEffects
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import shapes as rio_shapes
from rasterio.transform import rowcol
from shapely.geometry import shape

# -----------------------
# Inputs
# -----------------------
buildings_path = "data_2/buildings.geojson"
final_tif = "data_2/derived/final_obstacle_with_rfz_wall_res30m.tif"
TOPCOL = "TopHeight"
RFZ_WALL_M = 1e6  # must match what you wrote into the final obstacle map

# Folder that contains your targets (uuid-named .json files)
VISIT_DIR = "data_2/targets/organized"
VISIT_GLOB = os.path.join(VISIT_DIR, "*.json")

# Coverage radius (meters)
COVERAGE_R_M = 15000.0

# Origins (lon, lat) in EPSG:4326
origins = [
    ("333 Java Road, North Point", 114.208345, 22.292170),
    ("130 Hennessy Road, Wan Chai", 114.172800, 22.277140),
    ("11 Hoi Ting Road, Yau Ma Tei", 114.1611528, 22.3133717),
    ("38 Pier Road, Central", 114.155024, 22.286587),
    ("3 Pik Fung Road, Fanling", 114.138276, 22.494580),
    ("1 Sheung Wo Che Road, Sha Tin", 114.1868988, 22.3855247),
    ("34 Chan Man Street, Sai Kung", 114.2721408, 22.3822716),
    ("1 Ting Kok Road, Tai Po, New Territories", 114.1643734, 22.4508456),
    ("174-208 Castle Peak Road, Tsuen Wan", 114.1187603, 22.3725982),
    ("38 Sai Lau Kok Road, Tsuen Wan", 114.1153388, 22.3744696),
    ("1 Tuen Hi Road, Tuen Mun", 113.9756601, 22.3903651),
    ("2 Kiu Lok Square, Yuen Long, New Territories", 114.0266686, 22.4456058),
    ("2 Yuen Ching Road, Yuen Long", 114.0376516, 22.4431843),
]


# -----------------------
# Helpers
# -----------------------
def sample_cell(arr, transform, x, y):
    r, c = rowcol(transform, x, y)
    if r < 0 or c < 0 or r >= arr.shape[0] or c >= arr.shape[1]:
        return np.nan
    return float(arr[r, c])


def polygonize_rfz_union(obstacle, transform, wall_value):
    """
    Convert RFZ wall cells (obstacle >= wall_value) into a single unioned polygon.
    Returns shapely geometry (can be MultiPolygon) or None if no RFZ cells.
    """
    rfz_mask = np.isfinite(obstacle) & (obstacle >= wall_value)
    if not np.any(rfz_mask):
        return None

    geoms = []
    for geom_mapping, val in rio_shapes(
        rfz_mask.astype("uint8"), mask=rfz_mask, transform=transform
    ):
        if val == 1:
            geoms.append(shape(geom_mapping))

    if not geoms:
        return None

    # union via GeoSeries (handles MultiPolygons safely)
    return gpd.GeoSeries(geoms).unary_union


# -----------------------
# Load raster (for CRS + background + obstacle sampling)
# -----------------------
with rasterio.open(final_tif) as src:
    raster_crs = src.crs
    transform = src.transform
    extent = (src.bounds.left, src.bounds.right, src.bounds.bottom, src.bounds.top)
    obstacle = src.read(1).astype("float32")

# -----------------------
# Load visit polygons (geojson files), reproject to raster CRS
# -----------------------
json_paths = sorted(glob.glob(VISIT_GLOB))
if not json_paths:
    raise FileNotFoundError(f"No .json files found matching: {VISIT_GLOB}")

visit_gdfs = []
for p in json_paths:
    try:
        g = gpd.read_file(p)
    except Exception as e:
        print(f"Skipping unreadable file: {p} ({e})")
        continue

    if g.crs is None:
        raise ValueError(f"GeoJSON has no CRS: {p}")

    g = g.to_crs(raster_crs)
    uuid = os.path.splitext(os.path.basename(p))[0]
    g["uuid"] = uuid
    g["uuid6"] = uuid[:6]
    visit_gdfs.append(g)

if not visit_gdfs:
    raise ValueError("No valid GeoJSON targets were loaded (all files failed to read).")

visit_areas_all = gpd.GeoDataFrame(
    pd.concat(visit_gdfs, ignore_index=True), crs=raster_crs
)

# -----------------------
# Origins GeoDataFrame and projection to raster CRS
# -----------------------
df = pd.DataFrame(origins, columns=["name", "lon", "lat"])
orig_gdf = gpd.GeoDataFrame(
    df,
    geometry=gpd.points_from_xy(df["lon"], df["lat"]),
    crs="EPSG:4326",
).to_crs(raster_crs)

# -----------------------
# Buildings: load and project to raster CRS (optional; kept from your script)
# -----------------------
bld = gpd.read_file(buildings_path).to_crs(raster_crs)
if TOPCOL not in bld.columns:
    raise ValueError(
        f"'{TOPCOL}' not found in buildings file. Columns: {list(bld.columns)}"
    )
bld[TOPCOL] = pd.to_numeric(bld[TOPCOL], errors="coerce")
bld = bld[bld[TOPCOL].notnull() & bld.geometry.notnull()].copy()

joined = gpd.sjoin(
    orig_gdf,
    bld[[TOPCOL, "geometry"]],
    how="left",
    predicate="intersects",
).rename(columns={TOPCOL: "origin_building_top_msl"})

joined = joined.groupby(["name", "lon", "lat"], as_index=False).agg(
    {"geometry": "first", "origin_building_top_msl": "max"}
)
joined = gpd.GeoDataFrame(joined, geometry="geometry", crs=raster_crs)

# -----------------------
# Sample final obstacle map at each origin (RFZ check)
# -----------------------
joined["origin_obstacle_msl"] = [
    sample_cell(obstacle, transform, pt.x, pt.y) for pt in joined.geometry
]
joined["origin_in_rfz"] = joined["origin_obstacle_msl"] >= RFZ_WALL_M

# Export origins table
os.makedirs("data_2/derived", exist_ok=True)
joined.drop(columns="geometry")[
    [
        "name",
        "lat",
        "lon",
        "origin_building_top_msl",
        "origin_obstacle_msl",
        "origin_in_rfz",
    ]
].to_excel("data_2/derived/origins.xlsx", index=False)

# -----------------------
# Make 15 km coverage circles around each valid origin (in raster CRS units)
# -----------------------
valid_origins = joined[~joined["origin_in_rfz"]].copy()
if len(valid_origins) == 0:
    raise ValueError(
        "No valid origins (all origins are in RFZ). Cannot compute reachability."
    )

coverage_zones = valid_origins.copy()
coverage_zones["geometry"] = coverage_zones.geometry.buffer(COVERAGE_R_M)

coverage_zones["zone_id"] = (
    coverage_zones["name"]
    .str.replace(r"[^A-Za-z0-9]+", "", regex=True)
    .str[:3]
    .str.upper()
)

coverage_union = coverage_zones.geometry.unary_union

# -----------------------
# STRICT target filtering
# Remove target if ANY point is outside reach OR ANY point is in RFZ
#   - outside reach: target polygon NOT fully within coverage_union
#   - in RFZ: target polygon intersects rfz_union (polygonized from wall cells)
# -----------------------
targets = (
    visit_areas_all[["uuid", "uuid6", "geometry"]]
    .dissolve(by="uuid", as_index=False)
    .copy()
)

targets["fully_in_reach"] = targets.geometry.within(coverage_union)

rfz_union = polygonize_rfz_union(obstacle, transform, RFZ_WALL_M)
targets["touches_rfz"] = (
    False if rfz_union is None else targets.geometry.intersects(rfz_union)
)

targets_valid = targets[targets["fully_in_reach"] & (~targets["touches_rfz"])].copy()
targets_valid["label_point"] = targets_valid.geometry.representative_point()

n_total = len(targets)
n_not_fully_in_reach = int((~targets["fully_in_reach"]).sum())
n_touches_rfz = int(targets["touches_rfz"].sum())
n_removed_total = n_total - len(targets_valid)

print("\n--- Target filtering summary (STRICT) ---")
print("Total targets (unique uuid):", n_total)
print("Removed (any point outside reach):", n_not_fully_in_reach)
print("Removed (any intersection with RFZ):", n_touches_rfz)
print("Kept (valid):", len(targets_valid))
print("Removed (total):", n_removed_total)

# For plotting areas: keep only features whose uuid is valid
valid_uuid_set = set(targets_valid["uuid"].tolist())
visit_areas = visit_areas_all[visit_areas_all["uuid"].isin(valid_uuid_set)].copy()

# Export targets tables
targets_valid.drop(columns="geometry").assign(
    x=targets_valid["label_point"].x,
    y=targets_valid["label_point"].y,
).drop(columns=["label_point"]).to_excel(
    "data_2/derived/targets_valid.xlsx", index=False
)

targets.drop(columns="geometry").to_excel(
    "data_2/derived/targets_all_with_flags.xlsx", index=False
)

# -----------------------
# Plot
# -----------------------
finite = obstacle[np.isfinite(obstacle) & (obstacle < RFZ_WALL_M)]
if finite.size:
    vmin = float(np.percentile(finite, 1))
    vmax = float(np.percentile(finite, 99))
else:
    vmin, vmax = 0.0, 1.0

fig, ax = plt.subplots(1, 1, figsize=(12, 10))

im = ax.imshow(
    obstacle, extent=extent, cmap="terrain", vmin=vmin, vmax=vmax, origin="upper"
)
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Elevation from HKPD (m)")

# Visit areas (VALID ONLY)
visit_areas.plot(
    ax=ax,
    facecolor="tab:green",
    edgecolor="tab:green",
    linewidth=0.8,
    alpha=0.25,
    zorder=3,
    label=f"Visit areas (valid): {len(targets_valid)} / {n_total}",
)

# Label each VALID target (uuid6)
for _, row in targets_valid.iterrows():
    pt = row["label_point"]
    txt = ax.annotate(
        row["uuid6"],
        (pt.x, pt.y),
        xytext=(2, 2),
        textcoords="offset points",
        fontsize=7,
        color="tab:green",
        weight="bold",
        zorder=4,
    )
    txt.set_path_effects([PathEffects.withStroke(linewidth=3, foreground="w")])

# Coverage zones
coverage_zones.plot(
    ax=ax,
    facecolor="tab:orange",
    edgecolor="tab:orange",
    linewidth=1.8,
    alpha=0.05,
    zorder=4,
    label="15 km coverage zone (valid origins)",
)
for _, row in coverage_zones.iterrows():
    txt = ax.annotate(
        row["zone_id"],
        (row.geometry.centroid.x, row.geometry.centroid.y),
        xytext=(6, 6),
        textcoords="offset points",
        fontsize=9,
        color="tab:orange",
        weight="bold",
        zorder=6,
    )
    txt.set_path_effects([PathEffects.withStroke(linewidth=3, foreground="w")])

# Origin points
safe = joined[~joined["origin_in_rfz"]]
bad = joined[joined["origin_in_rfz"]]

if len(safe):
    safe.plot(ax=ax, color="tab:cyan", markersize=40, zorder=7, label="Origin (safe)")
if len(bad):
    bad.plot(ax=ax, color="tab:red", markersize=50, zorder=8, label="Origin (in RFZ)")

ax.set_title("Obstacle map with targets (strict filtered) and 15km coverage zones")
ax.set_xlabel(f"X ({raster_crs.to_string()})")
ax.set_ylabel(f"Y ({raster_crs.to_string()})")

ax.legend(loc="lower left")
fig.tight_layout()

os.makedirs("data_2/export", exist_ok=True)
fig.savefig("data_2/export/obstacle_targets_strict_filtered_coverage.png", dpi=200)

import rasterio
from rasterio.features import rasterize

# -----------------------
# Export targets as GeoTIFF masks on the same grid as the obstacle raster
# -----------------------
out_dir = "data_2/derived"
os.makedirs(out_dir, exist_ok=True)

H, W = obstacle.shape
out_profile = {
    "driver": "GTiff",
    "height": H,
    "width": W,
    "count": 1,
    "dtype": "uint8",
    "crs": raster_crs,
    "transform": transform,
    "compress": "deflate",
    "tiled": True,
    "blockxsize": 256,
    "blockysize": 256,
    "nodata": 0,
}


def to_mask_gdf(gdf: gpd.GeoDataFrame) -> np.ndarray:
    if gdf is None or len(gdf) == 0:
        return np.zeros((H, W), dtype=np.uint8)

    # ensure same CRS
    gdf2 = gdf.to_crs(raster_crs)

    shapes_iter = (
        (geom, 1) for geom in gdf2.geometry if geom is not None and not geom.is_empty
    )
    mask = rasterize(
        shapes=shapes_iter,
        out_shape=(H, W),
        transform=transform,
        fill=0,
        dtype="uint8",
        all_touched=False,  # set True if you want a more "inclusive" mask
    )
    return mask


# 1) All targets (unfiltered)
targets_all_mask = to_mask_gdf(visit_areas_all)
targets_all_tif = os.path.join(out_dir, "targets_all_mask.tif")
with rasterio.open(targets_all_tif, "w", **out_profile) as dst:
    dst.write(targets_all_mask, 1)
print("Saved:", targets_all_tif)

# 2) Valid targets only (strict-filtered)
targets_valid_mask = to_mask_gdf(visit_areas)  # visit_areas is your filtered set
targets_valid_tif = os.path.join(out_dir, "targets_valid_mask.tif")
with rasterio.open(targets_valid_tif, "w", **out_profile) as dst:
    dst.write(targets_valid_mask, 1)
print("Saved:", targets_valid_tif)
