from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import folium
from folium.plugins import HeatMap

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"

CAND_FILES = [
    "candidates_scored.geojson",
    "candidates_scored.GeoJSON",
]
STORES_FILE = "stores_charlotte_clean.geojson"

def _read_first_existing(path_list):
    for p in path_list:
        pp = DATA_DIR / p
        if pp.exists():
            return pp
    return None

def load_data():
    cand_path = _read_first_existing(CAND_FILES)
    if cand_path is None:
        raise FileNotFoundError("Could not find candidates_scored geojson in /data")

    candidates = gpd.read_file(cand_path)
    stores_path = DATA_DIR / STORES_FILE
    stores = gpd.read_file(stores_path) if stores_path.exists() else None

    if candidates.crs is None or candidates.crs.to_string() != "EPSG:4326":
        candidates = candidates.to_crs("EPSG:4326")
    if stores is not None and (stores.crs is None or stores.crs.to_string() != "EPSG:4326"):
        stores = stores.to_crs("EPSG:4326")

    return candidates, stores

def _minmax(x):
    x = pd.Series(x, dtype="float64").replace([np.inf, -np.inf], np.nan).fillna(x.median())
    lo, hi = x.min(), x.max()
    if hi == lo:
        return pd.Series(0.5, index=x.index)
    return (x - lo) / (hi - lo)

def score_candidates(candidates: gpd.GeoDataFrame, w_income: float, w_access: float, w_comp: float):
    df = candidates.copy()

    base_col = None
    for c in ["pair_score_like", "pair_score"]:
        if c in df.columns:
            base_col = c
            break

    income_col = None
    for c in ["med_income", "median_income", "income", "income_proxy"]:
        if c in df.columns:
            income_col = c
            break

    access_col = None
    for c in ["blocks_used", "access", "road_access", "accessibility"]:
        if c in df.columns:
            access_col = c
            break

    comp_col = None
    for c in ["stores_per_10k", "competitors_per_10k", "competition"]:
        if c in df.columns:
            comp_col = c
            break

    if base_col is not None and (w_income == 0 and w_access == 0 and w_comp == 0):
        df["final_score"] = _minmax(df[base_col])
    else:
        parts = []
        if income_col:
            parts.append(w_income * _minmax(df[income_col]))
        if access_col:
            parts.append(w_access * _minmax(df[access_col]))
        if comp_col:
            parts.append(-w_comp * _minmax(df[comp_col]))
        if base_col:
            parts.append(0.3 * _minmax(df[base_col]))

        if not parts:
            df["final_score"] = 0.0
        else:
            df["final_score"] = np.sum(parts, axis=0)

    top = df.sort_values("final_score", ascending=False).head(10).copy()
    return df, top

def make_map(df_all, top10, stores, show_heatmap=True, show_stores=True, show_labels=True):
    m = folium.Map(location=[35.2271, -80.8431], zoom_start=11, tiles="CartoDB positron")

    if show_heatmap and "final_score" in df_all.columns:
        pts = [
            [row.geometry.y, row.geometry.x, float(row.final_score)]
            for _, row in df_all.iterrows()
            if row.geometry is not None
        ]
        if pts:
            HeatMap(pts, radius=18, blur=22, max_zoom=12, min_opacity=0.2).add_to(m)

    if show_stores and stores is not None:
        for _, r in stores.iterrows():
            folium.CircleMarker(
                [r.geometry.y, r.geometry.x],
                radius=4, color="red", fill=True, fill_opacity=0.9
            ).add_to(m)

    if not top10.empty:
        for i, (_, r) in enumerate(top10.iterrows(), start=1):
            folium.Marker(
                [r.geometry.y, r.geometry.x],
                icon=folium.DivIcon(html=f"""
                    <div style="background:#2ecc71;color:white;border-radius:50%;
                                width:28px;height:28px;line-height:28px;text-align:center;
                                font-weight:700;border:2px solid #1b8f54;">{i}</div>
                """),
                popup=f"Rank {i}<br>Score: {r.final_score:.3f}"
            ).add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    return m
