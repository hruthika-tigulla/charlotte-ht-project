# =========================
# model_approach2.py  (Diverse Top-N + Corrected Centroids)
# =========================
import os
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from scipy.spatial import cKDTree

# ----------- FILES (adjust paths to your /data) -----------
STORES_FILE      = "data/stores_charlotte_clean.geojson"
BG_ACS_FILE      = "data/mecklenburg_bg_with_acs.geojson"
CANDIDATES_FILE  = "data/candidates_scored.geojson"
ROADS_FILE       = "data/charlotte_roads_drive.geojson"
BOUNDARY_FILE    = "data/charlotte_boundary.geojson"   # "" to disable

# ----------- CRS / CONSTANTS -----------
CRS_LL = 4326         # lat/lon
CRS_M  = 32119        # NC StatePlane (meters)  <-- keep for Charlotte work
MILE_M = 1609.344

def _exists(path: str) -> bool:
    return os.path.exists(path) and os.path.isfile(path)

def _read_to_ll(path: str) -> gpd.GeoDataFrame:
    gdf = gpd.read_file(path)
    if gdf.crs is None:
        # Assume WGS84 if unspecified
        gdf.set_crs(CRS_LL, inplace=True, allow_override=True)
    return gdf.to_crs(CRS_LL)

def time_minutes(dist_m: np.ndarray) -> np.ndarray:
    mps = 35 * MILE_M / 3600.0
    return (dist_m / mps) / 60.0

def huff_share_vs_competitors(t_new: np.ndarray, t_comps: np.ndarray, beta: float) -> np.ndarray:
    # t_new: [Nbg], t_comps: [Nbg, K]
    # Larger beta => steeper distance decay
    A_new  = np.where(t_new <= 0, 1e9, 1.0 / (t_new ** beta))
    A_comp = np.sum(np.where(t_comps > 0, 1.0 / (t_comps ** beta), 1e9), axis=1)
    return A_new / (A_new + A_comp + 1e-9)

# ------------------- LOAD & PREP -------------------
def load_all():
    # ---- STORES ----
    if not _exists(STORES_FILE):
        raise FileNotFoundError(f"Missing: {STORES_FILE}")
    stores_ll = _read_to_ll(STORES_FILE)

    # robust HT flag from brand or name
    brand = stores_ll["brand"].astype(str).str.lower() if "brand" in stores_ll.columns else None
    name  = stores_ll["name"].astype(str).str.lower()  if "name"  in stores_ll.columns else None
    is_ht = (brand.fillna("").str.contains("harris teeter") if brand is not None else False) | \
            (name.fillna("").str.contains("harris teeter")  if name  is not None else False)
    stores_ll["is_ht"] = is_ht

    # ---- BLOCK GROUPS + ACS ----
    if not _exists(BG_ACS_FILE):
        raise FileNotFoundError(f"Missing: {BG_ACS_FILE}")
    bg_ll = _read_to_ll(BG_ACS_FILE)
    if "income" not in bg_ll.columns:
        if "med_income" in bg_ll.columns:
            bg_ll = bg_ll.rename(columns={"med_income": "income"})
        else:
            raise ValueError("ACS layer must have 'income' or 'med_income' column.")
    if "population" not in bg_ll.columns:
        if "pop" in bg_ll.columns:
            bg_ll = bg_ll.rename(columns={"pop": "population"})
        else:
            raise ValueError("ACS layer must have 'population' or 'pop' column.")

    # ---- CANDIDATES ----
    # Correct centroid computation: compute in meters CRS (projected), then convert to LL.
    if _exists(CANDIDATES_FILE):
        cands_ll = _read_to_ll(CANDIDATES_FILE)
        if cands_ll.geometry.is_empty.any():
            # robust fallback if any empties
            c_m = cands_ll.to_crs(CRS_M)
            c_m["geometry"] = c_m.geometry.centroid
            cands_ll = c_m.to_crs(CRS_LL)
    else:
        # derive from BG polygons
        bg_m_tmp = bg_ll.to_crs(CRS_M).copy()
        bg_m_tmp["geometry"] = bg_m_tmp.geometry.centroid  # centroid in meters
        cands_ll = bg_m_tmp.to_crs(CRS_LL)

    # ---- ROADS (optional) ----
    roads_ll = None
    try:
        if _exists(ROADS_FILE) and ROADS_FILE.lower().endswith((".geojson", ".json", ".geo.geojson")):
            roads_ll = _read_to_ll(ROADS_FILE)
    except Exception as e:
        print(f"[load_all] Skipping roads (invalid/unreadable): {e}")
        roads_ll = None

    # ---- CITY BOUNDARY CLIP (Charlotte only) ----
    try:
        if _exists(BOUNDARY_FILE):
            boundary_ll = _read_to_ll(BOUNDARY_FILE)[["geometry"]]
            boundary_m = boundary_ll.to_crs(CRS_M)
            boundary_buf_m = boundary_m.buffer(200).unary_union  # gentle 200 m buffer

            stores_ll = stores_ll[stores_ll.to_crs(CRS_M).within(boundary_buf_m)].to_crs(CRS_LL)
            cands_ll  = cands_ll[cands_ll.to_crs(CRS_M).within(boundary_buf_m)].to_crs(CRS_LL)
            try:
                bg_ll = gpd.overlay(bg_ll, boundary_ll, how="intersection")
            except Exception as e:
                print("[load_all] BG overlay fallback:", e)
                bg_ll = bg_ll[bg_ll.to_crs(CRS_M).intersects(boundary_buf_m)].to_crs(CRS_LL)
            if roads_ll is not None:
                try:
                    roads_ll = gpd.overlay(roads_ll, boundary_ll, how="intersection")
                except Exception as e:
                    print("[load_all] Roads overlay fallback:", e)
                    roads_ll = roads_ll[roads_ll.to_crs(CRS_M).intersects(boundary_buf_m)].to_crs(CRS_LL)
    except Exception as e:
        print(f"[load_all] Boundary clip skipped: {e}")

    # ---- Project to analysis CRS ----
    ht_m    = stores_ll[stores_ll["is_ht"]].to_crs(CRS_M)[["geometry"]]
    comp_m  = stores_ll[~stores_ll["is_ht"]].to_crs(CRS_M)[["geometry"]]
    bg_m    = bg_ll.to_crs(CRS_M)[["geometry","population","income"]]
    cands_m = cands_ll.to_crs(CRS_M)[["geometry"]]
    roads_m = roads_ll.to_crs(CRS_M)[["geometry"]] if roads_ll is not None else None

    print(
        f"[load_all] stores={len(stores_ll)} | HT={len(ht_m)} | comp={len(comp_m)} | "
        f"BG={len(bg_ll)} | cands={len(cands_ll)} | roads={0 if roads_m is None else len(roads_m)}"
    )

    return {
        "stores_ll": stores_ll,   # WGS84
        "ht_m": ht_m,             # meters
        "comp_m": comp_m,         # meters
        "bg_m": bg_m,             # meters
        "cands_ll": cands_ll,     # WGS84
        "cands_m": cands_m,       # meters
        "roads_m": roads_m        # meters or None
    }

# ------------------- METRICS (5-mile buffer) -------------------
def _stores_per_10k(buf_m, stores_m, bg_m) -> float:
    st = stores_m[stores_m.intersects(buf_m)]

    inter = gpd.overlay(
        bg_m[["geometry", "population"]],
        gpd.GeoDataFrame(geometry=[buf_m], crs=CRS_M),
        how="intersection"
    )
    if inter.empty:
        return 0.0

    base = bg_m[["geometry"]].copy()
    base["orig_area"] = base.geometry.area
    inter["part_area"] = inter.geometry.area
    inter = inter.join(base["orig_area"], how="left")
    inter["area_prop"] = (inter["part_area"] / inter["orig_area"].replace(0, np.nan)).clip(0, 1)

    pop_buf = float((inter["population"] * inter["area_prop"]).sum())
    if pop_buf <= 0:
        return 0.0

    return len(st) / (pop_buf / 10000.0)

def _accessibility_roadlen(buf_m, roads_m) -> float:
    if roads_m is None or roads_m.empty:
        return 0.0
    cut = roads_m[roads_m.intersects(buf_m)]
    if cut.empty:
        return 0.0
    clipped = gpd.overlay(cut, gpd.GeoDataFrame(geometry=[buf_m], crs=CRS_M), how="intersection")
    return float(clipped.length.sum())

def _median_income(buf_m, bg_m) -> float:
    inter = gpd.overlay(
        bg_m[["geometry","income"]],
        gpd.GeoDataFrame(geometry=[buf_m], crs=CRS_M),
        how="intersection"
    )
    if inter.empty:
        return 0.0
    w = inter.geometry.area.values.astype(float)
    vals = inter["income"].astype(float).fillna(0).values
    m = float(np.average(vals, weights=np.where(w > 0, w, 1.0)))
    return float(np.clip(m, 0, 300000))

# ------------------- DIVERSE SELECTION -------------------
def select_top_diverse(out_m: gpd.GeoDataFrame,
                       scores_col: str = "pair_score",
                       N: int = 10,
                       min_sep_m: float = 3.0 * MILE_M) -> gpd.GeoDataFrame:
    """
    Greedy non-maximum suppression to enforce spatial spread:
      - Sort by score desc
      - Iteratively keep the next candidate that is >= min_sep_m from all kept ones
    Returns rows in their kept order (top to bottom).
    """
    if out_m.empty:
        return out_m

    cand = out_m.sort_values(scores_col, ascending=False).reset_index(drop=True)
    kept_idx = []
    xs = cand.geometry.x.values
    ys = cand.geometry.y.values

    for i in range(len(cand)):
        if len(kept_idx) >= N:
            break
        if not kept_idx:
            kept_idx.append(i)
            continue
        dx = xs[i] - xs[kept_idx]
        dy = ys[i] - ys[kept_idx]
        dist = np.sqrt(dx*dx + dy*dy)
        if np.all(dist >= min_sep_m):
            kept_idx.append(i)

    if not kept_idx:
        kept_idx = [0]
    return cand.iloc[kept_idx].reset_index(drop=True)

# ------------------- SCORING (Notebook-equivalent + diversity) -------------------
def score_all_candidates_like_ht(state,
                                 radius_miles=5.0,
                                 beta=2.5,
                                 penalty_lambda=0.25,
                                 K=3,
                                 heat_sample=500,
                                 max_candidates=None,
                                 topN=10,
                                 min_sep_miles=3.0):
    """
    Scoring synced with your notebook intent:
      • competitors = K nearest per *block* (precomputed once)
      • recompute stores_per_10k if not present in candidates file
      • select Top-N with a spatial separation constraint (min_sep_miles)
    """
    ht_m     = state["ht_m"]
    comp_m   = state["comp_m"]
    cands_ll = state["cands_ll"].copy()   # WGS84
    cands_m  = state["cands_m"].copy()    # meters
    bg_m     = state["bg_m"]              # meters

    rad_m = radius_miles * MILE_M

    # Optional hard cap (keeps behavior deterministic)
    if max_candidates is not None and len(cands_ll) > max_candidates:
        cands_ll = cands_ll.iloc[:max_candidates].reset_index(drop=True)
        cands_m  = cands_m.iloc[:max_candidates].reset_index(drop=True)

    # Ensure aligned 0..n-1 indices
    cands_ll = cands_ll.reset_index(drop=True)
    cands_m  = cands_m.reset_index(drop=True)

    # --- Build demand side (vectorized)
    bg_cent = bg_m.copy()
    if "cent" not in bg_cent.columns:
        # Compute centroids in meters CRS (already is CRS_M)
        bg_cent["cent"] = bg_cent.geometry.centroid
    bg_xy  = np.c_[bg_cent["cent"].x.values, bg_cent["cent"].y.values]
    bg_pop = bg_cent["population"].astype(float).values
    inc    = bg_cent["income"].astype(float).values
    inc0, inc1 = np.nanmin(inc), np.nanmax(inc)
    inc_factor  = (inc - inc0) / ((inc1 - inc0) or 1.0)

    # --- Precompute competitor times for EACH BLOCK
    SPEED_MPS = 35 * MILE_M / 3600.0
    if not comp_m.empty:
        comp_xy = np.c_[comp_m.geometry.x.values, comp_m.geometry.y.values]
        tree = cKDTree(comp_xy)
        k_eff = min(max(1, K), len(comp_xy))
        dists_bg_to_comp, _ = tree.query(bg_xy, k=k_eff)      # [Nbg,k] or [Nbg]
        if dists_bg_to_comp.ndim == 1:
            dists_bg_to_comp = dists_bg_to_comp[:, None]
        bg_tcomp = (dists_bg_to_comp / SPEED_MPS) / 60.0      # minutes, [Nbg,k]
    else:
        bg_tcomp = np.full((len(bg_xy), 1), 60.0)

    # ---- Intermediary columns present?
    has_s10k = "stores_per_10k"   in cands_ll.columns
    has_road = "access_len_m_5mi" in cands_ll.columns
    has_inc5 = "income_5mi_est"   in cands_ll.columns

    # combine all stores for coverage when recomputing s10k
    stores_all_m = gpd.GeoDataFrame(
        geometry=pd.concat([ht_m.geometry, comp_m.geometry], ignore_index=True),
        crs=CRS_M
    )

    pair_scores = []
    metr_s10k, metr_acc, metr_inc = [], [], []

    cand_xy = np.c_[cands_m.geometry.x.values, cands_m.geometry.y.values]

    for i in range(len(cands_m)):
        cx, cy = cand_xy[i]

        # ---- Intermediary metrics (reuse if present; else recompute as needed)
        if has_s10k:
            s10k = float(cands_ll["stores_per_10k"].iloc[i])
        else:
            buf = Point(cx, cy).buffer(rad_m)
            s10k = _stores_per_10k(buf, stores_all_m, bg_m)

        acc  = float(cands_ll["access_len_m_5mi"].iloc[i]) if has_road else 0.0
        incM = float(cands_ll["income_5mi_est"].iloc[i])   if has_inc5 else 0.0
        metr_s10k.append(s10k); metr_acc.append(acc); metr_inc.append(incM)

        # ---- Huff capture: per-block times from this candidate
        d_new = np.hypot(bg_xy[:,0] - cx, bg_xy[:,1] - cy)
        t_new = (d_new / SPEED_MPS) / 60.0                 # [Nbg]
        share = huff_share_vs_competitors(t_new, bg_tcomp, beta)   # [Nbg]

        potential = float(np.nansum(bg_pop * inc_factor * share))
        # Penalty for local competition density
        pair_scores.append(potential - penalty_lambda * s10k)

    ps = np.asarray(pair_scores, float)
    inten = (ps - np.nanmin(ps)) / (np.nanmax(ps) - np.nanmin(ps) + 1e-9)

    # Master output (LL for UI, M for distance ops)
    out_ll = cands_ll.copy()
    out_ll["pair_score"]     = ps
    out_ll["intensity"]      = inten
    out_ll["stores_per_10k"] = np.asarray(metr_s10k, float)
    out_ll["access_len_m"]   = np.asarray(metr_acc, float)
    out_ll["income_med"]     = np.asarray(metr_inc, float)

    # Heat sample (no randomness unless >heat_sample)
    heat_df = out_ll.dropna(subset=["intensity"]).copy()
    if len(heat_df) > heat_sample:
        heat_df = heat_df.sort_values("intensity", ascending=False).head(heat_sample)
    heat_points = [[float(p.y), float(p.x), float(i)] for p, i in zip(heat_df.geometry, heat_df["intensity"])]

    # --- Diverse Top-N (work in meters to enforce min separation)
    out_m = out_ll.to_crs(CRS_M)
    diverse_top = select_top_diverse(
        out_m[["geometry","pair_score","stores_per_10k","access_len_m","income_med"]].copy(),
        scores_col="pair_score",
        N=topN,
        min_sep_m=float(min_sep_miles) * MILE_M
    )
    # Return topN back in LL for UI
    top10 = diverse_top.to_crs(CRS_LL).reset_index(drop=True)

    return top10, heat_points
