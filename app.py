from flask import Flask, request, jsonify, render_template
from model_approach2 import load_all, score_all_candidates_like_ht

app = Flask(__name__, template_folder="templates")
STATE = None


def gdf_points_to_list(gdf_m):
    if gdf_m is None or gdf_m.empty:
        return []
    ll = gdf_m.to_crs(4326)
    return [[float(g.y), float(g.x)] for g in ll.geometry]
@app.get("/health")
def health():
    return jsonify({
        "ok": True,
        "stores": int(len(STATE["stores_ll"])),
        "ht": int(len(STATE["ht_m"])),
        "competitors": int(len(STATE["comp_m"])),
        "bg": int(len(STATE["bg_m"])),
        "cands": int(len(STATE["cands_ll"])),
    })
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/recompute", methods=["GET", "POST"])
def recompute():
    # Accept both POST JSON and query params (GET) for robustness
    if request.method == "POST":
        params = request.get_json(silent=True) or {}
    else:
        args = request.args
        params = {
            "radius_miles": args.get("radius_miles", 5.0),
            "beta": args.get("beta", 2.5),
            "lambda": args.get("lambda", 0.25),
            "K": args.get("K", 3),
        }

    radius = float(params.get("radius_miles", 5.0))
    beta   = float(params.get("beta", 2.5))
    lam    = float(params.get("lambda", 0.25))
    K      = int(params.get("K", 3))

    top10, heat_points = score_all_candidates_like_ht(
        STATE, radius_miles=radius, beta=beta, penalty_lambda=lam, K=K
    )

    top10_payload = []
    for _, r in top10.iterrows():
        g = r.geometry
        top10_payload.append({
            "lat": float(g.y),
            "lon": float(g.x),
            "score": float(r.pair_score),
            "stores_per_10k": float(r.stores_per_10k),
            "access_len_m": float(r.access_len_m),
            "income_med": float(r.income_med),
        })

    return jsonify({
        "ok": True,
        "heat_points": heat_points,
        "top10": top10_payload,
        "existing_ht": gdf_points_to_list(STATE["ht_m"]),
        "competitors": gdf_points_to_list(STATE["comp_m"]),
    })

if __name__ == "__main__":
    STATE = load_all()  # load once
    app.run(host="0.0.0.0", port=5000, debug=True)
