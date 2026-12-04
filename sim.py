"""OrbitLink simulator: multi-orbit link environment for vessels.

Generates per-voyage candidate links (LEO satellites, one GEO satellite, coastal
terrestrial 5G) with context features, noisy telemetry and ground-truth utility.
Simplified physics; parameters are documented in README.md.
"""
import numpy as np

RE, H_LEO, MU = 6371.0, 550.0, 398600.4418
INC = np.deg2rad(53.0)
N_PLANES, N_PER = 36, 20
NSAT = N_PLANES * N_PER            # 720 LEO satellites (one Walker shell)
A_LEO = RE + H_LEO
MEAN_MOTION = np.sqrt(MU / A_LEO ** 3)
OMEGA_E = 7.2921159e-5
R_GEO, GEO_LON = 42164.0, np.deg2rad(128.0)
DT = 15.0                          # decision epoch, s (Starlink reconfiguration interval)
T_STEPS = 600                      # 2.5 h per voyage
HZN = 8                            # label horizon: 8 steps = 2 min
EXTRA = 24
MIN_EL_LEO = np.sin(np.deg2rad(25.0))
N_LEO_SLOTS = 8
N_SLOTS = N_LEO_SLOTS + 2          # + GEO + terrestrial
GEO_ID, TERR_ID = NSAT, NSAT + 1
TEL_LEN = 8
TERR_RANGE_KM = 30.0
RESTRICT_KM = 22.0                 # ~12 nautical miles

PORTS = np.deg2rad(np.array([
    [35.10, 129.04],   # Busan
    [30.63, 122.06],   # Shanghai (Yangshan)
    [1.26, 103.82],    # Singapore
    [35.44, 139.65],   # Yokohama
    [22.61, 120.28],   # Kaohsiung
    [14.58, 120.96],   # Manila
    [22.29, 114.16],   # Hong Kong
    [43.10, 131.88],   # Vladivostok
    [37.45, 126.60],   # Incheon
    [10.35, 107.07],   # Vung Tau
]))
RESTRICTED_PORTS = np.array([1, 6, 7, 9])   # LEO service not licensed in these waters (assumed)

RAAN = np.repeat(2 * np.pi * np.arange(N_PLANES) / N_PLANES, N_PER)
U0 = (np.tile(2 * np.pi * np.arange(N_PER) / N_PER, N_PLANES)
      + np.repeat(2 * np.pi * np.arange(N_PLANES) / NSAT, N_PER))

# application profiles: demand (Mbps) and utility weights (throughput, latency, cost)
PROFILES = {
    0: dict(name="ops", demand=20.0, w=(1.0, 0.8, 0.1)),
    1: dict(name="crew", demand=150.0, w=(1.0, 0.1, 0.3)),
    2: dict(name="iot", demand=2.0, w=(1.0, 0.05, 0.9)),
}
OUTAGE_U = -0.5
N_CTX = 16
N_USER = 8


def haversine(lat1, lon1, lat2, lon2):
    d = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * RE * np.arcsin(np.sqrt(np.clip(d, 0, 1)))


def make_vessel(rng, vid):
    return dict(
        vid=vid,
        profile=int(rng.integers(0, 3)),
        block_center=rng.uniform(-np.pi, np.pi),
        block_half=np.deg2rad(rng.uniform(30, 60)),
        block_loss=rng.uniform(8, 14),
        term_offset=rng.normal(0, 1.5),
        cost=np.array([rng.uniform(1, 5), rng.uniform(1, 8), rng.uniform(0.05, 0.5)]),
        speed_kn=rng.uniform(14, 22),
    )


def ar1(rng, shape_t, n, rho, sigma, x0=None):
    x = np.empty((shape_t, n))
    x[0] = rng.normal(0, sigma, n) if x0 is None else x0
    s = sigma * np.sqrt(1 - rho ** 2)
    for t in range(1, shape_t):
        x[t] = rho * x[t - 1] + rng.normal(0, s, n)
    return x


def utility(thr, lat, cost, prof):
    p = PROFILES[prof]
    wt, wl, wc = p["w"]
    sat = np.sqrt(np.minimum(thr, p["demand"]) / p["demand"])
    u = wt * sat - wl * np.minimum(lat / 600.0, 1.0) - wc * (cost / 8.0) * sat
    return np.where(thr < 0.5, OUTAGE_U, u)


def gen_voyage(rng, ves):
    Tn = T_STEPS + EXTRA
    tt = rng.uniform(0, 86400) + np.arange(Tn) * DT
    # ---- route -----------------------------------------------------------
    a, b = rng.choice(len(PORTS), 2, replace=False)
    (la, lo), (lb, lob) = PORTS[a], PORTS[b]
    D = haversine(la, lo, lb, lob)
    step_km = ves["speed_kn"] * 1.852 / 3600 * DT
    span = step_km * Tn / D
    r = rng.random()
    f0 = 0.0 if r < 0.3 else (1.0 - span if r < 0.5 else rng.uniform(0, 1 - span))
    f = np.clip(f0 + step_km * np.arange(Tn) / D, 0, 1)
    lat, lon = la + (lb - la) * f, lo + (lob - lo) * f
    heading = np.arctan2(np.sin(lob - lo) * np.cos(lb),
                         np.cos(la) * np.sin(lb) - np.sin(la) * np.cos(lb) * np.cos(lob - lo))
    dports = haversine(lat[:, None], lon[:, None], PORTS[None, :, 0], PORTS[None, :, 1])
    dshore = dports.min(1)
    restricted = (dports[:, RESTRICTED_PORTS].min(1) < RESTRICT_KM)

    # ---- geometry --------------------------------------------------------
    u = U0[None, :] + MEAN_MOTION * tt[:, None]
    cu, su = np.cos(u), np.sin(u)
    cO, sO = np.cos(RAAN)[None, :], np.sin(RAAN)[None, :]
    x = A_LEO * (cO * cu - sO * su * np.cos(INC))
    y = A_LEO * (sO * cu + cO * su * np.cos(INC))
    z = A_LEO * su * np.sin(INC)
    th = OMEGA_E * tt[:, None]
    xe, ye = x * np.cos(th) + y * np.sin(th), -x * np.sin(th) + y * np.cos(th)
    gx = np.full((Tn, 1), R_GEO * np.cos(GEO_LON)); gy = np.full((Tn, 1), R_GEO * np.sin(GEO_LON))
    sx, sy, sz = np.hstack([xe, gx]), np.hstack([ye, gy]), np.hstack([z, np.zeros((Tn, 1))])
    cl, sl, cp, sp = np.cos(lon), np.sin(lon), np.cos(lat), np.sin(lat)
    ux, uy, uz = cp * cl, cp * sl, sp
    dx, dy, dz = sx - RE * ux[:, None], sy - RE * uy[:, None], sz - RE * uz[:, None]
    rngk = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)
    sin_el = (dx * ux[:, None] + dy * uy[:, None] + dz * uz[:, None]) / rngk
    east = dx * (-sl)[:, None] + dy * cl[:, None]
    north = dx * (-sp * cl)[:, None] + dy * (-sp * sl)[:, None] + dz * cp[:, None]
    relaz = np.arctan2(east, north) - heading

    NL = NSAT + 2
    typ = np.zeros(NL, dtype=np.int64); typ[GEO_ID] = 1; typ[TERR_ID] = 2
    SE = np.zeros((Tn, NL)); SE[:, :NSAT + 1] = sin_el
    RA = np.zeros((Tn, NL)); RA[:, :NSAT + 1] = relaz
    vis = np.zeros((Tn, NL), dtype=bool)
    vis[:, :NSAT] = sin_el[:, :NSAT] > MIN_EL_LEO
    vis[:, GEO_ID] = sin_el[:, NSAT] > np.sin(np.deg2rad(10))
    vis[:, TERR_ID] = dshore < TERR_RANGE_KM
    SEc = np.clip(SE, 0.17, 1.0)

    # ---- hidden environment ---------------------------------------------
    rain = 12.0 * np.maximum(ar1(rng, Tn, 1, 0.997, 1.0)[:, 0] - 0.8, 0) ** 1.5
    mu = np.concatenate([rng.beta(2, 3, NSAT), rng.uniform(0.3, 0.7, 1), rng.uniform(0.2, 0.6, 1)])
    load = np.clip(mu[None, :] + ar1(rng, Tn, NL, 0.98, 0.12), 0.02, 0.97)
    obs_load = np.clip(load + rng.normal(0, 0.15, load.shape), 0.0, 1.0)

    dwrap = np.abs((RA - ves["block_center"] + np.pi) % (2 * np.pi) - np.pi)
    bw = np.clip(1 - (dwrap - ves["block_half"]) / np.deg2rad(10), 0, 1)
    block = ves["block_loss"] * bw * (SE < np.sin(np.deg2rad(60)))
    block[:, TERR_ID] = 0

    def snr_fn(ld_unused, with_hidden):
        a_ku = 0.02 * rain[:, None] ** 1.2 * 2.5 / SEc
        a_ka = 0.075 * rain[:, None] ** 1.1 * 2.5 / SEc
        snr = np.empty((Tn, NL))
        snr[:, :NSAT] = (13 - 20 * np.log10(rngk[:, :NSAT] / H_LEO) - 2 * (1 - SEc[:, :NSAT]) - a_ku[:, :NSAT])
        snr[:, GEO_ID] = 9 - 2 * (1 - SEc[:, GEO_ID]) - a_ka[:, GEO_ID]
        snr[:, TERR_ID] = 28 - 22 * np.log10(np.maximum(dshore, 0.5))
        if with_hidden:
            snr = snr - block
            snr[:, :NSAT + 1] += ves["term_offset"]
        return snr, np.where(typ[None, :] == 0, a_ku, np.where(typ[None, :] == 1, a_ka, 0.0))

    BW = np.where(typ == 0, 40.0, np.where(typ == 1, 12.0, 30.0))[None, :]

    def thr_fn(snr, ld):
        se = np.clip(np.log2(1 + 10 ** (snr / 10)), 0, 5.5)
        se = np.where(snr < -3, 0.0, se)
        return BW * se * (1 - ld)

    def lat_fn(ld):
        base = np.where(typ == 0, 30.0, np.where(typ == 1, 590.0, 25.0))[None, :]
        slope = np.where(typ == 0, 40.0, np.where(typ == 1, 60.0, 30.0))[None, :]
        return base + slope * ld + np.where(typ[None, :] == 0, 10 * (1 - SEc), 0.0)

    snr_true, _ = snr_fn(None, True)
    snr_exp, att = snr_fn(None, False)
    thr_true = thr_fn(snr_true, load) * vis
    thr_real = thr_true * np.exp(rng.normal(0, 0.1, thr_true.shape))
    thr_exp = thr_fn(snr_exp, obs_load) * vis
    lat_true, lat_exp = lat_fn(load), lat_fn(obs_load)
    cost = ves["cost"][typ][None, :] * np.ones((Tn, 1))
    prof = ves["profile"]
    U = np.where(vis, utility(thr_real, lat_true, cost, prof), OUTAGE_U)
    U_exp = np.where(vis, utility(thr_exp, lat_exp, cost, prof), OUTAGE_U)

    cs = np.vstack([np.zeros((1, NL)), np.cumsum(U, 0)])
    y_stay_all = (cs[HZN:HZN + T_STEPS] - cs[:T_STEPS]) / HZN

    rem = np.zeros((Tn, NL)); rem[-1] = vis[-1]
    for t in range(Tn - 2, -1, -1):
        rem[t] = np.minimum((rem[t + 1] + 1) * vis[t], 20)
    rem[:, GEO_ID] = 20 * vis[:, GEO_ID]
    dse = np.zeros((Tn, NL)); dse[:-1] = SE[1:] - SE[:-1]; dse[:, NSAT:] = 0

    # ---- candidate slots -------------------------------------------------
    T = T_STEPS
    masked = np.where(vis[:T, :NSAT], SE[:T, :NSAT], -9.0)
    leo_idx = np.argsort(-masked, axis=1)[:, :N_LEO_SLOTS]
    ids = np.concatenate([leo_idx, np.full((T, 1), GEO_ID), np.full((T, 1), TERR_ID)], 1)
    ar = np.arange(T)[:, None]
    valid = vis[ar, ids]
    g = lambda arr: arr[ar, ids]
    dem = PROFILES[prof]["demand"]
    ctx = np.zeros((T, N_SLOTS, N_CTX), dtype=np.float32)
    ty = typ[ids]
    for k in range(3):
        ctx[:, :, k] = ty == k
    ctx[:, :, 3] = g(SE)
    ctx[:, :, 4] = g(dse) * 50
    ctx[:, :, 5] = g(rem) / 20
    ctx[:, :, 6] = np.sin(g(RA)) * (ty != 2)
    ctx[:, :, 7] = np.cos(g(RA)) * (ty != 2)
    ctx[:, :, 8] = g(thr_exp) / 200
    ctx[:, :, 9] = g(obs_load)
    ctx[:, :, 10] = g(lat_exp) / 600
    ctx[:, :, 11] = g(cost) / 8
    ctx[:, :, 12] = g(att) / 10
    ctx[:, :, 13] = np.sqrt(np.minimum(g(thr_exp), dem) / dem)
    ctx[:, :, 14] = g(U_exp)
    ctx[:, :, 15] = (dshore[:T, None] / TERR_RANGE_KM) * (ty == 2)
    ctx *= valid[:, :, None]

    tel = -np.ones((T, N_SLOTS, TEL_LEN), dtype=np.float32)
    for k in range(TEL_LEN):
        tk = np.arange(T) - (TEL_LEN - 1) + k
        ok = tk >= 0
        tkc = np.clip(tk, 0, None)[:, None]
        v = np.where(vis[tkc, ids] & ok[:, None], obs_load[tkc, ids], -1.0)
        tel[:, :, k] = v
    tel[~valid] = -1

    user = np.zeros((T, N_USER), dtype=np.float32)
    user[:, prof] = 1
    user[:, 3] = rain[:T] / 20
    user[:, 4] = lat[:T] / np.deg2rad(45)
    user[:, 5] = vis[:T, :NSAT].sum(1) / 8
    user[:, 6] = restricted[:T]
    user[:, 7] = dshore[:T] < TERR_RANGE_KM

    return dict(
        ids=ids.astype(np.int16), valid=valid, type=ty.astype(np.int8), ctx=ctx, tel=tel, user=user,
        y_stay=np.where(valid, g(y_stay_all), OUTAGE_U).astype(np.float32),
        u_inst=np.where(valid, g(U[:T]), OUTAGE_U).astype(np.float32),
        thr=(g(thr_real[:T]) * valid).astype(np.float32),
        thr_exp=(g(thr_exp[:T]) * valid).astype(np.float32),
        lat=g(lat_true[:T]).astype(np.float32), cost=g(cost[:T]).astype(np.float32),
        restricted=restricted[:T], rain=rain[:T].astype(np.float32),
        profile=np.int8(prof), vid=np.int16(ves["vid"]),
        nvis=vis[:T, :NSAT].sum(1).astype(np.int16),
    )


def gen_split(seed, vessels, vids):
    rng = np.random.default_rng(seed)
    voys = [gen_voyage(rng, vessels[v]) for v in vids]
    return {k: np.stack([v[k] for v in voys]) for k in voys[0]}


def build_all(seed=7):
    rng = np.random.default_rng(seed)
    vessels = [make_vessel(rng, i) for i in range(132)]
    splits = dict(
        train=gen_split(seed + 1, vessels, [i % 100 for i in range(160)]),
        val=gen_split(seed + 2, vessels, list(rng.choice(100, 16, replace=False))),
        test_warm=gen_split(seed + 3, vessels, list(range(0, 96, 3))),
        test_cold=gen_split(seed + 4, vessels, list(range(100, 132))),
    )
    return vessels, splits


if __name__ == "__main__":
    import time, pickle
    t = time.time()
    vessels, splits = build_all()
    with open("data.pkl", "wb") as f:
        pickle.dump(dict(vessels=vessels, splits=splits), f, protocol=4)
    print("built in %.1fs" % (time.time() - t))
    for k, s in splits.items():
        v = s["valid"]
        print(k, s["ctx"].shape, "mean LEO visible %.2f" % s["nvis"].mean(),
              "no-LEO steps %.3f" % (s["nvis"] == 0).mean(),
              "terr avail %.3f" % v[:, :, 9].mean(), "restricted %.3f" % s["restricted"].mean(),
              "rain>0 %.3f" % (s["rain"] > 0).mean())
        best = np.where(v, s["y_stay"], -9).argmax(2)
        bt = np.take_along_axis(s["type"], best[:, :, None], 2)[:, :, 0]
        print("   oracle-best type share LEO/GEO/TERR:", [round(float((bt == i).mean()), 3) for i in range(3)],
              " best slot==max-elev %.3f" % (best == 0).mean(),
              " mean best y %.3f" % np.where(v, s["y_stay"], -9).max(2).mean(),
              " thr mean LEO %.1f GEO %.1f" % (s["thr"][:, :, 0][v[:, :, 0]].mean(), s["thr"][:, :, 8].mean()))
