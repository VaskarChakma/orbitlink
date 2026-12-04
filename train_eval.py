# OrbitLink prototype: train recommenders on simulator logs, evaluate offline and closed-loop.
import sys, time, json, pickle
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import lightgbm as lgb
from sim import HZN, N_SLOTS, N_CTX, N_USER, TEL_LEN

torch.set_num_threads(2)
LH, FH = 64, 11
PEN_LL, PEN_X, PEN_LOST = 0.07, 0.25, 0.25     # utility-steps lost per switch
N_CAND = N_CTX + 2                              # + is_current, switch penalty
GEO_SLOT, TERR_SLOT = 8, 9
QUICK = "--quick" in sys.argv
SEEDS = [0] if QUICK else [0, 1, 2]
EPOCHS = 3 if QUICK else 6


# closed-loop environment
def rollout(S, policy, record=False, seed=0):
    V, T = S["valid"].shape[:2]
    rng = np.random.default_rng(seed)
    ar = np.arange(V)
    cur_id = -np.ones(V, dtype=np.int64); cur_type = -np.ones(V, dtype=np.int64)
    hist = np.zeros((V, LH, FH), dtype=np.float32); hmask = np.zeros((V, LH), dtype=bool)
    L = {k: np.zeros((V, T), dtype=np.float32) for k in ["u", "thr", "lat", "cost", "y_sel", "y_best"]}
    L.update({k: np.zeros((V, T), dtype=np.int8) for k in ["choice", "ctype", "sw", "viol"]})
    if record:
        R = dict(cand=np.zeros((V, T, N_SLOTS, N_CAND), dtype=np.float32),
                 tok=np.zeros((V, T, FH), dtype=np.float32))
    for t in range(T):
        ids, valid, ty = S["ids"][:, t].astype(np.int64), S["valid"][:, t], S["type"][:, t].astype(np.int64)
        is_cur = (ids == cur_id[:, None]) & valid
        has_cur = is_cur.any(1)
        ct = np.where(has_cur, cur_type, -1)[:, None]
        pen = np.where(is_cur, 0.0, np.where(ct == -1, PEN_LOST, np.where((ct == 0) & (ty == 0), PEN_LL, PEN_X)))
        cand = np.concatenate([S["ctx"][:, t], is_cur[:, :, None], pen[:, :, None]], 2).astype(np.float32)
        y = np.where(valid, S["y_stay"][:, t] - pen / HZN, -9.0)
        st = dict(t=t, cand=cand, tel=S["tel"][:, t], user=S["user"][:, t], valid=valid, type=ty,
                  is_cur=is_cur, pen=pen, hist=hist, hmask=hmask, vid=S["vid"], rng=rng,
                  restricted=S["restricted"][:, t], _y_true=y)
        c = policy(st)
        assert valid[ar, c].all(), "policy chose an invalid link"
        sw = ~is_cur[ar, c]
        L["choice"][:, t] = c; L["ctype"][:, t] = ty[ar, c]
        L["sw"][:, t] = np.where(~sw, 0, np.where(ct[:, 0] == -1, 3, np.where((ct[:, 0] == 0) & (ty[ar, c] == 0), 1, 2)))
        L["u"][:, t] = S["u_inst"][ar, t, c] - pen[ar, c]
        L["thr"][:, t] = S["thr"][ar, t, c]; L["lat"][:, t] = S["lat"][ar, t, c]; L["cost"][:, t] = S["cost"][ar, t, c]
        L["viol"][:, t] = S["restricted"][:, t] & (ty[ar, c] == 0)
        L["y_sel"][:, t] = y[ar, c]; L["y_best"][:, t] = y.max(1)
        tok = np.zeros((V, FH), dtype=np.float32)
        tok[ar, ty[ar, c]] = 1
        tok[:, 3:6] = cand[ar, c][:, [6, 7, 3]]
        thr_m, thr_e = S["thr"][ar, t, c], S["thr_exp"][ar, t, c]
        tok[:, 6] = thr_m / 200; tok[:, 7] = thr_e / 200
        tok[:, 8] = np.clip(np.log((thr_m + 1) / (thr_e + 1)), -3, 3) / 3
        tok[:, 9] = S["user"][:, t, 3]; tok[:, 10] = sw
        if record:
            R["cand"][:, t] = cand; R["tok"][:, t] = tok
        hist = np.concatenate([hist[:, 1:], tok[:, None]], 1)
        hmask = np.concatenate([hmask[:, 1:], np.ones((V, 1), dtype=bool)], 1)
        cur_id, cur_type = ids[ar, c], ty[ar, c]
    return (L, R) if record else L


def summarize(L, S):
    V, T = L["u"].shape
    hours = T * 15 / 3600
    ops = S["profile"] == 0
    return dict(
        utility=float(L["u"].mean()), thr=float(L["thr"].mean()),
        outage=float((L["thr"] < 1.0).mean() * 100),
        ho_per_h=float((L["sw"] > 0).sum() / V / hours),
        inter_per_h=float((L["sw"] == 2).sum() / V / hours),
        lat_ops=float(L["lat"][ops].mean()) if ops.any() else float("nan"),
        cost=float((L["cost"] * L["thr"]).sum() / max(L["thr"].sum(), 1e-9)),
        viol=float(L["viol"].mean() * 100),
        share=[float((L["ctype"] == k).mean()) for k in range(3)],
        per_profile=[float(L["u"][S["profile"] == p].mean()) for p in range(3)],
    )

# heuristic policies
def masked_argmax(score, valid):
    return np.where(valid, score, -1e9).argmax(1)

def p_random(st):
    return masked_argmax(st["rng"].random(st["valid"].shape), st["valid"])

def s_maxelev(st):
    return np.where(st["type"] == 0, st["cand"][:, :, 3], np.where(st["type"] == 1, -1.0, -2.0))

def p_maxelev(st):
    return masked_argmax(s_maxelev(st), st["valid"])

def p_geo(st):
    return np.full(len(st["valid"]), GEO_SLOT)

def s_utilfn(st):
    return st["cand"][:, :, 14] - st["pen"] / HZN

def p_utilfn(st):
    return masked_argmax(s_utilfn(st), st["valid"])

def p_rule(st):
    """Rule-based SD-WAN (incumbent): least-cost routing with failover, terrestrial > LEO > GEO.
    Sticky on the serving LEO link; fails over when the last measured throughput drops below 2 Mbps."""
    v, ty, cand = st["valid"], st["type"], st["cand"]
    bad_cur = (st["hmask"][:, -1] & (st["hist"][:, -1, 6] * 200 < 2.0))[:, None] & st["is_cur"]
    usable = v & (cand[:, :, 8] * 200 >= 2.0) & ~bad_cur
    leo_ok = usable & (ty == 0) & ~st["restricted"][:, None]
    s = np.where(leo_ok, 10 + cand[:, :, 3] + 5 * (st["is_cur"] & (cand[:, :, 5] > 0.05)), -1e9)
    s = np.where(v & (ty == 1), 1.0, s)
    s = np.where(usable & (ty == 2), 100.0, s)
    return s.argmax(1)

def p_behavior(st):
    """Logging policy: sticky max-elevation with 6% random exploration."""
    v, ty, cand = st["valid"], st["type"], st["cand"]
    s = np.where(v & (ty == 0), 10 + cand[:, :, 3] + 5 * (st["is_cur"] & (cand[:, :, 5] > 0.05)), -1e9)
    s = np.where(v & (ty == 1), 1.0 + 20 * st["is_cur"] * (st["rng"].random(len(v)) < 0.9)[:, None], s)
    s = np.where(v & (ty == 2), 2.0 + 20 * st["is_cur"] * (st["rng"].random(len(v)) < 0.9)[:, None], s)
    c = s.argmax(1)
    explore = st["rng"].random(len(v)) < 0.06
    return np.where(explore, p_random(st), c)

def p_oracle(st):
    return st["_y_true"].argmax(1)

def rule_filter(score, st):
    """Knowledge-based guard: licence geofence, latency SLA for ops traffic, expiring links."""
    v, ty, cand = st["valid"], st["type"], st["cand"]
    ok = v.copy()
    ok &= ~((ty == 0) & st["restricted"][:, None])
    ops = st["user"][:, 0] > 0.5
    ok2 = ok & ~((ty == 1) & ops[:, None])
    ok = np.where(ok2.any(1, keepdims=True), ok2, ok)
    ok3 = ok & ~((cand[:, :, 5] <= 0.05) & (ty == 0))
    ok = np.where(ok3.any(1, keepdims=True), ok3, ok)
    ok = np.where(ok.any(1, keepdims=True), ok, v)
    return np.where(ok, score, -1e9).argmax(1)


# learned rankers
def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))


class Ranker(nn.Module):
    """Context-aware sequential ranker. use_hist / use_tel switch the two sequence inputs on and off."""
    def __init__(self, d=64, use_hist=True, use_tel=True):
        super().__init__()
        self.use_hist, self.use_tel = use_hist, use_tel
        if use_tel:
            self.tel_gru = nn.GRU(2, 16, batch_first=True)
        self.cand = mlp(N_CAND + N_USER + (16 if use_tel else 0), 128, d)
        if use_hist:
            self.tok = nn.Linear(FH, d)
            self.pos = nn.Parameter(torch.zeros(1, LH, d))
            self.null = nn.Parameter(torch.zeros(1, 1, d))
            self.enc = nn.TransformerEncoderLayer(d, 4, 128, dropout=0.0, batch_first=True, norm_first=True)
            self.xattn = nn.MultiheadAttention(d, 4, batch_first=True)
        self.out = mlp(d * (3 if use_hist else 1), 128, 1)

    def forward(self, cand, tel, user, hist, hmask):
        B, K, _ = cand.shape
        x = [cand, user[:, None].expand(B, K, -1)]
        if self.use_tel:
            m = (tel >= 0).float()
            seq = torch.stack([tel * m, m], -1).reshape(B * K, TEL_LEN, 2)
            x.append(self.tel_gru(seq)[1][0].reshape(B, K, 16))
        h = self.cand(torch.cat(x, -1))
        if self.use_hist:
            tok = torch.cat([self.null.expand(B, 1, -1), self.tok(hist) + self.pos], 1)
            pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool), ~hmask], 1)
            e = self.enc(tok, src_key_padding_mask=pad)
            a, _ = self.xattn(h, e, e, key_padding_mask=pad)
            keep = (~pad).float()[:, :, None]
            summ = (e * keep).sum(1) / keep.sum(1)
            h = torch.cat([h, a, summ[:, None].expand(B, K, -1)], -1)
        return self.out(h).squeeze(-1)


class SeqOnly(nn.Module):
    """Sequence-only baseline (next-item style): predicts the next best link type from history alone."""
    def __init__(self, d=48):
        super().__init__()
        self.gru = nn.GRU(FH + 1, d, batch_first=True); self.out = nn.Linear(d, 3)
    def forward(self, hist, hmask):
        return self.out(self.gru(torch.cat([hist, hmask[:, :, None].float()], -1))[1][0])


class Data:
    def __init__(self, S, R):
        V, T = S["valid"].shape[:2]
        self.V, self.T = V, T
        self.cand = R["cand"].reshape(V * T, N_SLOTS, N_CAND)
        self.tel = S["tel"].reshape(V * T, N_SLOTS, TEL_LEN)
        self.user = S["user"].reshape(V * T, N_USER)
        self.valid = S["valid"].reshape(V * T, N_SLOTS)
        self.y = np.where(self.valid, S["y_stay"].reshape(V * T, N_SLOTS) - self.cand[:, :, 17] / HZN, 0).astype(np.float32)
        self.tokp = np.concatenate([np.zeros((V, LH, FH), dtype=np.float32), R["tok"]], 1)
        self.type = S["type"].reshape(V * T, N_SLOTS)
        self.vid = np.repeat(S["vid"], T)
        self.n = V * T

    def hist(self, idx):
        v, t = idx // self.T, idx % self.T
        w = self.tokp[v[:, None], t[:, None] + np.arange(LH)[None, :]]
        m = (t[:, None] + np.arange(LH)[None, :]) >= LH
        return w, m

    def batch(self, idx):
        h, m = self.hist(idx)
        f = torch.from_numpy
        return (f(self.cand[idx]), f(self.tel[idx]), f(self.user[idx]), f(h), f(m), f(self.y[idx]), f(self.valid[idx]))


def rank_loss(s, y, valid):
    mse = ((s - y) ** 2 * valid).sum() / valid.sum()
    tgt = F.softmax(torch.where(valid, y, torch.full_like(y, -1e4)) / 0.05, -1)
    logp = F.log_softmax(torch.where(valid, s, torch.full_like(s, -1e4)) / 0.05, -1)
    return mse + 0.02 * -(tgt * logp).sum(-1).mean()


def predict(model, D, bs=4096):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, D.n, bs):
            b = D.batch(np.arange(i, min(i + bs, D.n)))
            out.append(model(*b[:5]).numpy())
    return np.concatenate(out)


def offline_metrics(score, D):
    v = D.valid; multi = v.sum(1) >= 2
    s = np.where(v, score, -1e9)[multi]; y = np.where(v, D.y, -1e9)[multi]; vv = v[multi]
    order = np.argsort(-s, 1); best = y.argmax(1)
    top = order[:, 0]; ar = np.arange(len(y))
    hit = (y[ar, top] >= y.max(1) - 1e-6).mean()
    rank = (order == best[:, None]).argmax(1) + 1
    lo = np.where(vv, y, 9).min(1, keepdims=True)
    gain = np.where(vv, (y - lo) / np.maximum(y.max(1, keepdims=True) - lo, 1e-6), 0)
    disc = 1 / np.log2(np.arange(2, 5))
    dcg = (np.take_along_axis(gain, order[:, :3], 1) * disc).sum(1)
    idcg = (-np.sort(-gain, 1)[:, :3] * disc).sum(1)
    return dict(hit1=float(hit), ndcg3=float((dcg / np.maximum(idcg, 1e-9)).mean()), mrr=float((1 / rank).mean()),
                regret=float((y.max(1) - y[ar, top]).mean()))


def train_ranker(Dtr, Dva, seed, **kw):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = Ranker(**kw); opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=EPOCHS * (Dtr.n // 512 + 1))
    best, best_state = 1e9, None
    for ep in range(EPOCHS):
        model.train(); perm = rng.permutation(Dtr.n)
        for i in range(0, Dtr.n, 512):
            b = Dtr.batch(np.sort(perm[i:i + 512]))
            loss = rank_loss(model(*b[:5]), b[5], b[6])
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        m = offline_metrics(predict(model, Dva), Dva)
        if m["regret"] < best:
            best, best_state = m["regret"], {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval()
    return model


def ranker_policy(model, filt=False):
    def pol(st):
        f = torch.from_numpy
        with torch.no_grad():
            s = model(f(st["cand"]), f(st["tel"]), f(st["user"]), f(st["hist"]), f(st["hmask"])).numpy()
        return rule_filter(s, st) if filt else masked_argmax(s, st["valid"])
    return pol


# LightGBM (context-aware, pointwise)
def flat(D):
    X = np.concatenate([D.cand, np.repeat(D.user[:, None], N_SLOTS, 1)], 2)
    return X[D.valid], D.y[D.valid]

def train_gbm(Dtr, Dva):
    Xt, yt = flat(Dtr); Xv, yv = flat(Dva)
    return lgb.train(dict(objective="regression", learning_rate=0.05, num_leaves=63, min_data_in_leaf=50,
                          feature_fraction=0.9, verbose=-1, num_threads=2),
                     lgb.Dataset(Xt, yt), 600 if not QUICK else 100, valid_sets=[lgb.Dataset(Xv, yv)],
                     callbacks=[lgb.early_stopping(40, verbose=False)])

def gbm_scores(g, cand, user):
    X = np.concatenate([cand, np.repeat(user[:, None], N_SLOTS, 1)], 2)
    return g.predict(X.reshape(-1, X.shape[-1])).reshape(cand.shape[:2])


# collaborative filtering (matrix factorisation on served interactions)
def buckets(cand, ty):
    elb = np.digitize(cand[:, :, 3], [np.sin(np.deg2rad(40)), np.sin(np.deg2rad(60))])
    sec = ((np.arctan2(cand[:, :, 6], cand[:, :, 7]) + np.pi) / (2 * np.pi) * 8).astype(int).clip(0, 7)
    return np.where(ty == 0, elb * 8 + sec, np.where(ty == 1, 24 + sec, 32))

class MF(nn.Module):
    def __init__(self, nu=100, ni=33, d=8):
        super().__init__()
        self.pu, self.qi = nn.Embedding(nu + 1, d), nn.Embedding(ni, d)
        self.bu, self.bi = nn.Embedding(nu + 1, 1), nn.Embedding(ni, 1)
        self.mu = nn.Parameter(torch.zeros(1))
        for e in (self.pu, self.qi): nn.init.normal_(e.weight, 0, 0.05)
        for e in (self.bu, self.bi): nn.init.zeros_(e.weight)
    def forward(self, u, i):
        return self.mu + self.bu(u).squeeze(-1) + self.bi(i).squeeze(-1) + (self.pu(u) * self.qi(i)).sum(-1)

def train_cf(Dtr, Ltr):
    c = Ltr["choice"].reshape(-1).astype(np.int64); ar = np.arange(Dtr.n)
    item = buckets(Dtr.cand, Dtr.type)[ar, c]; r = Dtr.y[ar, c]
    u, i, r = torch.from_numpy(Dtr.vid.astype(np.int64)), torch.from_numpy(item), torch.from_numpy(r)
    torch.manual_seed(0); m = MF(); opt = torch.optim.Adam(m.parameters(), lr=0.02, weight_decay=1e-5)
    for _ in range(150 if not QUICK else 40):
        loss = ((m(u, i) - r) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():   # cold-start user = "unknown" row 100 kept at zero
        m.pu.weight[100] = 0; m.bu.weight[100] = 0
    return m

def cf_scores(m, cand, ty, vid, pen):
    B = buckets(cand, ty)
    u = torch.from_numpy(np.where(vid < 100, vid, 100).astype(np.int64))[:, None].expand(-1, N_SLOTS)
    with torch.no_grad():
        return m(u, torch.from_numpy(B)).numpy() - pen / HZN


def train_seq(Dtr, seed=0):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = SeqOnly(); opt = torch.optim.Adam(m.parameters(), lr=2e-3)
    yb = np.where(Dtr.valid, Dtr.y, -9).argmax(1); lab = Dtr.type[np.arange(Dtr.n), yb].astype(np.int64)
    for ep in range(3 if not QUICK else 1):
        perm = rng.permutation(Dtr.n)
        for i in range(0, Dtr.n, 512):
            idx = np.sort(perm[i:i + 512]); h, mk = Dtr.hist(idx)
            loss = F.cross_entropy(m(torch.from_numpy(h), torch.from_numpy(mk)), torch.from_numpy(lab[idx]))
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval(); return m

def seq_scores(m, hist, hmask, cand, ty):
    with torch.no_grad():
        lg = m(torch.from_numpy(hist), torch.from_numpy(hmask)).numpy()
    return np.take_along_axis(lg, ty, 1) * 10 + cand[:, :, 3] * (ty == 0)


# --------------------------------------------------------------------------
def main():
    t0 = time.time()
    with open("data.pkl", "rb") as f:
        S = pickle.load(f)["splits"]
    logs = {k: rollout(S[k], p_behavior, record=True, seed=11 + i) for i, k in enumerate(S)}
    D = {k: Data(S[k], logs[k][1]) for k in S}
    print("behaviour logs ready %.0fs; train samples %d" % (time.time() - t0, D["train"].n), flush=True)

    res = dict(offline={}, closed={}, meta=dict(seeds=SEEDS, epochs=EPOCHS, train_samples=D["train"].n))
    tests = ["test_warm", "test_cold"]

    def add_off(name, fn):
        res["offline"][name] = {k: offline_metrics(fn(D[k]), D[k]) for k in tests}

    def add_closed(name, pol):
        res["closed"][name] = {}
        keep = {}
        for k in tests:
            L = rollout(S[k], pol, seed=5)
            res["closed"][name][k] = summarize(L, S[k]); keep[k] = L
        return keep

    def st_like(Dk):   # heuristics need a state-like dict for offline scoring
        return dict(cand=Dk.cand, type=Dk.type.astype(np.int64), pen=Dk.cand[:, :, 17], valid=Dk.valid)

    # heuristics 
    rng = np.random.default_rng(0)
    add_off("Random", lambda Dk: rng.random(Dk.valid.shape))
    add_off("Max elevation", lambda Dk: s_maxelev(st_like(Dk)))
    add_off("Utility function", lambda Dk: s_utilfn(st_like(Dk)))
    saved = {}
    for name, pol in [("Random", p_random), ("GEO only", p_geo), ("Max elevation", p_maxelev),
                      ("Rule-based SD-WAN", p_rule), ("Utility function", p_utilfn), ("Oracle", p_oracle)]:
        saved[name] = add_closed(name, pol)
    print("heuristics done %.0fs" % (time.time() - t0), flush=True)

    # CF, sequence-only, GBM 
    cf = train_cf(D["train"], logs["train"][0])
    add_off("Collaborative filtering", lambda Dk: cf_scores(cf, Dk.cand, Dk.type.astype(np.int64), Dk.vid, Dk.cand[:, :, 17]))
    add_closed("Collaborative filtering", lambda st: masked_argmax(cf_scores(cf, st["cand"], st["type"], st["vid"], st["pen"]), st["valid"]))
    sq = train_seq(D["train"])
    def seq_off(Dk):
        out = []
        for i in range(0, Dk.n, 8192):
            idx = np.arange(i, min(i + 8192, Dk.n)); h, m = Dk.hist(idx)
            out.append(seq_scores(sq, h, m, Dk.cand[idx], Dk.type[idx].astype(np.int64)))
        return np.concatenate(out)
    add_off("Sequential only", seq_off)
    add_closed("Sequential only", lambda st: masked_argmax(seq_scores(sq, st["hist"], st["hmask"], st["cand"], st["type"]), st["valid"]))
    g = train_gbm(D["train"], D["val"])
    add_off("Context GBM", lambda Dk: gbm_scores(g, Dk.cand, Dk.user))
    add_closed("Context GBM", lambda st: masked_argmax(gbm_scores(g, st["cand"], st["user"]), st["valid"]))
    print("CF / seq / GBM done %.0fs" % (time.time() - t0), flush=True)

    # neural rankers: ablation over the two sequence inputs 
    variants = [("Context MLP", dict(use_hist=False, use_tel=False)),
                ("Context + telemetry seq.", dict(use_hist=False, use_tel=True)),
                ("Context + vessel history", dict(use_hist=True, use_tel=False)),
                ("Hybrid (full)", dict(use_hist=True, use_tel=True))]
    if QUICK:
        variants = [variants[0], variants[3]]
    models = {}
    for name, kw in variants:
        offs, closeds = [], []
        for sd in SEEDS:
            m = train_ranker(D["train"], D["val"], sd, **kw)
            offs.append({k: offline_metrics(predict(m, D[k]), D[k]) for k in tests})
            closeds.append({k: summarize(rollout(S[k], ranker_policy(m), seed=5), S[k]) for k in tests})
            if sd == SEEDS[0]:
                models[name] = m
            print("  %s seed %d  warm hit1 %.3f  closed warm u %.4f cold u %.4f  (%.0fs)" % (
                name, sd, offs[-1]["test_warm"]["hit1"], closeds[-1]["test_warm"]["utility"],
                closeds[-1]["test_cold"]["utility"], time.time() - t0), flush=True)
        agg = lambda lst, k, f: [float(np.mean([x[k][f] for x in lst])), float(np.std([x[k][f] for x in lst]))]
        res["offline"][name] = {k: {f: agg(offs, k, f)[0] for f in offs[0][k]} | {f + "_std": agg(offs, k, f)[1] for f in offs[0][k]} for k in tests}
        res["closed"][name] = {k: closeds[0][k] | {"utility_mean": agg(closeds, k, "utility")[0], "utility_std": agg(closeds, k, "utility")[1],
                                                    "ho_mean": agg(closeds, k, "ho_per_h")[0], "outage_mean": agg(closeds, k, "outage")[0],
                                                    "thr_mean": agg(closeds, k, "thr")[0]} for k in tests}
    hyb = models["Hybrid (full)"]
    saved["Hybrid (full)"] = add_closed("Hybrid (full) seed0", ranker_policy(hyb))
    saved["Hybrid + rule filter"] = add_closed("Hybrid + rule filter", ranker_policy(hyb, filt=True))

    # inference latency
    b = D["test_cold"].batch(np.array([300]))
    with torch.no_grad():
        for _ in range(20): hyb(*b[:5])
        ts = []
        for _ in range(300):
            t1 = time.perf_counter(); hyb(*b[:5]); ts.append((time.perf_counter() - t1) * 1000)
    res["meta"]["latency_ms_median"] = float(np.median(ts)); res["meta"]["latency_ms_p95"] = float(np.percentile(ts, 95))
    res["meta"]["hybrid_params"] = int(sum(p.numel() for p in hyb.parameters()))
    res["meta"]["runtime_s"] = time.time() - t0

    with open("results.json", "w") as f:
        json.dump(res, f, indent=1)
    np.savez_compressed("rollouts.npz", **{f"{n}|{k}|{f}": saved[n][k][f] for n in saved for k in saved[n] for f in ["ctype", "u", "thr", "sw"]})
    torch.save(hyb.state_dict(), "hybrid.pt")
    print(json.dumps(res["meta"]))
    print("\nOFFLINE (test_warm / test_cold): hit@1  ndcg@3  mrr  regret")
    for n, r in res["offline"].items():
        print("%-28s" % n, "  ".join("%.3f %.3f %.3f %.4f" % (r[k]["hit1"], r[k]["ndcg3"], r[k]["mrr"], r[k]["regret"]) for k in tests))
    print("\nCLOSED LOOP (warm | cold): utility thr outage% ho/h inter/h viol% cost")
    for n, r in res["closed"].items():
        print("%-28s" % n, " | ".join("%.4f %6.1f %5.2f %6.1f %5.1f %5.2f %4.2f" % (
            r[k]["utility"], r[k]["thr"], r[k]["outage"], r[k]["ho_per_h"], r[k]["inter_per_h"], r[k]["viol"], r[k]["cost"]) for k in tests))


if __name__ == "__main__":
    main()
