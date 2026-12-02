"""Votes-only loadout. Same weights as retr.memory_rank; this copy is what the installed server runs.

The research module pulls Toucan and pyarrow, which the `deja` wheel does not ship. RAMP defaults to 20
here (a ~60-tool catalog). retr.py keeps 400, the value fit on Toucan's 2,236 tools.
"""
import collections, math, os, re, unicodedata
import numpy as np

STOP = set("a an the and or of to in on for with by from at is are be this that these those i me my we our you your it its as "
           "can could would should will do does did have has had need want help please also then than what which who how when where "
           "about into using use get find give make show tell any some all each other more most just like so if not no".split())
SPLIT = re.compile(r"(?<=[.?!;])\s+|,?\s+and then\s+|,\s+then\s+|,\s+and finally\s+|,\s+and\s+(?=[a-z]+\s)", re.I)
LAM, CLAUSE, TOKPEN = 1.0, 0.5, 0.05
HYB_MU = float(os.environ.get("DEJA_HYB_MU", 0.15))
RAMP = int(os.environ.get("DEJA_RAMP", 20))

def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", s)).strip()

def terms(q):
    return {w for w in norm(q).split() if w not in STOP and len(w) > 2}

def clauses(q):
    s = [x.strip() for x in SPLIT.split(q) if x and len(x.split()) >= 4]
    return s[:6] if len(s) > 1 else []

def ramp(L):
    return min(1.0, L.N / RAMP) if RAMP else 1.0

def rank(cand, score):
    return sorted(cand, key=lambda n: (-round(float(score(n)), 9), n))

def pack(ranked, cat, budget):
    out, used = [], 0
    for n in ranked:
        if used + cat[n]["tokens"] <= budget:
            out.append(n); used += cat[n]["tokens"]
    return out

class BM25:
    def __init__(s, cat, names, k1=1.2, b=0.75):
        s.n, s.k1, s.b = len(names), k1, b
        docs = [norm(cat[n]["text"]).split() for n in names]
        s.dl = np.array([len(d) for d in docs], dtype=np.float32)
        s.avg = float(s.dl.mean()) if s.n else 1.0
        s.avg = s.avg or 1.0
        s.post = collections.defaultdict(dict)
        for k, d in enumerate(docs):
            for w, c in collections.Counter(d).items():
                s.post[w][k] = c
    def __call__(s, q):
        out = np.zeros(s.n, dtype=np.float32)
        for w in terms(q):
            p = s.post.get(w)
            if not p:
                continue
            idf = math.log(1 + (s.n - len(p) + 0.5) / (len(p) + 0.5))
            ks = np.fromiter(p.keys(), int); tf = np.fromiter(p.values(), np.float32)
            out[ks] += idf * tf * (s.k1 + 1) / (tf + s.k1 * (1 - s.b + s.b * s.dl[ks] / s.avg))
        return out

_BM, _LT = None, {}

def bind(cat, names):
    global _BM, _LT
    _BM = BM25(cat, names) if names else None
    _LT = {n: math.log(cat[n]["tokens"]) for n in cat}

def tp(n):
    return TOKPEN * _LT[n]

def base_scores(q, sim):
    if not HYB_MU or _BM is None:
        return sim
    bs = _BM(q)
    return sim + HYB_MU * bs / (bs.max() or 1.0)

def live(active):
    if active is None:
        return lambda d: d
    def keep(d):
        return {n: v for n, v in d.items() if n in active}
    return keep

def clause_matrix(q, embed):
    c = clauses(q)
    if not c:
        return np.zeros((0, 1), np.float32)
    return embed(c)

def memory_rank(L, q, qvec, sim, V, nix, embed, active=None):
    """Base relevance, plus votes from the 20 nearest past tasks and from each step. No graph hops."""
    keep = live(active)
    b = base_scores(q, sim)
    kn, cl = map(keep, L.task_and_step_votes(qvec, clause_matrix(q, embed)))
    r = ramp(L)
    score = lambda n: b[nix[n]] + r * (LAM * kn.get(n, 0) + CLAUSE * cl.get(n, 0)) - tp(n)
    return rank(set(V[:200]) | set(kn) | set(cl), score)
