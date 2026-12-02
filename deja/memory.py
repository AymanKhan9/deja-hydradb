"""SQLite memory for one machine. The in-memory mirror is rebuilt from the tables, so a restart
serves the same votes. A second process that cannot take the lock serves that snapshot and does not write.
"""
import collections, fcntl, hashlib, json, sqlite3
from pathlib import Path
import numpy as np

Q_WIN, Q_FAIL, PROBE, KNN, VOTE_POW = 5, 4, 200, 20, 8

def tally(nb, used):
    z = sum(w for _, w in nb)
    out = collections.Counter()
    if z:
        for i, w in nb:
            for g in used.get(i, ()):
                out[g] += w / z
    return out

class Memory:
    def __init__(self, home):
        self.home = Path(home)
        self.home.mkdir(parents=True, exist_ok=True)
        self.pending = self.home / "pending.json"
        self.log = self.home / "tasks.jsonl"
        self.lockf = open(self.home / "learn.lock", "a+")
        try:
            fcntl.flock(self.lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.learns = True
        except BlockingIOError:
            self.learns = False   # another session is learning: serve the snapshot, don't write
        self.db = sqlite3.connect(self.home / "deja.sqlite", isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA busy_timeout=3000")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS tasks (id INTEGER PRIMARY KEY, q TEXT NOT NULL, emb BLOB NOT NULL, unserved INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS calls (task_id INTEGER NOT NULL, seq INTEGER NOT NULL, tool TEXT NOT NULL, ok INTEGER NOT NULL, PRIMARY KEY (task_id, seq));
            CREATE TABLE IF NOT EXISTS applied (id TEXT PRIMARY KEY);
        """)
        self._load()

    def close(self):
        self.db.close()
        try:
            fcntl.flock(self.lockf, fcntl.LOCK_UN)
        finally:
            self.lockf.close()

    def _load(self):
        rows = self.db.execute("SELECT id, emb, unserved FROM tasks ORDER BY id").fetchall()
        by_task = collections.defaultdict(list)
        for tid, seq, tool, ok in self.db.execute("SELECT task_id, seq, tool, ok FROM calls ORDER BY task_id, seq"):
            by_task[tid].append((tool, bool(ok)))
        embs, self.past, self.pastgold = [], [], {}
        self.recent = collections.defaultdict(lambda: collections.deque(maxlen=Q_WIN))
        self.co, self.uses, self.N = collections.defaultdict(collections.Counter), collections.Counter(), 0
        for tid, emb, unserved in rows:
            pairs = by_task.get(tid, [])
            oks = [t for t, ok in pairs if ok]
            fails = [t for t, ok in pairs if not ok]
            for g in oks:
                self.recent[g].append(1)
            for g in fails:
                self.recent[g].append(0)
            if unserved:
                continue
            i = len(embs)
            embs.append(np.frombuffer(emb, dtype=np.float32).copy())
            self.past.append(i)
            self.pastgold[i] = sorted(oks)
            self.N += 1
            for g in oks:
                self.uses[g] += 1
                for h in oks:
                    if g != h:
                        self.co[g][h] += 1
        self.Q = np.vstack(embs) if embs else np.zeros((0, 0), np.float32)

    def learn(self, q, qvec, calls, pending_id=None):
        if not self.learns:
            return False
        if pending_id and self.db.execute("SELECT 1 FROM applied WHERE id=?", (pending_id,)).fetchone():
            return False
        qvec = np.asarray(qvec, np.float32).reshape(-1)
        ok = [n for n, v in calls.items() if v]
        failed = [n for n, v in calls.items() if not v]
        unserved = not ok
        self.db.execute("BEGIN")
        try:
            tid = self.db.execute("INSERT INTO tasks(q, emb, unserved) VALUES (?, ?, ?)", (q, qvec.tobytes(), int(unserved))).lastrowid
            for seq, n in enumerate(ok + failed):
                self.db.execute("INSERT INTO calls(task_id, seq, tool, ok) VALUES (?, ?, ?, ?)", (tid, seq, n, int(n in ok)))
            if pending_id:
                self.db.execute("INSERT INTO applied(id) VALUES (?)", (pending_id,))
            self.db.execute("COMMIT")
        except Exception:
            self.db.execute("ROLLBACK")
            raise
        row = {"q": q, "gold": list(calls), "gold_ok": ok, "failed": failed}
        if unserved:
            row["unserved"] = True
        with self.log.open("a") as f:
            f.write(json.dumps(row) + "\n")
        self._load()
        return True

    def recover(self, embed):
        """A client may kill the server on exit. The open task was written after every call; learn it once."""
        if not self.learns or not self.pending.is_file():
            return
        raw = self.pending.read_bytes()
        try:
            c = json.loads(raw)
        except json.JSONDecodeError:
            self.pending.unlink(missing_ok=True)
            return
        calls = c.get("calls") or {}
        calls = {str(k): bool(v) for k, v in calls.items()} if isinstance(calls, dict) else {}
        digest = c.get("_id") or hashlib.sha256(raw).hexdigest()
        if c.get("q") and calls:
            self.learn(str(c["q"]), embed([str(c["q"])])[0], calls, pending_id=digest)
        self.pending.unlink(missing_ok=True)

    def neighbours(self, qvec):
        if not self.past:
            return []
        ids = np.array(self.past)
        sc = self.Q[ids] @ qvec
        top = np.argsort(-sc, kind="stable")[:KNN]
        return [(int(ids[j]), max(float(sc[j]), 0.0)) for j in top]

    def task_and_step_votes(self, qvec, C):
        nbs = [[(i, w ** VOTE_POW) for i, w in self.neighbours(v)] for v in (qvec, *C)]
        if not nbs[0]:
            return {}, {}
        used = {i: self.pastgold[i] for i, _ in ((i, 0) for i in sorted({i for nb in nbs for i, _ in nb}))}
        cl = collections.Counter()
        for nb in nbs[1:]:
            for g, x in tally(nb, used).items():
                cl[g] = max(cl[g], x)
        return dict(tally(nbs[0], used)), dict(cl)

    def held(self):
        return {n for n, d in self.recent.items() if len(d) == Q_WIN and d.count(0) >= Q_FAIL}

    def probing(self, n):
        return (self.N + int(hashlib.md5(n.encode()).hexdigest()[:8], 16)) % PROBE == 0

    def quarantined(self):
        return {n for n in self.held() if not self.probing(n)}

    def co_scores(self, seeds):
        out = collections.Counter()
        for r, a in enumerate(seeds):
            if not self.uses[a]:
                continue
            for b, n in self.co[a].items():
                out[b] = max(out[b], n / self.uses[a] / (1 + r))
        return out
