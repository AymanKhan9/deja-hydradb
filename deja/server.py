"""stdio MCP server. The agent sees deja_load_tools and deja_call; upstream servers stay behind them.

Votes only: the 20 nearest past tasks, and each step of a multi-step task, vote for tools whose calls worked.
Memory is ~/.deja/deja.sqlite (or DEJA_HOME). The open task is written after every call, because clients kill
this process on exit, and learned on the next start.
"""
import collections, contextlib, hashlib, json, math, os, re, sys, time
from pathlib import Path
import anyio
import numpy as np
from mcp import Client, StdioServerParameters
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from deja.memory import Memory
from deja.rank import bind, memory_rank, pack, rank, tp

BUDGET = int(os.environ.get("DEJA_BUDGET", 1000))
LISTED = int(os.environ.get("DEJA_LISTED", 10))
TOPUP = int(os.environ.get("DEJA_TOPUP", BUDGET // 2))
log = lambda *a: print(*a, file=sys.stderr, flush=True)

def api_name(server, tool):
    s = re.sub(r"[^a-zA-Z0-9_-]", "_", f"{server}-{tool}")
    return s if len(s) <= 64 else s[:55] + "_" + hashlib.md5(s.encode()).hexdigest()[:8]

class Deja:
    def __init__(self, home):
        from fastembed import TextEmbedding
        self.mem = Memory(home)
        self.model = TextEmbedding("BAAI/bge-small-en-v1.5", threads=2)
        self.ups, self.cat, self.names = {}, {}, []
        self.TE = np.zeros((0, 384), np.float32)
        self.cur, self.clauses = None, {}
        self.vec_path = Path(home) / "tool_vecs.npz"
        self.vec_cache = self._read_vecs()
        self.up = anyio.Event()
        self.mem.recover(self.embed)
        log(f"deja: {self.mem.N} past tasks" + ("" if self.mem.learns else "; another Deja is learning, this one only serves"))

    def close(self):
        self.mem.close()

    def embed(self, texts):
        if not texts:
            return np.zeros((0, 384), np.float32)
        E = np.array(list(self.model.embed(texts)), dtype=np.float32)
        E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
        return E

    def _read_vecs(self):
        if not self.vec_path.exists():
            return {}
        with np.load(self.vec_path) as z:
            return {k: np.array(z[k], dtype=np.float32) for k in z.files}

    def cached(self, texts):
        keys = ["v" + hashlib.sha1(t.encode()).hexdigest() for t in texts]
        new = sorted({k: t for k, t in zip(keys, texts) if k not in self.vec_cache}.items())
        if new:
            got = self.embed([t for _, t in new])
            self.vec_cache.update(zip((k for k, _ in new), got))
            if self.mem.learns:
                np.savez(self.vec_path, **self.vec_cache)
        if not keys:
            return np.zeros((0, 384), np.float32)
        return np.array([self.vec_cache[k] for k in keys], np.float32)

    async def refresh(self):
        cat = {}
        for srv, c in self.ups.items():
            cursor = None
            while True:
                r = await c.list_tools(cursor=cursor, cache_mode="bypass")
                for t in r.tools:
                    n = api_name(srv, t.name)
                    d = t.description or ""
                    cat[n] = {"name": n, "server": srv, "tool": t.name, "description": d, "schema": t.input_schema,
                              "text": f"{n}: {d}", "tokens": max(1, len(json.dumps(t.input_schema)) // 4 + len(d) // 4 + 8)}
                cursor = r.next_cursor
                if not cursor:
                    break
        if set(cat) != set(self.cat) or any(cat[n]["text"] != self.cat[n]["text"] for n in cat):
            self.cat = cat
            self.names = sorted(cat)
            self.nix = {n: k for k, n in enumerate(self.names)}
            self.TE = await anyio.to_thread.run_sync(self.cached, [cat[n]["text"] for n in self.names])
            bind(cat, self.names)
            log(f"catalog: {len(cat)} tools from {len(self.ups)} servers")

    def save_pending(self):
        c = self.cur
        if not self.mem.learns or not c or not c.get("q"):
            return
        body = {}
        for k, v in c.items():
            if k == "qvec" or isinstance(v, np.ndarray):
                continue
            body[k] = sorted(v) if isinstance(v, set) else v
        raw = json.dumps(body).encode()
        body["_id"] = hashlib.sha256(raw).hexdigest()
        self.mem.pending.write_bytes(json.dumps(body).encode())

    def finish(self):
        c, self.cur = self.cur, None
        if not self.mem.learns or not c or not c["calls"] or c.get("qvec") is None:
            return
        digest = None
        if self.mem.pending.is_file():
            try:
                digest = json.loads(self.mem.pending.read_text()).get("_id")
            except json.JSONDecodeError:
                digest = None
        self.mem.learn(c["q"], c["qvec"], c["calls"], pending_id=digest)
        self.mem.pending.unlink(missing_ok=True)

    def full(self, n):
        return {"name": n, "description": self.cat[n]["description"], "input_schema": self.cat[n]["schema"]}

    def _embed_clauses(self, texts):
        missing = [t for t in texts if t not in self.clauses]
        if missing:
            for t, row in zip(missing, self.embed(missing)):
                self.clauses[t] = row
        if not texts:
            dim = self.TE.shape[1] if self.TE.ndim == 2 and self.TE.shape[1] else 384
            return np.zeros((0, dim), np.float32)
        return np.stack([self.clauses[t] for t in texts])

    async def load(self, task, more):
        await self.up.wait()
        if more and self.cur and task.strip() in ("", self.cur["q"]):
            got = [n for n in more if n in self.cat]
            self.cur["more"] |= set(got) - set(self.cur["loaded"])
            self.save_pending()
            return {"tools": [self.full(n) for n in got], "unknown": [n for n in more if n not in self.cat]}
        self.finish()
        await self.refresh()
        if not self.names:
            return {"tools": [], "note": "no upstream tools"}
        qv = self.embed([task])[0]
        sim = self.TE @ qv
        held = self.mem.quarantined()
        active = set(self.names) - held
        V = [self.names[k] for k in np.argsort(-sim, kind="stable") if self.names[k] in active][:400]
        ranked = memory_rank(self.mem, task, qv, sim, V, self.nix, self._embed_clauses, active=active)
        picked = pack(ranked, self.cat, BUDGET)
        listed = [n for n in ranked if n not in picked][:LISTED]
        self.cur = {"q": task, "qvec": qv, "calls": {}, "loaded": picked, "more": set(), "ranked": ranked[:60], "topup_left": TOPUP}
        return {"tools": [self.full(n) for n in picked],
                "also_available": [{"name": n, "description": self.cat[n]["description"][:100]} for n in listed],
                "memory": {"past_tasks": self.mem.N, "quarantined": sorted(held)},
                "how": "Call a tool with deja_call(tool, arguments). To use a listed tool, call deja_load_tools with the same task and more=[names]."}

    async def call(self, tool, arguments):
        await self.up.wait()
        if tool not in self.cat:
            raise ToolError(f"unknown tool {tool!r}: call deja_load_tools first")
        if self.cur is None:
            self.cur = {"q": "", "qvec": None, "calls": {}, "loaded": [], "more": set()}
        c = self.cat[tool]
        try:
            r = await self.ups[c["server"]].call_tool(c["tool"], arguments or {})
        except Exception as e:
            self.cur["calls"][tool] = self.cur["calls"].get(tool, False)
            self.save_pending()
            raise ToolError(f"{type(e).__name__}: {e}")
        self.cur["calls"][tool] = self.cur["calls"].get(tool, False) or not r.is_error
        self.save_pending()
        text = "\n".join(getattr(b, "text", None) or f"[{b.type} content]" for b in r.content) or json.dumps(r.structured_content)
        if r.is_error:
            raise ToolError(text)
        nxt = self.next_tools()
        return text + ("\n\n---\nDeja: tools this task will likely need next, now loaded (call them with deja_call):\n"
                       + json.dumps([self.full(n) for n in nxt]) if nxt else "")

    def next_tools(self):
        c = self.cur
        if not c.get("ranked") or c["topup_left"] <= 0:
            return []
        co = collections.Counter()
        for a in [n for n, ok in c["calls"].items() if ok]:
            for b, v in self.mem.co_scores([a]).items():
                co[b] = max(co[b], v)
        pos = {n: k for k, n in enumerate(c["ranked"])}
        held = self.mem.quarantined()
        cand = [n for n in set(co) | set(c["ranked"]) if n in self.cat and n not in held and n not in c["loaded"] and n not in c["calls"]]
        if not any(co.get(n) for n in cand):
            return []
        score = lambda n: co.get(n, 0) + 0.5 * math.exp(-pos.get(n, 10 ** 6) / 20) - tp(n)
        got = pack(rank(cand, score), self.cat, c["topup_left"])
        c["topup_left"] -= sum(self.cat[n]["tokens"] for n in got)
        c["loaded"] = c["loaded"] + got
        c.setdefault("topped_up", []).extend(got)
        return got

def serve(config: Path):
    config = Path(config)
    if not config.is_file():
        log(f"no upstream config at {config}. Run `deja install` or pass the path to an mcpServers JSON file.")
        raise SystemExit(1)
    specs = json.loads(config.read_text()).get("mcpServers") or {}
    home = Path(os.environ.get("DEJA_HOME", Path.home() / ".deja"))
    servers = ", ".join(specs) or "(none configured)"
    D = {"deja": None}

    async def hold(name, spec, ready, stop):
        target = spec["url"] if "url" in spec else StdioServerParameters(
            command=spec["command"], args=spec.get("args", []), env=spec.get("env"))
        try:
            async with Client(target) as c:
                D["deja"].ups[name] = c
                ready.set()
                await stop.wait()
        except Exception as e:
            log(f"upstream {name} failed: {type(e).__name__}: {e}")
        finally:
            if D["deja"]:
                D["deja"].ups.pop(name, None)
            ready.set()

    @contextlib.asynccontextmanager
    async def lifespan(server):
        D["deja"] = Deja(home)
        t0, stop = time.time(), anyio.Event()
        ready = {n: anyio.Event() for n in specs}
        async def start():
            for e in ready.values():
                await e.wait()
            await D["deja"].refresh()
            D["deja"].up.set()
            log(f"{len(D['deja'].ups)}/{len(specs)} upstreams up in {time.time() - t0:.1f}s")
        async with anyio.create_task_group() as tg:
            for n, spec in specs.items():
                tg.start_soon(hold, n, spec, ready[n], stop)
            tg.start_soon(start)
            try:
                yield None
            finally:
                D["deja"].finish()
                D["deja"].close()
                stop.set()

    mcp = MCPServer("deja", lifespan=lifespan, instructions=(
        f"Deja holds the tools of these MCP servers: {servers}. When a task could use one of them, call deja_load_tools with the "
        "user's task first: it returns the tools that fit. Then call them with deja_call."))

    @mcp.tool(description=f"""Get the tools for a task from these MCP servers: {servers}. Call this first with the user's task, in their
words. Returns full definitions of the tools to use and a short list of other relevant tools; pass the same task with
more=[names] to load listed ones.""")
    async def deja_load_tools(task: str, more: list[str] | None = None) -> str:
        return json.dumps(await D["deja"].load(task, more or []))

    @mcp.tool()
    async def deja_call(tool: str, arguments: dict | None = None) -> str:
        """Call a tool returned by deja_load_tools, with arguments matching its input_schema."""
        return await D["deja"].call(tool, arguments)

    mcp.run("stdio")
