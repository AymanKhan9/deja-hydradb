"""End-to-end check of the local Deja server. No HydraDB.
  uv run python product_check.py
A scripted MCP client -> `deja serve` -> three fixture servers (proxy_check.py). Budget 110, ramp 3, so a loadout has to choose.
"""
import asyncio, hashlib, json, os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np

def memory_checks():
    from deja.memory import Memory
    from deja import rank as R
    rng = np.random.default_rng(0)
    def unit():
        v = rng.standard_normal(8).astype(np.float32)
        v /= np.linalg.norm(v)
        return v
    def probe(n, k):
        return (k + int(hashlib.md5(n.encode()).hexdigest()[:8], 16)) % 200 == 0
    bad = "bad-tool"
    for i in range(1000):
        bad = f"bad-tool-{i}"
        if not any(probe(bad, k) for k in range(12)):
            break
    d = tempfile.mkdtemp()
    m = Memory(d)
    m2 = Memory(d)
    assert m.learns and not m2.learns
    for k in range(5):
        m.learn(f"alerts {k}", unit(), {bad: False, "good-tool": True})
    assert m.N == 5 and bad in m.quarantined() and "good-tool" not in m.quarantined()
    assert m2.learn("nope", unit(), {"good-tool": True}) is False and m2.N == 0
    n = m.N
    m.learn("nothing worked", unit(), {bad: False})
    assert m.N == n
    m.learn("picnic", unit(), {"weather-get_forecast": True, "notes-add_note": True})
    assert m.co_scores(["weather-get_forecast"])["notes-add_note"] > 0
    m2.close(); m.close()
    m3 = Memory(d)
    assert m3.N == 6 and bad in m3.quarantined()
    assert m3.co_scores(["weather-get_forecast"])["notes-add_note"] > 0
    m3.close()
    raw = json.dumps({"q": "Organise a picnic in Nantes this weekend", "calls": {"weather-get_forecast": True, "notes-add_note": True}, "loaded": [], "more": []}).encode()
    p = Path(d) / "pending.json"
    p.write_bytes(raw)
    m4 = Memory(d)
    before = m4.N
    m4.recover(lambda texts: np.stack([unit() for _ in texts]))
    assert m4.N == before + 1 and not p.exists()
    p.write_bytes(raw)
    m4.recover(lambda texts: np.stack([unit() for _ in texts]))
    assert m4.N == before + 1
    m4.close()
    # a repeated success outranks a tool that only looks related
    cat = {"alpha": {"name": "alpha", "text": "alpha: add a note to the notebook", "tokens": 20},
           "beta": {"name": "beta", "text": "beta: convert currency amounts", "tokens": 20}}
    names = ["alpha", "beta"]
    R.bind(cat, names)
    d2 = tempfile.mkdtemp()
    mv = Memory(d2)
    qv = np.zeros(8, np.float32); qv[0] = 1
    for i in range(max(R.RAMP, 1)):
        mv.learn(f"picnic {i}", qv, {"alpha": True})
    sim = np.array([0.2, 0.95], np.float32)
    ranked = R.memory_rank(mv, "organise a picnic", qv, sim, names, {n: i for i, n in enumerate(names)}, lambda texts: (_ for _ in ()).throw(AssertionError(texts)), active=set(names))
    assert ranked[0] == "alpha", ranked
    mv.close()

def install_checks():
    home = tempfile.mkdtemp()
    env = {**os.environ, "DEJA_HOME": home}
    r = subprocess.run([sys.executable, "-m", "deja", "install", "--print"], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert "DEJA_RAMP=20" in r.stdout and "DEJA_BUDGET=1000" in r.stdout and "serve" in r.stdout and "mcpServers" in r.stdout, r.stdout
    cfg = os.path.join(home, "upstreams.json")
    assert "mcpServers" in open(cfg).read()
    missing = subprocess.run([sys.executable, "-m", "deja", "serve", os.path.join(home, "missing.json")], env=env, capture_output=True, text=True, timeout=30)
    assert missing.returncode != 0 and "no upstream config" in missing.stderr, missing.stderr

HERE = os.path.dirname(os.path.abspath(__file__))
from mcp import Client, StdioServerParameters
TMP = tempfile.mkdtemp(); HOME = os.path.join(TMP, "deja"); FLAG = os.path.join(TMP, "drop")
CFG = os.path.join(TMP, "upstreams.json")
env_up = {**os.environ, "DROP_FLAG": FLAG}
json.dump({"mcpServers": {n: {"command": sys.executable, "args": [os.path.join(HERE, "proxy_check.py"), "serve", n], "env": env_up}
                          for n in ("weather", "notes", "calendar")}}, open(CFG, "w"))
child = {**os.environ, "DEJA_HOME": HOME, "DEJA_BUDGET": "110", "DEJA_LISTED": "3", "DEJA_RAMP": "3",
         "FASTEMBED_CACHE_PATH": os.environ.get("FASTEMBED_CACHE_PATH", "/tmp/fastembed_cache")}
PROXY = StdioServerParameters(command=sys.executable, args=["-m", "deja", "serve", CFG], cwd=HERE, env=child)

async def load(c, task, more=None):
    r = await c.call_tool("deja_load_tools", {"task": task, **({"more": more} if more else {})})
    return json.loads(r.content[0].text)

async def call(c, tool, args):
    r = await c.call_tool("deja_call", {"tool": tool, "arguments": args})
    return not r.is_error, r.content[0].text

async def main():
    out = {}
    logf = os.path.join(HOME, "tasks.jsonl")
    async with Client(PROXY) as c:
        tools = (await c.list_tools()).tools
        out["agent_sees"] = sorted(t.name for t in tools)
        assert out["agent_sees"] == ["deja_call", "deja_load_tools"]
        desc = next(t.description for t in tools if t.name == "deja_load_tools")
        assert all(s in desc for s in ("weather", "notes", "calendar")), desc
        first = await load(c, "Organise a picnic in Paris this weekend")
        out["picnic_loadout_before_learning"] = [t["name"] for t in first["tools"]]
        assert "weather-get_forecast" in out["picnic_loadout_before_learning"] and "calendar-list_events" in out["picnic_loadout_before_learning"], out
        for city in ("Paris", "Lyon", "Nice"):
            if city != "Paris":
                await load(c, f"Organise a picnic in {city} this weekend")
            assert (await call(c, "weather-get_forecast", {"city": city}))[0]
            assert (await call(c, "notes-add_note", {"text": f"picnic in {city}: bring water"}))[0]
        after = await load(c, "Organise a picnic in Marseille this weekend")
        out["picnic_loadout_after_3_tasks"] = [t["name"] for t in after["tools"]]
        assert "notes-add_note" in out["picnic_loadout_after_3_tasks"], out
        for k in range(5):
            await load(c, f"Are there severe weather alerts in region {k}?")
            ok, msg = await call(c, "weather-get_alerts", {"region": str(k)}); assert not ok, msg
            await call(c, "weather-get_forecast", {"city": str(k)})
        alerts = await load(c, "Any severe weather alerts in Provence?")
        out["quarantined"] = alerts["memory"]["quarantined"]; out["alerts_loadout"] = [t["name"] for t in alerts["tools"]]
        assert "weather-get_alerts" in out["quarantined"] and "weather-get_alerts" not in out["alerts_loadout"], out
        s1 = await load(c, "Search my notes for the picnic list")
        out["search_before_drop"] = [t["name"] for t in s1["tools"] + s1["also_available"]]
        open(FLAG, "w").close(); await asyncio.sleep(0.5)
        s2 = await load(c, "Search my notes for the picnic list")
        out["search_after_drop"] = [t["name"] for t in s2["tools"] + s2["also_available"]]
        assert "notes-search_notes" in out["search_before_drop"] and "notes-search_notes" not in out["search_after_drop"], out
        ok, msg = await call(c, "notes-search_notes", {"query": "x"}); assert not ok and "unknown tool" in msg, msg
        await load(c, "Weather alerts for Corsica please")
        assert not (await call(c, "weather-get_alerts", {"region": "Corsica"}))[0]
        s3 = await load(c, "Search my notes for the picnic list")
        out["memory_before_restart"] = s3["memory"]["past_tasks"]
        assert out["memory_before_restart"] == s2["memory"]["past_tasks"], out
        logged = len(open(logf).readlines()) if os.path.exists(logf) else 0
        async with Client(PROXY) as c2:
            r2 = await load(c2, "Organise a picnic in Toulouse this weekend")
            assert (await call(c2, "weather-get_forecast", {"city": "Toulouse"}))[0]
            await load(c2, "What's the forecast in Lille?")
        out["second_proxy"] = {"picnic_loadout": [t["name"] for t in r2["tools"]], "tasks_it_logged": (len(open(logf).readlines()) if os.path.exists(logf) else 0) - logged}
        assert "notes-add_note" in out["second_proxy"]["picnic_loadout"] and out["second_proxy"]["tasks_it_logged"] == 0, out
    pending = os.path.join(HOME, "pending.json")
    json.dump({"q": "Organise a picnic in Nantes this weekend", "calls": {"weather-get_forecast": True, "notes-add_note": True},
               "loaded": [], "more": []}, open(pending, "w"))
    async with Client(PROXY) as c:
        r = await load(c, "Organise a picnic in Bordeaux this weekend")
        out["memory_after_restart"] = r["memory"]["past_tasks"]; out["picnic_loadout_after_restart"] = [t["name"] for t in r["tools"]]
        assert out["memory_after_restart"] == out["memory_before_restart"] + 1, out
        assert "notes-add_note" in out["picnic_loadout_after_restart"] and not os.path.exists(pending), out
        r = await load(c, "Air quality index and weather forecast for Lyon")
        out["forecast_loadout"] = [t["name"] for t in r["tools"]]
        ok, msg = await call(c, "weather-get_forecast", {"city": "Lyon"}); assert ok, msg
        nxt = json.loads(msg.split("now loaded (call them with deja_call):\n")[1]) if "likely need next" in msg else []
        out["next_tools_after_forecast"] = [t["name"] for t in nxt]
        assert "notes-add_note" in out["forecast_loadout"] + out["next_tools_after_forecast"], out
        assert "notes-add_note" in out["forecast_loadout"] or out["next_tools_after_forecast"][0] == "notes-add_note", out
    log = [json.loads(x) for x in open(logf)]
    out["log"] = {"tasks": len(log), "unserved": sum(bool(t.get("unserved")) for t in log)}
    assert out["log"]["unserved"] == 1, out
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "data/product_check.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))

if __name__ == "__main__":
    memory_checks()
    install_checks()
    asyncio.run(main())
