"""`deja serve` is the MCP server. `deja install` registers it with Claude Code."""
import argparse, json, os, shlex, shutil, subprocess, sys
from importlib.resources import files
from pathlib import Path

EXAMPLE = files("deja").joinpath("upstreams.example.json").read_text()

def home():
    return Path(os.environ.get("DEJA_HOME", Path.home() / ".deja")).expanduser()

def repo_root():
    root = Path(__file__).resolve().parents[1]
    if (root / "pyproject.toml").is_file() and (root / "deja" / "__init__.py").is_file():
        return root
    return None

def resolve_config(path, create=False):
    cfg = Path(path).expanduser() if path else Path(os.environ.get("DEJA_UPSTREAMS", home() / "upstreams.json"))
    cfg = cfg.resolve()
    if create and not cfg.exists():
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text(EXAMPLE)
    return cfg

def serve_argv(config: Path):
    root = repo_root()
    if root:
        return ["uv", "run", "--directory", str(root), "deja", "serve", str(config)]
    return ["uvx", "deja", "serve", str(config)]

def install(config, show=False):
    cfg = resolve_config(config, create=True)
    h = home()
    argv = serve_argv(cfg)
    cmd = ["claude", "mcp", "add", "-s", "user", "deja",
           "-e", "DEJA_RAMP=20", "-e", "DEJA_BUDGET=1000", "-e", f"DEJA_HOME={h}",
           "--", *argv]
    fragment = {"mcpServers": {"deja": {"command": argv[0], "args": argv[1:], "env": {
        "DEJA_RAMP": "20", "DEJA_BUDGET": "1000", "DEJA_HOME": str(h)}}}}
    print(shlex.join(cmd))
    print(json.dumps(fragment, indent=2))
    if show or not shutil.which("claude"):
        if not show:
            print("claude is not on PATH. The command above registers Deja once it is; the JSON is the same server for any MCP client.", file=sys.stderr)
        return 0
    return subprocess.run(cmd).returncode

def main(argv=None):
    p = argparse.ArgumentParser(prog="deja", description="Learned tool loadouts for MCP agents")
    sub = p.add_subparsers(dest="cmd")
    s = sub.add_parser("serve", help="stdio MCP server in front of the servers in an mcpServers JSON file")
    s.add_argument("config", nargs="?", help="path to mcpServers JSON (default: ~/.deja/upstreams.json)")
    i = sub.add_parser("install", help="register Deja with Claude Code")
    i.add_argument("config", nargs="?", help="mcpServers JSON to serve (default: ~/.deja/upstreams.json, written from the example if missing)")
    i.add_argument("--print", action="store_true", dest="show", help="print the claude command and an mcp.json fragment")
    args = p.parse_args(argv)
    if args.cmd == "install":
        raise SystemExit(install(args.config, show=args.show))
    from deja.server import serve
    cfg = resolve_config(args.config if args.cmd == "serve" else None)
    serve(cfg)

if __name__ == "__main__":
    main()
