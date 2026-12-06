"""Reads config.toml and resolves paths. Imported by every script (each script puts 02_Code on sys.path)."""
import tomllib
from pathlib import Path

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
CFG = tomllib.loads((CODE / "config.toml").read_text(encoding="utf-8"))


def path(key):
    """Absolute path for an entry of [paths]."""
    return ROOT / CFG["paths"][key]


for _k in ("tables", "figures", "results"):
    path(_k).mkdir(parents=True, exist_ok=True)
