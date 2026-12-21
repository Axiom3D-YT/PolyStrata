"""Set-and-forget pinned conversation auto-save / auto-restore for PolyStrata."""

from __future__ import annotations

import hashlib
import json
import re
import struct
import tempfile
import time
from pathlib import Path

_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,48}$")


def _pins_dir(svc) -> Path:
    base = Path(svc.slot_save_path) / "pins" if getattr(svc, "slot_save_path", None) else Path(tempfile.gettempdir()) / "polystrata_pins"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _load_manifest(pdir: Path) -> dict:
    mf = pdir / "pins.json"
    if not mf.exists():
        return {"pins": {}}
    try:
        d = json.loads(mf.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) and isinstance(d.get("pins"), dict) else {"pins": {}}
    except Exception:
        return {"pins": {}}


def _save_manifest(pdir: Path, data: dict) -> None:
    (pdir / "pins.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _prefix_hash(ids: list[int] | tuple[int, ...], n: int = 1024) -> tuple[int, str]:
    k = min(len(ids), n)
    raw = struct.pack(f"<{k}I", *(int(x) & 0xFFFFFFFF for x in ids[:k]))
    return k, hashlib.sha256(raw).hexdigest()


def _match_pin(svc, ids: list[int] | tuple[int, ...]) -> tuple[str, dict, Path] | None:
    pdir = _pins_dir(svc)
    pins = _load_manifest(pdir).get("pins", {})
    best: tuple[int, str, dict, Path] | None = None
    for name, info in pins.items():
        if info.get("model") != svc.model:
            continue
        # Prefer full-prompt anchor_len/anchor_hash (avoids collisions on shared system prompts);
        # fall back to legacy prefix_len/prefix_hash for older pins.json entries.
        alen = int(info.get("anchor_len") or 0)
        ahash = info.get("anchor_hash")
        if alen > 0 and ahash:
            plen, phash = alen, ahash
        else:
            plen = int(info.get("prefix_len") or 0)
            phash = info.get("prefix_hash")
        if plen <= 0 or not phash or len(ids) < plen:
            continue
        _, h = _prefix_hash(ids, plen)
        if h == phash:
            fp = pdir / f"{name}.bin"
            if fp.is_file() and (best is None or plen > best[0]):
                best = (plen, name, info, fp)
    return (best[1], best[2], best[3]) if best else None


def before_generate(svc, ids: list[int] | tuple[int, ...]) -> None:
    m = _match_pin(svc, ids)
    if not m:
        cur = getattr(svc, "_active_pin", None)
        if cur:
            info = _load_manifest(_pins_dir(svc)).get("pins", {}).get(cur)
            plen = int((info or {}).get("prefix_len") or 0)
            phash = (info or {}).get("prefix_hash")
            if info and info.get("model") == svc.model and plen > 0 and phash and len(ids) >= plen:
                if _prefix_hash(ids, plen)[1] == phash:
                    return  # compacted continuation of active pin; keep active_pin for after_generate
        svc._active_pin = None
        return
    name, info, fp = m
    if getattr(svc, "_active_pin", None) == name:
        return
    try:
        if hasattr(svc.engine, "session_file") and getattr(svc.engine, "disk_sessions", True):
            r = svc.engine.session_file("restore", str(fp))
            svc._active_pin = name
            print(f"[strata] pins: auto-restored '{name}' ({r.get('tokens', info.get('full_tokens', 0))} tok in {r.get('ms', 0)}ms)", flush=True)
    except Exception as e:
        print(f"[strata] pins: auto-restore '{name}' skipped ({e})", flush=True)


def after_generate(svc, ids: list[int] | tuple[int, ...], raw_ids: list[int]) -> None:
    svc._last_pin_ids = list(ids)
    svc._last_pin_len = len(ids) + len(raw_ids)
    name = getattr(svc, "_active_pin", None)
    if not name:
        return
    pdir = _pins_dir(svc)
    mf = _load_manifest(pdir)
    info = mf["pins"].get(name)
    if not info:
        return
    prev_full = int(info.get("full_tokens", 0))
    grew = svc._last_pin_len >= prev_full + 256
    compacted = svc._last_pin_len < prev_full - 1024
    if not (grew or compacted):
        return
    try:
        fp = pdir / f"{name}.bin"
        r = svc.engine.session_file("save", str(fp))
        alen, ahash = _prefix_hash(ids, len(ids))
        info["anchor_len"] = alen
        info["anchor_hash"] = ahash
        info["full_tokens"] = svc._last_pin_len
        info["saved_tokens"] = r.get("tokens", svc._last_pin_len)
        info["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _save_manifest(pdir, mf)
        tag = " (compacted)" if compacted else ""
        print(f"[strata] pins: auto-updated '{name}'{tag} ({info['full_tokens']} tok)", flush=True)
    except Exception as e:
        print(f"[strata] pins: auto-update '{name}' failed ({e})", flush=True)


def list_pins(svc) -> dict:
    pdir = _pins_dir(svc)
    mf = _load_manifest(pdir)
    pins_out = {}
    total_bytes = 0
    for name, info in (mf.get("pins") or {}).items():
        fp = pdir / f"{name}.bin"
        sz = fp.stat().st_size if fp.is_file() else 0
        total_bytes += sz
        pins_out[name] = {**info, "size_bytes": sz}
    return {
        "pins": pins_out,
        "total_bytes": total_bytes,
        "active_pin": getattr(svc, "_active_pin", None),
        "last_tokens": getattr(svc, "_last_pin_len", 0),
    }


def handle_post(svc, req: dict) -> tuple[int, dict]:
    name = str(req.get("name") or "").strip()
    if not _NAME_RE.match(name):
        return 400, {"error": {"message": "pin name must match [A-Za-z0-9_-]{1,48}"}}
    pdir = _pins_dir(svc)
    mf = _load_manifest(pdir)
    fp = pdir / f"{name}.bin"
    action = req.get("action")
    if action in ("unpin", "delete"):
        mf["pins"].pop(name, None)
        _save_manifest(pdir, mf)
        if fp.exists():
            fp.unlink()
        if getattr(svc, "_active_pin", None) == name:
            svc._active_pin = None
        return 200, {"status": "unpinned", "name": name}

    if action == "save":
        if getattr(svc, "_active_pin", None) != name or name not in mf["pins"]:
            return 400, {"error": {"message": f"'{name}' is not the active pin"}}
        last_ids = getattr(svc, "_last_pin_ids", None) or []
        with svc.fifo:
            if not svc.loaded():
                return 503, {"error": {"message": "model not loaded"}}
            r = svc.engine.session_file("save", str(fp))
            info = mf["pins"][name]
            if last_ids:
                alen, ahash = _prefix_hash(last_ids, len(last_ids))
                info["anchor_len"] = alen
                info["anchor_hash"] = ahash
            info["full_tokens"] = getattr(svc, "_last_pin_len", info.get("full_tokens", 0))
            info["saved_tokens"] = r.get("tokens", info["full_tokens"])
            info["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            _save_manifest(pdir, mf)
        return 200, {"status": "saved", "pin": mf["pins"][name]}

    last_ids = getattr(svc, "_last_pin_ids", None)
    if not last_ids:
        return 400, {"error": {"message": "send at least one turn in the conversation before pinning"}}
    with svc.fifo:
        if not svc.loaded():
            return 503, {"error": {"message": "model not loaded"}}
        r = svc.engine.session_file("save", str(fp))
        plen, phash = _prefix_hash(last_ids, 1024)
        alen, ahash = _prefix_hash(last_ids, len(last_ids))
        mf["pins"][name] = {
            "name": name,
            "model": svc.model,
            "prefix_len": plen,
            "prefix_hash": phash,
            "anchor_len": alen,
            "anchor_hash": ahash,
            "full_tokens": getattr(svc, "_last_pin_len", len(last_ids)),
            "saved_tokens": r.get("tokens", 0),
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        _save_manifest(pdir, mf)
        svc._active_pin = name
    return 200, {"status": "pinned", "pin": mf["pins"][name]}
