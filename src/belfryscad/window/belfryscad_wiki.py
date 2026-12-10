"""Lookup into the BelfrySCAD wiki at https://github.com/BelfrySCAD/BelfrySCAD/wiki.

Mirrors bosl2_docs.py: GitHub wikis serve every page as raw markdown at
raw.githubusercontent.com/wiki/<owner>/<repo>/<Page>.md. Pages are cached
under ~/.cache/BelfrySCAD/belfryscad-wiki/ for a week, with fallback to a
stale cache entry or an optional build-time offline bundle at
src/belfryscad/resources/wiki/.

Qt-free by design: runs on the AI worker thread.
"""
from __future__ import annotations

import re
import time
from pathlib import Path
from urllib.request import Request, urlopen

WIKI = "https://github.com/BelfrySCAD/BelfrySCAD/wiki"
_RAW = "https://raw.githubusercontent.com/wiki/BelfrySCAD/BelfrySCAD/{}.md"
_CACHE_DIR = Path.home() / ".cache" / "BelfrySCAD" / "belfryscad-wiki"
_BUNDLE_DIR = Path(__file__).resolve().parent.parent / "resources" / "wiki"
_MAX_AGE = 7 * 24 * 3600
_TIMEOUT = 10

_WIKI_LINK_RE = re.compile(r"\[\[([^\]|]+?)(?:\|([^\]]+))?\]\]")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)#\s]+?)(?:\.md)?(?:#[^)]+)?\)")


def _safe_page_name(page: str) -> str:
    """Normalise a page name and reject path traversal."""
    name = (page or "").strip()
    if name.lower().endswith(".md"):
        name = name[:-3]
    name = name.replace(" ", "-")
    if not name or "/" in name or "\\" in name or ".." in name:
        raise ValueError(f"Invalid wiki page name: {page!r}")
    return name


def fetch_page(
    page: str,
    *,
    cache_dir: Path | None = None,
    bundle_dir: Path | None = None,
    allow_network: bool = True,
) -> str:
    """Return raw markdown for `page` from cache, network, or bundled copy."""
    safe = _safe_page_name(page)
    cdir = cache_dir if cache_dir is not None else _CACHE_DIR
    bdir = bundle_dir if bundle_dir is not None else _BUNDLE_DIR
    cached = cdir / f"{safe}.md"
    bundled = bdir / f"{safe}.md"

    if cached.is_file() and (time.time() - cached.stat().st_mtime) < _MAX_AGE:
        return cached.read_text(encoding="utf-8", errors="replace")

    if allow_network:
        try:
            req = Request(_RAW.format(safe), headers={"User-Agent": "BelfrySCAD"})
            from belfryscad.window.library_manager import _SSL_CTX
            with urlopen(req, timeout=_TIMEOUT, context=_SSL_CTX) as resp:
                text = resp.read().decode("utf-8", errors="replace")
            try:
                cdir.mkdir(parents=True, exist_ok=True)
                cached.write_text(text, encoding="utf-8")
            except OSError:
                pass
            return text
        except Exception:      # noqa: BLE001 -- fall back to stale cache / bundle
            pass

    if cached.is_file():
        return cached.read_text(encoding="utf-8", errors="replace")
    if bundled.is_file():
        return bundled.read_text(encoding="utf-8", errors="replace")
    raise FileNotFoundError(
        f"Could not fetch BelfrySCAD wiki page {safe!r} (offline and not cached)."
    )


def list_pages(
    *,
    cache_dir: Path | None = None,
    bundle_dir: Path | None = None,
    allow_network: bool = True,
) -> list[str]:
    """Return wiki page names discovered from _Sidebar.md / Home.md (or
    local bundle/cache when offline)."""
    pages: list[str] = []
    seen: set[str] = set()

    def _add(p: str):
        p = p.strip().replace(" ", "-")
        if p.lower().endswith(".md"):
            p = p[:-3]
        if p and "/" not in p and not p.startswith("http") and p not in seen:
            seen.add(p)
            pages.append(p)

    for index_page in ("_Sidebar", "Home"):
        try:
            md = fetch_page(
                index_page, cache_dir=cache_dir, bundle_dir=bundle_dir,
                allow_network=allow_network,
            )
        except Exception:      # noqa: BLE001
            continue
        for m in _WIKI_LINK_RE.finditer(md):
            target = (m.group(2) or m.group(1)).strip()
            _add(target)
        for m in _MD_LINK_RE.finditer(md):
            target = m.group(2).strip()
            if not target.startswith(("http://", "https://", "#")):
                _add(target)
        if pages:
            break

    # Also include any locally bundled/cached pages if the index wasn't reachable.
    if not pages:
        for folder in (bundle_dir or _BUNDLE_DIR, cache_dir or _CACHE_DIR):
            if folder.is_dir():
                for f in sorted(folder.glob("*.md")):
                    if not f.stem.startswith("_"):
                        _add(f.stem)
    return pages


def extract_intro(markdown: str) -> str:
    """Return the text between the first heading and the second heading."""
    lines = markdown.splitlines()
    first_h: int | None = None
    second_h: int | None = None
    in_fence = False
    for i, line in enumerate(lines):
        stripped = line.lstrip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if re.match(r"^#{1,6}\s+\S", stripped):
            if first_h is None:
                first_h = i
            else:
                second_h = i
                break
    if first_h is None:
        return markdown.strip()
    body = lines[first_h + 1 : second_h] if second_h is not None else lines[first_h + 1 :]
    return "\n".join(body).strip()


_FALLBACK_EXTENSIONS_INTRO = (
    "BelfrySCAD extends OpenSCAD with features such as render() expressions, "
    "render_module(), 3D offset(), alpha_wrap(), children(separate=true), "
    "export_as(), $export_name, profile_time(), and supported_feature(). "
    "Call cad.wiki('Language-Extensions') for the full reference."
)


def extensions_intro(
    *,
    cache_dir: Path | None = None,
    bundle_dir: Path | None = None,
    allow_network: bool = True,
) -> str:
    """Intro section (between first and second heading) of Language-Extensions.md."""
    try:
        md = fetch_page(
            "Language-Extensions", cache_dir=cache_dir, bundle_dir=bundle_dir,
            allow_network=allow_network,
        )
        intro = extract_intro(md)
        if intro:
            return intro
    except Exception:      # noqa: BLE001
        pass
    return _FALLBACK_EXTENSIONS_INTRO
