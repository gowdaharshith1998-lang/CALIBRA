#!/usr/bin/env python3
"""Generate Tauri updater latest.json from signed release assets."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote


PLATFORM_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("darwin-aarch64", (".app.tar.gz", ".dmg")),
    ("linux-x86_64", (".appimage", ".deb", ".rpm")),
    ("windows-x86_64", (".exe", ".msi")),
)


def _asset_platform(name: str) -> str | None:
    lower = name.lower()
    for platform, suffixes in PLATFORM_PATTERNS:
        if any(lower.endswith(suffix) or suffix in lower for suffix in suffixes):
            return platform
    return None


def _asset_priority(platform: str, name: str) -> int:
    lower = name.lower()
    suffixes = dict(PLATFORM_PATTERNS)[platform]
    for index, suffix in enumerate(suffixes):
        if lower.endswith(suffix) or suffix in lower:
            return index
    return len(suffixes)


def _asset_url(repo: str, tag: str, asset_name: str) -> str:
    encoded = quote(asset_name)
    return f"https://github.com/{repo}/releases/download/{tag}/{encoded}"


def _extract_changelog_notes(path: Path, version: str) -> str:
    if not path.exists():
        return ""
    lines = path.read_text(encoding="utf-8").splitlines()
    heading_indexes = [
        index
        for index, line in enumerate(lines)
        if line.startswith("## ") and version in line
    ]
    if not heading_indexes:
        return ""
    start = heading_indexes[0] + 1
    end = next((index for index in range(start, len(lines)) if lines[index].startswith("## ")), len(lines))
    return "\n".join(lines[start:end]).strip()


def build_manifest(
    *,
    assets_dir: Path,
    version: str,
    repo: str,
    tag: str,
    notes: str,
    pub_date: str | None = None,
) -> dict[str, Any]:
    platforms: dict[str, dict[str, str]] = {}
    candidates: list[tuple[int, str, Path]] = []
    for sig_path in assets_dir.glob("*.sig"):
        asset_name = sig_path.name.removesuffix(".sig")
        platform = _asset_platform(asset_name)
        if platform is None:
            continue
        candidates.append((_asset_priority(platform, asset_name), asset_name.lower(), sig_path))

    for _, _, sig_path in sorted(candidates):
        asset_name = sig_path.name.removesuffix(".sig")
        platform = _asset_platform(asset_name)
        if platform is None or platform in platforms:
            continue
        platforms[platform] = {
            "url": _asset_url(repo, tag, asset_name),
            "signature": sig_path.read_text(encoding="utf-8").strip(),
        }

    return {
        "version": version,
        "notes": notes,
        "pub_date": pub_date or datetime.now(timezone.utc).isoformat(),
        "platforms": platforms,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-dir", type=Path, default=Path("release-assets"))
    parser.add_argument("--version", required=True)
    parser.add_argument("--repo", default="gowdaharshith1998-lang/CALIBRA")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--changelog", type=Path, default=Path("CHANGELOG.md"))
    args = parser.parse_args()

    notes = _extract_changelog_notes(args.changelog, args.version)
    manifest = build_manifest(
        assets_dir=args.assets_dir,
        version=args.version,
        repo=args.repo,
        tag=args.tag,
        notes=notes,
    )
    if not manifest["platforms"]:
        raise SystemExit("No signed Tauri assets found in release-assets")

    output = args.assets_dir / "latest.json"
    output.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
