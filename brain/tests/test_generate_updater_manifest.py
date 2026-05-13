"""Tests for Tauri updater manifest generation."""

from __future__ import annotations

import json

from scripts.generate_updater_manifest import build_manifest


def test_build_manifest_maps_signed_assets_to_tauri_platforms(tmp_path) -> None:
    assets = tmp_path / "release-assets"
    assets.mkdir()
    (assets / "Calibra_0.1.2_amd64.AppImage.sig").write_text("linux-signature\n", encoding="utf-8")
    (assets / "Calibra_0.1.2_amd64.deb.sig").write_text("deb-signature\n", encoding="utf-8")
    (assets / "Calibra-0.1.2-1.x86_64.rpm.sig").write_text("rpm-signature\n", encoding="utf-8")
    (assets / "Calibra_0.1.2_x64-setup.exe.sig").write_text("windows-signature\n", encoding="utf-8")
    (assets / "Calibra_0.1.2_x64_en-US.msi.sig").write_text("msi-signature\n", encoding="utf-8")
    (assets / "Calibra_0.1.2_aarch64.dmg.sig").write_text("dmg-signature\n", encoding="utf-8")
    (assets / "Calibra.app.tar.gz.sig").write_text("darwin-signature\n", encoding="utf-8")

    manifest = build_manifest(
        assets_dir=assets,
        version="0.1.2",
        repo="gowdaharshith1998-lang/CALIBRA",
        tag="v0.1.2",
        notes="Auto-update enabled.",
        pub_date="2026-05-13T12:00:00+00:00",
    )

    assert manifest["version"] == "0.1.2"
    assert manifest["notes"] == "Auto-update enabled."
    assert set(manifest["platforms"]) == {"linux-x86_64", "windows-x86_64", "darwin-aarch64"}
    assert manifest["platforms"]["linux-x86_64"] == {
        "url": "https://github.com/gowdaharshith1998-lang/CALIBRA/releases/download/v0.1.2/Calibra_0.1.2_amd64.AppImage",
        "signature": "linux-signature",
    }
    assert manifest["platforms"]["windows-x86_64"] == {
        "url": "https://github.com/gowdaharshith1998-lang/CALIBRA/releases/download/v0.1.2/Calibra_0.1.2_x64-setup.exe",
        "signature": "windows-signature",
    }
    assert manifest["platforms"]["darwin-aarch64"] == {
        "url": "https://github.com/gowdaharshith1998-lang/CALIBRA/releases/download/v0.1.2/Calibra.app.tar.gz",
        "signature": "darwin-signature",
    }

    json.dumps(manifest)
