#!/usr/bin/env python3
"""Verify the checked-in NumPy oracle manifest and vector checksums.

Uses only the Python standard library (no NumPy import), so this can run in
any environment/CI job to validate the generated artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_VECTORS_DIR = HERE / "vectors"
DEFAULT_MANIFEST = DEFAULT_VECTORS_DIR / "manifest.json"
DEFAULT_GENERATOR = HERE / "generate_vectors.py"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest(
    manifest_path: Path = DEFAULT_MANIFEST,
    vectors_dir: Path = DEFAULT_VECTORS_DIR,
    generator_path: Path = DEFAULT_GENERATOR,
) -> dict:
    if not manifest_path.is_file():
        raise ValueError(f"manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    expected_numpy = "2.5.5"
    got_numpy = manifest.get("numpy_version")
    if got_numpy != expected_numpy:
        raise ValueError(
            f"manifest numpy_version is {got_numpy!r}, expected {expected_numpy!r}"
        )

    gen_info = manifest.get("generator")
    if not isinstance(gen_info, dict):
        raise ValueError("manifest missing 'generator' metadata")
    if gen_info.get("file") != generator_path.name:
        raise ValueError(
            f"manifest generator file is {gen_info.get('file')!r}, "
            f"expected {generator_path.name!r}"
        )
    actual_gen_hash = sha256_file(generator_path)
    if gen_info.get("sha256") != actual_gen_hash:
        raise ValueError(
            "generator script checksum mismatch: "
            f"manifest={gen_info.get('sha256')} actual={actual_gen_hash}"
        )

    aux_generators = manifest.get("auxiliary_generators", [])
    if not isinstance(aux_generators, list):
        raise ValueError("manifest 'auxiliary_generators' must be a list")
    for aux in aux_generators:
        if not isinstance(aux, dict) or "file" not in aux or "sha256" not in aux:
            raise ValueError(
                "manifest auxiliary generator entry missing file/sha256"
            )
        aux_path = generator_path.parent / aux["file"]
        if not aux_path.is_file():
            raise ValueError(f"auxiliary generator not found: {aux_path}")
        actual_aux_hash = sha256_file(aux_path)
        if aux["sha256"] != actual_aux_hash:
            raise ValueError(
                f"auxiliary generator checksum mismatch for {aux['file']}: "
                f"manifest={aux['sha256']} actual={actual_aux_hash}"
            )

    files = manifest.get("vector_files")
    if not isinstance(files, dict) or not files:
        raise ValueError("manifest missing non-empty 'vector_files'")

    listed = set(files)
    on_disk = {
        p.name
        for p in vectors_dir.glob("*.json")
        if p.name != manifest_path.name
    }
    if listed != on_disk:
        missing = sorted(listed - on_disk)
        extra = sorted(on_disk - listed)
        raise ValueError(
            f"vector file set mismatch: missing={missing} extra={extra}"
        )

    for name, info in sorted(files.items()):
        path = vectors_dir / name
        if not isinstance(info, dict) or "sha256" not in info:
            raise ValueError(f"manifest entry for {name!r} missing sha256")
        actual_hash = sha256_file(path)
        if info["sha256"] != actual_hash:
            raise ValueError(
                f"checksum mismatch for {name}: "
                f"manifest={info['sha256']} actual={actual_hash}"
            )
        if "bytes" in info and info["bytes"] != path.stat().st_size:
            raise ValueError(
                f"size mismatch for {name}: "
                f"manifest={info['bytes']} actual={path.stat().st_size}"
            )

    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="path to vectors/manifest.json",
    )
    parser.add_argument(
        "--vectors-dir",
        type=Path,
        default=None,
        help="directory containing vector files (default: manifest's directory)",
    )
    parser.add_argument(
        "--generator",
        type=Path,
        default=DEFAULT_GENERATOR,
        help="path to generate_vectors.py",
    )
    args = parser.parse_args(argv)
    vectors_dir = args.vectors_dir or args.manifest.parent

    try:
        manifest = verify_manifest(args.manifest, vectors_dir, args.generator)
    except ValueError as exc:
        print(f"manifest check FAILED: {exc}", file=sys.stderr)
        return 1

    count = len(manifest["vector_files"])
    print(
        f"manifest check OK: {count} vector file(s), "
        f"NumPy {manifest['numpy_version']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
