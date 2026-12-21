#!/usr/bin/env python3
"""Release metadata validator and release-notes generator for rmatch.

Uses only the Python 3 standard library (`tomllib` on Python 3.11+ with regex fallback).
- Validates that a SemVer 2.0.0 release tag (`vX.Y.Z`) matches the versions declared in:
  * root `Cargo.toml` (`[workspace.package].version`, `rmatch-core`, `rmatch-io`)
  * `crates/rmatch-py/Cargo.toml` (`[package].version`, `rmatch-core`, `rmatch-io`)
  * `crates/rmatch-py/pyproject.toml` (`[project].version`, fail-closed unless `'version'` is in `[project].dynamic`)
- Validates `--sums` fail-closed (non-empty, well-formed 64-hex SHA256 lines, safe filenames, no duplicates).
- Extracts the matching release section from `CHANGELOG.md` and renders checksums from validated entries.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any, Final

if sys.version_info >= (3, 11):
    import tomllib
else:
    tomllib = None

WORKSPACE_CARGO_TOML: Final[Path] = Path("Cargo.toml")
PY_CARGO_TOML: Final[Path] = Path("crates/rmatch-py/Cargo.toml")
PY_PYPROJECT_TOML: Final[Path] = Path("crates/rmatch-py/pyproject.toml")
CHANGELOG_MD: Final[Path] = Path("CHANGELOG.md")

SEMVER_TAG_RE: Final[re.Pattern[str]] = re.compile(
    r"\Av(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
    r"(?:-(?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*)(?:\.(?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*))*)?"
    r"(?:\+[0-9a-zA-Z-]+(?:\.[0-9a-zA-Z-]+)*)?\Z"
)
SHA256_LINE_RE: Final[re.Pattern[str]] = re.compile(r"^([0-9a-fA-F]{64})\s+\*?(.+)$")
_TOML_STRING_RE: Final[str] = r"""(?:"([^"]+)"|'([^']+)')"""
_FORBIDDEN_FILENAME_CHARS: Final[frozenset[str]] = frozenset({"/", "\\", "*", "`"})


def _load_toml(path: Path) -> dict[str, Any] | None:
    if tomllib is None:
        return None
    return tomllib.loads(path.read_text(encoding="utf-8"))


def _get_nested(data: dict[str, Any], *keys: str) -> Any:
    cur: Any = data
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return cur


def _strip_toml_comment(line: str) -> str:
    """Strip an unquoted TOML `# ...` comment from a single line."""
    in_double = False
    in_single = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "'" and not in_double:
            in_single = not in_single
        elif ch == "#" and not in_double and not in_single:
            return line[:idx]
    return line


def _extract_quoted_match(match: re.Match[str]) -> str:
    val = match.group(1) if match.group(1) is not None else match.group(2)
    return str(val)


def read_toml_section_value(path: Path, section: str, key: str) -> str | None:
    parsed = _load_toml(path)
    if parsed is not None:
        val = _get_nested(parsed, *section.split("."), key)
        return val if isinstance(val, str) else None

    text = path.read_text(encoding="utf-8")
    in_sec = False
    pattern = re.compile(rf"^{re.escape(key)}\s*=\s*{_TOML_STRING_RE}\s*$")
    for raw_line in text.splitlines():
        stripped = _strip_toml_comment(raw_line).strip()
        if not stripped:
            continue
        if stripped.startswith("["):
            in_sec = stripped == f"[{section}]"
            continue
        if in_sec:
            m = pattern.match(stripped)
            if m:
                return _extract_quoted_match(m)
    return None


def read_toml_section_string_list(path: Path, section: str, key: str) -> list[str] | None:
    parsed = _load_toml(path)
    if parsed is not None:
        val = _get_nested(parsed, *section.split("."), key)
        if isinstance(val, list) and all(isinstance(x, str) for x in val):
            return list(val)
        return None

    text = path.read_text(encoding="utf-8")
    in_sec = False
    pattern = re.compile(rf"^{re.escape(key)}\s*=\s*\[(.*)\]\s*$")
    str_item_re = re.compile(_TOML_STRING_RE)
    for raw_line in text.splitlines():
        stripped = _strip_toml_comment(raw_line).strip()
        if not stripped:
            continue
        if stripped.startswith("["):
            in_sec = stripped == f"[{section}]"
            continue
        if in_sec:
            m = pattern.match(stripped)
            if m:
                return [_extract_quoted_match(im) for im in str_item_re.finditer(m.group(1))]
    return None


def read_dep_version(path: Path, section: str, dep: str) -> str | None:
    parsed = _load_toml(path)
    if parsed is not None:
        entry = _get_nested(parsed, *section.split("."), dep)
        if isinstance(entry, str):
            return entry
        if isinstance(entry, dict):
            ver = entry.get("version")
            return ver if isinstance(ver, str) else None
        return None

    text = path.read_text(encoding="utf-8")
    in_sec = False
    plain_re = re.compile(rf"^{re.escape(dep)}\s*=\s*{_TOML_STRING_RE}\s*$")
    table_re = re.compile(rf"^{re.escape(dep)}\s*=\s*\{{[^}}]*\bversion\s*=\s*{_TOML_STRING_RE}")
    for raw_line in text.splitlines():
        stripped = _strip_toml_comment(raw_line).strip()
        if not stripped:
            continue
        if stripped.startswith("["):
            in_sec = stripped == f"[{section}]"
            continue
        if in_sec:
            m_plain = plain_re.match(stripped)
            if m_plain:
                return _extract_quoted_match(m_plain)
            m_tbl = table_re.match(stripped)
            if m_tbl:
                return _extract_quoted_match(m_tbl)
    return None


def verify_tag_versions(tag: str) -> str:
    if not SEMVER_TAG_RE.match(tag):
        raise RuntimeError(f"expected valid SemVer 2.0.0 tag 'vX.Y.Z', got: {tag!r}")
    version = tag[1:]

    checks: list[tuple[str, str | None]] = [
        ("Cargo.toml [workspace.package].version", read_toml_section_value(WORKSPACE_CARGO_TOML, "workspace.package", "version")),
        ("Cargo.toml [workspace.dependencies].rmatch-core", read_dep_version(WORKSPACE_CARGO_TOML, "workspace.dependencies", "rmatch-core")),
        ("Cargo.toml [workspace.dependencies].rmatch-io", read_dep_version(WORKSPACE_CARGO_TOML, "workspace.dependencies", "rmatch-io")),
        ("crates/rmatch-py/Cargo.toml [package].version", read_toml_section_value(PY_CARGO_TOML, "package", "version")),
        ("crates/rmatch-py/Cargo.toml [dependencies].rmatch-core", read_dep_version(PY_CARGO_TOML, "dependencies", "rmatch-core")),
        ("crates/rmatch-py/Cargo.toml [dependencies].rmatch-io", read_dep_version(PY_CARGO_TOML, "dependencies", "rmatch-io")),
    ]
    pyproject_ver = read_toml_section_value(PY_PYPROJECT_TOML, "project", "version")
    if pyproject_ver is not None:
        checks.append(("crates/rmatch-py/pyproject.toml [project].version", pyproject_ver))
    else:
        dynamic_fields = read_toml_section_string_list(PY_PYPROJECT_TOML, "project", "dynamic") or []
        if "version" not in dynamic_fields:
            raise RuntimeError(
                f"{PY_PYPROJECT_TOML} is missing [project].version and does not list 'version' in [project].dynamic"
            )

    mismatches: list[str] = []
    for label, found in checks:
        if found != version:
            mismatches.append(f"  - {label}: found {found!r}, expected {version!r}")
    if mismatches:
        raise RuntimeError(f"tag {tag!r} does not match repository manifests:\n" + "\n".join(mismatches))
    return version


def extract_changelog_section(changelog_path: Path, version: str) -> str:
    if not changelog_path.is_file():
        return ""
    lines = changelog_path.read_text(encoding="utf-8").splitlines()
    header_re = re.compile(rf"^##\s+\[?v?{re.escape(version)}\]?(?:\s|\(|$)")
    capturing = False
    captured: list[str] = []
    for line in lines:
        if capturing:
            if line.startswith("## "):
                break
            captured.append(line)
        elif header_re.match(line):
            capturing = True
    return "\n".join(captured).strip()


def _validate_checksum_filename(filename: str, sums_path: Path, lineno: int) -> None:
    if not filename or filename in (".", ".."):
        raise RuntimeError(f"invalid SHA256SUMS filename at {sums_path}:{lineno}: {filename!r}")
    for ch in filename:
        if ch in _FORBIDDEN_FILENAME_CHARS or ch.isspace() or ord(ch) < 32 or ord(ch) == 127:
            raise RuntimeError(f"unsafe character in SHA256SUMS filename at {sums_path}:{lineno}: {filename!r}")


def parse_sha256sums(sums_path: Path) -> dict[str, str]:
    if not sums_path.is_file():
        raise RuntimeError(f"SHA256SUMS file not found: {sums_path}")
    sums: dict[str, str] = {}
    for lineno, raw_line in enumerate(sums_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        match = SHA256_LINE_RE.match(line)
        if not match:
            raise RuntimeError(f"malformed SHA256SUMS entry at {sums_path}:{lineno}: {raw_line!r}")
        digest = match.group(1).lower()
        filename = match.group(2).strip()
        _validate_checksum_filename(filename, sums_path, lineno)
        if filename in sums:
            raise RuntimeError(f"duplicate SHA256SUMS entry for {filename!r} at {sums_path}:{lineno}")
        sums[filename] = digest
    if not sums:
        raise RuntimeError(f"SHA256SUMS file is empty: {sums_path}")
    return sums


def build_release_notes(tag: str, version: str, sums_path: Path | None) -> str:
    body = extract_changelog_section(CHANGELOG_MD, version)
    if not body:
        body = f"Release `{tag}` of `rmatch`."
    parts = [body]
    if sums_path is not None:
        sums = parse_sha256sums(sums_path)
        rendered_sums = "\n".join(f"{digest}  {filename}" for filename, digest in sorted(sums.items()))
        parts.append(f"### SHA256 Checksums\n\n```text\n{rendered_sums}\n```")
    return "\n\n".join(parts) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate rmatch release tag metadata and generate release notes.")
    parser.add_argument("--tag", required=True, help="Release tag (e.g. v0.2.0)")
    parser.add_argument("--verify", action="store_true", help="Verify all Cargo/Python manifests and CHANGELOG match --tag")
    parser.add_argument("--sums", type=Path, default=None, help="Path to combined SHA256SUMS file")
    parser.add_argument("--out", type=Path, default=None, help="Write generated Markdown release notes to this path")
    args = parser.parse_args()
    tag: str = str(args.tag)
    verify: bool = bool(args.verify)
    sums_path: Path | None = args.sums
    out_path: Path | None = args.out

    version = verify_tag_versions(tag)
    changelog_body = extract_changelog_section(CHANGELOG_MD, version)
    if verify and not changelog_body:
        raise RuntimeError(f"no section for [{version}] found in {CHANGELOG_MD}")

    if sums_path is not None:
        parse_sha256sums(sums_path)

    notes = build_release_notes(tag, version, sums_path)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(notes, encoding="utf-8")
        print(f"Wrote release notes for {tag} -> {out_path}", flush=True)
    else:
        print(f"OK: tag={tag} matches all manifests (CHANGELOG section: {len(changelog_body)} chars)", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
