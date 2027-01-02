#!/usr/bin/env python3
"""rust-metml (AxiomDL) Hardened Architecture Contract Guard (Anti-AI-Slop Gate v0.7).

Verifies:
1. Strict acyclic layer dependency DAG across all 10 workspace crates using `tomllib`
   (inspecting `[dependencies]`, `[dev-dependencies]`, `[build-dependencies]`,
   `[target.'cfg(...)'.*]`, `package = "..."` renames, and workspace member parity).
2. Zero external `crates.io`, `git`, or out-of-tree `path` dependencies.
3. Un-commented `#![forbid(unsafe_code)]` enforced in every target root (`src/lib.rs`,
   `src/main.rs`, `src/bin/*.rs`, `tests/*.rs`, `examples/*.rs`, `benches/*.rs`, `build.rs`)
   of all 7 safe-layer crates, with zero `allow/warn/deny(unsafe_code)` weakenings.
4. Full lexical comment/string stripping before scanning every `.rs` file for `unsafe`,
   `extern`, `no_mangle`, `export_name`, `link_section`, and `include!`, confining
   low-level constructs strictly to the 5 whitelisted firewall files.
5. PlantUML blueprints, architecture docs, and polyglot FFI artifacts remain synchronized.
"""

from __future__ import annotations

import pathlib
import re
import sys
import tomllib
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent

LAYER_RANK: dict[str, int] = {
    "metml-core": 0,
    "metml-pal": 1,
    "metml-hal": 2,
    "metml-tensor": 3,
    "metml-ir": 4,
    "metml-autograd": 5,
    "metml-nn": 6,
    "metml-weather": 7,
    "metml-ffi": 8,
    "metml-cli": 9,
}

FORBID_UNSAFE_CRATES: set[str] = {
    "metml-core",
    "metml-tensor",
    "metml-ir",
    "metml-autograd",
    "metml-nn",
    "metml-weather",
    "metml-cli",
}

ALLOWED_UNSAFE_PATHS: set[str] = {
    "crates/metml-pal/src/dlopen.rs",
    "crates/metml-pal/src/memory.rs",
    "crates/metml-hal/src/cpu/simd.rs",
    "crates/metml-hal/src/accel.rs",
    "crates/metml-ffi/src/lib.rs",
}


def strip_rust_comments_and_strings(src: str) -> str:
    """Strip Rust line/block comments (with nesting) and string/byte/char literals.

    Preserves newlines and replaces comments/literal bodies with spaces/empty quotes so
    token boundaries cannot fuse across stripped regions and keywords hidden inside
    comments or string literals neither trigger false positives nor mask real code.
    """
    out: list[str] = []
    n = len(src)
    i = 0

    while i < n:
        ch = src[i]

        # Line comment //
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            out.append(" ")
            continue

        # Nested block comment /* ... */
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            depth = 1
            i += 2
            out.append(" ")
            while i < n and depth > 0:
                if src[i] == "/" and i + 1 < n and src[i + 1] == "*":
                    depth += 1
                    i += 2
                elif src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    if src[i] == "\n":
                        out.append("\n")
                    i += 1
            out.append(" ")
            continue

        # Raw string r#"..."#, br#"..."#, cr#"..."#
        if ch in ("r", "b", "c") and (
            i == 0 or not (src[i - 1].isalnum() or src[i - 1] in ("_", "'"))
        ):
            start = i
            if ch in ("b", "c") and i + 1 < n and src[i + 1] == "r":
                j = i + 2
            elif ch == "r":
                j = i + 1
            else:
                j = -1

            if j != -1 and j < n and (src[j] == "#" or src[j] == '"'):
                hashes = 0
                while j < n and src[j] == "#":
                    hashes += 1
                    j += 1
                if j < n and src[j] == '"':
                    j += 1
                    closing = '"' + ("#" * hashes)
                    end_idx = src.find(closing, j)
                    if end_idx == -1:
                        newlines = src[start:].count("\n")
                        out.append('""' + ("\n" * newlines))
                        break
                    newlines = src[start : end_idx + len(closing)].count("\n")
                    out.append('""' + ("\n" * newlines))
                    i = end_idx + len(closing)
                    continue

        # Byte character literal b'x', b'"', b'\'', or b'\x7f'
        if (
            ch == "b"
            and i + 3 < n
            and src[i + 1] == "'"
            and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] in ("_", "'")))
        ):
            if (
                src[i + 2] != "\\"
                and src[i + 2] != "'"
                and src[i + 2] != "\n"
                and src[i + 3] == "'"
            ):
                out.append(" ' ' ")
                i += 4
                continue
            if i + 4 < n and src[i + 2] == "\\" and src[i + 3] != "\n":
                j = i + 4
                while j < n and src[j] != "'" and src[j] != "\n":
                    j += 1
                if j < n and src[j] == "'":
                    out.append(" ' ' ")
                    i = j + 1
                    continue

        # Byte / C string literal b"..." or c"..."
        if (
            ch in ("b", "c")
            and i + 1 < n
            and src[i + 1] == '"'
            and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] in ("_", "'")))
        ):
            i += 2
            newlines = 0
            while i < n:
                if src[i] == "\\":
                    if i + 1 < n and src[i + 1] == "\n":
                        newlines += 1
                    i += 2
                    continue
                if src[i] == "\n":
                    newlines += 1
                if src[i] == '"':
                    i += 1
                    break
                i += 1
            out.append('""' + ("\n" * newlines))
            continue

        # Normal string literal "..."
        if ch == '"':
            i += 1
            newlines = 0
            while i < n:
                if src[i] == "\\":
                    if i + 1 < n and src[i + 1] == "\n":
                        newlines += 1
                    i += 2
                    continue
                if src[i] == "\n":
                    newlines += 1
                if src[i] == '"':
                    i += 1
                    break
                i += 1
            out.append('""' + ("\n" * newlines))
            continue

        # Character literal 'x', '"', '\'', or '\x7f' (distinguished from lifetime 'a)
        if ch == "'":
            if (
                i + 2 < n
                and src[i + 1] != "\\"
                and src[i + 1] != "'"
                and src[i + 1] != "\n"
                and src[i + 2] == "'"
            ):
                out.append("' '")
                i += 3
                continue
            if i + 3 < n and src[i + 1] == "\\" and src[i + 2] != "\n":
                j = i + 3
                while j < n and src[j] != "'" and src[j] != "\n":
                    j += 1
                if j < n and src[j] == "'":
                    out.append("' '")
                    i = j + 1
                    continue

        out.append(ch)
        i += 1

    return "".join(out)


def _validate_dep_table(
    crate: str,
    rank: int,
    section_label: str,
    dep_table: dict[str, Any],
    errors: list[str],
) -> None:
    for dep_alias, spec in dep_table.items():
        actual_pkg = dep_alias
        if isinstance(spec, dict):
            if "package" in spec and isinstance(spec["package"], str):
                actual_pkg = spec["package"]
            for banned_key in ("git", "registry", "registry-index"):
                if banned_key in spec:
                    errors.append(
                        f"{crate} ({section_label}): forbidden external key '{banned_key}' on '{dep_alias}'"
                    )
            if "path" in spec:
                expected_path = f"../{actual_pkg}"
                if pathlib.PurePosixPath(str(spec["path"])).as_posix() != expected_path:
                    errors.append(
                        f"{crate} ({section_label}): dependency '{dep_alias}' path '{spec['path']}' "
                        f"must point strictly to '{expected_path}'"
                    )
        else:
            errors.append(
                f"{crate} ({section_label}): dependency '{dep_alias}' must use local workspace path table, not '{spec}'"
            )

        if actual_pkg not in LAYER_RANK:
            errors.append(
                f"{crate} ({section_label}): forbidden external dependency '{actual_pkg}' "
                f"(alias '{dep_alias}'; workspace must remain zero-dependency)"
            )
        elif LAYER_RANK[actual_pkg] >= rank:
            errors.append(
                f"{crate} (layer {rank}, {section_label}) illegally depends on "
                f"{actual_pkg} (layer {LAYER_RANK[actual_pkg]})"
            )


def check_cargo_deps(errors: list[str]) -> None:
    root_toml_path = ROOT / "Cargo.toml"
    if not root_toml_path.exists():
        errors.append("Missing workspace root Cargo.toml")
        return

    root_data = tomllib.loads(root_toml_path.read_text(encoding="utf-8"))
    for forbidden_root_section in ("dependencies", "patch", "replace"):
        if forbidden_root_section in root_data:
            errors.append(f"Root Cargo.toml must not contain [{forbidden_root_section}]")
    ws = root_data.get("workspace", {})
    if "dependencies" in ws and ws["dependencies"]:
        errors.append("Root [workspace.dependencies] must remain empty (zero external deps)")

    ws_pkg = ws.get("package", {})
    ws_edition = ws_pkg.get("edition") if isinstance(ws_pkg, dict) else None
    if ws_edition is not None and ws_edition != "2021":
        errors.append(
            f"Root [workspace.package].edition must be '2021', got {ws_edition!r}"
        )

    expected_members = {f"crates/{c}" for c in LAYER_RANK}
    actual_members = set(ws.get("members", []))
    if actual_members != expected_members:
        errors.append(
            f"Workspace members mismatch: expected {sorted(expected_members)}, got {sorted(actual_members)}"
        )

    crates_dir = ROOT / "crates"
    if crates_dir.exists():
        on_disk = {p.name for p in crates_dir.iterdir() if p.is_dir()}
        if on_disk != set(LAYER_RANK):
            errors.append(
                f"Unregistered directory under crates/: expected {sorted(LAYER_RANK)}, found {sorted(on_disk)}"
            )

    for crate, rank in LAYER_RANK.items():
        crate_dir = ROOT / "crates" / crate
        cargo_toml = crate_dir / "Cargo.toml"
        if not cargo_toml.exists():
            errors.append(f"Missing Cargo.toml for {crate}")
            continue
        data = tomllib.loads(cargo_toml.read_text(encoding="utf-8"))
        pkg = data.get("package", {})
        if not isinstance(pkg, dict):
            errors.append(f"{crate}: missing [package] table in Cargo.toml")
            continue
        pkg_name = pkg.get("name")
        if pkg_name != crate:
            errors.append(f"{crate}: Cargo.toml package.name='{pkg_name}' must match '{crate}'")

        ed = pkg.get("edition")
        ed_ok = ed == "2021" or (
            isinstance(ed, dict) and ed.get("workspace") is True and ws_edition == "2021"
        )
        if not ed_ok:
            errors.append(
                f"{crate}: Cargo.toml must specify edition = '2021' or edition.workspace = true (got {ed!r})"
            )

        if "build" in pkg:
            errors.append(f"{crate}: forbidden package.build override in Cargo.toml")
        if (crate_dir / "build.rs").exists():
            errors.append(f"{crate}: forbidden build.rs script")

        lib_tbl = data.get("lib")
        if isinstance(lib_tbl, dict) and "path" in lib_tbl:
            errors.append(f"{crate}: forbidden custom [lib].path override '{lib_tbl['path']}'")
        for target_sec in ("bin", "test", "example", "bench"):
            entries = data.get(target_sec)
            if isinstance(entries, list):
                for entry in entries:
                    if isinstance(entry, dict) and "path" in entry:
                        errors.append(
                            f"{crate}: forbidden custom [[{target_sec}]].path override '{entry['path']}'"
                        )

        for sec in ("dependencies", "dev-dependencies", "build-dependencies"):
            if sec in data and isinstance(data[sec], dict):
                _validate_dep_table(crate, rank, sec, data[sec], errors)

        targets = data.get("target", {})
        if isinstance(targets, dict):
            for cfg_expr, cfg_tbl in targets.items():
                if isinstance(cfg_tbl, dict):
                    for sec in ("dependencies", "dev-dependencies", "build-dependencies"):
                        if sec in cfg_tbl and isinstance(cfg_tbl[sec], dict):
                            _validate_dep_table(
                                crate, rank, f"target.{cfg_expr}.{sec}", cfg_tbl[sec], errors
                            )


def _crate_target_roots(crate_dir: pathlib.Path) -> list[pathlib.Path]:
    roots: list[pathlib.Path] = []
    for candidate in (
        crate_dir / "src" / "lib.rs",
        crate_dir / "src" / "main.rs",
        crate_dir / "build.rs",
    ):
        if candidate.exists():
            roots.append(candidate)
    for subdir in (
        crate_dir / "src" / "bin",
        crate_dir / "tests",
        crate_dir / "examples",
        crate_dir / "benches",
    ):
        if subdir.exists():
            roots.extend(sorted(subdir.glob("*.rs")))
            for nested_main in sorted(subdir.glob("*/main.rs")):
                roots.append(nested_main)
    return roots


FORBID_ATTR_RE = re.compile(r"#\s*!\s*\[\s*forbid\s*\(\s*unsafe_code\s*\)\s*\]")
WEAKEN_UNSAFE_ATTR_RE = re.compile(
    r"#\s*!?\s*\[\s*(?:allow|warn|deny|cfg_attr)\b[^]]*\bunsafe_code\b"
)
INNER_ATTR_RE = re.compile(r"#\s*!\s*\[[^]{};]*\]")
OUTER_ATTR_START_RE = re.compile(r"#\s*\[")
CFG_TOKEN_RE = re.compile(r"\bcfg(?:_attr)?\b")
ITEM_PRELUDE_RE = re.compile(
    r"\b(?:mod|fn|struct|enum|impl|trait|use|const|static|type|union|extern|macro_rules)\b"
)
UNSAFE_TOKEN_RE = re.compile(r"\bunsafe\b")
EXTERN_BLOCK_OR_FN_RE = re.compile(r"\bextern\b")
SYMBOL_EXPORT_ATTR_RE = re.compile(r"\b(?:no_mangle|export_name|link_section)\b")
INCLUDE_MACRO_RE = re.compile(r"\binclude(?:_str|_bytes)?\s*!")
ASM_MACRO_RE = re.compile(r"\b(?:global_asm|asm)\s*!")


def _has_crate_root_forbid_unsafe(stripped: str) -> bool:
    """Verify `#![forbid(unsafe_code)]` appears unconditionally at crate-root depth 0."""
    for m in FORBID_ATTR_RE.finditer(stripped):
        prefix = stripped[: m.start()]
        if any(ch in prefix for ch in ("{", "}", ";")):
            continue
        depth = 0
        bad_depth = False
        for ch in prefix:
            if ch in ("(", "["):
                depth += 1
            elif ch in (")", "]"):
                depth -= 1
                if depth < 0:
                    bad_depth = True
                    break
        if bad_depth or depth != 0:
            continue
        if ITEM_PRELUDE_RE.search(prefix):
            continue
        if OUTER_ATTR_START_RE.search(prefix) or CFG_TOKEN_RE.search(prefix):
            continue
        residual = INNER_ATTR_RE.sub(" ", prefix)
        if residual.strip():
            continue
        return True
    return False


def check_unsafe_boundaries(errors: list[str]) -> None:
    for crate in sorted(FORBID_UNSAFE_CRATES):
        crate_dir = ROOT / "crates" / crate
        roots = _crate_target_roots(crate_dir)
        if not roots:
            errors.append(f"{crate}: no target entry points (lib.rs / main.rs) found")
            continue
        for root_rs in roots:
            stripped = strip_rust_comments_and_strings(root_rs.read_text(encoding="utf-8"))
            rel = root_rs.relative_to(ROOT).as_posix()
            if not _has_crate_root_forbid_unsafe(stripped):
                errors.append(
                    f"{crate}: missing unconditional crate-root `#![forbid(unsafe_code)]` in {rel}"
                )
            if WEAKEN_UNSAFE_ATTR_RE.search(stripped):
                errors.append(f"{crate}: forbidden unsafe_code lint override in {rel}")

    for rs_file in sorted((ROOT / "crates").rglob("*.rs")):
        rel = rs_file.relative_to(ROOT).as_posix()
        stripped = strip_rust_comments_and_strings(rs_file.read_text(encoding="utf-8"))

        if INCLUDE_MACRO_RE.search(stripped):
            errors.append(f"Forbidden `include*!` macro in {rel} (all sources must be explicit modules)")

        if WEAKEN_UNSAFE_ATTR_RE.search(stripped):
            errors.append(f"Forbidden unsafe_code lint override in {rel}")

        if rel in ALLOWED_UNSAFE_PATHS:
            continue

        without_forbid = FORBID_ATTR_RE.sub(" ", stripped)
        if UNSAFE_TOKEN_RE.search(without_forbid):
            errors.append(
                f"Unauthorized `unsafe` token in {rel} (allowed only in {sorted(ALLOWED_UNSAFE_PATHS)})"
            )
        if EXTERN_BLOCK_OR_FN_RE.search(without_forbid):
            errors.append(
                f"Unauthorized `extern` FFI construct in {rel} (allowed only in {sorted(ALLOWED_UNSAFE_PATHS)})"
            )
        if SYMBOL_EXPORT_ATTR_RE.search(without_forbid):
            errors.append(
                f"Unauthorized symbol export attribute in {rel} (allowed only in {sorted(ALLOWED_UNSAFE_PATHS)})"
            )
        if ASM_MACRO_RE.search(without_forbid):
            errors.append(
                f"Unauthorized inline assembly macro in {rel} (allowed only in {sorted(ALLOWED_UNSAFE_PATHS)})"
            )


def check_plantuml_and_docs_sync(errors: list[str]) -> None:
    arch_dir = ROOT / "docs" / "architecture"
    pumls = sorted(arch_dir.glob("*.puml"))
    if len(pumls) < 3:
        errors.append(f"Expected >= 3 PlantUML blueprints in docs/architecture, found {len(pumls)}")
        return
    combined = "\n".join(p.read_text(encoding="utf-8") for p in pumls)
    for crate in LAYER_RANK:
        if crate not in combined:
            errors.append(f"Crate '{crate}' is missing from PlantUML architecture blueprints")

    arch_md = ROOT / "docs" / "ARCHITECTURE.md"
    md_text = ""
    if not arch_md.exists():
        errors.append("Missing docs/ARCHITECTURE.md")
    else:
        md_text = arch_md.read_text(encoding="utf-8")
        for crate in LAYER_RANK:
            if crate not in md_text:
                errors.append(f"Crate '{crate}' is missing from docs/ARCHITECTURE.md")

    for required_rel in (
        "include/axiom_metml.h",
        "python/metml.py",
        "fortran/axiom_metml_mod.f90",
        "c_tests/test_c99_bridge.c",
        ".github/workflows/ci.yml",
        "docs/USE_CASES_500.md",
    ):
        if not (ROOT / required_rel).exists():
            errors.append(f"Missing required polyglot FFI / CI artifact: {required_rel}")

    root_toml_path = ROOT / "Cargo.toml"
    if not root_toml_path.exists():
        return
    root_data = tomllib.loads(root_toml_path.read_text(encoding="utf-8"))
    ver_str = str(root_data.get("workspace", {}).get("package", {}).get("version", ""))
    ver_parts = ver_str.split("-")[0].split(".")
    if len(ver_parts) != 3 or not all(p.isdigit() for p in ver_parts):
        errors.append(f"Invalid [workspace.package].version in Cargo.toml: {ver_str!r}")
        return
    major, minor, patch = (int(p) for p in ver_parts)
    abi_packed = (major << 16) | (minor << 8) | patch
    expected_abi_hex_lower = f"0x{abi_packed:08x}"
    expected_py_abi_lower = f"{expected_abi_hex_lower[:6]}_{expected_abi_hex_lower[6:]}"
    expected_f90_abi_lower = f"z'{abi_packed:08x}'"

    h_path = ROOT / "include" / "axiom_metml.h"
    py_path = ROOT / "python" / "metml.py"
    f90_path = ROOT / "fortran" / "axiom_metml_mod.f90"
    h_text = h_path.read_text(encoding="utf-8") if h_path.exists() else ""
    py_text = py_path.read_text(encoding="utf-8") if py_path.exists() else ""
    f90_text = f90_path.read_text(encoding="utf-8") if f90_path.exists() else ""

    if h_path.exists() and expected_abi_hex_lower not in h_text.lower():
        errors.append(
            f"include/axiom_metml.h out of sync with Cargo.toml v{ver_str}: missing {expected_abi_hex_lower}"
        )
    if py_path.exists() and (
        expected_abi_hex_lower not in py_text.lower()
        and expected_py_abi_lower not in py_text.lower()
    ):
        errors.append(
            f"python/metml.py out of sync with Cargo.toml v{ver_str}: missing {expected_py_abi_lower}"
        )
    if f90_path.exists() and (
        expected_f90_abi_lower not in f90_text.lower()
        and f'z"{abi_packed:08x}"' not in f90_text.lower()
    ):
        errors.append(
            f"fortran/axiom_metml_mod.f90 out of sync with Cargo.toml v{ver_str}: missing {expected_f90_abi_lower}"
        )
    if arch_md.exists() and (
        expected_abi_hex_lower not in md_text.lower()
        and expected_py_abi_lower not in md_text.lower()
    ):
        errors.append(
            f"docs/ARCHITECTURE.md out of sync with Cargo.toml v{ver_str}: missing {expected_abi_hex_lower}"
        )

    ffi_rs = ROOT / "crates" / "metml-ffi" / "src" / "lib.rs"
    if ffi_rs.exists():
        ffi_stripped = strip_rust_comments_and_strings(ffi_rs.read_text(encoding="utf-8"))
        ffi_symbols = re.findall(
            r'\bpub\s+(?:unsafe\s+)?extern(?:\s+"")?\s+fn\s+(\w+)', ffi_stripped
        )
        if not ffi_symbols:
            errors.append(
                'Failed to extract any `pub extern "C" fn` symbols from crates/metml-ffi/src/lib.rs'
            )
        for sym in ffi_symbols:
            if h_path.exists() and not re.search(rf"\b{re.escape(sym)}\s*\(", h_text):
                errors.append(f"FFI symbol '{sym}' missing from include/axiom_metml.h")
            if py_path.exists() and not re.search(rf"\b{re.escape(sym)}\b", py_text):
                errors.append(f"FFI symbol '{sym}' missing from python/metml.py")
            if f90_path.exists() and not re.search(
                rf'bind\s*\(\s*[cC]\s*,\s*name\s*=\s*["\']{re.escape(sym)}["\']\s*\)',
                f90_text,
            ):
                errors.append(f"FFI symbol '{sym}' missing from fortran/axiom_metml_mod.f90")


def run_self_tests(errors: list[str]) -> None:
    """Built-in adversarial regression self-tests against known red-team bypass patterns."""
    sneaky_1 = "fn bad() { unsafe { core::ptr::null::<u8>().read(); } /* forbid(unsafe_code) */ }"
    s1 = FORBID_ATTR_RE.sub(" ", strip_rust_comments_and_strings(sneaky_1))
    if not UNSAFE_TOKEN_RE.search(s1):
        errors.append("Guard self-test failed: inline block-comment bypass was not detected")

    sneaky_2 = "// #![forbid(unsafe_code)]\npub fn f() {}"
    s2 = strip_rust_comments_and_strings(sneaky_2)
    if _has_crate_root_forbid_unsafe(s2):
        errors.append("Guard self-test failed: commented-out forbid(unsafe_code) was accepted")

    sneaky_3 = 'const S: &str = "#![forbid(unsafe_code)]";\npub fn f() {}'
    s3 = strip_rust_comments_and_strings(sneaky_3)
    if _has_crate_root_forbid_unsafe(s3):
        errors.append("Guard self-test failed: string-literal forbid(unsafe_code) was accepted")

    sneaky_4 = "fn sneak() { let _ = ('\\'','\"'); unsafe { core::ptr::null::<u8>().read(); } let _ = ('\"','\\''); }"
    s4 = FORBID_ATTR_RE.sub(" ", strip_rust_comments_and_strings(sneaky_4))
    if not UNSAFE_TOKEN_RE.search(s4):
        errors.append(
            "Guard self-test failed: escaped single-quote char literal bypass was not detected"
        )

    sneaky_5 = "fn sneak_b() { let _ = (b'\\'', b'\"'); unsafe { core::ptr::null::<u8>().read(); } let _ = (b'\"', b'\\''); }"
    s5 = FORBID_ATTR_RE.sub(" ", strip_rust_comments_and_strings(sneaky_5))
    if not UNSAFE_TOKEN_RE.search(s5):
        errors.append("Guard self-test failed: byte char literal bypass was not detected")

    sneaky_6 = 'm!(bar#""); unsafe { core::ptr::null::<u8>().read(); } // "#'
    s6 = FORBID_ATTR_RE.sub(" ", strip_rust_comments_and_strings(sneaky_6))
    if not UNSAFE_TOKEN_RE.search(s6):
        errors.append(
            "Guard self-test failed: identifier-suffixed raw-string hallucination bypass was not detected"
        )

    sneaky_7 = "#[cfg(any())]\n#![forbid(unsafe_code)]\npub fn f() {}"
    s7 = strip_rust_comments_and_strings(sneaky_7)
    if _has_crate_root_forbid_unsafe(s7):
        errors.append("Guard self-test failed: cfg-preceded forbid(unsafe_code) was accepted")

    sneaky_8 = "mod d { #![forbid(unsafe_code)] }\npub fn f() {}"
    s8 = strip_rust_comments_and_strings(sneaky_8)
    if _has_crate_root_forbid_unsafe(s8):
        errors.append("Guard self-test failed: nested-module forbid(unsafe_code) was accepted")

    sneaky_9 = '#![forbid(unsafe_code)]\ncore::arch::global_asm!("nop");'
    s9 = FORBID_ATTR_RE.sub(" ", strip_rust_comments_and_strings(sneaky_9))
    if not ASM_MACRO_RE.search(s9):
        errors.append("Guard self-test failed: global_asm! bypass was not detected")


def main() -> int:
    errors: list[str] = []
    run_self_tests(errors)
    check_cargo_deps(errors)
    check_unsafe_boundaries(errors)
    check_plantuml_and_docs_sync(errors)
    if errors:
        print("rust-metml Architecture Contract Guard FAILED:")
        for e in errors:
            print(f"  - {e}")
        return 1
    print(
        f"rust-metml Architecture Contract Guard PASSED "
        f"({len(LAYER_RANK)} crates, {len(FORBID_UNSAFE_CRATES)} forbid(unsafe_code), "
        f"{len(ALLOWED_UNSAFE_PATHS)} isolated unsafe files, tomllib + lexer + ABI/symbol parity verified)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
