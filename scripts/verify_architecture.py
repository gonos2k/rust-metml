#!/usr/bin/env python3
"""rust-metml (AxiomDL) Architecture Contract Guard (Anti-AI-Slop Gate).

Verifies:
1. Strict acyclic layer dependency rules across all 10 crates.
2. Zero external crates.io dependencies in the core workspace (pure Rust).
3. `#![forbid(unsafe_code)]` present in every safe-layer crate (7 of 10).
4. `unsafe` keywords confined strictly to whitelisted firewall files:
   - `axiom-pal` (OS dlopen & aligned memory)
   - `axiom-hal/src/cpu/simd.rs` (AVX-512F / AVX2+FMA intrinsics)
   - `axiom-hal/src/accel.rs` (live C-ABI driver symbol invocation)
   - `axiom-ffi/src/lib.rs` (extern "C" FFI pointer boundary)
5. PlantUML blueprints exist and cover all workspace crates.
"""

from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent

LAYER_RANK = {
    "axiom-core": 0,
    "axiom-pal": 1,
    "axiom-hal": 2,
    "axiom-tensor": 3,
    "axiom-ir": 4,
    "axiom-autograd": 5,
    "axiom-nn": 6,
    "metml-weather": 7,
    "axiom-ffi": 8,
    "axiom-cli": 9,
}

FORBID_UNSAFE_CRATES = {
    "axiom-core",
    "axiom-tensor",
    "axiom-ir",
    "axiom-autograd",
    "axiom-nn",
    "metml-weather",
    "axiom-cli",
}

ALLOWED_UNSAFE_PATHS = {
    "crates/axiom-pal/src/dlopen.rs",
    "crates/axiom-pal/src/memory.rs",
    "crates/axiom-hal/src/cpu/simd.rs",
    "crates/axiom-hal/src/accel.rs",
    "crates/axiom-ffi/src/lib.rs",
}


def check_cargo_deps(errors: list[str]) -> None:
    for crate, rank in LAYER_RANK.items():
        cargo_toml = ROOT / "crates" / crate / "Cargo.toml"
        if not cargo_toml.exists():
            errors.append(f"Missing Cargo.toml for {crate}")
            continue
        text = cargo_toml.read_text(encoding="utf-8")
        in_deps = False
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("["):
                in_deps = stripped in ("[dependencies]", "[dev-dependencies]")
                continue
            if not in_deps or not stripped or stripped.startswith("#"):
                continue
            m = re.match(r"^([a-zA-Z0-9_-]+)\s*=", stripped)
            if not m:
                continue
            dep = m.group(1)
            if dep not in LAYER_RANK:
                errors.append(
                    f"{crate}: forbidden external dependency '{dep}' (core must remain zero-dep)"
                )
            elif LAYER_RANK[dep] >= rank:
                errors.append(
                    f"{crate} (layer {rank}) illegally depends on {dep} (layer {LAYER_RANK[dep]})"
                )


def check_unsafe_boundaries(errors: list[str]) -> None:
    for crate in FORBID_UNSAFE_CRATES:
        lib_rs = ROOT / "crates" / crate / "src" / ("main.rs" if crate == "axiom-cli" else "lib.rs")
        if not lib_rs.exists():
            errors.append(f"Missing entry point {lib_rs}")
            continue
        text = lib_rs.read_text(encoding="utf-8")
        if "#![forbid(unsafe_code)]" not in text:
            errors.append(
                f"{crate}: missing `#![forbid(unsafe_code)]` in {lib_rs.relative_to(ROOT)}"
            )

    unsafe_re = re.compile(r"\bunsafe\b")
    for rs_file in sorted((ROOT / "crates").rglob("*.rs")):
        rel = rs_file.relative_to(ROOT).as_posix()
        text = rs_file.read_text(encoding="utf-8")
        cleaned_lines = []
        for line in text.splitlines():
            code = line.split("//", 1)[0]
            if "forbid(unsafe_code)" in code:
                continue
            cleaned_lines.append(code)
        cleaned = "\n".join(cleaned_lines)
        if unsafe_re.search(cleaned) and rel not in ALLOWED_UNSAFE_PATHS:
            errors.append(
                f"Unauthorized `unsafe` usage in {rel} (allowed only in {sorted(ALLOWED_UNSAFE_PATHS)})"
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
        "docs/USE_CASES_100.md",
    ):
        if not (ROOT / required_rel).exists():
            errors.append(f"Missing required polyglot FFI / CI artifact: {required_rel}")


def main() -> int:
    errors: list[str] = []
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
        f"{len(ALLOWED_UNSAFE_PATHS)} isolated unsafe files, docs & polyglot FFI synced)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
