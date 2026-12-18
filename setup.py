"""
Trellis.2 GGUF — extension setup script.

Creates an isolated venv and installs all required dependencies:
  - PyTorch (version selected by GPU SM / CUDA driver)
  - Custom CUDA wheels from https://pozzettiandrea.github.io/cuda-wheels/
      cumesh, flex-gemm (required); nvdiffrast, o-voxel (optional)
  - triton-windows (Windows) / triton upgrade (Linux, Blackwell)
  - Python packages from requirements (gguf, meshlib, rembg, trimesh, …)
  - trellis2_gguf source package (from ComfyUI-Trellis2-GGUF GitHub)
  - Patches: flexible_dual_grid.py, remeshing.py

Called by Modly at extension install time with:
    python setup.py '{"python_exe":"...","ext_dir":"...","gpu_sm":86,"cuda_version":124}'
"""

import io
import json
import platform
import re
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

_COMFYUI_TRELLIS2_ZIP = "https://github.com/Aero-Ex/ComfyUI-Trellis2-GGUF/archive/refs/heads/main.zip"
_WHEELS_INDEX_BASE    = "https://pozzettiandrea.github.io/cuda-wheels/"

# cumesh and flex-gemm are hard dependencies; the others are optional (texture baking)
# Keys are index URL names (hyphens); values are the pip-installable wheel names
_CUDA_WHEELS_REQUIRED = ["cumesh", "flex-gemm"]
_CUDA_WHEELS_OPTIONAL = ["nvdiffrast", "o-voxel"]
_CUDA_WHEELS = _CUDA_WHEELS_REQUIRED + _CUDA_WHEELS_OPTIONAL

# Standard Python packages
_PY_PACKAGES = [
    "Pillow",
    "numpy",
    "scipy",
    "trimesh",
    "pymeshlab",
    "meshlib",
    "opencv-python-headless",
    "gguf",
    "sdnq",
    "open3d",
    "rectpack",
    "requests",
    "plyfile",
    "zstandard",
    "tqdm",
    "huggingface_hub",
    "transformers==5.2.0",
    "accelerate",
    "einops",
    "easydict",
]


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #

def _pip(venv: Path, *args: str) -> None:
    is_win  = platform.system() == "Windows"
    pip_exe = venv / ("Scripts/pip.exe" if is_win else "bin/pip")
    subprocess.run([str(pip_exe), *args], check=True)


def _python(venv: Path) -> Path:
    is_win = platform.system() == "Windows"
    return venv / ("Scripts/python.exe" if is_win else "bin/python")


def _site_packages(venv: Path) -> Path:
    exe = _python(venv)
    out = subprocess.check_output(
        [str(exe), "-c",
         "import site; print([p for p in site.getsitepackages() if 'site-packages' in p][0])"],
        text=True,
    ).strip()
    return Path(out)


def _get_torch_version(venv: Path) -> str:
    """Return the installed PyTorch version string, e.g. '2.7.0'."""
    exe = _python(venv)
    try:
        out = subprocess.check_output(
            [str(exe), "-c", "import torch; print(torch.__version__.split('+')[0])"],
            text=True,
        ).strip()
        return out
    except Exception:
        return ""


# --------------------------------------------------------------------------- #
# Custom CUDA wheels (pozzettiandrea.github.io)                                #
# --------------------------------------------------------------------------- #

def _find_wheel_url(
    lib_name: str,
    python_tag: str,
    platform_tag: str,
    torch_ver: str,
    preferred_cuda_tags: list[str] | None = None,
) -> tuple[str | None, str | None]:
    """
    Fetch the pozzettiandrea.github.io wheel index for lib_name and return
    (url, cuda_tag) for the best matching wheel.

    preferred_cuda_tags: ordered list of CUDA tags to try (e.g. ["cu128", "cu126"]).
    Each tag is tried in order, with torch-version fallback within each tag.
    When None, no CUDA filtering is applied (any wheel matches).
    Returns (None, None) if the index is unreachable or no match found.
    """
    index_url = f"{_WHEELS_INDEX_BASE}{lib_name}/"
    try:
        with urllib.request.urlopen(index_url, timeout=30) as resp:
            html = resp.read().decode("utf-8")
    except Exception as exc:
        print(f"[setup] WARNING: Could not fetch wheel index for {lib_name}: {exc}")
        return None, None

    # Extract all .whl href links
    links = re.findall(r'href=["\']([^"\']*\.whl)["\']', html)
    if not links:
        links = re.findall(r'([\w\-\.]+\.whl)', html)

    def _abs(link: str) -> str:
        if link.startswith("http"):
            return link
        return f"{index_url}{link.split('/')[-1]}"

    # Normalise torch version: "2.7.0" -> "27" (index uses "torch27", not "torch270")
    parts = torch_ver.split(".")
    major, minor = int(parts[0]), int(parts[1])
    tv_tag = f"{major}{minor}"

    def _candidates(maj: int, min_: int, cuda_tag: str | None) -> list[str]:
        # Index display names use "torch26", GitHub URLs use "torch2.6".
        # The trailing "-" (every filename is "…torchX.Y-cpNNN-…") makes the
        # match exact: without it "torch21" also matches "torch2.10"/"torch2.11",
        # so the minor-version fallback below could silently install a wheel
        # built for a much newer torch and fail at import with "undefined symbol".
        tags = [f"torch{maj}{min_}-", f"torch{maj}.{min_}-"]
        return [
            _abs(link) for link in links
            if python_tag in link.split("/")[-1]
            and platform_tag in link.split("/")[-1]
            and any(t in link.split("/")[-1] for t in tags)
            and (cuda_tag is None or cuda_tag in link.split("/")[-1])
        ]

    cuda_tags_to_try: list[str | None] = list(preferred_cuda_tags) if preferred_cuda_tags else [None]

    for cuda_tag in cuda_tags_to_try:
        for m in range(minor, -1, -1):
            matches = _candidates(major, m, cuda_tag)
            if matches:
                if m != minor:
                    print(f"[setup] NOTE: No wheel for torch{tv_tag} — using torch{major}{m} fallback.")
                return matches[0], cuda_tag

    return None, None


def _install_cuda_wheels(venv: Path, gpu_sm: int, cuda_ver: int = 0) -> None:
    """Download and install custom CUDA wheels from pozzettiandrea.github.io."""
    is_win = platform.system() == "Windows"
    python_tag   = f"cp{sys.version_info.major}{sys.version_info.minor}"
    # "x86_64" (not "linux_x86_64") — wheel filenames now use manylinux_2_35_x86_64,
    # which doesn't contain "linux_x86_64" as a substring. "x86_64" alone is safe
    # here since win_amd64 filenames never contain it.
    platform_tag = "win_amd64" if is_win else "x86_64"
    torch_ver    = _get_torch_version(venv)
    if not torch_ver:
        raise RuntimeError(
            "[setup] Could not read the installed torch version, so no CUDA wheel "
            "can be matched. Check the PyTorch install above, then run Repair again."
        )
    # See note in setup(): cuda_ver alone (driver/toolkit version) must not
    # imply Blackwell — only trust it as a fallback when gpu_sm is unknown.
    is_blackwell = gpu_sm >= 100 or (gpu_sm == 0 and cuda_ver >= 128)

    # Prefer the CUDA tag matching the torch build actually installed (see the
    # cu128/cu126/cu124 branches in setup()) — picking an unrelated CUDA tag
    # (e.g. cu124 wheel against a cu126 torch) causes ABI mismatches at import
    # time ("undefined symbol"), not just a missing-wheel error.
    if is_blackwell:
        # Blackwell (SM 12.x / CUDA 12.8+): require cu128 directly, no fallback —
        # cu128 is the only build with SM 12.x kernels.
        preferred_cuda_tags: list[str] | None = ["cu128"]
    elif gpu_sm == 0 or gpu_sm >= 70:
        preferred_cuda_tags = ["cu126", None]
    else:
        preferred_cuda_tags = ["cu124", None]

    print(f"[setup] Installing CUDA wheels (python={python_tag}, platform={platform_tag}, torch={torch_ver}) …")

    # On Blackwell, uninstall existing CUDA wheels before reinstalling.
    # pip considers 0.0.1+cu126torch2.7 and 0.0.1+cu128torch2.7 as the same base
    # version (local identifiers are excluded from sort order) and may skip the
    # install thinking the package is already up-to-date.  Explicit uninstall
    # ensures the cu128 wheel always replaces a stale cu126 build.
    if is_blackwell:
        for lib in _CUDA_WHEELS:
            try:
                _pip(venv, "uninstall", "-y", lib)
            except subprocess.CalledProcessError:
                pass  # not installed — nothing to do

    # A required wheel that fails must fail the whole setup: exiting 0 here makes
    # Modly mark the extension ready, and the user only sees "No module named
    # 'cumesh'/'flex_gemm'" at generation time.
    failed_required: list[str] = []

    for lib in _CUDA_WHEELS:
        print(f"[setup] Finding wheel for {lib} …")
        url, _ = _find_wheel_url(lib, python_tag, platform_tag, torch_ver, preferred_cuda_tags)
        if url is None:
            if lib in _CUDA_WHEELS_REQUIRED:
                cuda_hint = " (cu128)" if is_blackwell else ""
                failed_required.append(
                    f"{lib}: no wheel for torch {torch_ver}{cuda_hint}, {python_tag}, {platform_tag} "
                    f"(see {_WHEELS_INDEX_BASE}{lib}/)"
                )
            else:
                print(f"[setup] WARNING: No wheel found for {lib} — texture baking will be unavailable.")
            continue

        print(f"[setup] Installing {lib} from {url} …")
        error: Exception | None = None
        for attempt in (1, 2):
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    wheel = _fetch_wheel(url, Path(tmp))
                    # --force-reinstall ensures pip replaces an already-installed wheel
                    # even when the local version tag changed (e.g. cu126 → cu128).
                    # pip normally skips installs where the base version matches.
                    _pip(venv, "install", "--force-reinstall", "--no-deps", str(wheel))
                print(f"[setup] {lib} installed.")
                error = None
                break
            except (subprocess.CalledProcessError, OSError, zipfile.BadZipFile) as exc:
                error = exc
                if attempt == 1:
                    print(f"[setup] Install of {lib} failed ({exc}); retrying once …")
        if error is None:
            continue
        if lib in _CUDA_WHEELS_REQUIRED:
            failed_required.append(f"{lib}: pip could not install {url} ({error})")
        else:
            print(f"[setup] WARNING: Failed to install {lib} ({error}). Texture baking may be unavailable.")

    if failed_required:
        raise RuntimeError(
            "[setup] Required CUDA wheels could not be installed, so the extension "
            "cannot load:\n  - " + "\n  - ".join(failed_required) + _platform_hint()
        )


def _fetch_wheel(url: str, dest_dir: Path) -> Path:
    """Download a wheel and repair a non-normalized .dist-info directory name.

    Some upstream Windows builds (e.g. flex_gemm/o_voxel cu126torch2.6) ship
    "flex-gemm-1.0.0+….dist-info": pip splits it at the first hyphen, reads the
    project name as "flex" and rejects the wheel with "inconsistent name".
    """
    whl = dest_dir / urllib.parse.unquote(url.rsplit("/", 1)[-1])
    with urllib.request.urlopen(url, timeout=300) as resp:
        whl.write_bytes(resp.read())

    project, version = whl.name.split("-")[:2]
    good = f"{project}-{version}.dist-info"
    with zipfile.ZipFile(whl) as zin:
        dist_infos = {n.split("/")[0] for n in zin.namelist() if n.split("/")[0].endswith(".dist-info")}
        bad = [d for d in dist_infos if d != good]
        if not bad or len(dist_infos) != 1:
            return whl
        old = bad[0]
        fixed = dest_dir / "fixed" / whl.name
        fixed.parent.mkdir()
        with zipfile.ZipFile(fixed, "w", zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                name = item.filename
                if name.startswith(old + "/"):
                    name = good + name[len(old):]
                    if name.endswith("/RECORD"):
                        data = data.replace(f"{old}/".encode(), f"{good}/".encode())
                zout.writestr(name, data)
    print(f"[setup] Repaired wheel metadata dir {old} -> {good}")
    return fixed


def _platform_hint() -> str:
    """Linux wheels are built for manylinux_2_35: older glibc rejects them."""
    if platform.system() != "Linux":
        return ""
    libc, version = platform.libc_ver()
    if libc != "glibc" or not version:
        return ""
    if tuple(int(x) for x in version.split(".")[:2]) >= (2, 35):
        return ""
    return (
        f"\n[setup] This system has glibc {version}; the CUDA wheels need glibc 2.35 "
        "or newer (Ubuntu 22.04+, Fedora 36+, Debian 12+)."
    )


def _verify_native_imports(venv: Path) -> None:
    """Import the required CUDA modules in the venv, so a broken wheel fails setup."""
    modules = [lib.replace("-", "_") for lib in _CUDA_WHEELS_REQUIRED]
    code = "import torch\n" + "".join(f"import {m}\n" for m in modules)
    result = subprocess.run([str(_python(venv)), "-c", code], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"[setup] {', '.join(modules)} installed but failed to import:\n"
            f"{result.stderr.strip()[-2000:]}"
        )
    print(f"[setup] Verified imports: {', '.join(modules)}.")


# --------------------------------------------------------------------------- #
# triton-windows (Windows only)                                                #
# --------------------------------------------------------------------------- #

def _install_triton_windows(venv: Path, torch_ver: str, gpu_sm: int = 0) -> None:
    """Install triton-windows matching the PyTorch version.

    Blackwell GPUs (SM 12.x) require triton-windows >= 3.3.1 which bundles
    ptxas 12.8 and adds SM 12.x support (triton-lang PR #8498).
    """
    if platform.system() != "Windows":
        return

    # Version constraints from ComfyUI-Trellis2-GGUF install.py
    tv = tuple(int(x) for x in torch_ver.split(".")[:2])
    if tv >= (2, 10):
        triton_spec = "triton-windows<3.7"
    elif tv >= (2, 9):
        triton_spec = "triton-windows<3.6"
    elif tv >= (2, 8):
        triton_spec = "triton-windows<3.5"
    elif tv >= (2, 7):
        if gpu_sm >= 100:
            # Blackwell: >=3.3.1 for ptxas 12.8 + SM 12.x.  No <3.4 cap:
            # newer releases add CUDA 13.x PTX mappings for recent drivers.
            triton_spec = "triton-windows>=3.3.1,<4.0"
        else:
            triton_spec = "triton-windows<4.0"
    else:
        triton_spec = "triton-windows"

    print(f"[setup] Installing {triton_spec} …")
    try:
        _pip(venv, "install", triton_spec)
        print("[setup] triton-windows installed.")
    except subprocess.CalledProcessError as exc:
        print(f"[setup] WARNING: triton-windows install failed ({exc}). Some CUDA kernels may not work.")


# --------------------------------------------------------------------------- #
# triton (Linux upgrade for consumer Blackwell, SM 12.x)                       #
# --------------------------------------------------------------------------- #

def _get_installed_triton_version(venv: Path) -> tuple[int, int, int] | None:
    """Return the installed Triton version as a tuple, or None if undetectable."""
    exe = _python(venv)
    try:
        out = subprocess.check_output(
            [str(exe), "-c",
             "import importlib.metadata as m; print(m.version('triton'))"],
            text=True,
        ).strip()
    except Exception:
        return None
    m = re.match(r"(\d+)\.(\d+)\.(\d+)", out)
    return tuple(int(x) for x in m.groups()) if m else None


def _install_triton_linux(venv: Path, gpu_sm: int = 0) -> None:
    """Upgrade Triton on Linux for consumer Blackwell (SM 12.x).

    PyTorch 2.7.0 (cu128) pins triton==3.3.0, whose TritonGPUAccelerateMatmul
    pass does not handle compute capability 12.0: every tl.dot kernel (such as
    flex_gemm's sparse conv) fails with "PassManager::run failed".
    Fixed in Triton 3.3.1 (triton-lang PR #6131, cherry-picked in #6771).
    Re-run after the PyTorch install so Repair doesn't leave triton at 3.3.0.
    """
    if platform.system() != "Linux" or gpu_sm < 120:
        return
    ver = _get_installed_triton_version(venv)
    if ver is not None and ver >= (3, 3, 1):
        return
    print(f"[setup] Installing triton==3.3.1 for Blackwell SM {gpu_sm} …")
    try:
        _pip(venv, "install", "--no-deps", "--force-reinstall", "triton==3.3.1")
        print("[setup] triton 3.3.1 installed.")
    except subprocess.CalledProcessError as exc:
        print(f"[setup] WARNING: triton 3.3.1 install failed ({exc}). "
              "Sparse conv kernels may fail to compile on SM 12.x.")


# --------------------------------------------------------------------------- #
# trellis2_gguf source                                                         #
# --------------------------------------------------------------------------- #

def _install_trellis2_gguf(venv: Path) -> None:
    """
    Download ComfyUI-Trellis2-GGUF from GitHub and extract:
      - trellis2_gguf/   -> site-packages/trellis2_gguf/
      - patch/           -> site-packages/trellis2_gguf_patch/

    Also applies the patches to the corresponding installed packages
    (flexible_dual_grid.py in spconv, remeshing.py in trellis2_gguf).
    """
    sp    = _site_packages(venv)
    dest  = sp / "trellis2_gguf"

    if dest.exists():
        # Don't re-download, but still ensure the standalone GGUF fallback patch is
        # applied (idempotent) so an existing install gets fixed on the next Repair.
        print("[setup] trellis2_gguf already installed; ensuring GGUF fallback patch.")
        _patch_gguf_fallback_linear(sp)
        return

    print("[setup] Downloading ComfyUI-Trellis2-GGUF source from GitHub …")
    try:
        with urllib.request.urlopen(_COMFYUI_TRELLIS2_ZIP, timeout=300) as resp:
            data = resp.read()
    except Exception as exc:
        raise RuntimeError(f"[setup] Could not download trellis2_gguf source: {exc}") from exc

    zip_root = "ComfyUI-Trellis2-GGUF-main/"
    pkg_prefix   = f"{zip_root}trellis2_gguf/"
    patch_prefix = f"{zip_root}patch/"

    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        # ── trellis2_gguf package ──────────────────────────────────────── #
        for member in zf.namelist():
            if not member.startswith(pkg_prefix):
                continue
            rel    = member[len(zip_root):]          # "trellis2_gguf/..."
            target = sp / rel
            if member.endswith("/"):
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zf.read(member))

        # ── patch files ────────────────────────────────────────────────── #
        patch_dest = sp / "trellis2_gguf_patch"
        for member in zf.namelist():
            if not member.startswith(patch_prefix):
                continue
            rel    = member[len(patch_prefix):]       # e.g. "flexible_dual_grid.py"
            if not rel or member.endswith("/"):
                continue
            target = patch_dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(zf.read(member))

    print(f"[setup] trellis2_gguf installed to {sp}.")

    # ── Fix the standalone GGUF fallback Linear ────────────────────────── #
    # Without ComfyUI, city96's GGUF ops can't import `comfy`, so trellis2_gguf
    # falls back to GGMLOpsFallback.Linear. Upstream that fallback is a bare
    # nn.Module, so GGMLSparseLinear loses GGMLLayer's _load_from_state_dict and
    # the quantized (e.g. Q8_0) weights crash in load_state_dict's copy_().
    _patch_gguf_fallback_linear(sp)

    # ── Apply patches ──────────────────────────────────────────────────── #
    _apply_patches(sp, patch_dest)


def _patch_gguf_fallback_linear(sp: Path) -> None:
    """
    Make GGMLOpsFallback.Linear inherit GGMLLayer + nn.Linear so GGMLSparseLinear
    keeps the custom _load_from_state_dict / cast_bias_weight path in a standalone
    (non-ComfyUI) environment. Targeted, idempotent, and fails loudly if upstream
    structure changed (so Repair surfaces it instead of shipping a silent crash).
    """
    target = sp / "trellis2_gguf" / "utils" / "gguf_utils.py"
    if not target.exists():
        raise RuntimeError(f"[setup] expected {target} after install, not found.")

    text = target.read_text(encoding="utf-8")
    if "_modly_fallback_linear" in text:
        print("[setup] GGUF fallback Linear already patched, skipping.")
        return

    broken = (
        "        class Linear(torch.nn.Module):\n"
        "            def __init__(self, *args, **kwargs):\n"
        "                super().__init__()\n"
    )
    fixed = (
        "        class Linear(GGMLLayer, torch.nn.Linear):  # _modly_fallback_linear\n"
        "            comfy_cast_weights = True\n"
        "            def __init__(self, in_features, out_features, bias=True, device=None, dtype=None):\n"
        "                torch.nn.Linear.__init__(self, in_features, out_features, bias=bias, device=device, dtype=dtype)\n"
        "            def forward_comfy_cast_weights(self, input, *args, **kwargs):\n"
        "                weight, bias = self.cast_bias_weight(input)\n"
        "                return torch.nn.functional.linear(input, weight, bias)\n"
        "            def forward(self, input, *args, **kwargs):\n"
        "                return self.forward_comfy_cast_weights(input, *args, **kwargs)\n"
    )
    if broken not in text:
        raise RuntimeError(
            "[setup] Could not patch GGMLOpsFallback.Linear in gguf_utils.py: the "
            "expected upstream code block was not found (Aero-Ex may have changed it). "
            "Refusing to install a GGUF loader that would crash on quantized weights."
        )

    target.write_text(text.replace(broken, fixed, 1), encoding="utf-8")
    print("[setup] Patched GGMLOpsFallback.Linear for standalone GGUF loading.")


def _install_comfyui_gguf(venv: Path) -> None:
    """
    Download ops.py / dequant.py / loader.py from city96/ComfyUI-GGUF into the
    path that trellis2_gguf's _setup_native_gguf() searches:
      <site-packages>/../ComfyUI-GGUF/
    Without these files the GGUF dequant falls back to a CPU implementation.
    """
    sp       = _site_packages(venv)
    # The search path is relative to the installed package
    # (trellis2_gguf/utils/../../../ComfyUI-GGUF), so it must be derived from
    # site-packages: hardcoding <venv>/Lib works on Windows but not on Linux,
    # where site-packages lives under <venv>/lib/pythonX.Y/.
    gguf_dir = sp.parent / "ComfyUI-GGUF"
    _FILES   = ["ops.py", "dequant.py", "loader.py"]

    if all((gguf_dir / f).exists() for f in _FILES):
        print("[setup] ComfyUI-GGUF already installed, skipping.")
        return

    gguf_dir.mkdir(parents=True, exist_ok=True)
    base = "https://raw.githubusercontent.com/city96/ComfyUI-GGUF/main/"
    print(f"[setup] Installing ComfyUI-GGUF (city96) GGUF ops to {gguf_dir} …")
    for fname in _FILES:
        dest = gguf_dir / fname
        if dest.exists():
            continue
        try:
            with urllib.request.urlopen(base + fname, timeout=60) as resp:
                dest.write_bytes(resp.read())
            print(f"[setup]   downloaded {fname}")
        except Exception as exc:
            print(f"[setup] WARNING: could not download ComfyUI-GGUF/{fname}: {exc}")
    print("[setup] ComfyUI-GGUF installed.")


def _apply_patches(sp: Path, patch_dir: Path) -> None:
    """
    Replace specific files in installed packages with the patched versions.

    Known patches:
      flexible_dual_grid.py -> overwrites the same file inside spconv/modules/
      remeshing.py          -> overwrites the same file inside trellis2_gguf/
    """
    if not patch_dir.exists():
        return

    patch_map = {
        "flexible_dual_grid.py": _find_in_site(sp, "flexible_dual_grid.py"),
        # Exclude cumesh/remeshing.py — cumesh ships its own correct version;
        # overwriting it with the trellis2_gguf patch breaks cumesh remesh.
        "remeshing.py": [p for p in _find_in_site(sp, "remeshing.py")
                         if "cumesh" not in p.parts],
    }

    for patch_name, targets in patch_map.items():
        src = patch_dir / patch_name
        if not src.exists():
            continue
        for tgt in targets:
            try:
                tgt.write_bytes(src.read_bytes())
                print(f"[setup] Patched {tgt.relative_to(sp)}")
            except Exception as exc:
                print(f"[setup] WARNING: Could not patch {tgt}: {exc}")


def _find_in_site(sp: Path, filename: str) -> list[Path]:
    """Return all occurrences of filename under site-packages."""
    return list(sp.rglob(filename))


def _patch_o_voxel_tiled_fdg(sp: Path) -> None:
    """Append tiled_flexible_dual_grid_to_mesh to the installed o_voxel wheel.

    Uses AST to extract only the target function from the patch file — avoids
    executing top-level spconv imports that would fail outside their package context.
    Idempotent; safe to run on every Repair.
    """
    target = sp / "o_voxel" / "convert" / "__init__.py"
    patch  = sp / "trellis2_gguf_patch" / "flexible_dual_grid.py"

    if not target.exists() or not patch.exists():
        return

    existing  = target.read_text(encoding="utf-8")
    has_func  = "tiled_flexible_dual_grid_to_mesh" in existing
    needs_tqdm = (
        "from tqdm import tqdm" not in existing
        and "import tqdm" not in existing
    )

    # Function already present — only fix a missing tqdm import (repair path).
    if has_func:
        if needs_tqdm:
            target.write_text("from tqdm import tqdm\n" + existing, encoding="utf-8")
            print("[setup] Added missing tqdm import to o_voxel/convert/__init__.py")
        return

    patch_text = patch.read_text(encoding="utf-8")
    if "tiled_flexible_dual_grid_to_mesh" not in patch_text:
        print("[setup] WARNING: patch/flexible_dual_grid.py has no tiled_flexible_dual_grid_to_mesh")
        return

    import ast as _ast
    try:
        tree  = _ast.parse(patch_text)
        lines = patch_text.splitlines()
        for node in _ast.walk(tree):
            if isinstance(node, _ast.FunctionDef) and node.name == "tiled_flexible_dual_grid_to_mesh":
                dec_start = (node.decorator_list[0].lineno - 1
                             if node.decorator_list else node.lineno - 1)
                func_src  = "\n".join(lines[dec_start : node.end_lineno])

                # Ensure imports required by the appended function are present.
                extra_imports = []
                if "import torch" not in existing:
                    extra_imports.append("import torch")
                if needs_tqdm:
                    extra_imports.append("from tqdm import tqdm")
                prefix = ("\n" + "\n".join(extra_imports)) if extra_imports else ""

                target.write_text(
                    existing + prefix + "\n\n# ---- trellis2_gguf patch ----\n" + func_src + "\n",
                    encoding="utf-8",
                )
                print("[setup] Patched o_voxel/convert/__init__.py with tiled_flexible_dual_grid_to_mesh")
                return

        print("[setup] WARNING: AST scan found no tiled_flexible_dual_grid_to_mesh in patch file.")
    except Exception as exc:
        print(f"[setup] WARNING: Could not patch o_voxel.convert: {exc}")


# --------------------------------------------------------------------------- #
# Main setup                                                                   #
# --------------------------------------------------------------------------- #

def setup(python_exe: str, ext_dir: Path, gpu_sm: int, cuda_version: int = 0) -> None:
    venv = ext_dir / "venv"

    if venv.exists():
        # Repair path: venv already exists. Recreating it would fail on Windows
        # because python.exe inside the venv is locked while the extension process
        # is running. Skip creation and reuse the existing venv.
        print(f"[setup] Using existing venv at {venv}")
    else:
        print(f"[setup] Creating venv at {venv} …")
        subprocess.run([python_exe, "-m", "venv", str(venv)], check=True)

    # ── PyTorch — select build based on GPU architecture / CUDA driver ── #
    # Note: cuda_version reflects the installed driver/toolkit, not the GPU
    # architecture — a high driver CUDA version on an older (e.g. Ampere) card
    # is normal and must not force the Blackwell-only wheel set. Only fall
    # back to cuda_version when gpu_sm couldn't be detected at all.
    if gpu_sm >= 100 or (gpu_sm == 0 and cuda_version >= 128):
        # Blackwell (RTX 50xx, B100…) — SM 12.x kernels require PyTorch 2.7+
        torch_pkgs  = ["torch==2.7.0", "torchvision==0.22.0"]
        torch_index = "https://download.pytorch.org/whl/cu128"
        print(f"[setup] GPU SM {gpu_sm}, CUDA {cuda_version} -> PyTorch 2.7 + CUDA 12.8 (Blackwell)")
    elif gpu_sm == 0 or gpu_sm >= 70:
        # Volta / Turing / Ampere / Ada / Hopper
        torch_pkgs  = ["torch==2.6.0", "torchvision==0.21.0"]
        torch_index = "https://download.pytorch.org/whl/cu126"
        print(f"[setup] GPU SM {gpu_sm} -> PyTorch 2.6 + CUDA 12.6")
    else:
        # Pascal (SM 6.x) — last PyTorch with SM 6.1 support.
        # cu124 (not cu118): the custom CUDA wheels (cumesh, flex-gemm, …) ship
        # nothing below cu124, so cu118 torch would ABI-mismatch the wheels and
        # fail to import. cu124 stays within the CUDA 12.x minor-compat family
        # used by the cu126/cu128 branches.
        torch_pkgs  = ["torch==2.5.1", "torchvision==0.20.1"]
        torch_index = "https://download.pytorch.org/whl/cu124"
        print(f"[setup] GPU SM {gpu_sm} (legacy) -> PyTorch 2.5 + CUDA 12.4")

    print("[setup] Installing PyTorch …")
    _pip(venv, "install", *torch_pkgs, "--index-url", torch_index)

    # ── Core Python dependencies ─────────────────────────────────────── #
    print("[setup] Installing core Python dependencies …")
    _pip(venv, "install", *_PY_PACKAGES)

    # ── rembg (background removal) ───────────────────────────────────── #
    # CPU onnxruntime only: the runtime always forces CPUExecutionProvider
    # (see generator._preprocess force_cpu=True) to avoid corrupting the
    # torch CUDA context. onnxruntime-gpu (rembg[gpu]) is unused and its
    # wheel download fails pip hash verification.
    print("[setup] Installing rembg …")
    _pip(venv, "install", "rembg", "onnxruntime")

    # ── Custom CUDA wheels (cumesh, nvdiffrast, flex_gemm, …) ─────────── #
    _install_cuda_wheels(venv, gpu_sm, cuda_version)

    # ── triton-windows / Linux triton upgrade ─────────────────────────── #
    torch_ver = _get_torch_version(venv)
    if torch_ver:
        _install_triton_windows(venv, torch_ver, gpu_sm)
    _install_triton_linux(venv, gpu_sm)

    # ── trellis2_gguf source ──────────────────────────────────────────── #
    _install_trellis2_gguf(venv)

    # ── ComfyUI-GGUF (city96) — native GGUF dequant on GPU ───────────── #
    _install_comfyui_gguf(venv)

    # ── Patch o_voxel.convert with tiled_flexible_dual_grid_to_mesh ───── #
    # Runs on every install AND repair (idempotent) so the function is
    # always available even when _install_trellis2_gguf is skipped.
    _patch_o_voxel_tiled_fdg(_site_packages(venv))

    _verify_native_imports(venv)

    print("[setup] Done. Venv ready at:", venv)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        # PowerShell may pass the surrounding single quotes as part of the string
        raw = sys.argv[1].strip("'\"")
        args = json.loads(raw)
        setup(
            python_exe   = args["python_exe"],
            ext_dir      = Path(args["ext_dir"]),
            # 0 = "unknown" sentinel: setup() and _install_cuda_wheels() fall back
            # to cuda_version for Blackwell detection only when gpu_sm is 0.
            # A hard-coded 86 default would mask an undetected SM 12.x GPU.
            gpu_sm       = int(args.get("gpu_sm",        0)),
            cuda_version = int(args.get("cuda_version",  0)),
        )
    elif len(sys.argv) >= 4:
        setup(
            python_exe   = sys.argv[1],
            ext_dir      = Path(sys.argv[2]),
            gpu_sm       = int(sys.argv[3]),
            cuda_version = int(sys.argv[4]) if len(sys.argv) >= 5 else 0,
        )
    else:
        print("Usage (positional): python setup.py <python_exe> <ext_dir> <gpu_sm> [cuda_version]")
        print('Usage (JSON)      : python setup.py "{\"python_exe\":\"...\",\"ext_dir\":\"...\",\"gpu_sm\":86,\"cuda_version\":128}"')
        sys.exit(1)
