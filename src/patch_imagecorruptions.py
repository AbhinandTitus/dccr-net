"""
patch_imagecorruptions.py — Fix imagecorruptions library for numpy 2.0 and
scikit-image ≥ 0.19 compatibility.

Run this once after installing requirements.txt:
    python src/patch_imagecorruptions.py

Problems fixed
--------------
1. numpy 2.0 removed the `np.float_` alias → replace with `np.float64`
2. scikit-image ≥ 0.19 deprecated `multichannel=True` kwarg →
   replace with `channel_axis=-1`
3. The plasma_fractal wibbledmean lambda captures the wrong scope in some
   numpy versions → no code change needed (already uses np.random.uniform)

Without these patches, fog() and glass_blur() in imagecorruptions 1.1.2
produce near-clean images, silently corrupting the dataset.
"""
import importlib
import importlib.util
import re
import shutil
import sys
from pathlib import Path


PATCHES = [
    # (description, old_regex, new_string)
    (
        "np.float_ → np.float64",
        r"\bnp\.float_\b",
        "np.float64",
    ),
    (
        "np.int_ → np.int64",
        r"\bnp\.int_\b",
        "np.int64",
    ),
    (
        "np.bool → np.bool_ (deprecated alias removed in numpy 2.0)",
        r"\bnp\.bool\b(?!_)",
        "np.bool_",
    ),
    (
        "np.complex → np.complex128",
        r"\bnp\.complex\b(?!128|64)",
        "np.complex128",
    ),
    (
        "multichannel=True → channel_axis=-1 (scikit-image ≥ 0.19)",
        r"multichannel\s*=\s*True",
        "channel_axis=-1",
    ),
    (
        "multichannel=False → channel_axis=None (scikit-image ≥ 0.19)",
        r"multichannel\s*=\s*False",
        "channel_axis=None",
    ),
]


def find_corruptions_py() -> Path:
    """Return the path to imagecorruptions/corruptions.py in the active env."""
    spec = importlib.util.find_spec("imagecorruptions")
    if spec is None:
        sys.exit(
            "ERROR: imagecorruptions not found. "
            "Run: pip install -r requirements.txt"
        )
    pkg_dir = Path(spec.origin).parent   # .../imagecorruptions/
    target = pkg_dir / "corruptions.py"
    if not target.exists():
        sys.exit(f"ERROR: could not find {target}")
    return target


def apply_patches(path: Path) -> int:
    """Apply all patches to *path*. Returns number of replacements made."""
    original = path.read_text(encoding="utf-8")
    patched = original
    total_changes = 0

    for description, pattern, replacement in PATCHES:
        new_text, count = re.subn(pattern, replacement, patched)
        if count:
            print(f"  [PATCH] {description}  ({count} occurrence{'s' if count > 1 else ''})")
            patched = new_text
            total_changes += count
        else:
            print(f"  [SKIP]  {description}  (not found — already patched or not applicable)")

    if total_changes == 0:
        print("\nNo changes needed — library is already compatible.")
        return 0

    # Backup original
    backup = path.with_suffix(".py.orig")
    if not backup.exists():
        shutil.copy2(path, backup)
        print(f"\nOriginal backed up to: {backup}")

    path.write_text(patched, encoding="utf-8")
    print(f"\nWrote patched file: {path}")
    return total_changes


def verify() -> bool:
    """Quick smoke-test: import imagecorruptions and apply fog at severity 1."""
    try:
        # Force reimport from patched file
        import importlib as il
        import imagecorruptions
        import imagecorruptions.corruptions as ic
        il.reload(ic)
        il.reload(imagecorruptions)

        import numpy as np
        from PIL import Image

        test_img = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        result = imagecorruptions.corrupt(test_img, corruption_name="fog", severity=1)
        arr = np.array(result)
        source_arr = np.array(test_img)
        mean_diff = np.abs(arr.astype(float) - source_arr.astype(float)).mean()
        if mean_diff < 1.0:
            print(
                f"WARNING: fog mean pixel diff = {mean_diff:.3f} — output looks"
                " near-clean. The patch may not have taken effect."
            )
            return False
        print(f"Verification OK: fog mean pixel diff = {mean_diff:.2f} (expected > 1)")
        return True
    except Exception as exc:
        print(f"Verification ERROR: {exc}")
        return False


def main():
    print("=" * 60)
    print("imagecorruptions compatibility patch")
    print("=" * 60)

    path = find_corruptions_py()
    print(f"Target: {path}\n")

    apply_patches(path)

    print("\n--- Verification ---")
    ok = verify()

    print("\n" + ("=" * 60))
    if ok:
        print("PATCH COMPLETE — imagecorruptions is ready to use.")
    else:
        print(
            "PATCH INCOMPLETE — manual inspection may be needed.\n"
            f"File: {path}"
        )
    print("=" * 60)


if __name__ == "__main__":
    main()
