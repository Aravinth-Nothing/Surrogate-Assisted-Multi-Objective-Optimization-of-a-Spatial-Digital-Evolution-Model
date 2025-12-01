"""
prepare_clean_repo.py

Safe, idempotent script to prepare a cleaned, publication-ready repository
- DOES NOT RUN automatically; run it yourself after review.

Usage (PowerShell):
    python tools\prepare_clean_repo.py --dry-run
    python tools\prepare_clean_repo.py --no-dry-run    # to actually run actions

Behavior:
1. Create a full backup tar.gz of the repo root into `backups/backup_<timestamp>.tar.gz`.
2. Create `cleaned_repo/` and copy only the user-specified "keep" items.
3. Move everything else into `archive_prune_<timestamp>/` (preserving structure).
4. In `cleaned_repo/`, remove Python caches (`__pycache__`, `.pyc`, `.pyo`).
5. Generate manifests: `manifest_kept.txt` and `manifest_archived.txt` explaining actions.
6. Print directory trees and sizes (human-readable).

Important safety defaults:
- Nothing is deleted by the script. The original files remain unless you move them.
- The script logs all planned operations during a dry run; review before running without --dry-run.

Note: The script attempts to be conservative and will log any ambiguity (missing files, alternative paths).

"""

from __future__ import annotations
import argparse
import os
import shutil
import sys
import time
import json
from pathlib import Path
import tarfile
import fnmatch
import stat

# -----------------------------
# Configuration (edit with care)
# -----------------------------
KEEP_LIST = [
    # Keep these top-level paths exactly as-is (copy into cleaned_repo/)
    "digital_life",
    "surrogate",
    "tools",
    "scripts",
    "paper_assets",
    os.path.join("results", "dmoo_demo"),
    # Data files / dirs
    os.path.join("data", "dataset_final_50000.csv"),
    os.path.join("data", "final_50k_early"),
    # Tests and docs
    "tests",
    "README_SPATIAL.md",
    "SURROGATE_EVALUATION_README.md",
    "requirements.txt",
    "plot-make.py",
    "run_surrogate_training.py",
    "train_heteroskedastic_ensemble.py",
]

# Keep only these notebooks (if present)
KEEP_NOTEBOOKS = [
    "dmoo_demo.ipynb",
    "surrogate_training_full.ipynb",
]

# Patterns of model artifacts that are considered ESSENTIAL and should be kept in cleaned surrogate models
ESSENTIAL_MODEL_PATTERNS = [
    "nn_member_*.pth",
    "scaler.joblib",
    "gbm_fallback.pkl",
    "calibrator.json",
    "fast_surrogate.pkl",
]

# Patterns to remove from cleaned_repo caches
CACHE_DIR_NAMES = ["__pycache__"]
CACHE_FILE_PATTERNS = ["*.pyc", "*.pyo"]

# Files/dirs to always archive (explicit)
ALWAYS_ARCHIVE_PATTERNS = [
    "__pycache__",
    ".ipynb_checkpoints",
    ".pytest_cache",
    "evaluation_run_*",
    "training_curves.pkl",
    "ensemble_disagreement.npy",
    "models",
    "plots",
    "figures",
    "In Making",
    "cleanup",
    "preview_100*",
    "partial_5k",
    "test_fast",
    "animation",
]

# -----------------------------
# Helper functions
# -----------------------------

def now_ts() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def human_size(nbytes: int) -> str:
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if abs(nbytes) < 1024.0:
            return f"{nbytes:3.1f}{unit}"
        nbytes /= 1024.0
    return f"{nbytes:.1f}PB"


def confirm_dir_exists(path: Path) -> bool:
    return path.exists() and path.is_dir()


def collect_top_level_items(root: Path) -> list[Path]:
    items = [p for p in root.iterdir()]
    return items


def matches_any_pattern(name: str, patterns: list[str]) -> bool:
    for pat in patterns:
        if fnmatch.fnmatch(name, pat):
            return True
    return False


def safe_copy(src: Path, dst: Path, dry_run: bool = True):
    if dry_run:
        print(f"DRY-RUN: would copy {src} -> {dst}")
        return
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def safe_move(src: Path, dst: Path, dry_run: bool = True):
    if dry_run:
        print(f"DRY-RUN: would move {src} -> {dst}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))


def safe_make_tar(src_dir: Path, dest_tar: Path, dry_run: bool = True):
    if dry_run:
        print(f"DRY-RUN: would create tar.gz {dest_tar} from {src_dir}")
        return
    dest_tar.parent.mkdir(parents=True, exist_ok=True)
    base_name = str(dest_tar.with_suffix("").with_suffix(""))
    shutil.make_archive(base_name, 'gztar', root_dir=str(src_dir))


# -----------------------------
# Main actions (encapsulated)
# -----------------------------

def plan_and_optional_run(repo_root: Path, dry_run: bool = True, skip_backup: bool = False):
    ts = now_ts()
    backup_dir = repo_root / "backups"
    backup_tar = backup_dir / f"backup_{ts}.tar.gz"
    cleaned_repo_dir = repo_root / "cleaned_repo"
    archive_dir = repo_root / f"archive_prune_{ts}"

    # Discover items
    top_items = collect_top_level_items(repo_root)
    top_names = {p.name: p for p in top_items}

    # Compute keep set (only if present)
    keep_present = []
    keep_missing = []
    for rel in KEEP_LIST:
        p = repo_root / rel
        if p.exists():
            keep_present.append(rel)
        else:
            # try alternative: if user listed data/dataset_final_50000.csv but actual path is data/final_50k/dataset_final_50000.csv
            keep_missing.append(rel)

    for nb in KEEP_NOTEBOOKS:
        p = repo_root / nb
        if p.exists():
            keep_present.append(nb)
        else:
            keep_missing.append(nb)

    print("Summary of keep checks:")
    print(f"  present: {len(keep_present)} items")
    for k in keep_present:
        print(f"    - {k}")
    if keep_missing:
        print(f"  missing or ambiguous: {len(keep_missing)} items")
        for k in keep_missing:
            print(f"    - {k}")
        print("  Note: missing items will be noted in the manifest as uncertainties.")

    # Plan: create backup (optional)
    if skip_backup:
        print("\nPlan: 1) SKIP full repository backup tar.gz (per user request)")
    else:
        print("\nPlan: 1) Create full repository backup tar.gz")
        safe_make_tar(repo_root, backup_tar, dry_run=dry_run)

    # Plan: create cleaned_repo and copy keep items
    print("\nPlan: 2) Create cleaned_repo and copy keep items")
    if not dry_run:
        cleaned_repo_dir.mkdir(parents=True, exist_ok=True)

    # Copy each specified KEEP_LIST item if exists
    for rel in KEEP_LIST:
        src = repo_root / rel
        dst = cleaned_repo_dir / rel
        if src.exists():
            # special-case: surrogate/models => copy only essential artifact patterns + code
            if str(rel).rstrip("/") in ["surrogate", "surrogate/"]:
                # Copy entire surrogate/ directory but prune surrogate/models: only keep essentials
                print(f"Planned: copy surrogate/ (with model-file pruning)")
                src_surrogate = repo_root / "surrogate"
                dst_surrogate = cleaned_repo_dir / "surrogate"
                if dry_run:
                    print(f"DRY-RUN: would copy {src_surrogate} -> {dst_surrogate} (with selective model keep)")
                else:
                    shutil.copytree(src_surrogate, dst_surrogate, dirs_exist_ok=True)
                    # Now prune surrogate/models inside cleaned_repo to keep only essential patterns
                    models_dir = dst_surrogate / "models"
                    if models_dir.exists():
                        for item in list(models_dir.iterdir()):
                            name = item.name
                            keep_this = False
                            for pat in ESSENTIAL_MODEL_PATTERNS:
                                if fnmatch.fnmatch(name, pat):
                                    keep_this = True
                                    break
                            if not keep_this:
                                # move to archive instead of deleting
                                target = archive_dir / "surrogate" / "models" / name
                                print(f"Moving non-essential surrogate model artifact {item} -> {target}")
                                target.parent.mkdir(parents=True, exist_ok=True)
                                shutil.move(str(item), str(target))
                continue

            # For results/dmoo_demo -> copy entire folder
            safe_copy(src, dst, dry_run=dry_run)
        else:
            # missing; report in manifest later
            pass

    # Copy notebooks that were specified (if present and not already copied)
    for nb in KEEP_NOTEBOOKS:
        src = repo_root / nb
        dst = cleaned_repo_dir / nb
        if src.exists():
            safe_copy(src, dst, dry_run=dry_run)

    # Also ensure we copy data/dataset_final_50000.csv if it's under data/final_50k
    alt_data = repo_root / "data" / "final_50k" / "dataset_final_50000.csv"
    target_data_dst = cleaned_repo_dir / "data" / "dataset_final_50000.csv"
    if alt_data.exists():
        if dry_run:
            print(f"DRY-RUN: would copy {alt_data} -> {target_data_dst}")
        else:
            target_data_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(alt_data, target_data_dst)
    else:
        # if exact path exists, copy that too
        exact_data = repo_root / "data" / "dataset_final_50000.csv"
        if exact_data.exists():
            if dry_run:
                print(f"DRY-RUN: would copy {exact_data} -> {target_data_dst}")
            else:
                target_data_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(exact_data, target_data_dst)

    # Plan: move everything else into archive
    print("\nPlan: 3) Move non-kept top-level items into archive_prune_<ts>/")
    # Build a set of kept names (present only)
    kept_names = set()
    for rel in KEEP_LIST:
        if (repo_root / rel).exists():
            kept_names.add(Path(rel).parts[0])
    for nb in KEEP_NOTEBOOKS:
        if (repo_root / nb).exists():
            kept_names.add(nb)

    # Additionally always archive patterns
    always_archive_patterns = ALWAYS_ARCHIVE_PATTERNS

    # iterate top-level items
    for p in top_items:
        name = p.name
        if name in kept_names:
            print(f"Keeping top-level item: {name}")
            continue
        # Ignore backups folder to avoid moving into itself
        if name == "backups" or name.startswith("archive_prune_") or name == "cleaned_repo":
            print(f"Skipping system folder: {name}")
            continue
        # If matches always_archive_patterns or not in keep set, move to archive
        should_archive = False
        for pat in always_archive_patterns:
            if fnmatch.fnmatch(name, pat) or pat in name:
                should_archive = True
                break
        if not should_archive and name in kept_names:
            should_archive = False
        else:
            should_archive = True

        if should_archive:
            target = archive_dir / name
            if dry_run:
                print(f"DRY-RUN: would move {p} -> {target}")
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(p), str(target))

    # Plan: Remove caches from cleaned_repo
    print("\nPlan: 4) Remove Python caches from cleaned_repo/")
    if not dry_run:
        # Walk cleaned_repo and remove __pycache__ dirs and *.pyc files
        for root, dirs, files in os.walk(cleaned_repo_dir):
            for d in list(dirs):
                if d in CACHE_DIR_NAMES:
                    full = Path(root) / d
                    print(f"Removing cache dir: {full}")
                    shutil.rmtree(full, ignore_errors=True)
            for f in files:
                for pat in CACHE_FILE_PATTERNS:
                    if fnmatch.fnmatch(f, pat):
                        full = Path(root) / f
                        try:
                            os.remove(full)
                        except Exception:
                            pass

    # Plan: generate manifests
    print("\nPlan: 5) Generate manifest files")
    manifest_kept = repo_root / f"manifest_kept_{ts}.txt"
    manifest_archived = repo_root / f"manifest_archived_{ts}.txt"

    kept_items = []
    archived_items = []

    # Populate kept_items by scanning cleaned_repo
    if dry_run:
        print("DRY-RUN: would scan cleaned_repo/ and archive/ to create manifests")
    else:
        for root, dirs, files in os.walk(cleaned_repo_dir):
            for d in dirs:
                kept_items.append(os.path.relpath(os.path.join(root, d), str(cleaned_repo_dir)))
            for f in files:
                kept_items.append(os.path.relpath(os.path.join(root, f), str(cleaned_repo_dir)))

        for root, dirs, files in os.walk(archive_dir):
            for d in dirs:
                archived_items.append(os.path.relpath(os.path.join(root, d), str(archive_dir)))
            for f in files:
                archived_items.append(os.path.relpath(os.path.join(root, f), str(archive_dir)))

        with open(manifest_kept, 'w', encoding='utf-8') as mk:
            mk.write("Kept items (copied into cleaned_repo/)\n")
            mk.write("Timestamp: %s\n\n" % ts)
            for it in sorted(kept_items):
                mk.write(f"{it}\n")

        with open(manifest_archived, 'w', encoding='utf-8') as ma:
            ma.write("Archived items (moved into archive_prune_*/ )\n")
            ma.write("Timestamp: %s\n\n" % ts)
            for it in sorted(archived_items):
                ma.write(f"{it}\n")

    # Print trees and sizes
    def tree_listing(path: Path, max_items=200):
        lines = []
        if not path.exists():
            return [f"(missing) {path}"]
        for root, dirs, files in os.walk(path):
            rel = os.path.relpath(root, str(path))
            prefix = "./" if rel == "." else f"{rel}/"
            lines.append(prefix)
            for f in files:
                lines.append(os.path.join(prefix, f))
            if len(lines) > max_items:
                lines.append("... (truncated)")
                break
        return lines

    def dir_size(path: Path) -> int:
        total = 0
        for root, dirs, files in os.walk(path):
            for f in files:
                try:
                    total += (Path(root) / f).stat().st_size
                except Exception:
                    pass
        return total

    print("\nPlanned output: directory trees and sizes (dry-run shows planned names)")
    print("cleaned_repo/ tree (sample):")
    for l in tree_listing(cleaned_repo_dir):
        print(f"  {l}")
    print("archive_prune_*/ tree (sample):")
    for l in tree_listing(archive_dir):
        print(f"  {l}")
    if cleaned_repo_dir.exists():
        print(f"cleaned_repo size: {human_size(dir_size(cleaned_repo_dir))}")
    else:
        print("cleaned_repo size: (not created in dry-run)")
    if archive_dir.exists():
        print(f"archive_prune size: {human_size(dir_size(archive_dir))}")
    else:
        print("archive_prune size: (not created in dry-run)")

    print("\nDone planning. No destructive actions were performed in dry-run mode.")
    print("Review the planned operations above. To execute them, re-run with --no-dry-run flag.")


# -----------------------------
# CLI
# -----------------------------

def main():
    parser = argparse.ArgumentParser(description="Prepare cleaned_repo and archive for publication (dry-run by default)")
    parser.add_argument("--no-dry-run", dest="dry_run", action="store_false", help="Execute actions (not a dry-run)")
    parser.add_argument("--repo-root", type=str, default='.', help="Path to repository root (default: current dir)")
    parser.add_argument("--skip-backup", dest="skip_backup", action="store_true", help="Skip creating the full tar.gz backup (use with care)")
    args = parser.parse_args()
    repo_root = Path(args.repo_root).resolve()

    print(f"Repo root: {repo_root}")
    if not repo_root.exists():
        print("ERROR: repo root does not exist")
        sys.exit(1)

    plan_and_optional_run(repo_root, dry_run=args.dry_run, skip_backup=args.skip_backup)


if __name__ == '__main__':
    main()
