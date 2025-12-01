"""
Direct cleaner: performs the requested cleaning (no backup) immediately.
- Moves non-kept top-level items to archive_prune_<timestamp>/
- Copies required keep items into cleaned_repo/
- Prunes surrogate/models to retain only essential artifacts
- Removes Python caches from cleaned_repo/
- Writes manifest files in repo root

USAGE (PowerShell):
    python tools\perform_clean_no_backup_direct.py

This script WILL perform file moves and copies. It follows the user's instruction
"dont back up just clean". No deletion is performed; moved files go into the
archive_prune folder.
"""
from __future__ import annotations
import shutil
import time
import fnmatch
import os
from pathlib import Path

# ---- Config (matches prepare_clean_repo defaults) ----
KEEP_LIST = [
    "digital_life",
    "surrogate",
    "tools",
    "scripts",
    "paper_assets",
    os.path.join("results", "dmoo_demo"),
    os.path.join("data", "dataset_final_50000.csv"),
    os.path.join("data", "final_50k_early"),
    "tests",
    "README_SPATIAL.md",
    "SURROGATE_EVALUATION_README.md",
    "requirements.txt",
    "plot-make.py",
    "run_surrogate_training.py",
    "train_heteroskedastic_ensemble.py",
]
KEEP_NOTEBOOKS = ["dmoo_demo.ipynb", "surrogate_training_full.ipynb"]
ESSENTIAL_MODEL_PATTERNS = [
    "nn_member_*.pth",
    "scaler.joblib",
    "gbm_fallback.pkl",
    "calibrator.json",
    "fast_surrogate.pkl",
]

CACHE_DIR_NAMES = ["__pycache__"]
CACHE_FILE_PATTERNS = ["*.pyc", "*.pyo"]

# -----------------------

def now_ts():
    return time.strftime("%Y%m%d_%H%M%S")


def human_size(nbytes: int) -> str:
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if abs(nbytes) < 1024.0:
            return f"{nbytes:3.1f}{unit}"
        nbytes /= 1024.0
    return f"{nbytes:.1f}PB"


def dir_size(path: Path) -> int:
    total = 0
    for root, dirs, files in os.walk(path):
        for f in files:
            try:
                total += (Path(root) / f).stat().st_size
            except Exception:
                pass
    return total


def tree_listing(path: Path, max_items=400):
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


def matches_any(name: str, patterns: list[str]) -> bool:
    for pat in patterns:
        if fnmatch.fnmatch(name, pat):
            return True
    return False


def main():
    repo_root = Path('.').resolve()
    ts = now_ts()
    cleaned = repo_root / 'cleaned_repo'
    archive = repo_root / f'archive_prune_{ts}'
    cleaned.mkdir(parents=True, exist_ok=True)
    archive.mkdir(parents=True, exist_ok=True)

    # 1) Copy keep items
    print('Copying keep items...')
    for rel in KEEP_LIST:
        src = repo_root / rel
        dst = cleaned / rel
        if src.exists():
            try:
                if src.is_dir():
                    print(f'  Copy dir: {src} -> {dst}')
                    shutil.copytree(src, dst, dirs_exist_ok=True)
                else:
                    print(f'  Copy file: {src} -> {dst}')
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
            except Exception as e:
                print(f'  WARNING: failed to copy {src}: {e}')
        else:
            # missing; will note in manifest later
            pass

    # Copy notebooks explicitly
    for nb in KEEP_NOTEBOOKS:
        src = repo_root / nb
        dst = cleaned / nb
        if src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            print(f'  Copied notebook: {src} -> {dst}')

    # Ensure dataset_final_50000 is present in cleaned_repo (try alternate path)
    alt = repo_root / 'data' / 'final_50k' / 'dataset_final_50000.csv'
    target = cleaned / 'data' / 'dataset_final_50000.csv'
    if alt.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(alt, target)
        print(f'  Copied dataset from {alt} -> {target}')
    else:
        exact = repo_root / 'data' / 'dataset_final_50000.csv'
        if exact.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(exact, target)
            print(f'  Copied dataset from {exact} -> {target}')

    # 2) Prune surrogate/models inside cleaned_repo to keep only essentials
    print('\nPruning surrogate/models to keep essential artifacts...')
    models_dir = cleaned / 'surrogate' / 'models'
    if models_dir.exists():
        for item in list(models_dir.iterdir()):
            name = item.name
            if not matches_any(name, ESSENTIAL_MODEL_PATTERNS):
                target = archive / 'surrogate' / 'models' / name
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    print(f'  Moving non-essential surrogate model artifact {item} -> {target}')
                    shutil.move(str(item), str(target))
                except Exception as e:
                    print(f'    WARNING moving {item}: {e}')
    else:
        print('  No surrogate/models directory found in cleaned_repo; skipping prune')

    # 3) Move non-kept top-level items to archive
    print('\nMoving non-kept top-level items to archive...')
    # build kept_names
    kept_names = set()
    for rel in KEEP_LIST:
        p = Path(rel)
        kept_names.add(p.parts[0])
    for nb in KEEP_NOTEBOOKS:
        kept_names.add(nb)

    skip_names = {'backups'}
    for p in repo_root.iterdir():
        name = p.name
        if name in skip_names or name.startswith('archive_prune_') or name == 'cleaned_repo':
            print(f'  Skipping system folder: {name}')
            continue
        if name in kept_names:
            print(f'  Keeping top-level item: {name}')
            continue
        # move to archive
        dest = archive / name
        try:
            print(f'  Moving {p} -> {dest}')
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), str(dest))
        except Exception as e:
            print(f'    WARNING moving {p}: {e}')

    # 4) Remove Python caches from cleaned_repo
    print('\nRemoving Python caches from cleaned_repo...')
    for root, dirs, files in os.walk(cleaned):
        for d in list(dirs):
            if d in CACHE_DIR_NAMES:
                full = Path(root) / d
                try:
                    print(f'  Removing cache dir: {full}')
                    shutil.rmtree(full, ignore_errors=True)
                except Exception as e:
                    print(f'    WARNING removing {full}: {e}')
        for f in files:
            for pat in CACHE_FILE_PATTERNS:
                if fnmatch.fnmatch(f, pat):
                    full = Path(root) / f
                    try:
                        print(f'  Removing cache file: {full}')
                        full.unlink()
                    except Exception as e:
                        print(f'    WARNING removing {full}: {e}')

    # 5) Generate manifests
    print('\nGenerating manifests...')
    manifest_kept = repo_root / f'manifest_kept_{ts}.txt'
    manifest_archived = repo_root / f'manifest_archived_{ts}.txt'

    kept_items = []
    archived_items = []
    for root, dirs, files in os.walk(cleaned):
        for d in dirs:
            kept_items.append(os.path.relpath(os.path.join(root, d), str(cleaned)))
        for f in files:
            kept_items.append(os.path.relpath(os.path.join(root, f), str(cleaned)))

    for root, dirs, files in os.walk(archive):
        for d in dirs:
            archived_items.append(os.path.relpath(os.path.join(root, d), str(archive)))
        for f in files:
            archived_items.append(os.path.relpath(os.path.join(root, f), str(archive)))

    with open(manifest_kept, 'w', encoding='utf-8') as mk:
        mk.write('Kept items (copied into cleaned_repo/)\n')
        mk.write(f'Timestamp: {ts}\n\n')
        for it in sorted(kept_items):
            mk.write(f"{it}\n")

    with open(manifest_archived, 'w', encoding='utf-8') as ma:
        ma.write('Archived items (moved into archive_prune_*/ )\n')
        ma.write(f'Timestamp: {ts}\n\n')
        for it in sorted(archived_items):
            ma.write(f"{it}\n")

    # 6) Print summary trees and sizes
    print('\ncleaned_repo/ tree (sample):')
    for l in tree_listing(cleaned):
        print('  ' + l)
    print('\narchive_prune_*/ tree (sample):')
    for l in tree_listing(archive):
        print('  ' + l)

    print(f'\ncleaned_repo size: {human_size(dir_size(cleaned))}')
    print(f'archive_prune size: {human_size(dir_size(archive))}')

    print('\nCleaning complete. No files were permanently deleted; review the archive folder before any deletion.')


if __name__ == '__main__':
    main()
