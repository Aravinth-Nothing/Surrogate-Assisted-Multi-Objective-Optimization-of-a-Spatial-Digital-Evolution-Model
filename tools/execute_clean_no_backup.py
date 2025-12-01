from pathlib import Path
from prepare_clean_repo import plan_and_optional_run

if __name__ == '__main__':
    repo_root = Path('.').resolve()
    # Execute the plan: dry_run=False, skip_backup=True
    plan_and_optional_run(repo_root, dry_run=False, skip_backup=True)
