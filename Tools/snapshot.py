#!/usr/bin/env python3
"""Create a clean, verified Git maintenance snapshot; no model/runtime dependencies.

Run: python3 Tools/snapshot.py [--output-dir ~/Downloads]
The repository is discovered relative to this script, not the working directory.
The output includes every committed file and a generated identity, not .git history,
ignored files, model weights or datasets unless explicitly tracked in Git.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import subprocess
import tempfile
import zipfile

PREFIX = "LLM_From_Scratch_to_Chat/"
IDENTITY = PREFIX + "SNAPSHOT_IDENTITY.txt"
# Frozen formal_v002 evidence (verified 2026-11-29).
PINNED = {
    'Verification_Evidence/B07_A3_formal_v002_20261126/from_cloud/root/rivermind-data/llm_experiments/formal_preparation/formal_v002/tokenizers_and_reports.zip': '7708da12612f255160d7fa876de44ac5397f56d7e9fd9742403476789c703e71',
}


def require(condition, message):
    if not condition:
        raise SystemExit("STOP: " + message)


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def clean(repo):
    require(not git(repo, "status", "--porcelain", "--untracked-files=all"),
            "Git worktree or index is dirty; review and commit changes first.")


def digest_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot(repo, outdir):
    clean(repo)
    commit = git(repo, "rev-parse", "HEAD").decode().strip()
    tree = git(repo, "rev-parse", commit + "^{tree}").decode().strip()
    tracked = {n.decode("utf-8") for n in git(repo, "ls-tree", "-r", "--name-only", "-z", commit).split(b"\0") if n}
    require("SNAPSHOT_IDENTITY.txt" not in tracked, "Generated identity must not be tracked.")
    for name, expected in PINNED.items():
        path = repo / name
        require(name in tracked and path.is_file() and not path.is_symlink()
                and digest_file(path) == expected, "Frozen asset missing or changed: " + name)
    print("FROZEN_ASSETS_PASS", len(PINNED), flush=True)
    require(not outdir.is_relative_to(repo), "Output directory must be outside the repository.")
    outdir.mkdir(parents=True, exist_ok=True)
    now = datetime.now().astimezone()
    name = "LLM_From_Scratch_to_Chat_" + now.strftime("%Y%m%d_%H%M%S") + ".zip"
    out = outdir / name
    checksum = outdir / (name + ".sha256")
    require(not out.exists() and not checksum.exists(), "Snapshot or checksum already exists.")
    with tempfile.TemporaryDirectory(dir=outdir) as tmp:
        archive = Path(tmp) / name
        git(repo, "archive", "--format=zip", "--prefix=" + PREFIX, "--output=" + str(archive), commit)
        with zipfile.ZipFile(archive, "a", compression=zipfile.ZIP_DEFLATED) as z:
            files = [i.filename for i in z.infolist() if not i.is_dir()]
            require(len(files) == len(set(files)) and set(files) == {PREFIX + n for n in tracked},
                    "Archive does not contain exactly the committed file paths (check export-ignore or submodules).")
            identity = (
                f"created_at_utc={now.astimezone(timezone.utc):%Y-%m-%dT%H:%M:%SZ}\n"
                f"git_commit={commit}\ngit_short={commit[:7]}\ngit_tree={tree}\ndirty_paths=0\n"
                f"package_name={name}\nnote=maintenance_snapshot_git_archive_plus_generated_identity\n"
            )
            z.writestr(IDENTITY, identity)
        with zipfile.ZipFile(archive) as z:
            require(z.testzip() is None and z.comment.decode() == commit, "ZIP CRC or commit identity check failed.")
            require(z.read(IDENTITY).decode() == identity, "Generated identity mismatch.")
            for path, expected in PINNED.items():
                require(hashlib.sha256(z.read(PREFIX + path)).hexdigest() == expected,
                        "Archived frozen asset differs: " + path)
        digest = digest_file(archive)
        require(git(repo, "rev-parse", "HEAD").decode().strip() == commit, "HEAD changed during packaging.")
        clean(repo)
        sha_tmp = Path(tmp) / checksum.name
        sha_tmp.write_text(f"{digest}  {name}\n", encoding="utf-8")
        # Publish without overwriting previous snapshots. Both links use the same filesystem.
        out.hardlink_to(archive)
        try:
            checksum.hardlink_to(sha_tmp)
        except BaseException:
            out.unlink()
            raise
    print(f"SNAPSHOT_PASS {len(tracked)} tracked files + 1 generated identity")
    print("Commit:", commit)
    print("SHA256:", digest)
    print("Snapshot:", out)
    print("Checksum:", checksum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path.home() / "Downloads")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parent.parent
    require(Path(git(repo, "rev-parse", "--show-toplevel").decode().strip()).resolve() == repo,
            "Install this script at Tools/snapshot.py inside the Git repository.")
    snapshot(repo, args.output_dir.expanduser().resolve())


if __name__ == "__main__":
    main()
