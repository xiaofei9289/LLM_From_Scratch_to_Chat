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
# Frozen historical archive and formal_v002 evidence (verified 2026-11-29).
PINNED = {'Archive/B07_A_completed/README.md': '0926bbb96920c3d76d70874f1f697e8859532d9397070552da55ebedc9009f40',
 'Archive/B07_A_completed/documents/README_DP_P0_P1.md': 'f0a5c9c290022e1a737e213fd922d03476e43f9b3f1f0d68f9c64fd951f4486c',
 'Archive/B07_A_completed/documents/README_Workflow10.md': '2b395c29ab56edc5d9ce042249107c90f78f252c39c54b549dac0291110c66e3',
 'Archive/B07_A_completed/documents/README_正式数据准备.md': '954ee2c1318055f7af50a6fc12788e6e01b1f7f9a4bdc0881816f8c46b2fb7bb',
 'Archive/B07_A_completed/scripts/.formal_prep_watch.sh': '0761d3ce80f5d321a925f166649e79003074c3bbfee086991165630f2963796e',
 'Archive/B07_A_completed/scripts/audit_first_corpus.sh': '40fe19d9ec979416764083ec5e53573778be1b12c72156acab8d8141cd0733f8',
 'Archive/B07_A_completed/scripts/check_formal_corpus_budget.sh': '84eadb5a896c522bf7d845dadde8eb59eb1b1b2d06560a175f31b2be196f3843',
 'Archive/B07_A_completed/scripts/collect_b07_final_evidence.py': '3a60bfe3bb849885c09ce9988433480f239b017320979be63a77558ea201b4ef',
 'Archive/B07_A_completed/scripts/fill_fineweb_from_modelscope.py': '7d10cc5e23046b2b84148649d5a4d63608ed52f74bd494cd2108acf4b2464591',
 'Archive/B07_A_completed/scripts/run_formal_data_preparation.sh': '003d752c19ddefa49e596d6fc0e02eb332652bfea8ea28c1c1d5f36934716d0e',
 'Archive/B07_A_completed/scripts/run_real_corpus_local_pilot.sh': '75406401713014032083a0ffb4357b59acfc19c2f734e21d139577b5f8328439',
 'Archive/B07_A_completed/scripts/verify_cloud_environment.sh': '922b355e62fd0f31586725c8958c9992a9e5e7215eb6bc325e80b0ca47d584bb',
 'Archive/B07_A_completed/scripts/verify_dp_p0_p1.py': '2a398655bc68619093914d701b2b77a8502005442fecde3bab656bfd3d000289',
 'Verification_Evidence/B07_A3_formal_v002_20261126/from_cloud/root/rivermind-data/llm_experiments/formal_preparation/formal_v002/tokenizers_and_reports.zip': '7708da12612f255160d7fa876de44ac5397f56d7e9fd9742403476789c703e71'}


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
