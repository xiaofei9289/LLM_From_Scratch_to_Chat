"""Reuse completed corpus audit and encoding shards across preparation attempts."""
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_stamp(path):
    info = Path(path).stat()
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def build_shard(root, source, options, names, build, *, persistent):
    """A preparation run owns its cache. Only complete, verified shards are reused."""
    source = Path(source)
    stamp = source_stamp(source)
    if not persistent:
        root.mkdir()
        build(root)
        if stamp != source_stamp(source):
            raise ValueError(f"Source changed while processing: {source}")
        return root

    key = [str(source.resolve()), file_sha256(source), options]
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    target = root / digest
    marker = target / "_SUCCESS"
    if target.exists():
        try:
            recorded = json.loads(marker.read_bytes())
            if recorded == {name: file_sha256(target / name) for name in names}:
                if stamp != source_stamp(source):
                    raise ValueError(f"Source changed while processing: {source}")
                return target
        except (OSError, json.JSONDecodeError):
            pass
        shutil.rmtree(target)

    with TemporaryDirectory(dir=root, prefix=".shard-") as folder:
        staged = Path(folder) / "data"
        staged.mkdir()
        build(staged)
        if stamp != source_stamp(source):
            raise ValueError(f"Source changed while processing: {source}")
        hashes = {name: file_sha256(staged / name) for name in names}
        (staged / "_SUCCESS").write_text(json.dumps(hashes), encoding="utf-8")
        staged.rename(target)
    return target
