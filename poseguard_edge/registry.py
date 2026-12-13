"""Select an immutable local release for the next process start."""

import argparse
import json
import os
import re
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

from .runtime import load_release, validate_version

STATE = ".selection.json"


def _reference(value):
    if not isinstance(value, dict) or set(value) != {"version", "sha256"}:
        raise ValueError("Invalid release reference")
    if not isinstance(value["version"], str):
        raise ValueError("Missing version")
    validate_version(value["version"])
    if not isinstance(value["sha256"], str) or not re.fullmatch("[0-9a-f]{64}", value["sha256"]):
        raise ValueError("Expected a lowercase SHA-256 digest")
    return value


def selection(root):
    path = Path(root) / STATE
    if path.is_symlink():
        raise ValueError("Refusing a symbolic link for the selection")
    state = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(state, dict) or set(state) != {"active", "previous"}:
        raise ValueError("Invalid model selection")
    _reference(state["active"])
    if state["previous"] is not None:
        _reference(state["previous"])
    return state


def _load(root, version, expected=None):
    validate_version(version)
    folder = Path(root) / version
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError(f"Missing local release directory for {version}")
    release = load_release(folder)
    if release.version != version or (expected is not None and release.sha256 != expected):
        raise ValueError("Release does not match the selected version and digest")
    return release


def load_active(root):
    """Readers only need read access. Pin a single verified snapshot at startup."""
    ref = selection(root)["active"]
    return _load(root, ref["version"], ref["sha256"])


@contextmanager
def _writer(root):
    # Advisory directory locking serializes independent operators on a local
    # Linux/macOS filesystem. Process exit releases the lock after a crash.
    if os.name != "posix":
        raise OSError("Use a POSIX host for activation or rollback")
    import fcntl

    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
        os.fsync(fd)
    finally:
        os.close(fd)


def select(root, version=None):
    """Validate before atomic replacement. With no version, restore the previous pin."""
    root = Path(root)
    with _writer(root):
        state = selection(root) if (root / STATE).exists() or (root / STATE).is_symlink() else {}
        if version is None:
            ref = state.get("previous")
            if not ref:
                raise ValueError("No previous release to restore")
            model = _load(root, ref["version"], ref["sha256"])
        else:
            model = _load(root, version)
        target = {"version": model.version, "sha256": model.sha256}
        previous = state.get("active")
        if previous == target:
            return state
        if previous and previous["version"] == model.version:
            raise ValueError("A changed model needs a new version")
        new = {"active": target, "previous": previous}
        temp = NamedTemporaryFile(mode="w", dir=root, prefix=".selection-", delete=False)
        try:
            with temp:
                json.dump(new, temp, sort_keys=True, indent=2)
                temp.write("\n")
                temp.flush()
                # Readable in a separate, non-root runtime container.
                os.fchmod(temp.fileno(), 0o644)
                os.fsync(temp.fileno())
            os.replace(temp.name, root / STATE)
        finally:
            Path(temp.name).unlink(missing_ok=True)
        return new


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", required=True, type=Path)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("activate", help="Pin a release for the next restart").add_argument("version")
    sub.add_parser("rollback", help="Swap the active and previous pins")
    sub.add_parser("show", help="Read current pins without loading either model")
    sub.add_parser("verify", help="Load and verify the active release")
    args = parser.parse_args()
    try:
        if args.action == "show":
            result = selection(args.registry)
        elif args.action == "verify":
            model = load_active(args.registry)
            result = {"version": model.version, "sha256": model.sha256, "model_name": model.model_name}
        else:
            result = select(args.registry, getattr(args, "version", None))
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
