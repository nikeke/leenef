"""Synthetic falsification benchmark for analytic feature composition."""

import hashlib
import subprocess

from benchmarks.sl_clean.sl_repro import CODE_IDENTITY_PATHS, REPO_ROOT, code_identity


def gate_code_identity() -> str:
    code_identity.cache_clear()
    identity = code_identity()
    if identity is None:
        raise RuntimeError("The benchmark must run from a git checkout")
    paths = subprocess.check_output(
        ["git", "ls-files", "-z", "--others", "--exclude-standard", "--", *CODE_IDENTITY_PATHS],
        cwd=REPO_ROOT,
    ).split(b"\0")
    if not paths[0]:
        return identity
    # The shared helper fingerprints the names, but not the contents, of untracked files.
    digest = hashlib.sha256(identity.encode())
    for path in paths[:-1]:
        digest.update(hashlib.sha256((REPO_ROOT / path.decode()).read_bytes()).digest())
    return f"{identity.split('-dirty-')[0]}-dirty-{digest.hexdigest()[:12]}"
