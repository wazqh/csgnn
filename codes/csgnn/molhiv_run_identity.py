from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


def canonical_json_bytes(payload: object) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_hex(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def canonical_json_hash(payload: object) -> str:
    return sha256_hex(canonical_json_bytes(payload))


@dataclass(frozen=True)
class MolHIVSourceIdentity:
    git_commit: str
    git_tree_hash: str
    worktree_dirty: bool
    source_state_digest: str

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "git_commit": self.git_commit,
            "git_tree_hash": self.git_tree_hash,
            "source_state_digest": self.source_state_digest,
            "worktree_dirty": self.worktree_dirty,
        }


@dataclass(frozen=True)
class MolHIVTrainingIdentity:
    canonical_training_config: dict[str, Any]
    training_config_hash: str


@dataclass(frozen=True)
class MolHIVRunIdentity:
    source: MolHIVSourceIdentity
    training: MolHIVTrainingIdentity
    code_identity_hash: str
    run_identity_hash: str
    seed: int
    dataset: str
    protocol: str
    canonical_variant: str


@dataclass(frozen=True)
class IdentityMismatch:
    field: str
    expected: Any
    observed: Any


def _git(repo_root: Path, args: list[str], *, text: bool = True) -> str | bytes:
    return subprocess.check_output(["git", *args], cwd=repo_root, text=text)


def _tracked_status_dirty(status_lines: Iterable[str]) -> bool:
    return any(line.strip() for line in status_lines)


def _untracked_file_digest(repo_root: Path, rel_path: str) -> str:
    path = repo_root / rel_path
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_source_identity(repo_root: str | Path) -> MolHIVSourceIdentity:
    root = Path(repo_root)
    git_commit = _git(root, ["rev-parse", "HEAD"]).strip()
    git_tree_hash = _git(root, ["rev-parse", "HEAD^{tree}"]).strip()
    status = _git(root, ["status", "--porcelain=v1", "--untracked-files=normal"]).splitlines()
    dirty = _tracked_status_dirty(status)
    if not dirty:
        digest = canonical_json_hash({"git_commit": git_commit, "git_tree_hash": git_tree_hash})
        return MolHIVSourceIdentity(
            git_commit=git_commit,
            git_tree_hash=git_tree_hash,
            worktree_dirty=False,
            source_state_digest=digest,
        )

    untracked = sorted(line[3:] for line in status if line.startswith("?? "))
    untracked_payload = [
        {"path": path, "sha256": _untracked_file_digest(root, path)}
        for path in untracked
        if (root / path).is_file()
    ]
    binary_diff = _git(root, ["diff", "--binary", "HEAD"], text=False)
    staged_diff = _git(root, ["diff", "--cached", "--binary"], text=False)
    dirty_payload = {
        "git_commit": git_commit,
        "git_tree_hash": git_tree_hash,
        "tracked_diff_sha256": sha256_hex(binary_diff),
        "staged_diff_sha256": sha256_hex(staged_diff),
        "untracked": untracked_payload,
    }
    return MolHIVSourceIdentity(
        git_commit=git_commit,
        git_tree_hash=git_tree_hash,
        worktree_dirty=True,
        source_state_digest=canonical_json_hash(dirty_payload),
    )


def training_identity(canonical_training_config: dict[str, Any]) -> MolHIVTrainingIdentity:
    return MolHIVTrainingIdentity(
        canonical_training_config=canonical_training_config,
        training_config_hash=canonical_json_hash(canonical_training_config),
    )


def code_identity_hash(
    source: MolHIVSourceIdentity,
    *,
    runner_schema_version: int,
    model_schema_version: int,
    checkpoint_schema_version: int,
    completion_schema_version: int,
) -> str:
    return canonical_json_hash(
        {
            "git_commit": source.git_commit,
            "git_tree_hash": source.git_tree_hash,
            "source_state_digest": source.source_state_digest,
            "runner_schema_version": int(runner_schema_version),
            "model_schema_version": int(model_schema_version),
            "checkpoint_schema_version": int(checkpoint_schema_version),
            "completion_schema_version": int(completion_schema_version),
        }
    )


def run_identity_hash(
    *,
    training_config_hash: str,
    code_identity_hash: str,
    seed: int,
    dataset: str,
    protocol: str,
    canonical_variant: str,
) -> str:
    return canonical_json_hash(
        {
            "training_config_hash": training_config_hash,
            "code_identity_hash": code_identity_hash,
            "seed": int(seed),
            "dataset": dataset,
            "protocol": protocol,
            "canonical_variant": canonical_variant,
        }
    )


def build_run_identity(
    *,
    source: MolHIVSourceIdentity,
    training: MolHIVTrainingIdentity,
    code_hash: str,
    seed: int,
    dataset: str,
    protocol: str,
    canonical_variant: str,
) -> MolHIVRunIdentity:
    return MolHIVRunIdentity(
        source=source,
        training=training,
        code_identity_hash=code_hash,
        run_identity_hash=run_identity_hash(
            training_config_hash=training.training_config_hash,
            code_identity_hash=code_hash,
            seed=seed,
            dataset=dataset,
            protocol=protocol,
            canonical_variant=canonical_variant,
        ),
        seed=int(seed),
        dataset=dataset,
        protocol=protocol,
        canonical_variant=canonical_variant,
    )


def collect_mismatches(expected: dict[str, Any], observed: dict[str, Any]) -> list[IdentityMismatch]:
    mismatches: list[IdentityMismatch] = []
    for field, expected_value in expected.items():
        observed_value = observed.get(field)
        if observed_value != expected_value:
            mismatches.append(IdentityMismatch(field=field, expected=expected_value, observed=observed_value))
    return mismatches


def format_identity_mismatches(mismatches: Iterable[IdentityMismatch]) -> str:
    lines = [
        f"{mismatch.field}: expected={mismatch.expected!r} observed={mismatch.observed!r}"
        for mismatch in mismatches
    ]
    return "; ".join(lines)
