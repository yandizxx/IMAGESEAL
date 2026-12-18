"""Multi-level batch deduplication: L1 dHash/pHash multi-index -> L2 SSIM -> L3 optional Embedding."""

from __future__ import annotations

import fnmatch
import hashlib
import json
import math
import sys
import threading
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from imageseal.gates_l1 import GateResult, _block_ssim, compute_dhash, hamming_distance
from imageseal.io import LoadedImage, PathSecurityError, atomic_write_text, check_no_symlink_in_path, validate_safe_path
from imageseal.policy import NearDuplicateGateConfig

_fcntl: Any = None
try:
    import fcntl as _fcntl
except ImportError:
    pass

_msvcrt: Any = None
try:
    import msvcrt as _msvcrt
except ImportError:
    pass

_LOCK_WARN_ONCE = threading.Lock()
_LOCK_WARNED = False


def _warn_no_file_lock() -> None:
    global _LOCK_WARNED
    with _LOCK_WARN_ONCE:
        if not _LOCK_WARNED:
            _LOCK_WARNED = True
            sys.stderr.write(
                "[imageseal] WARNING: Neither fcntl nor msvcrt file locking is available; "
                "concurrent dedup index writes are unprotected.\n"
            )


@contextmanager
def _index_file_lock(index_path: Path) -> Iterator[None]:
    if _fcntl is None and _msvcrt is None:
        _warn_no_file_lock()
        yield
        return
    lock_path = index_path.parent / f".{index_path.name}.lock"
    if lock_path.is_symlink():
        raise PathSecurityError(f"Symlink lock file is not allowed: {lock_path}")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as lfh:
        if _fcntl is not None:
            _fcntl.flock(lfh.fileno(), _fcntl.LOCK_EX)
            try:
                yield
            finally:
                _fcntl.flock(lfh.fileno(), _fcntl.LOCK_UN)
        else:
            locked = False
            for _ in range(100):
                try:
                    lfh.seek(0)
                    _msvcrt.locking(lfh.fileno(), _msvcrt.LK_NBLCK, 1)
                    locked = True
                    break
                except OSError:
                    time.sleep(0.05)
            if not locked:
                lfh.seek(0)
                _msvcrt.locking(lfh.fileno(), _msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                lfh.seek(0)
                _msvcrt.locking(lfh.fileno(), _msvcrt.LK_UNLCK, 1)

# Precomputed 32x32 Type-II DCT orthonormal basis matrix for fast pure-NumPy pHash
_N = 32
_K = np.arange(_N, dtype=np.float32)[:, None]
_I = np.arange(_N, dtype=np.float32)[None, :]
_DCT_BASIS = np.cos(math.pi * (2.0 * _I + 1.0) * _K / (2.0 * _N)).astype(np.float32)
_DCT_BASIS[0, :] *= 1.0 / math.sqrt(_N)
_DCT_BASIS[1:, :] *= math.sqrt(2.0 / _N)


def compute_phash(img: LoadedImage) -> int:
    """Compute a 64-bit DCT perceptual hash (pHash) using a precomputed 32x32 DCT matrix."""
    pil_gray = Image.fromarray(img.rgb, mode="RGB").convert("L").resize(
        (32, 32), Image.Resampling.BILINEAR
    )
    arr = np.asarray(pil_gray, dtype=np.float32)
    dct = _DCT_BASIS @ arr @ _DCT_BASIS.T
    low = dct[:8, :8].reshape(-1)
    # Use median excluding DC component [0] for illumination invariance
    med = float(np.median(low[1:]))
    bits = low > med
    h_val = 0
    for b in bits:
        h_val = (h_val << 1) | int(bool(b))
    return h_val


def _make_thumb_luma(img: LoadedImage, size: int = 64) -> np.ndarray:
    pil_gray = Image.fromarray(img.rgb, mode="RGB").convert("L").resize(
        (size, size), Image.Resampling.BILINEAR
    )
    return np.asarray(pil_gray, dtype=np.float32)


@dataclass(frozen=True)
class DedupSignature:
    """Lightweight O(1)-memory dedup fingerprint (~16 KB) avoiding retaining raw 4K pixel buffers."""

    content_hash: str
    dhash: int
    phash: int | None
    thumb: np.ndarray | None = None


@dataclass
class HashEntry:
    entry_idx: int
    file_label: str
    dhash: int
    phash: int | None
    content_hash: str = ""
    group_id: str | None = None
    thumb: np.ndarray | None = None
    embedding: np.ndarray | None = None


class MultiIndexHashStore:
    """8x8-bit Multi-Index Hash table guaranteeing exact recall for Hamming distance <= 7 without O(N^2)."""

    def __init__(self) -> None:
        self.entries: list[HashEntry] = []
        self._buckets: list[dict[int, list[int]]] = [{} for _ in range(8)]

    def add(self, entry: HashEntry) -> int:
        pos = len(self.entries)
        self.entries.append(entry)
        h = entry.dhash
        for b in range(8):
            key = (h >> (b * 8)) & 0xFF
            self._buckets[b].setdefault(key, []).append(pos)
        return pos

    def query_dhash(self, cand_hash: int, max_dist: int) -> list[tuple[HashEntry, int]]:
        """Return candidate entries with dHash Hamming distance <= max_dist, sorted by distance."""
        if not self.entries:
            return []
        if max_dist <= 7:
            # Pigeonhole principle: at least 1 of 8 8-bit bands must match identically
            cand_positions: set[int] = set()
            for b in range(8):
                key = (cand_hash >> (b * 8)) & 0xFF
                hits = self._buckets[b].get(key)
                if hits:
                    cand_positions.update(hits)
            positions: Iterable[int] = cand_positions
        else:
            positions = range(len(self.entries))

        matches: list[tuple[HashEntry, int]] = []
        for pos in positions:
            e = self.entries[pos]
            d = hamming_distance(cand_hash, e.dhash)
            if d <= max_dist:
                matches.append((e, d))
        matches.sort(key=lambda item: (item[1], item[0].entry_idx))
        return matches

    def to_serializable(self) -> list[dict[str, Any]]:
        return [
            {
                "entry_idx": e.entry_idx,
                "file_label": e.file_label,
                "dhash": f"{e.dhash:016x}",
                "phash": f"{e.phash:016x}" if e.phash is not None else None,
                "content_hash": e.content_hash,
                "group_id": e.group_id,
            }
            for e in self.entries
        ]

    def load_serializable(self, rows: list[dict[str, Any]]) -> None:
        for row in rows:
            dh = int(row["dhash"], 16)
            ph = int(row["phash"], 16) if row.get("phash") else None
            self.add(
                HashEntry(
                    entry_idx=int(row["entry_idx"]),
                    file_label=str(row["file_label"]),
                    dhash=dh,
                    phash=ph,
                    content_hash=str(row.get("content_hash", "")),
                    group_id=row.get("group_id"),
                )
            )


class BatchDeduplicator:
    """Three-tier deduplicator (L1 dHash/pHash MIH -> L2 SSIM -> L3 optional Embedding) with grouping & incremental index."""

    def __init__(self, cfg: NearDuplicateGateConfig) -> None:
        self.cfg = cfg
        self.store = MultiIndexHashStore()
        self._group_counter = 0

    def _ensure_group(self, entry: HashEntry) -> str:
        if entry.group_id is None:
            self._group_counter += 1
            entry.group_id = f"dup_group_{self._group_counter:04d}"
        return entry.group_id

    @staticmethod
    def _validate_index_path(path: str | Path, base_dir: Path | None = None) -> Path:
        p = Path(path)
        if ".." in p.parts:
            raise PathSecurityError(f"Dedup index_path must not contain parent traversal '..': {p}")
        if base_dir is None:
            check_no_symlink_in_path(p)
        return validate_safe_path(p, base_dir=base_dir or p.parent, allow_symlinks=False)

    def prune_recent_indices(self, rejected_indices: set[int], *, start_pos: int = 0) -> None:
        """Remove newly added entries whose final decision was not PASS before saving index."""
        if not rejected_indices:
            return
        kept = [
            e
            for pos, e in enumerate(self.store.entries)
            if pos < start_pos or e.entry_idx not in rejected_indices
        ]
        if len(kept) == len(self.store.entries):
            return
        rebuilt = MultiIndexHashStore()
        for e in kept:
            rebuilt.add(e)
        self.store = rebuilt

    def save_index(self, path: str | Path, *, base_dir: Path | None = None) -> None:
        p = self._validate_index_path(path, base_dir=base_dir)
        p.parent.mkdir(parents=True, exist_ok=True)
        with _index_file_lock(p):
            merged_rows: list[dict[str, Any]] = []
            seen_keys: set[tuple[str, str, str]] = set()
            disk_counter = 0
            if p.is_file():
                try:
                    existing = json.loads(p.read_text(encoding="utf-8"))
                    disk_counter = int(existing.get("group_counter", 0))
                    for row in existing.get("entries", []):
                        key = (
                            str(row.get("content_hash", "")),
                            str(row.get("dhash", "")),
                            str(row.get("file_label", "")),
                        )
                        if key not in seen_keys:
                            seen_keys.add(key)
                            merged_rows.append(row)
                except (json.JSONDecodeError, OSError, TypeError, ValueError):
                    pass
            for row in self.store.to_serializable():
                key = (
                    str(row.get("content_hash", "")),
                    str(row.get("dhash", "")),
                    str(row.get("file_label", "")),
                )
                if key not in seen_keys:
                    seen_keys.add(key)
                    merged_rows.append(row)
            payload = {
                "version": "1.0",
                "group_counter": max(disk_counter, self._group_counter),
                "entries": merged_rows,
            }
            content = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
            atomic_write_text(p, content)

    def load_index(self, path: str | Path, *, base_dir: Path | None = None) -> None:
        p = self._validate_index_path(path, base_dir=base_dir)
        if not p.is_file():
            return
        with _index_file_lock(p):
            data = json.loads(p.read_text(encoding="utf-8"))
        self._group_counter = int(data.get("group_counter", 0))
        self.store.load_serializable(data.get("entries", []))

    def extract_signature(self, img: LoadedImage) -> DedupSignature:
        """Compute lightweight dedup signature (thread-safe, stateless) so full pixels can be freed."""
        return DedupSignature(
            content_hash=hashlib.blake2b(img.rgb.tobytes(), digest_size=16).hexdigest(),
            dhash=compute_dhash(img),
            phash=compute_phash(img) if self.cfg.use_phash else None,
            thumb=_make_thumb_luma(img) if self.cfg.ssim_verify_threshold is not None else None,
        )

    def check_and_register(
        self,
        batch_idx: int,
        file_label: str,
        img: LoadedImage,
        *,
        accept_if_unique: bool = True,
        embedding: np.ndarray | None = None,
    ) -> GateResult:
        if not self.cfg.enabled:
            return GateResult(gate="near_duplicate", status="SKIPPED", message="Disabled by policy")
        return self.check_and_register_signature(
            batch_idx,
            file_label,
            self.extract_signature(img),
            accept_if_unique=accept_if_unique,
            embedding=embedding,
        )

    def check_and_register_signature(
        self,
        batch_idx: int,
        file_label: str,
        sig: DedupSignature,
        *,
        accept_if_unique: bool = True,
        embedding: np.ndarray | None = None,
    ) -> GateResult:
        if not self.cfg.enabled:
            return GateResult(gate="near_duplicate", status="SKIPPED", message="Disabled by policy")

        cand_content = sig.content_hash
        cand_dhash = sig.dhash
        cand_phash = sig.phash
        cand_thumb = sig.thumb

        l1_hits = self.store.query_dhash(cand_dhash, self.cfg.max_hamming_distance)
        matched_entry: HashEntry | None = None
        matched_d_dist = 64
        matched_p_dist: int | None = None
        matched_ssim: float | None = None
        dup_type: str | None = None
        similarity_score: float | None = None

        for entry, d_dist in l1_hits:
            p_dist: int | None = None
            if self.cfg.use_phash and cand_phash is not None and entry.phash is not None:
                p_dist = hamming_distance(cand_phash, entry.phash)
                if p_dist > self.cfg.max_phash_distance:
                    continue

            ssim_val: float | None = None
            if (
                self.cfg.ssim_verify_threshold is not None
                and cand_thumb is not None
                and entry.thumb is not None
            ):
                ssim_val = _block_ssim(cand_thumb, entry.thumb)
                if ssim_val < self.cfg.ssim_verify_threshold:
                    continue

            matched_entry = entry
            matched_d_dist = d_dist
            matched_p_dist = p_dist
            matched_ssim = ssim_val
            if cand_content and entry.content_hash and cand_content == entry.content_hash:
                dup_type = "EXACT"
                similarity_score = 1.0
            else:
                dup_type = "VISUAL_NEAR"
                similarity_score = round(
                    ssim_val if ssim_val is not None else max(0.0, 1.0 - d_dist / 64.0), 4
                )
            break

        # L3 optional semantic similarity check when L1/L2 did not match
        if (
            matched_entry is None
            and embedding is not None
            and self.cfg.embedding_verify_threshold is not None
        ):
            best_cos = -1.0
            best_sem_entry: HashEntry | None = None
            for entry in self.store.entries:
                if entry.embedding is None:
                    continue
                cos = float(np.dot(embedding, entry.embedding))
                if cos > best_cos:
                    best_cos = cos
                    best_sem_entry = entry
            if best_sem_entry is not None and best_cos >= self.cfg.embedding_verify_threshold:
                matched_entry = best_sem_entry
                matched_d_dist = hamming_distance(cand_dhash, best_sem_entry.dhash)
                dup_type = "SEMANTIC_NEAR"
                similarity_score = round(best_cos, 4)

        metrics: dict[str, float | int | bool | str | None] = {
            "dhash": f"{cand_dhash:016x}",
            "max_hamming_distance": self.cfg.max_hamming_distance,
        }
        if cand_phash is not None:
            metrics["phash"] = f"{cand_phash:016x}"

        is_whitelisted = False
        if self.cfg.whitelist_patterns:
            base_name = Path(file_label).name
            is_whitelisted = any(
                fnmatch.fnmatch(file_label, pat) or fnmatch.fnmatch(base_name, pat)
                for pat in self.cfg.whitelist_patterns
            )

        if matched_entry is not None and dup_type is not None and not is_whitelisted:
            grp = self._ensure_group(matched_entry)
            metrics["min_hamming_distance"] = matched_d_dist
            if matched_p_dist is not None:
                metrics["phash_distance"] = matched_p_dist
            if matched_ssim is not None:
                metrics["ssim_similarity"] = round(matched_ssim, 4)
            if similarity_score is not None:
                metrics["similarity_score"] = similarity_score
            metrics["duplicate_type"] = dup_type
            metrics["duplicate_of_index"] = matched_entry.entry_idx
            metrics["duplicate_of_file"] = matched_entry.file_label
            metrics["group_id"] = grp
            return GateResult(
                gate="near_duplicate",
                status="REJECT",
                reason_code="NEAR_DUPLICATE",
                metrics=metrics,
                message=(
                    f"{dup_type} duplicate of batch_index={matched_entry.entry_idx} "
                    f"({matched_entry.file_label}, group={grp}, dHash={matched_d_dist})"
                ),
            )

        if accept_if_unique:
            self.store.add(
                HashEntry(
                    entry_idx=batch_idx,
                    file_label=file_label,
                    dhash=cand_dhash,
                    phash=cand_phash,
                    content_hash=cand_content,
                    thumb=cand_thumb,
                    embedding=embedding,
                )
            )
        peers = self.store.entries[:-1] if (accept_if_unique and self.store.entries and self.store.entries[-1].entry_idx == batch_idx) else self.store.entries
        if l1_hits:
            metrics["min_hamming_distance"] = l1_hits[0][1]
        elif peers and len(peers) <= 64:
            metrics["min_hamming_distance"] = min(hamming_distance(cand_dhash, e.dhash) for e in peers)
        else:
            metrics["min_hamming_distance"] = None
        if is_whitelisted:
            metrics["whitelisted"] = True
        return GateResult(gate="near_duplicate", status="PASS", metrics=metrics, message="OK")
