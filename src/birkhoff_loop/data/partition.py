"""Stable document membership shared across streaming sources and WSD phases."""

import hashlib


def accepts_document(text: str, partition: str | None) -> bool:
    if partition is None:
        return True
    if partition not in ("train", "val"):
        raise ValueError(f"Unknown document partition {partition!r}")
    # Identical extracted text must always go to one side, even in another source.
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    held_out = int.from_bytes(digest, "big") % 20 == 0
    return held_out == (partition == "val")
