"""Find the folders of an experiment that hold diffraction data.

Discovery is independent of beamline filename rules: it reports every folder
with a pattern format the app accepts, and separately how many of those files
the caller's Live reader can process. It reads names only, never follows links,
and stops at fixed limits.
"""
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import os
import re

from .facility import PATTERN_SUFFIXES

# Raw events and images hold no reduced patterns but can be very large.
_SKIPPED_FOLDERS = {"nexus", "prenexus", "adara", "images"}


@dataclass(frozen=True)
class DataFolder:
    relative: str
    counts: dict[str, int]
    live_count: int
    partial: bool

    def describe(self) -> str:
        files = ", ".join(f"{n} {suffix}" for suffix, n in sorted(self.counts.items(), key=lambda i: (-i[1], i[0])))
        if self.partial:
            files = f"at least {files}"
        live = f"Live can read {self.live_count}" if self.live_count else "no files Live can read"
        return f"{files or 'no pattern files'} · {live}"


def find_data_folders(experiment: str | Path, *, live_name: re.Pattern, scandir=os.scandir,
                      max_depth: int = 4, folder_entry_limit: int = 5000,
                      total_entry_limit: int = 60000) -> tuple[list[DataFolder], bool]:
    """Return folders below ``experiment`` that contain pattern files.

    The second result is true when a limit left part of the tree unread.
    """
    experiment = Path(experiment)
    found: list[DataFolder] = []
    truncated = False
    budget = total_entry_limit
    queue: list[tuple[str, int]] = [("", 0)]
    while queue:
        relative, depth = queue.pop(0)
        if budget <= 0:
            truncated = True
            break
        counts: Counter = Counter()
        live = 0
        partial = False
        children = []
        try:
            with scandir(experiment / relative) as entries:
                for scanned, entry in enumerate(entries):
                    if scanned >= folder_entry_limit or budget <= 0:
                        partial = truncated = True
                        break
                    budget -= 1
                    name = entry.name
                    if name.startswith("."):
                        continue
                    suffix = os.path.splitext(name)[1].lower()
                    if suffix in PATTERN_SUFFIXES and entry.is_file(follow_symlinks=False):
                        counts[suffix] += 1
                        live += bool(live_name.fullmatch(name))
                    elif (depth < max_depth and name.lower() not in _SKIPPED_FOLDERS
                          # Older SNS experiments keep raw runs in numbered top-level folders.
                          and not (depth == 0 and name.isdigit()) and entry.is_dir(follow_symlinks=False)):
                        children.append(name)
        except OSError:
            continue
        if relative and counts:
            found.append(DataFolder(relative, dict(counts), live, partial))
        # shared/ and its autoreduce folder are read first, ahead of the limits.
        ordered = sorted(children, key=lambda n: (n not in {"shared", "autoreduce"}, n))
        nested = [(f"{relative}/{name}" if relative else name, depth + 1) for name in ordered]
        queue = sorted(queue + nested, key=lambda item: item[0].split("/")[0] != "shared")
    return found, truncated
