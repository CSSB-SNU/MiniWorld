"""Find (and optionally delete) FoldBench prediction targets left half-written by a killed inference job (asked 2026-12-16: "how do you
remove half-written target because of scancel?").

The inference writes <target>/<target>_seed{s}_sample{k}_pred.cif one file at a time, seeds in order, and on the next run SKIPS a target
when the LAST file (seed<n-1>_sample<n-1>) exists. Two things a kill can leave behind:
  * INCOMPLETE  -- fewer than --expect files. Harmless: the last file is missing, so the next run redoes the target from seed 0 and
                   overwrites everything. Listed for information.
  * TRUNCATED   -- a file cut off mid-write. Dangerous ONLY when it is the last file: that file exists, so the next run skips the target
                   and the broken CIF survives into scoring. Deleting the target (or just that file) is the fix.
Truncation is caught two ways, since every prediction of one target writes the same atoms and so nearly the same bytes:
  * size < --min-frac x the median size of that target's files;
  * the file does not end in a newline, or its last line is not a complete ATOM/HETATM record (the writer emits no end marker).
--delete removes each affected target's whole directory, so the next run of the same job predicts it again from scratch. Without it,
nothing is written. CPU, cheap (stat + the tail of each file).

    $MW_PY sh_scripts/fb_pred_integrity.py --pred-dir <out>/predictions --expect 500 [--targets list.txt] [--delete]
"""

from __future__ import annotations

import argparse
import shutil
import statistics
import sys
from pathlib import Path


def last_line_ok(p: Path) -> bool:
    """True if the file ends with a newline and its last line is a complete atom record."""
    try:
        with p.open("rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            if size == 0:
                return False
            fh.seek(max(0, size - 4096))
            tail = fh.read()
    except OSError:
        return False
    if not tail.endswith(b"\n"):
        return False
    lines = [ln for ln in tail.split(b"\n") if ln.strip()]
    if not lines:
        return False
    last = lines[-1].split()
    # batch_to_cif writes the atom_site loop last: "ATOM/HETATM <id> <element> <atom> . <res> <chain> ..." (20 fields).
    return last[0] in (b"ATOM", b"HETATM") and len(last) >= 15


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred-dir", type=Path, required=True)
    ap.add_argument("--expect", type=int, required=True, help="predictions per target (n_seeds x n_samples)")
    ap.add_argument("--targets", type=Path, help="file of target ids to check (default: every directory under --pred-dir)")
    ap.add_argument("--min-frac", type=float, default=0.9, help="a file smaller than this fraction of the target's median is truncated")
    ap.add_argument("--delete", action="store_true", help="delete the directory of every target with a truncated file")
    a = ap.parse_args()

    if a.targets:
        names = [t.strip() for t in a.targets.read_text().split() if t.strip()]
    else:
        names = sorted(d.name for d in a.pred_dir.iterdir() if d.is_dir())
    incomplete, truncated, complete = [], [], 0
    for name in names:
        d = a.pred_dir / name
        files = sorted(d.glob("*_pred.cif")) if d.is_dir() else []
        if not files:
            incomplete.append((name, 0, []))
            continue
        med = statistics.median(f.stat().st_size for f in files)
        bad = [f for f in files if f.stat().st_size < a.min_frac * med or not last_line_ok(f)]
        if bad:
            truncated.append((name, len(files), [f.name for f in bad]))
        elif len(files) < a.expect:
            incomplete.append((name, len(files), []))
        else:
            complete += 1

    print(f"{a.pred_dir}: {len(names)} targets checked, expecting {a.expect} predictions each")
    print(f"  complete and clean   {complete}")
    print(f"  incomplete (safe, the next run redoes them from seed 0)   {len(incomplete)}")
    for name, n, _ in incomplete[:20]:
        print(f"      {name}: {n}/{a.expect}")
    if len(incomplete) > 20:
        print(f"      ... and {len(incomplete) - 20} more")
    print(f"  TRUNCATED files (must be removed)   {len(truncated)}")
    for name, n, bad in truncated:
        print(f"      {name}: {n}/{a.expect} files, {len(bad)} truncated: {', '.join(bad[:3])}")
    if truncated and a.delete:
        for name, _, _ in truncated:
            shutil.rmtree(a.pred_dir / name)
            print(f"  deleted {a.pred_dir / name}")
        print(f"  deleted {len(truncated)} target directories: rerun the inference job to predict them again")
    elif truncated:
        print("  (nothing deleted; pass --delete to remove these target directories)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
