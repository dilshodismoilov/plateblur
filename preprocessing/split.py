"""Fixed train/val/test split, grouped by listing_id so images of the same ad (same car)
never end up in different splits. Run ONCE, commit the output; the test set never changes.
Usage: python preprocessing/split.py --images data/raw --manifest docs/manifest.csv --seed 42
Writes preprocessing/splits/{train,val,test}.txt (image file names) + split_report.txt
"""
import argparse, csv, random, sys
from pathlib import Path

EXT = {".jpg", ".jpeg", ".png"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="data/raw")
    ap.add_argument("--manifest", default="docs/manifest.csv")
    ap.add_argument("--out", default="preprocessing/splits")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratios", type=float, nargs=3, default=[0.70, 0.15, 0.15])
    ap.add_argument("--group-col", default=None, help="manifest column with listing id (auto-detected if omitted)")
    ap.add_argument("--force", action="store_true", help="overwrite existing split (DON'T after labeling started)")
    a = ap.parse_args()

    out = Path(a.out)
    if (out / "test.txt").exists() and not a.force:
        sys.exit("preprocessing/splits/test.txt already exists. The test set must never change. Use --force only if you really mean it.")

    files = sorted(p.name for p in Path(a.images).iterdir() if p.suffix.lower() in EXT)
    stems = {Path(f).stem: f for f in files}

    with open(a.manifest, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    cols = list(rows[0].keys())
    print("manifest columns:", cols)

    # file column = the one whose values match most image stems
    best, best_n = None, 0
    for c in cols:
        n = sum(1 for r in rows if Path(str(r[c])).stem in stems)
        if n > best_n: best, best_n = c, n
    if best is None:
        sys.exit("Could not match any manifest column to image file names. Paste `head docs/manifest.csv` to the chat.")
    gcol = a.group_col or next((c for c in cols if "listing" in c.lower()), None)
    if gcol is None:
        sys.exit("No listing column found. Pass --group-col NAME (see columns printed above).")
    print(f"file column: {best} ({best_n}/{len(files)} matched) | group column: {gcol}")

    groups = {}
    matched = set()
    for r in rows:
        stem = Path(str(r[best])).stem
        if stem in stems and stems[stem] not in matched:
            matched.add(stems[stem])
            gid = str(r[gcol]).strip() or f"__solo_{stem}"
            groups.setdefault(gid, []).append(stems[stem])
    for f in files:
        if f not in matched:
            print(f"WARNING: {f} not in manifest -> own group")
            groups[f"__solo_{f}"] = [f]

    gids = sorted(groups)
    random.Random(a.seed).shuffle(gids)
    total = len(files)
    targets = [r * total for r in a.ratios]
    names = ["train", "val", "test"]
    split = {n: [] for n in names}
    gsplit = {n: 0 for n in names}
    for g in gids:
        k = max(range(3), key=lambda i: targets[i] - len(split[names[i]]))
        split[names[k]].extend(groups[g]); gsplit[names[k]] += 1

    out.mkdir(parents=True, exist_ok=True)
    rep = [f"seed={a.seed} ratios={a.ratios} total_images={total} total_groups={len(groups)}"]
    for n in names:
        (out / f"{n}.txt").write_text("\n".join(sorted(split[n])) + "\n")
        rep.append(f"{n}: {len(split[n])} images ({len(split[n])/total:.1%}), {gsplit[n]} listings")
    assert sum(len(v) for v in split.values()) == total and len({f for v in split.values() for f in v}) == total
    (out / "split_report.txt").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))

if __name__ == "__main__":
    main()
