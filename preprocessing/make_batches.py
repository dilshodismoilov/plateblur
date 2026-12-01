"""Split data/raw into N labeling batches (one per member) so nobody labels the same image twice.
Usage: python preprocessing/make_batches.py --images data/raw --out data/label_batches --n 4 --seed 42
"""
import argparse, random, shutil
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="data/raw")
    ap.add_argument("--out", default="data/label_batches")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    files = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    random.Random(a.seed).shuffle(files)
    for i in range(a.n):
        d = Path(a.out) / f"member{i+1}"
        d.mkdir(parents=True, exist_ok=True)
        part = files[i::a.n]
        for p in part:
            shutil.copy2(p, d / p.name)
        print(f"member{i+1}: {len(part)} images -> {d}")

if __name__ == "__main__":
    main()
