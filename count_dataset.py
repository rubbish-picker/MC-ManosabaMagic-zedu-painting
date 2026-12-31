from __future__ import annotations

from pathlib import Path


def main() -> None:
    data_dir = Path("dataset")
    if not data_dir.exists():
        raise SystemExit(f"dataset dir not found: {data_dir.resolve()}")

    classes = sorted([p.name for p in data_dir.iterdir() if p.is_dir()])
    print("folders:", classes)

    img_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    counts: dict[str, int] = {}
    for cls in classes:
        n = 0
        for p in (data_dir / cls).rglob("*"):
            if p.is_file() and p.suffix.lower() in img_exts:
                n += 1
        counts[cls] = n

    total = sum(counts.values())
    print("counts:", counts)
    print("total:", total)

    if len(counts) == 2:
        vals = list(counts.values())
        if min(vals) > 0:
            print("imbalance ratio (max/min):", max(vals) / min(vals))


if __name__ == "__main__":
    main()
