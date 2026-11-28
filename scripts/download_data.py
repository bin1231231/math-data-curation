"""下载 NuminaMath-1.5（约 90 万条），存到 data/raw/numinamath15.parquet。"""
from pathlib import Path

from datasets import load_dataset

out_dir = Path("data/raw")
out_dir.mkdir(parents=True, exist_ok=True)

ds = load_dataset("AI-MO/NuminaMath-1.5", split="train")
print(ds)

out_path = out_dir / "numinamath15.parquet"
ds.to_parquet(out_path)
print(f"saved {len(ds)} rows -> {out_path}")
