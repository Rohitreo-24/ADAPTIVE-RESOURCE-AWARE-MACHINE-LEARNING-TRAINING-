"""
Heavy Dataset Generator for AdaptiveML Demo
============================================
Run this ONCE to generate the heavy dataset:
    python3 generate_dataset.py

Creates: heavy_dataset.csv (~400MB, 500k rows x 100 features)
Perfect for triggering CPU/RAM adaptive pause/resume.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
import os, time

print("=" * 50)
print("  Heavy Dataset Generator")
print("  AdaptiveML — Team 16 Team D")
print("=" * 50)

print("\nGenerating 500,000 rows × 100 features...")
print("(This takes about 30-60 seconds...)\n")

start = time.time()

X, y = make_classification(
    n_samples    = 500_000,
    n_features   = 100,
    n_informative= 50,
    n_redundant  = 25,
    n_classes    = 5,
    random_state = 42,
)

df = pd.DataFrame(X, columns=[f"feature_{i:03d}" for i in range(100)])
df["target"] = y

output_file = "heavy_dataset.csv"
df.to_csv(output_file, index=False)

elapsed  = time.time() - start
size_mb  = os.path.getsize(output_file) / (1024 * 1024)

print(f"✅ Done!")
print(f"   File    : {output_file}")
print(f"   Rows    : {len(df):,}")
print(f"   Columns : {len(df.columns)}")
print(f"   Size    : {size_mb:.1f} MB")
print(f"   Time    : {elapsed:.1f}s")
print(f"\nNow upload this file in the AdaptiveML web UI as the dataset!")
print("=" * 50)
