"""
AdaptiveML — HDFS Block-by-Block Training Script
==================================================
Flow:
  1. Connect to HDFS via WebHDFS
  2. Read dataset in chunks of 100,000 rows (approx 128MB each)
  3. Train model block by block using partial_fit (incremental learning)
  4. After EACH block:
       - Delete chunk from memory completely
       - Force garbage collection (RAM freed)
       - Sleep 5 seconds (EVERYTHING stops — pandas, numpy, all)
       - Then load next block
  5. Save final model to OUTPUT_PATH

This solves the VirtualBox RAM spike problem:
  - Never loads full dataset into RAM
  - RAM drops every 5 seconds between blocks
  - System stays cool and stable
"""

import os
import time
import gc
import sys
import numpy as np
import joblib
from io import StringIO

# ── Config from environment ────────────────────────────────
DATASET_PATH  = os.environ.get("DATASET_PATH", "uploads/dataset.csv")
OUTPUT_PATH   = os.environ.get("OUTPUT_PATH",  "outputs/model.pkl")
HDFS_URL      = os.environ.get("HDFS_URL",      "http://namenode:9870")
HDFS_DATA_DIR = os.environ.get("HDFS_DATA_DIR", "/adaptiveml/data")
HDFS_FILE     = f"{HDFS_DATA_DIR}/dataset.csv"

CHUNK_SIZE    = 100_000   # rows per block (~128MB)
BLOCK_PAUSE   = 5         # seconds to sleep between blocks

print("=" * 60)
print("  AdaptiveML — HDFS Block Training")
print("=" * 60)

# ── Connect to HDFS ────────────────────────────────────────
print("\n[1/5] Connecting to HDFS...")
hdfs_available = False
hdfs_client = None

try:
    from hdfs import InsecureClient
    hdfs_client = InsecureClient(HDFS_URL, user="root")
    # Test connection
    hdfs_client.status("/")
    hdfs_available = True
    print(f"      ✅ HDFS connected: {HDFS_URL}")
    print(f"      📂 Reading from: {HDFS_FILE}")
except Exception as e:
    print(f"      ⚠️  HDFS not available ({e})")
    print(f"      📂 Falling back to local file: {DATASET_PATH}")

# ── Count total rows first ─────────────────────────────────
print("\n[2/5] Counting dataset rows...")

def count_rows_hdfs(client, path):
    with client.read(path, encoding="utf-8") as reader:
        count = sum(1 for _ in reader) - 1  # minus header
    return count

def count_rows_local(path):
    with open(path, "r") as f:
        count = sum(1 for _ in f) - 1
    return count

try:
    if hdfs_available:
        total_rows = count_rows_hdfs(hdfs_client, HDFS_FILE)
    else:
        total_rows = count_rows_local(DATASET_PATH)
    total_blocks = max(1, (total_rows + CHUNK_SIZE - 1) // CHUNK_SIZE)
    print(f"      Total rows   : {total_rows:,}")
    print(f"      Chunk size   : {CHUNK_SIZE:,} rows per block")
    print(f"      Total blocks : {total_blocks}")
except Exception as e:
    print(f"      Error counting rows: {e}")
    total_blocks = 1
    total_rows = CHUNK_SIZE

# ── Setup model (SGDClassifier supports partial_fit) ───────
print("\n[3/5] Setting up incremental model (SGDClassifier)...")

from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score

scaler = StandardScaler()
model  = None
le     = LabelEncoder()
classes = None

# ── Get classes from first chunk ───────────────────────────
print("      Reading first chunk to detect classes...")

import pandas as pd

def read_chunk_hdfs(client, path, skip_rows, chunk_size):
    """Read a specific chunk from HDFS using row skip."""
    with client.read(path, encoding="utf-8") as reader:
        lines = []
        header = reader.readline()
        current = 0
        for line in reader:
            if current < skip_rows:
                current += 1
                continue
            lines.append(line)
            if len(lines) >= chunk_size:
                break
    if not lines:
        return None
    content = header + "".join(lines)
    return pd.read_csv(StringIO(content))

def read_chunk_local(path, skip_rows, chunk_size):
    """Read a specific chunk from local file."""
    try:
        df = pd.read_csv(
            path,
            skiprows=range(1, skip_rows + 1),  # skip rows after header
            nrows=chunk_size
        )
        return df if len(df) > 0 else None
    except Exception:
        return None

def get_chunk(block_num):
    skip = block_num * CHUNK_SIZE
    if hdfs_available:
        return read_chunk_hdfs(hdfs_client, HDFS_FILE, skip, CHUNK_SIZE)
    else:
        return read_chunk_local(DATASET_PATH, skip, CHUNK_SIZE)

# Read first chunk to get classes
first_chunk = get_chunk(0)
if first_chunk is None:
    print("ERROR: Cannot read dataset!")
    sys.exit(1)

target_col = first_chunk.columns[-1]
y_sample   = first_chunk[target_col].values

# Fit label encoder on sample classes
le.fit(y_sample.astype(str))
classes = np.unique(y_sample)
print(f"      Target column : {target_col}")
print(f"      Classes found : {list(classes)}")

# Free first chunk
del first_chunk
gc.collect()

# ── Block-by-Block Training ────────────────────────────────
print(f"\n[4/5] Training block by block ({total_blocks} blocks, {BLOCK_PAUSE}s pause between each)...")
print("      After each block: RAM freed → {BLOCK_PAUSE}s full stop → next block")
print("-" * 60)

from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
model  = SGDClassifier(
    loss="modified_huber",
    max_iter=1,
    tol=None,
    warm_start=True,
    random_state=42,
    n_jobs=-1,
)

block_accuracies = []
scaler_fitted    = False

for block_num in range(total_blocks):
    block_start = time.time()
    print(f"\n  ┌─ BLOCK {block_num + 1}/{total_blocks} ─────────────────────────")

    # ── Load chunk
    print(f"  │  📥 Loading rows {block_num*CHUNK_SIZE:,} → {(block_num+1)*CHUNK_SIZE:,} from {'HDFS' if hdfs_available else 'local'}...")
    chunk = get_chunk(block_num)

    if chunk is None or len(chunk) == 0:
        print(f"  │  ⚠️  Empty block — skipping")
        continue

    print(f"  │  Rows loaded: {len(chunk):,}")

    # ── Preprocess
    target_col = chunk.columns[-1]
    X = chunk.drop(columns=[target_col]).copy()
    y = chunk[target_col].copy()

    # Encode object columns
    for col in X.select_dtypes(include="object").columns:
        X[col] = LabelEncoder().fit_transform(X[col].astype(str))
    X = X.fillna(0).values.astype(np.float32)

    # Encode target
    y_encoded = le.transform(y.astype(str)) if y.dtype == object else y.values

    # Scale
    if not scaler_fitted:
        X = scaler.fit_transform(X)
        scaler_fitted = True
    else:
        X = scaler.transform(X)

    # ── Train on this block
    print(f"  │  🤖 Training on block {block_num + 1}...")
    X_train = X[:int(len(X)*0.8)]
    y_train = y_encoded[:int(len(y_encoded)*0.8)]
    X_test  = X[int(len(X)*0.8):]
    y_test  = y_encoded[int(len(y_encoded)*0.8):]

    model.partial_fit(X_train, y_train, classes=classes)

    # Evaluate this block
    if len(X_test) > 0:
        y_pred = model.predict(X_test)
        acc    = accuracy_score(y_test, y_pred)
        block_accuracies.append(acc)
        print(f"  │  📊 Block accuracy : {acc*100:.2f}%")

    block_time = time.time() - block_start
    print(f"  │  ⏱️  Block trained in : {block_time:.1f}s")

    # ── FREE ALL MEMORY ──────────────────────────────────
    print(f"  │  🧹 Freeing RAM — deleting chunk from memory...")
    del chunk, X, y, X_train, y_train, X_test, y_test, y_encoded
    gc.collect()          # Force Python garbage collector
    gc.collect()          # Run twice to be sure
    time.sleep(0.5)       # Small wait for OS to reclaim

    # ── 5 SECOND FULL STOP ───────────────────────────────
    if block_num < total_blocks - 1:  # No pause after last block
        print(f"  │  ⏸️  5 second cooldown pause — nothing running...")
        print(f"  │  {'█' * 5}", end="", flush=True)
        for i in range(BLOCK_PAUSE):
            time.sleep(1)
            print(f"{'█'}", end="", flush=True)
        print(f" ✅ RAM cooled")
        print(f"  └─────────────────────────────────────────────")
    else:
        print(f"  └─ Final block complete ──────────────────────")

# ── Final accuracy ─────────────────────────────────────────
print(f"\n[5/5] Training Summary")
print("-" * 60)
if block_accuracies:
    avg_acc = sum(block_accuracies) / len(block_accuracies)
    print(f"  Blocks trained     : {len(block_accuracies)}")
    print(f"  Average accuracy   : {avg_acc*100:.2f}%")
    print(f"  Best block acc     : {max(block_accuracies)*100:.2f}%")
    print(f"  Source             : {'HDFS' if hdfs_available else 'Local file'}")

# ── Save model ─────────────────────────────────────────────
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
joblib.dump({
    "model":   model,
    "scaler":  scaler,
    "encoder": le,
    "classes": classes,
    "accuracies": block_accuracies,
    "hdfs_source": hdfs_available,
}, OUTPUT_PATH)

print(f"\n✅ Model saved to: {OUTPUT_PATH}")
print("=" * 60)
