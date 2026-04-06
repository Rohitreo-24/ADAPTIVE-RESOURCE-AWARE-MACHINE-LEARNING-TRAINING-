# AdaptiveML — Hadoop + AI + Docker Adaptive Training System
> Team 16 – Team D | College Project MVP

---

## 🏗️ Full Architecture

```
AdaptiveML System
├── hadoop-namenode (Apache Hadoop 3)   ← HDFS NameNode  → :9870
├── hadoop-datanode (Apache Hadoop 3)   ← HDFS DataNode
└── adaptiveml-monitor (Flask + Python) ← Web Dashboard  → :5000
      ├── System Monitor (psutil)        ← CPU, RAM, Temp, Fan
      ├── Adaptive Controller            ← Auto-pause @90%CPU / @95%RAM
      ├── Training Subprocess            ← Runs your ML script
      └── Live Dashboard (SSE)           ← Real-time metrics
```

---

## 📋 Project Requirements Coverage

| Requirement | Status |
|---|---|
| Design unified architecture | ✅ Flask + Hadoop + Docker |
| Deploy Hadoop | ✅ NameNode + DataNode in Docker |
| Monitor CPU/RAM usage | ✅ Live gauges on dashboard |
| Implement adaptive controller | ✅ Auto pause/resume logic |
| Run ML training workload | ✅ Random Forest on CSV dataset |
| Live dashboard visualization | ✅ http://localhost:5000 |
| Compare static vs adaptive | ✅ Pause count + elapsed time shown |
| Checkpoint recovery | ✅ SIGSTOP/SIGCONT (process preserved) |
| Performance benchmarking | ✅ Elapsed time + pause stats |
| Resource utilization graph | ✅ Live CPU/RAM bars |
| Reliability improvement proof | ✅ Pause log with timestamps |

---

## 🚀 Quick Start

### Step 1 — Start all services (Hadoop + AdaptiveML)
```bash
cd adaptiveml
docker compose up -d
```

### Step 2 — Check all 3 containers are running
```bash
docker ps
```
You should see:
- `hadoop-namenode`   ✅
- `hadoop-datanode`   ✅
- `adaptiveml-monitor` ✅

### Step 3 — Open dashboards
| Service | URL |
|---|---|
| AdaptiveML Dashboard | http://localhost:5000 |
| Hadoop Web UI (HDFS) | http://localhost:9870 |

---

## 🐘 Hadoop HDFS — Upload Dataset

```bash
# 1. Copy dataset into namenode container
docker cp uploads/dataset.csv hadoop-namenode:/tmp/dataset.csv

# 2. Create HDFS directory
docker exec hadoop-namenode hdfs dfs -mkdir -p /adaptiveml/data

# 3. Upload to HDFS
docker exec hadoop-namenode hdfs dfs -put /tmp/dataset.csv /adaptiveml/data/

# 4. Verify it's in HDFS
docker exec hadoop-namenode hdfs dfs -ls /adaptiveml/data/
```

---

## 🧪 Demo Steps for Faculty

### 1. Generate heavy dataset
```bash
python3 -c "
from sklearn.datasets import make_classification
import pandas as pd
X, y = make_classification(n_samples=500000, n_features=100, n_informative=50, n_redundant=25, n_classes=5, random_state=42)
df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(100)])
df['target'] = y
df.to_csv('heavy_dataset.csv', index=False)
print('Done!')
"
```

### 2. Upload to HDFS (show faculty)
```bash
docker cp heavy_dataset.csv hadoop-namenode:/tmp/dataset.csv
docker exec hadoop-namenode hdfs dfs -mkdir -p /adaptiveml/data
docker exec hadoop-namenode hdfs dfs -put /tmp/dataset.csv /adaptiveml/data/
```

### 3. Open http://localhost:9870 → show HDFS file browser to faculty

### 4. Open http://localhost:5000 → upload dataset + script → Start Training

### 5. Watch auto-pause trigger when CPU > 90% or RAM > 95%

---

## 🐳 Push to Docker Hub

```bash
# Login
docker login

# Tag (replace YOUR_USERNAME)
docker tag adaptiveml-adaptiveml:latest YOUR_USERNAME/adaptiveml:latest

# Push
docker push YOUR_USERNAME/adaptiveml:latest
```

---

## 📁 Project Structure

```
adaptiveml/
├── app.py                 ← Flask backend + adaptive controller
├── templates/
│   └── index.html         ← Live dashboard UI
├── requirements.txt       ← Python dependencies
├── Dockerfile             ← Ubuntu 22.04 container
├── docker-compose.yml     ← Hadoop + AdaptiveML together
├── hadoop.env             ← Hadoop configuration
├── example_train.py       ← Sample training script
├── uploads/               ← Uploaded dataset + script
└── outputs/               ← Trained model saved here
```

---

## ⚙️ Adaptive Controller Thresholds

| Metric | Pause At | Resume At |
|---|---|---|
| CPU | > 90% | < 70% |
| RAM | > 95% | CPU < 70% (RAM ignored on resume) |
