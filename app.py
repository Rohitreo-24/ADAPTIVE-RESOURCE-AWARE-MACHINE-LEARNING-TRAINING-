from flask import Flask, render_template, request, jsonify, Response, send_file
import psutil
import subprocess
import signal
import os
import threading
import time
import json
from pathlib import Path

app = Flask(__name__)

UPLOAD_DIR = Path("uploads")
OUTPUT_DIR = Path("outputs")
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# ── Thresholds ─────────────────────────────────────────────
CPU_PAUSE_THRESHOLD = 90   # Pause if CPU  > 90%
RAM_PAUSE_THRESHOLD = 95   # Pause if RAM  > 95%
RESUME_THRESHOLD    = 70   # Resume when CPU drops below 70%

# ── HDFS Config ────────────────────────────────────────────
HDFS_URL      = os.environ.get("HDFS_URL", "http://namenode:9870")
HDFS_DATA_DIR = "/adaptiveml/data"

# Global training state
training_state = {
    "running": False,
    "paused": False,
    "done": False,
    "pid": None,
    "logs": [],
    "start_time": None,
    "pause_count": 0,
    "total_pause_time": 0,
    "last_pause_start": None,
}

training_process = None
state_lock = threading.Lock()


# ── HDFS Helper ────────────────────────────────────────────
def get_hdfs_client():
    try:
        from hdfs import InsecureClient
        client = InsecureClient(HDFS_URL, user="root")
        return client
    except Exception:
        return None


def push_to_hdfs(local_path, filename):
    """Push file to HDFS. Returns True if success."""
    try:
        client = get_hdfs_client()
        if client is None:
            return False, "HDFS client not available"
        # Create directory if not exists
        try:
            client.makedirs(HDFS_DATA_DIR)
        except Exception:
            pass
        hdfs_path = f"{HDFS_DATA_DIR}/{filename}"
        client.upload(hdfs_path, str(local_path), overwrite=True)
        return True, hdfs_path
    except Exception as e:
        return False, str(e)


# ── Metrics ────────────────────────────────────────────────
def get_metrics():
    cpu = psutil.cpu_percent(interval=0.3)
    ram = psutil.virtual_memory().percent

    temp = None
    try:
        temps = psutil.sensors_temperatures()
        if temps:
            for name, entries in temps.items():
                if entries:
                    temp = round(entries[0].current, 1)
                    break
    except Exception:
        pass

    fan = None
    try:
        fans = psutil.sensors_fans()
        if fans:
            for name, entries in fans.items():
                if entries:
                    fan = entries[0].current
                    break
    except Exception:
        pass

    return {"cpu": round(cpu, 1), "ram": round(ram, 1), "temperature": temp, "fan": fan}


def add_log(msg):
    with state_lock:
        training_state["logs"].append({"time": time.strftime("%H:%M:%S"), "msg": msg})


# ── Adaptive Monitor ───────────────────────────────────────
def monitor_and_control():
    global training_process

    add_log(f"🔍 Monitor active — CPU pause:>{CPU_PAUSE_THRESHOLD}%  RAM pause:>{RAM_PAUSE_THRESHOLD}%  Resume: CPU<{RESUME_THRESHOLD}%")

    while True:
        with state_lock:
            if not training_state["running"]:
                break
            proc = training_process

        if proc is None:
            time.sleep(1)
            continue

        ret = proc.poll()
        if ret is not None:
            with state_lock:
                training_state["running"] = False
                training_state["paused"] = False
                training_state["done"] = True
                pauses = training_state["pause_count"]
                pause_time = round(training_state["total_pause_time"], 1)
            add_log(f"🎉 Training COMPLETE! Exit code: {ret}")
            add_log(f"📊 Stats: {pauses} pause(s), {pause_time}s total pause time")
            break

        metrics = get_metrics()
        cpu = metrics["cpu"]
        ram = metrics["ram"]

        with state_lock:
            is_paused = training_state["paused"]

        if not is_paused:
            if cpu > CPU_PAUSE_THRESHOLD:
                try:
                    os.kill(proc.pid, signal.SIGSTOP)
                    with state_lock:
                        training_state["paused"] = True
                        training_state["pause_count"] += 1
                        training_state["last_pause_start"] = time.time()
                    add_log(f"⛔ PAUSED — CPU {cpu}% exceeded {CPU_PAUSE_THRESHOLD}%")
                except ProcessLookupError:
                    pass
            elif ram > RAM_PAUSE_THRESHOLD:
                try:
                    os.kill(proc.pid, signal.SIGSTOP)
                    with state_lock:
                        training_state["paused"] = True
                        training_state["pause_count"] += 1
                        training_state["last_pause_start"] = time.time()
                    add_log(f"⛔ PAUSED — RAM {ram}% exceeded {RAM_PAUSE_THRESHOLD}%")
                except ProcessLookupError:
                    pass
        else:
            # Resume on CPU only — RAM high is normal (data in memory)
            if cpu < RESUME_THRESHOLD:
                try:
                    os.kill(proc.pid, signal.SIGCONT)
                    with state_lock:
                        training_state["paused"] = False
                        if training_state["last_pause_start"]:
                            elapsed = time.time() - training_state["last_pause_start"]
                            training_state["total_pause_time"] += elapsed
                            training_state["last_pause_start"] = None
                    add_log(f"▶️  RESUMED — CPU cooled to {cpu}%  RAM {ram}%")
                except ProcessLookupError:
                    pass

        time.sleep(2)


# ── Routes ─────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload/dataset", methods=["POST"])
def upload_dataset():
    f = request.files.get("file")
    if not f:
        return jsonify({"error": "No file provided"}), 400

    # Save locally
    local_path = UPLOAD_DIR / "dataset.csv"
    f.save(local_path)
    size = os.path.getsize(local_path)

    # Push to HDFS in background
    def hdfs_push():
        add_log("📤 Pushing dataset to HDFS...")
        ok, result = push_to_hdfs(local_path, "dataset.csv")
        if ok:
            add_log(f"✅ Dataset stored in HDFS: {result}")
        else:
            add_log(f"⚠️  HDFS push failed (using local): {result}")

    threading.Thread(target=hdfs_push, daemon=True).start()

    return jsonify({"ok": True, "name": f.filename, "size": size})


@app.route("/upload/script", methods=["POST"])
def upload_script():
    f = request.files.get("file")
    if not f:
        return jsonify({"error": "No file provided"}), 400
    f.save(UPLOAD_DIR / "train.py")
    return jsonify({"ok": True, "name": f.filename})


@app.route("/start-training", methods=["POST"])
def start_training():
    global training_process

    with state_lock:
        if training_state["running"]:
            return jsonify({"error": "Training already running"}), 400

    dataset_path = UPLOAD_DIR / "dataset.csv"
    script_path  = UPLOAD_DIR / "train.py"

    if not dataset_path.exists():
        return jsonify({"error": "Please upload a dataset first"}), 400
    if not script_path.exists():
        return jsonify({"error": "Please upload a training script first"}), 400

    with state_lock:
        training_state.update({
            "running": True, "paused": False, "done": False,
            "pid": None, "logs": [], "start_time": time.time(),
            "pause_count": 0, "total_pause_time": 0, "last_pause_start": None,
        })

    env = os.environ.copy()
    env["DATASET_PATH"] = str(dataset_path.absolute())
    env["OUTPUT_PATH"]  = str((OUTPUT_DIR / "model.pkl").absolute())
    env["HDFS_URL"]     = HDFS_URL
    env["HDFS_DATA_DIR"]= HDFS_DATA_DIR

    training_process = subprocess.Popen(
        ["python3", str(script_path.absolute())],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    with state_lock:
        training_state["pid"] = training_process.pid

    add_log(f"🚀 Training started — PID {training_process.pid}")

    def capture():
        for line in training_process.stdout:
            line = line.strip()
            if line:
                add_log(f"  {line}")

    threading.Thread(target=capture, daemon=True).start()
    threading.Thread(target=monitor_and_control, daemon=True).start()

    return jsonify({"ok": True, "pid": training_process.pid})


@app.route("/stop-training", methods=["POST"])
def stop_training():
    global training_process
    if training_process and training_process.poll() is None:
        try:
            os.kill(training_process.pid, signal.SIGCONT)
            training_process.terminate()
        except Exception:
            pass
    with state_lock:
        training_state["running"] = False
        training_state["paused"] = False
    add_log("🛑 Training stopped by user")
    return jsonify({"ok": True})


@app.route("/stream")
def stream():
    def generate():
        while True:
            metrics = get_metrics()
            with state_lock:
                state_copy = {
                    "running":     training_state["running"],
                    "paused":      training_state["paused"],
                    "done":        training_state["done"],
                    "pause_count": training_state["pause_count"],
                    "logs":        training_state["logs"][-30:],
                    "elapsed":     round(time.time() - training_state["start_time"], 0)
                                   if training_state["start_time"] else 0,
                }
            payload = json.dumps({"metrics": metrics, "state": state_copy})
            yield f"data: {payload}\n\n"
            time.sleep(2)

    return Response(generate(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.route("/download")
def download():
    model_path = OUTPUT_DIR / "model.pkl"
    if not model_path.exists():
        return jsonify({"error": "No trained model found"}), 404
    return send_file(str(model_path.absolute()), as_attachment=True,
                     download_name="trained_model.pkl")


@app.route("/metrics")
def metrics_now():
    return jsonify(get_metrics())


@app.route("/hdfs-status")
def hdfs_status():
    try:
        client = get_hdfs_client()
        if client is None:
            return jsonify({"ok": False, "error": "hdfs package not installed"})
        files = client.list(HDFS_DATA_DIR, status=True)
        return jsonify({"ok": True, "files": [
            {"name": f, "size": s["length"]} for f, s in files
        ]})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)})


if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=5000, threaded=True)
