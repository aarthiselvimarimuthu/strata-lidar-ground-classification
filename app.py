"""
STRATA - LiDAR Ground Classification Workstation (Flask)

Run:
    python app.py            -> http://127.0.0.1:5000

Environment variables (optional):
    STRATA_HOST / STRATA_PORT     bind address (default 127.0.0.1:5000)
    STRATA_DATA_DIR               where uploads go (default ./data/uploads)
    STRATA_OUTPUT_DIR             classification outputs (default ./output)
    STRATA_MAX_VIEW_POINTS        default viewer point budget (default 2,000,000)
    STRATA_ALLOW_LOCAL_PATHS      1/0 - allow opening files by server path (default 1)
    STRATA_SCAN_DIRS              extra folders (os.pathsep separated) to list in "Browse"
"""
import os
import glob
import time

from flask import Flask, jsonify, request, render_template, send_file, Response, abort
from werkzeug.utils import secure_filename

from lidar import lasio
from lidar.store import Store
import sys
import shutil
from lidar.processing import JobManager, PRESETS, available_engines

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("STRATA_DATA_DIR", os.path.join(BASE, "data", "uploads"))
OUTPUT_DIR = os.environ.get("STRATA_OUTPUT_DIR", os.path.join(BASE, "output"))
MAX_VIEW_POINTS = int(os.environ.get("STRATA_MAX_VIEW_POINTS", 2_000_000))
ALLOW_LOCAL_PATHS = os.environ.get("STRATA_ALLOW_LOCAL_PATHS", "1") == "1"
SCAN_DIRS = [d for d in os.environ.get("STRATA_SCAN_DIRS", "").split(os.pathsep) if d]

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = None  # local tool: allow large LAS uploads
store = Store()
jobs = JobManager(store, OUTPUT_DIR)


def err(msg, code=400):
    return jsonify({"error": msg}), code


@app.errorhandler(KeyError)
def _keyerror(e):
    return err(str(e).strip("'\""), 404)


# --------------------------------------------------------------------------- #
@app.route("/")
def index():
    return render_template("index.html", max_view_points=MAX_VIEW_POINTS)


@app.get("/api/status")
def status():
    return jsonify({
        "backends": {
            "laspy": lasio.HAS_LASPY,
            "laz": lasio.laz_backend_available() or lasio.HAS_PDAL,
            "pdal": lasio.HAS_PDAL,
        },
        "engines": available_engines(),
        "pdal_error": lasio.PDAL_IMPORT_ERROR,
        "pdal_cli": shutil.which("pdal"),
        "python": sys.executable,
        "allow_local_paths": ALLOW_LOCAL_PATHS,
        "max_view_points": MAX_VIEW_POINTS,
        "presets": PRESETS,
        "output_dir": OUTPUT_DIR,
        "datasets": store.list(),
        "class_names": {str(k): v for k, v in lasio.ASPRS_CLASSES.items()},
    })


@app.get("/api/datasets")
def datasets():
    return jsonify(store.list())


@app.post("/api/upload")
def upload():
    f = request.files.get("file")
    if not f or not f.filename:
        return err("No file uploaded")
    name = secure_filename(f.filename) or "upload.las"
    if not name.lower().endswith((".las", ".laz")):
        return err("Only .las and .laz files are supported")
    dest = os.path.join(DATA_DIR, name)
    f.save(dest)
    try:
        ds = store.register(dest, name=f.filename)
    except Exception as e:
        return err(f"Could not read file: {e}")
    return jsonify(ds.summary())


@app.post("/api/open")
def open_path():
    if not ALLOW_LOCAL_PATHS:
        return err("Opening server paths is disabled", 403)
    path = (request.get_json(silent=True) or {}).get("path", "").strip().strip('"')
    if not path:
        return err("No path given")
    path = os.path.expanduser(path)
    if not os.path.isabs(path):
        path = os.path.join(BASE, path)
    if not os.path.isfile(path):
        return err(f"File not found: {path}", 404)
    if not path.lower().endswith((".las", ".laz")):
        return err("Only .las and .laz files are supported")
    try:
        ds = store.register(path)
    except Exception as e:
        return err(f"Could not read file: {e}")
    return jsonify(ds.summary())


@app.get("/api/files")
def browse_files():
    if not ALLOW_LOCAL_PATHS:
        return jsonify([])
    roots = [BASE, DATA_DIR, OUTPUT_DIR] + SCAN_DIRS
    seen, out = set(), []
    for r in roots:
        for pat in ("*.las", "*.laz", "*.LAS", "*.LAZ"):
            for p in glob.glob(os.path.join(r, pat)):
                p = os.path.abspath(p)
                if p in seen:
                    continue
                seen.add(p)
                st = os.stat(p)
                out.append({"path": p, "name": os.path.basename(p), "size": st.st_size,
                            "modified": st.st_mtime, "folder": os.path.dirname(p)})
    out.sort(key=lambda d: -d["modified"])
    return jsonify(out)


@app.get("/api/datasets/<did>/info")
def dataset_info(did):
    try:
        return jsonify(store.info(did))
    except KeyError:
        raise
    except Exception as e:
        return err(str(e), 500)


@app.get("/api/datasets/<did>/points")
def dataset_points(did):
    mx = request.args.get("max", type=int)
    if mx is None:
        mx = MAX_VIEW_POINTS
    try:
        payload = store.view_payload(did, mx)
    except KeyError:
        raise
    except Exception as e:
        return err(str(e), 500)
    return Response(payload, mimetype="application/octet-stream",
                    headers={"Content-Length": str(len(payload)), "Cache-Control": "no-store"})


def _section_args(src):
    a = [float(v) for v in src["a"]]
    b = [float(v) for v in src["b"]]
    width = float(src.get("width", 2.0))
    if width <= 0:
        raise ValueError("Section width must be > 0")
    return a, b, width


@app.post("/api/datasets/<did>/section")
def dataset_section(did):
    body = request.get_json(silent=True) or {}
    try:
        a, b, width = _section_args(body)
        payload = store.section_payload(did, a, b, width, int(body.get("max", 600_000)))
    except KeyError:
        raise
    except Exception as e:
        return err(str(e))
    return Response(payload, mimetype="application/octet-stream")


@app.get("/api/datasets/<did>/section.csv")
def dataset_section_csv(did):
    try:
        args = {"a": request.args["a"].split(","), "b": request.args["b"].split(","),
                "width": request.args.get("width", 2.0)}
        a, b, width = _section_args(args)
        text, meta = store.section_csv(did, a, b, width)
    except KeyError:
        raise
    except Exception as e:
        return err(str(e))
    name = f"{os.path.splitext(store.get(did).name)[0]}_section_{int(time.time())}.csv"
    return Response(text, mimetype="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


@app.get("/api/datasets/<did>/download")
def dataset_download(did):
    ds = store.get(did)
    if not os.path.isfile(ds.path):
        abort(404)
    return send_file(ds.path, as_attachment=True, download_name=os.path.basename(ds.path))


@app.post("/api/datasets/<did>/classify")
def classify(did):
    store.get(did)
    params = request.get_json(silent=True) or {}
    job = jobs.start_classification(did, params)
    return jsonify(job.to_dict())


@app.get("/api/jobs/<jid>")
def job_status(jid):
    return jsonify(jobs.get(jid).to_dict())


@app.delete("/api/datasets/<did>")
def dataset_close(did):
    store.remove(did)
    return jsonify({"ok": True})


if __name__ == "__main__":
    host = os.environ.get("STRATA_HOST", "127.0.0.1")
    port = int(os.environ.get("STRATA_PORT", 5000))
    print(f"STRATA LiDAR workstation -> http://{host}:{port}")
    print(f"  python: {sys.executable}")
    print(f"  laspy: {lasio.HAS_LASPY}   LAZ: {lasio.laz_backend_available()}   PDAL python: {lasio.HAS_PDAL}   pdal CLI: {shutil.which('pdal')}")
    if lasio.PDAL_IMPORT_ERROR:
        print(f"  PDAL import error: {lasio.PDAL_IMPORT_ERROR}  -> classification uses the built-in SMRF engine")
    app.run(host=host, port=port, threaded=True, debug=False)
