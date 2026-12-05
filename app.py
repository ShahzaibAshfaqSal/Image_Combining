"""Photo Fusion: single-worker CPU-friendly API."""
import logging
import os
import threading
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request, send_file
from PIL import Image, ImageOps, UnidentifiedImageError
from rembg import new_session, remove
from werkzeug.exceptions import HTTPException

from storage import Storage

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 48 * 1024**2
logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)
MAX_SIDE = 2048
MAX_PIXELS = 24_000_000
Image.MAX_IMAGE_PIXELS = MAX_PIXELS
store = Storage(
    os.getenv("SESSION_DIR", "/tmp/photo-fusion/sessions"),
    os.getenv("FINAL_IMAGE_DIR", "/tmp/photo-fusion/final"),
    ttl=int(os.getenv("SESSION_TTL_SECONDS", "3600")),
    archive_limit=int(os.getenv("FINAL_IMAGE_LIMIT_MB", "500")) * 1024**2,
    session_limit=int(os.getenv("MAX_SESSIONS", "32")),
    temp_limit=int(os.getenv("TEMP_IMAGE_LIMIT_MB", "512")) * 1024**2,
)
# Serialize model use, session mutation and cleanup on the small CPU instance.
processing = threading.RLock()


@lru_cache(maxsize=1)
def segmentation_session():
    return new_session(model_name=os.getenv("SEGMENTATION_MODEL", "u2net_human_seg"))


def read_upload(key):
    upload = request.files.get(key)
    if upload is None or not upload.filename:
        raise ValueError(f"Missing {key} image")
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        try:
            with Image.open(upload.stream) as image:
                if image.format not in ("JPEG", "PNG", "WEBP"):
                    raise ValueError(f"{key}: use JPEG, PNG or WebP")
                if image.width * image.height > MAX_PIXELS:
                    raise ValueError(f"{key}: image exceeds pixel limit")
                image.verify()
            upload.stream.seek(0)
            with Image.open(upload.stream) as image:
                image = ImageOps.exif_transpose(image).convert("RGBA")
                image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
                return image
        except (OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
            raise ValueError(f"{key}: invalid or oversized image") from exc


def extract(image):
    result = remove(image, session=segmentation_session()).convert("RGBA")
    bounds = result.getchannel("A").point(lambda x: 255 if x >= 32 else 0).getbbox()
    if not bounds:
        raise ValueError("No foreground detected. Try another photo.")
    # Keep soft alpha boundaries around the detected subject.
    alpha_bounds = result.getchannel("A").getbbox()
    return result.crop(alpha_bounds or bounds)


def load(sid, name):
    with Image.open(store.path(sid, name)) as image:
        return image.convert("RGBA")


def geometry(data, bg):
    values = []
    for i in (1, 2):
        for field in ("x", "y", "w", "h"):
            value = data.get(f"{field}{i}")
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
                raise ValueError("Invalid placement coordinates")
            value = round(value)
            if field in ("w", "h") and not 1 <= value <= MAX_SIDE * 2:
                raise ValueError("Invalid subject dimensions")
            if field in ("x", "y") and abs(value) > MAX_SIDE * 4:
                raise ValueError("Placement out of bounds")
            values.append(value)
    return values


def compose(p1, p2, bg, coords, harmonize=False):
    result = bg.copy()
    reference = np.asarray(bg.convert("RGB"), dtype=np.float32)
    for person, (x, y, w, h) in zip((p1, p2), (coords[:4], coords[4:])):
        person = person.resize((w, h), Image.Resampling.LANCZOS)
        if harmonize:
            # Conservative non-generative color matching, only on foreground.
            # Use the local background, falling back to the full scene if off-canvas.
            region = reference[max(0,y):min(bg.height,y+h), max(0,x):min(bg.width,x+w)] if x+w>0 and y+h>0 and x<bg.width and y<bg.height else reference
            if not region.size:
                region = reference
            rgba = np.asarray(person, dtype=np.float32).copy()
            valid = rgba[:,:,3] >= 192
            if valid.any():
                src = rgba[:,:,:3][valid].mean(axis=0)
                dst = region.reshape(-1,3).mean(axis=0)
                shift = np.clip((dst-src)*0.15, -18, 18)
                rgba[:,:,:3] = np.clip(rgba[:,:,:3]+shift, 0, 255)
                person = Image.fromarray(rgba.astype(np.uint8), "RGBA")
        result.alpha_composite(person, dest=(x,y))
    return result


def initial(person, bg, side):
    factor = min(bg.width*.4/person.width, bg.height*.6/person.height, 1)
    w, h = max(1,round(person.width*factor)), max(1,round(person.height*factor))
    return (round(bg.width*(.35 if side==1 else .65)-w/2), max(0,bg.height-h-20), w,h)


def url(sid, name):
    return f"/images/{sid}/{name}"


def payload():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    sid = data.get("session_id")
    store.directory(sid)
    return sid, data


@app.before_request
def sweep():
    # Nonblocking admission: do not start cleanup while a job is active.
    if processing.acquire(blocking=False):
        try:
            store.sweep()
        finally:
            processing.release()


def janitor():
    while True:
        threading.Event().wait(60)
        try:
            with processing:
                store.sweep()
        except Exception:
            log.exception("Session cleanup failed")


@app.errorhandler(ValueError)
def invalid(exc):
    return jsonify(error=str(exc)), 400


@app.errorhandler(FileNotFoundError)
def missing(exc):
    return jsonify(error="Session or image not found"), 404


@app.errorhandler(OverflowError)
def full(exc):
    return jsonify(error=str(exc)), 503


@app.errorhandler(Exception)
def failed(exc):
    if isinstance(exc, HTTPException):
        return jsonify(error=exc.description), exc.code
    log.exception("Processing failed")
    return jsonify(error="Image processing failed. Please try again."), 500


@app.after_request
def privacy(response):
    if request.path.startswith("/images/") or request.method != "GET":
        response.headers["Cache-Control"] = "no-store"
        response.headers["Referrer-Policy"] = "no-referrer"
    return response


@app.get("/")
def index():
    return send_file("templates/index.html")


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.get("/images/<sid>/<name>")
def image_file(sid, name):
    # High-entropy session ID is a bearer capability; no public archive route.
    with processing:
        return send_file(store.path(sid, name), mimetype="image/png", conditional=False)


@app.post("/upload")
def upload_images():
    if not processing.acquire(blocking=False):
        return jsonify(error="Server busy. Please retry shortly."), 503
    sid = None
    try:
        store.sweep()
        p1, p2, bg = (read_upload(key) for key in ("person1","person2","background"))
        sid = store.create()
        p1, p2 = extract(p1), extract(p2)
        for name, image in (("person1.png",p1),("person2.png",p2),("background.png",bg)):
            store.save(sid,name,image)
        coords = initial(p1,bg,1)+initial(p2,bg,2)
        store.save(sid,"composite.png",compose(p1,p2,bg,coords))
        result = dict(session_id=sid, person1_url=url(sid,"person1.png"),
                      person2_url=url(sid,"person2.png"), background_url=url(sid,"background.png"),
                      composite_url=url(sid,"composite.png"), bg_width=bg.width,bg_height=bg.height)
        result.update({f"initial_{key}{i}":v for i, values in ((1,coords[:4]),(2,coords[4:])) for key,v in zip(("x","y","w","h"),values)})
        return jsonify(result)
    except Exception:
        if sid:
            store.delete(sid)
        raise
    finally:
        processing.release()


@app.post("/adjust")
def adjust():
    with processing:
        sid,data = payload()
        p1,p2,bg = (load(sid,name) for name in ("person1.png","person2.png","background.png"))
        coords = geometry(data,bg)
        store.save(sid,"composite.png",compose(p1,p2,bg,coords))
        return jsonify(session_id=sid,composite_url=url(sid,"composite.png"))


@app.post("/enhance")
@app.post("/apply_harmonizer")
def enhance():
    if not processing.acquire(blocking=False):
        return jsonify(error="Server busy. Please retry shortly."), 503
    try:
        sid,data = payload()
        p1,p2,bg = (load(sid,name) for name in ("person1.png","person2.png","background.png"))
        coords = geometry(data,bg)
        store.save(sid,"composite.png",compose(p1,p2,bg,coords))
        store.save(sid,"harmonized.png",compose(p1,p2,bg,coords,harmonize=True))
        retained = False
        if data.get("retain_final") is True:
            try:
                retained = store.retain(sid)
            except OSError:
                log.exception("Final archive unavailable")
        return jsonify(session_id=sid, enhanced_url=url(sid,"composite.png"),
                       harmonized_url=url(sid,"harmonized.png"), retained=retained,
                       message="Composition and foreground color matching complete." +
                       (" Final image retained." if retained else ""))
    finally:
        processing.release()


@app.delete("/cleanup")
def cleanup():
    with processing:
        store.delete(request.args.get("session_id"))
    return jsonify(message="Temporary session removed")


# One worker only: shared storage and model lifecycle are process-local.
threading.Thread(target=janitor, daemon=True, name="session-janitor").start()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860)
