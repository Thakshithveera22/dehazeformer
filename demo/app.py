"""Simple dehazing demo.  Run:  python app.py   then open http://127.0.0.1:5000"""
import base64, json, traceback

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request

import pipeline

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 60 * 1024 * 1024
SAMPLES = {s["id"]: s for s in pipeline.list_samples()}


def to_data_url(rgb):
    a = np.round(np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", a[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/samples")
def samples():
    return jsonify([dict(id=s["id"], label=s["label"]) for s in SAMPLES.values()])


@app.get("/sample_image/<path:sid>/<which>")
def sample_image(sid, which):
    s = SAMPLES.get(sid)
    if not s or which not in ("hazy", "gt"):
        return "not found", 404
    rgb = pipeline.resize_long(pipeline.read_rgb(s[which]))
    ok, buf = cv2.imencode(".jpg", (rgb[..., ::-1] * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return Response(buf.tobytes(), mimetype="image/jpeg")


@app.post("/run")
def run():
    try:
        sid = request.form.get("sample", "")
        if sid:
            s = SAMPLES[sid]
            hazy, gt = pipeline.read_rgb(s["hazy"]), pipeline.read_rgb(s["gt"])
        else:
            f = request.files.get("hazy")
            if not f:
                return jsonify(error="Please choose a hazy image or a sample."), 400
            hazy = pipeline.read_rgb(f.read())
            g = request.files.get("gt")
            gt = pipeline.read_rgb(g.read()) if g and g.filename else None
    except Exception as e:
        return jsonify(error=str(e)), 400

    def stream():
        try:
            for item in pipeline.process(hazy, gt):
                if item["kind"] == "image":
                    item = dict(item, img=to_data_url(item["img"]))
                yield json.dumps(item) + "\n"
        except Exception as e:
            traceback.print_exc()
            yield json.dumps(dict(kind="error", message=str(e))) + "\n"

    return Response(stream(), mimetype="application/x-ndjson")


if __name__ == "__main__":
    print(f"Device: {pipeline.DEVICE}   checkpoint: {pipeline.CKPT}")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
