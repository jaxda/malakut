from flask import Flask, request, jsonify
from flask_cors import CORS
import clip_encoder
import db

app = Flask(__name__)
CORS(app)

@app.route("/search", methods=["POST"])
def search():
    filters = {
        "period":      request.form.get("period"),
        "medium":      request.form.get("medium"),
        "atmosphere":  request.form.get("atmosphere"),
    }
    filters = {k: v for k, v in filters.items() if v}  # boşları temizle

    file = request.files.get("image")
    if not file:
        return jsonify({"error": "image required"}), 400

    embedding = clip_encoder.encode_image(file)
    results   = db.search(embedding, filters, limit=24)
    return jsonify(results)


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
