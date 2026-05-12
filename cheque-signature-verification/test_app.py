"""
Minimal Flask test - without any inference imports
"""
from flask import Flask, jsonify

app = Flask(__name__)

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

if __name__ == "__main__":
    print("Starting test Flask server...")
    app.run(host="0.0.0.0", port=5000, debug=False)
