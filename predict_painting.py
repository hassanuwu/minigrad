"""Identify a painting photo using CLIP + your trained my-micrograd network.

Run with Python 3.14:
    py -3.14 predict_painting.py path/to/photo.jpg
    py -3.14 predict_painting.py https://example.com/some-painting.jpg

Saves prediction.png showing the photo alongside the confidence bar chart.
"""

import io
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from extract_features import get_image_embedding, load_clip
from nn import MLP
from train_paintings import softmax

MODEL_FILE = Path("painting_model.json")
OUTPUT_PLOT = Path("prediction.png")
USER_AGENT = "my-micrograd-paintings/1.0 (educational project)"


def load_image(source):
    if source.startswith(("http://", "https://")):
        req = urllib.request.Request(source, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=20) as resp:
            return Image.open(io.BytesIO(resp.read())).convert("RGB")
    return Image.open(source).convert("RGB")


def load_trained_mlp(payload):
    network = MLP(payload["mlp_sizes"], last_linear=payload["last_linear"])
    for p, value in zip(network.parameters(), payload["parameters"], strict=True):
        p.data = value
    return network


def project_pca(vec, pca):
    mean = np.array(pca["mean"], dtype=np.float64)
    components = np.array(pca["components"], dtype=np.float64)
    scale = np.array(pca["scale"], dtype=np.float64)
    return ((vec - mean) @ components.T / scale).tolist()


def save_prediction_image(img, ranked, best_sim, threshold, is_unknown):
    """Draw the input painting alongside a clean probability bar chart using Pillow."""
    width, height = 1000, 480
    canvas = Image.new("RGB", (width, height), "#f8f9fa")
    draw = ImageDraw.Draw(canvas)

    def load_font(size):
        for candidate in ("arial.ttf", "DejaVuSans.ttf", "segoeui.ttf"):
            try:
                return ImageFont.truetype(candidate, size)
            except OSError:
                continue
        return ImageFont.load_default()

    font_title = load_font(22)
    font_label = load_font(15)
    font_small = load_font(13)

    # Left panel: input painting
    thumb = img.copy()
    thumb.thumbnail((400, 390), Image.Resampling.LANCZOS)
    px = 30 + (400 - thumb.width) // 2
    py = 65 + (390 - thumb.height) // 2
    draw.rectangle([28, 63, 432, 457], fill="#e9ecef", outline="#ced4da", width=1)
    canvas.paste(thumb, (px, py))

    title = "Unknown / Not Recognized" if is_unknown else f"{ranked[0][0]} ({ranked[0][1] * 100:.1f}%)"
    title_color = "#c0392b" if is_unknown else "#1e8449"
    draw.text((30, 22), title, fill=title_color, font=font_title)

    # Right panel: probability bar chart
    chart_x, chart_w = 465, 505
    draw.text(
        (chart_x, 26),
        f"my-micrograd confidence  (sim {best_sim:.3f} vs cutoff {threshold:.3f})",
        fill="#343a40",
        font=font_small,
    )
    bar_x = chart_x + 215
    bar_max_w = chart_w - 275
    row_h = 46
    start_y = 75

    for idx, (name, prob, _) in enumerate(ranked[:8]):
        y = start_y + idx * row_h
        label = name if len(name) <= 25 else name[:23] + "…"
        draw.text((chart_x, y + 6), label, fill="#212529", font=font_label)
        draw.rectangle([bar_x, y + 6, bar_x + bar_max_w, y + 28], fill="#e9ecef")
        fill_w = max(2, int(round(prob * bar_max_w)))
        color = "#c0392b" if (idx == 0 and is_unknown) else ("#2ecc71" if idx == 0 else "#3498db")
        draw.rectangle([bar_x, y + 6, bar_x + fill_w, y + 28], fill=color)
        draw.text((bar_x + bar_max_w + 8, y + 6), f"{prob * 100:5.1f}%", fill="#212529", font=font_small)

    canvas.save(OUTPUT_PLOT)
    print(f"\nSaved visual prediction to {OUTPUT_PLOT}")


def predict_image(source, save_plot=True, model_bundle=None):
    payload = json.loads(MODEL_FILE.read_text(encoding="utf-8"))
    if model_bundle is None:
        clip_model, processor = load_clip(payload["model_name"])
    else:
        clip_model, processor = model_bundle

    img = load_image(source)
    vec = get_image_embedding(clip_model, processor, img)

    # Check how close this image is to our known paintings (catches non-paintings / unknown art)
    centroids = np.array(payload["centroids"], dtype=np.float64)
    sims = centroids @ vec
    best_sim = float(np.max(sims))
    is_unknown = best_sim < payload["unknown_threshold"]

    # Run the saved my-micrograd MLP to get class probabilities
    features = project_pca(vec, payload["pca"])
    mlp = load_trained_mlp(payload)
    probs = [p.data for p in softmax(mlp(features))]
    classes = payload["classes"]
    ranked = sorted(zip(classes, probs, sims.tolist()), key=lambda row: row[1], reverse=True)

    print(f"\nImage: {source}")
    if is_unknown:
        print(
            f"Result: UNKNOWN / NOT ONE OF MY KNOWN PAINTINGS "
            f"(max similarity {best_sim:.3f} < cutoff {payload['unknown_threshold']:.3f})"
        )
    else:
        top_name, top_prob, _ = ranked[0]
        print(f"Result: {top_name} ({top_prob * 100:.1f}% confidence, similarity {best_sim:.3f})")

    print("\nTop guesses (my-micrograd softmax):")
    for name, prob, sim in ranked[:5]:
        bar = "#" * int(round(prob * 25))
        print(f"  {name:28} {prob * 100:5.1f}%  {bar:25} (sim {sim:.3f})")

    if save_plot:
        save_prediction_image(img, ranked, best_sim, payload["unknown_threshold"], is_unknown)

    return {"unknown": is_unknown, "best_sim": best_sim, "ranked": ranked}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: py -3.14 predict_painting.py <image_path_or_url>")
        sys.exit(1)
    predict_image(sys.argv[1])
