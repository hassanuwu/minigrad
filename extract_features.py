"""Turn painting images into compact vectors using a pretrained CLIP vision model.

Run with Python 3.14 (which has torch + transformers installed):
    py -3.14 extract_features.py

Reads every folder inside paintings/<painting_name>/ (each containing 1 or more images),
creates realistic augmented copies so a tiny dataset generalizes well, runs CLIP once per
image, reduces the 512-dim vectors with PCA (fit on train only), and writes
paintings_features.json for train_paintings.py (which uses your own my-micrograd engine).
"""

import io
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from transformers import CLIPModel, CLIPProcessor

MODEL_NAME = "openai/clip-vit-base-patch32"
PAINTINGS_DIR = Path("paintings")
OUTPUT_FILE = Path("paintings_features.json")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

TRAIN_VIEWS_PER_CLASS = 16
TEST_VIEWS_PER_CLASS = 8
PCA_DIMS = 16

# Nice display names for the starter folders; any new folder is title-cased automatically.
PRETTY_NAMES = {
    "mona_lisa": "Mona Lisa",
    "the_starry_night": "The Starry Night",
    "the_scream": "The Scream",
    "girl_with_a_pearl_earring": "Girl with a Pearl Earring",
    "the_great_wave_off_kanagawa": "The Great Wave off Kanagawa",
    "american_gothic": "American Gothic",
    "the_creation_of_adam": "The Creation of Adam",
    "nighthawks": "Nighthawks",
}


def display_name(slug):
    return PRETTY_NAMES.get(slug, slug.replace("_", " ").title())


def load_clip(model_name=MODEL_NAME):
    print(f"Loading pretrained vision model: {model_name} ...")
    processor = CLIPProcessor.from_pretrained(model_name)
    model = CLIPModel.from_pretrained(model_name)
    model.eval()
    return model, processor


def get_image_embedding(model, processor, image):
    """Return a unit-length 512-number numpy vector describing the image."""
    image = image.convert("RGB")
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        features = model.get_image_features(**inputs)
    # Handle both tensor return (older transformers) and ModelOutput (transformers 5.x)
    if not isinstance(features, torch.Tensor):
        if hasattr(features, "image_embeds") and features.image_embeds is not None:
            features = features.image_embeds
        elif hasattr(features, "pooler_output") and features.pooler_output is not None:
            features = features.pooler_output
            if hasattr(model, "visual_projection") and features.shape[-1] == model.visual_projection.in_features:
                features = model.visual_projection(features)
        else:
            features = features[0]
    vec = features[0].float().cpu().numpy()
    norm = np.linalg.norm(vec)
    return vec / max(norm, 1e-12)


def random_crop(img, rng, min_scale, max_scale):
    w, h = img.size
    scale = rng.uniform(min_scale, max_scale)
    cw, ch = max(16, int(w * scale)), max(16, int(h * scale))
    left = rng.randint(0, w - cw)
    top = rng.randint(0, h - ch)
    return img.crop((left, top, left + cw, top + ch))


def jpeg_reencode(img, quality):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def augment_image(img, rng, hard=False):
    """Create a realistic variant: crop, slight tilt, lighting shift, optional blur/JPEG."""
    out = img.convert("RGB")
    if hard:
        out = random_crop(out, rng, 0.55, 0.85)
        angle = rng.uniform(-16, 16)
        out = out.rotate(angle, resample=Image.Resampling.BILINEAR, expand=False)
        out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.65, 1.35))
        out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.7, 1.35))
        out = ImageEnhance.Color(out).enhance(rng.uniform(0.6, 1.35))
        if rng.random() < 0.5:
            out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 1.4)))
        if rng.random() < 0.5:
            out = jpeg_reencode(out, rng.randint(25, 65))
    else:
        out = random_crop(out, rng, 0.72, 0.98)
        angle = rng.uniform(-8, 8)
        out = out.rotate(angle, resample=Image.Resampling.BILINEAR, expand=False)
        out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.8, 1.2))
        out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.8, 1.2))
        out = ImageEnhance.Color(out).enhance(rng.uniform(0.8, 1.2))
        if rng.random() < 0.25:
            out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.2, 0.8)))
    return out


def collect_paintings():
    if not PAINTINGS_DIR.exists():
        raise FileNotFoundError(f"Missing folder: {PAINTINGS_DIR}/ (run download_paintings.py first)")
    classes = []
    for folder in sorted(p for p in PAINTINGS_DIR.iterdir() if p.is_dir()):
        files = sorted(f for f in folder.iterdir() if f.suffix.lower() in IMAGE_EXTS)
        if files:
            classes.append((display_name(folder.name), files))
    if len(classes) < 2:
        raise ValueError("Need at least 2 painting folders with images inside paintings/.")
    return classes


def main():
    classes = collect_paintings()
    class_names = [name for name, _ in classes]
    print(f"Found {len(class_names)} paintings: {', '.join(class_names)}")

    model, processor = load_clip()
    train_rng = random.Random(42)
    test_rng = random.Random(999)

    train_vecs, train_labels, train_sources = [], [], []
    test_vecs, test_labels, test_sources = [], [], []
    centroids = []

    for class_idx, (name, files) in enumerate(classes):
        originals = [Image.open(f).convert("RGB") for f in files]
        class_train_vecs = []

        # Include every original image as-is first
        for f, img in zip(files, originals):
            vec = get_image_embedding(model, processor, img)
            train_vecs.append(vec)
            class_train_vecs.append(vec)
            train_labels.append(class_idx)
            train_sources.append(f.name)

        # Fill up to TRAIN_VIEWS_PER_CLASS with realistic augmented views
        needed = max(0, TRAIN_VIEWS_PER_CLASS - len(originals))
        for i in range(needed):
            base_idx = i % len(originals)
            aug = augment_image(originals[base_idx], train_rng, hard=False)
            vec = get_image_embedding(model, processor, aug)
            train_vecs.append(vec)
            class_train_vecs.append(vec)
            train_labels.append(class_idx)
            train_sources.append(f"{files[base_idx].stem}_aug{i}")

        # Build tougher unseen test views (heavier crop, tilt, lighting, blur, JPEG)
        for i in range(TEST_VIEWS_PER_CLASS):
            base_idx = i % len(originals)
            aug = augment_image(originals[base_idx], test_rng, hard=True)
            vec = get_image_embedding(model, processor, aug)
            test_vecs.append(vec)
            test_labels.append(class_idx)
            test_sources.append(f"{files[base_idx].stem}_test{i}")

        centroid = np.mean(class_train_vecs, axis=0)
        centroid = centroid / max(np.linalg.norm(centroid), 1e-12)
        centroids.append(centroid)
        print(f"  [{class_idx}] {name}: {len(class_train_vecs)} train views, {TEST_VIEWS_PER_CLASS} hard test views")

    X_train = np.array(train_vecs, dtype=np.float64)
    X_test = np.array(test_vecs, dtype=np.float64)

    # Fit PCA on training embeddings ONLY (no peeking at test images)
    mean = X_train.mean(axis=0)
    X_centered = X_train - mean
    _, _, vt = np.linalg.svd(X_centered, full_matrices=False)
    n_dims = min(PCA_DIMS, X_train.shape[0] - 1, X_train.shape[1])
    components = vt[:n_dims]

    Z_train = X_centered @ components.T
    Z_test = (X_test - mean) @ components.T

    # Scale each axis by its training std so my-micrograd sees well-balanced inputs around [-1, 1]
    scale = Z_train.std(axis=0)
    scale = np.where(scale < 1e-8, 1.0, scale)
    Z_train = Z_train / scale
    Z_test = Z_test / scale

    explained = float(np.sum(np.var(Z_train * scale, axis=0)) / np.sum(np.var(X_centered, axis=0)))
    print(f"\nPCA compressed 512 -> {n_dims} numbers (keeps {explained * 100:.1f}% of training variance)")

    # Report rough nearest-centroid cosine similarities to calibrate "Unknown painting" detection
    sims = X_test @ np.array(centroids).T
    own_sims = [float(sims[i, test_labels[i]]) for i in range(len(test_labels))]
    other_sims = [
        float(np.max(np.delete(sims[i], test_labels[i]))) for i in range(len(test_labels))
    ]
    print(
        f"Test cosine similarity: same painting min={min(own_sims):.3f} avg={np.mean(own_sims):.3f} | "
        f"wrong painting max={max(other_sims):.3f}"
    )

    payload = {
        "model_name": MODEL_NAME,
        "classes": class_names,
        "centroids": [c.tolist() for c in centroids],
        "pca": {
            "mean": mean.tolist(),
            "components": components.tolist(),
            "scale": scale.tolist(),
        },
        "train": [
            {"x": Z_train[i].tolist(), "y": int(train_labels[i]), "source": train_sources[i]}
            for i in range(len(train_labels))
        ],
        "test": [
            {"x": Z_test[i].tolist(), "y": int(test_labels[i]), "source": test_sources[i]}
            for i in range(len(test_labels))
        ],
        "similarity_stats": {
            "test_same_min": min(own_sims),
            "test_same_avg": float(np.mean(own_sims)),
            "test_other_max": max(other_sims),
        },
    }
    OUTPUT_FILE.write_text(json.dumps(payload), encoding="utf-8")
    print(f"Saved features to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
