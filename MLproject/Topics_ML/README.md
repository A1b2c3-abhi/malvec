## Neural Fingerprints — Malware Attribution (Image-based)

This project builds a learned embedding space ("neural fingerprints") for malware images (e.g., Malimg dataset) and uses nearest-neighbor retrieval for attribution. It also includes:

- SVM baseline
- Supervised ResNet-18 classifier
- Metric learning with triplet loss (ResNet-18 encoder → L2-normalized embeddings)
- Retrieval with FAISS
- Robustness evaluation under perturbations
- Streamlit UI for interactive querying
- CLI retrieval so you can query from the terminal

All logic lives in a single file: `neural_fingerprints.py`.

### Dataset layout (ImageFolder format)
```
malimg_dataset/
  train/
    <class_1>/ image1.png ...
    <class_2>/ ...
    ...
  val/
    <class_1>/ ...
    ...
  test/
    <class_1>/ ...
    ...
```

---

## Setup

Create a virtual environment and install dependencies:
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r "./requirements.txt"
```

If FAISS installation is problematic on macOS, use `faiss-cpu` (already in requirements). If you hit OpenMP duplicate runtime issues on macOS, prepend `KMP_DUPLICATE_LIB_OK=TRUE` to your commands (examples below include it where relevant).

Paths used in examples below are for this workspace:
- Script: `/Users/manasadeshagouni/Desktop/untitled folder/Topics_ML/neural_fingerprints.py`
- Data: `/Users/manasadeshagouni/Desktop/untitled folder/Topics_ML/malimg_dataset`
- Artifacts: `/Users/manasadeshagouni/Desktop/untitled folder/Topics_ML/artifacts`

---

## Quick start: triplet encoder training (recommended)

Fast sanity run (subset per class, CPU-safe):
```bash
python3 \
  "/Users/manasadeshagouni/Desktop/untitled folder/Topics_ML/neural_fingerprints.py" \
  --data_root "/Users/manasadeshagouni/Desktop/untitled folder/Topics_ML/malimg_dataset" \
  --train_triplet --epochs 3 --batch_size 64 --embedding_dim 128 \
  --num_workers 0 --limit_per_class 20 --device cpu \
  --save_dir "/Users/manasadeshagouni/Desktop/untitled folder/Topics_ML/artifacts"
```

Full run (example 10 epochs on full dataset, CPU-safe):
```bash
python3 \
  "/Users/manasadeshagouni/Desktop/untitled folder/Topics_ML/neural_fingerprints.py" \
  --data_root "/Users/manasadeshagouni/Desktop/untitled folder/Topics_ML/malimg_dataset" \
  --train_triplet --epochs 10 --batch_size 64 --embedding_dim 128 \
  --num_workers 4 --limit_per_class 0 --device cpu \
  --save_dir "/Users/manasadeshagouni/Desktop/untitled folder/Topics_ML/artifacts"
```

Notes:
- Mixed precision is automatically used on CUDA.
- Checkpoints are written to `artifacts/triplet_encoder.pt` with class mapping.

---

## Evaluate embeddings

Run evaluation on any split (default `test`):
```bash
python3 \
  "/Users/manasadeshagouni/Desktop/untitled folder/Topics_ML/neural_fingerprints.py" \
  --data_root "/Users/manasadeshagouni/Desktop/untitled folder/Topics_ML/malimg_dataset" \
  --eval_triplet --eval_split test --device cpu \
  --ckpt "/Users/manasadeshagouni/Desktop/untitled folder/Topics_ML/artifacts/triplet_encoder.pt"
```

You’ll see: purity, silhouette, intra/inter-class distances, separation ratio, and retrieval top-1.

---

## Interactive UI (Streamlit)

Launch the UI and upload an image; the top neighbors and labels will appear:
```bash
streamlit run "/Users/manasadeshagouni/Desktop/untitled folder/Topics_ML/neural_fingerprints.py" -- \
  --ui --eval_split test \
  --ckpt "/Users/manasadeshagouni/Desktop/untitled folder/Topics_ML/artifacts/triplet_encoder.pt"
```

If you hit a browser static asset error, relaunch on another port after clearing cache:
```bash
streamlit cache clear
streamlit run "/Users/manasadeshagouni/Desktop/untitled folder/Topics_ML/neural_fingerprints.py" --server.port 8502 -- \
  --ui --eval_split test \
  --ckpt "/Users/manasadeshagouni/Desktop/untitled folder/Topics_ML/artifacts/triplet_encoder.pt"
```

---

## Terminal retrieval (classify without UI)

You can query an image from the terminal and list top‑K neighbors (label + similarity + file path).

Example:
```bash
KMP_DUPLICATE_LIB_OK=TRUE python3 \
  "/Users/manasadeshagouni/Desktop/untitled folder/Topics_ML/neural_fingerprints.py" \
  --data_root "/Users/manasadeshagouni/Desktop/untitled folder/Topics_ML/malimg_dataset" \
  --retrieve_image "/Users/manasadeshagouni/Desktop/untitled folder/Topics_ML/malimg_dataset/test/Adialer.C/018066f21bc00a3f0c0477db13511a5f.png" \
  --k 10 --gallery_split test --device cpu \
  --ckpt "/Users/manasadeshagouni/Desktop/untitled folder/Topics_ML/artifacts/triplet_encoder.pt"
```

The first neighbor’s class is the predicted label by NN classification.

Short alias (optional): add this helper to your shell and use `nf <image> [k] [split]`.
```bash
nf() {
  KMP_DUPLICATE_LIB_OK=TRUE python3 \
    "/Users/manasadeshagouni/Desktop/untitled folder/Topics_ML/neural_fingerprints.py" \
    --data_root "/Users/manasadeshagouni/Desktop/untitled folder/Topics_ML/malimg_dataset" \
    --retrieve_image "$1" --k "${2:-10}" --gallery_split "${3:-test}" --device cpu \
    --ckpt "/Users/manasadeshagouni/Desktop/untitled folder/Topics_ML/artifacts/triplet_encoder.pt"
}
```

---

## Other features

- SVM baseline:
```bash
python3 \
  "/Users/manasadeshagouni/Desktop/untitled folder/Topics_ML/neural_fingerprints.py" \
  --data_root "/Users/manasadeshagouni/Desktop/untitled folder/Topics_ML/malimg_dataset" \
  --svm --img_size 224
```

- Supervised classifier training:
```bash
python3 \
  "/Users/manasadeshagouni/Desktop/untitled folder/Topics_ML/neural_fingerprints.py" \
  --data_root "/Users/manasadeshagouni/Desktop/untitled folder/Topics_ML/malimg_dataset" \
  --train_classifier --epochs 20 --batch_size 64 --device cpu \
  --save_dir "/Users/manasadeshagouni/Desktop/untitled folder/Topics_ML/artifacts"
```

- Robustness evaluation (perturb probes, retrieve on clean gallery):
```bash
python3 \
  "/Users/manasadeshagouni/Desktop/untitled folder/Topics_ML/neural_fingerprints.py" \
  --data_root "/Users/manasadeshagouni/Desktop/untitled folder/Topics_ML/malimg_dataset" \
  --robustness_eval --rob_kind noise --rob_strength 0.1 \
  --rob_gallery_split test --rob_probe_split test --rob_k 5 \
  --ckpt "/Users/manasadeshagouni/Desktop/untitled folder/Topics_ML/artifacts/triplet_encoder.pt"
```

---

## Implementation highlights

- Encoder: ResNet‑18 (1‑channel adapted), projector → `embedding_dim` (default 128), L2-normalized
- Loss: batch‑hard triplet with distance from cosine similarity
- Training: AdamW, cosine scheduler, AMP on CUDA
- Evaluation: purity, silhouette, intra/inter distances, separation ratio, retrieval top‑1
- Retrieval: FAISS inner‑product over normalized embeddings
- UI: Streamlit; CLI retrieval added for headless usage

---

## Troubleshooting

- macOS pin_memory warning: harmless on CPU/MPS; pass `--device cpu`.
- OpenMP duplicate runtime on macOS: prefix commands with `KMP_DUPLICATE_LIB_OK=TRUE`.
- Streamlit static asset error: `streamlit cache clear` and relaunch on a different port.

---

## License

For educational/demo use. Dataset licensing/usage follows the original data source (e.g., Malimg).


