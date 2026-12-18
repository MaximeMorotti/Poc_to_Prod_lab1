"""Production cost of the deep learning candidates (issue #10), measured through the API in the
Docker image Render runs.

For each configuration, an image is built from launcher/Dockerfile with the Classic Model only
(MODELS=classic); a candidate's image adds ONNX Runtime and the candidate exported by
scripts/study_deep_candidates.py, registered next to the Classic Model. Each image is run with a
CPU limit (Render's plans give a fraction of a CPU) and measured:

- image size, compressed (what `docker image inspect` reports and a registry stores);
- load time: a fresh Python process imports the model's code and loads it (what the API does at
  the first request), median of 3;
- first POST /predict after start (every model loads), then warm POST /predict latency (median
  over 50 test Titles) and POST /predict/batch latency (the 359 test Titles in one request);
- RAM: the container's memory (API + web app + reverse proxy) after those predictions, as
  `docker stats` reports it (what Render's memory limit counts).

/predict answers for every deployed model, so a candidate's own cost is its configuration's figure
minus the Classic Model only configuration's.

Usage: uv run scripts/study_deep_cost.py [embeddings] [finetuned] [--cpus 1]
"""

import argparse
import json
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

from paths import MODELS_DIR, ROOT
from suggestion import TrainedModel

STUDY_DIR = MODELS_DIR / "study"
MAX_TITLE_TOKENS = 32
ONNXRUNTIME = "onnxruntime==1.32.0"  # the version the study trained and exported with
BASE_IMAGE = "tag-suggestion:study-classic"
HOST_PORT = 8599
NAMES = {"embeddings": "Embeddings Model (study)", "finetuned": "Fine-tuned MiniLM Model (study)"}


# --- in the image: the candidates as trained models ----------------------------------------------


def onnx_scorer(model_dir: Path):
    """Scores with ONNX Runtime and tokenizers only: no torch, no transformers."""
    import onnxruntime
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    tokenizer.enable_truncation(MAX_TITLE_TOKENS)
    tokenizer.enable_padding()
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1  # Render gives a fraction of a CPU
    session = onnxruntime.InferenceSession(str(model_dir / "model.onnx"), options, providers=["CPUExecutionProvider"])
    n_tags = session.get_outputs()[0].shape[1]

    def score(titles: list[str]) -> np.ndarray:
        out = []
        for start in range(0, len(titles), 64):
            encodings = tokenizer.encode_batch(titles[start : start + 64])
            ids = np.array([e.ids for e in encodings], dtype=np.int64)
            mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
            out.append(session.run(None, {"input_ids": ids, "attention_mask": mask})[0])
        return np.concatenate(out) if out else np.empty((0, n_tags), dtype=np.float32)

    return score


def load_candidate(name: str) -> TrainedModel:
    model_dir = STUDY_DIR / name
    settings = json.loads((model_dir / "tag_suggestion.json").read_text(encoding="utf-8"))
    return TrainedModel(
        name=NAMES[name],
        tag_vocabulary=settings["tag_vocabulary"],
        confidence_threshold=settings["confidence_threshold"],
        score=onnx_scorer(model_dir),
        training_report=settings.get("study"),
    )


def register_candidates(models: dict) -> None:
    """Add every exported candidate to the model registry (predict.MODELS), so that the API serves
    it next to the other models. Only the study images call it (appended to predict.py)."""
    from paths import MODEL_FILES, SAVED_MARKERS

    for name in NAMES:
        if (STUDY_DIR / name / "tag_suggestion.json").exists():
            models[name] = lambda name=name: load_candidate(name)
            SAVED_MARKERS[name] = STUDY_DIR / name / "tag_suggestion.json"
            MODEL_FILES[name] = [STUDY_DIR / name / file for file in ("model.onnx", "tokenizer.json", "tag_suggestion.json")]


# --- on the host: build, run, measure ------------------------------------------------------------


def docker(*args: str, stdin: str | None = None) -> str:
    return subprocess.run(["docker", *args], input=stdin, capture_output=True, text=True, check=True, encoding="utf-8").stdout


def build_images(candidates: list[str]) -> dict[str, str]:
    """Configuration name -> image tag."""
    print("Building the Classic Model only image...", flush=True)
    subprocess.run(
        ["docker", "build", "-q", "-f", "launcher/Dockerfile", "--build-arg", "MODELS=classic", "-t", BASE_IMAGE, "."],
        cwd=ROOT, check=True, stdout=subprocess.DEVNULL,
    )
    images = {"classic": BASE_IMAGE}
    for name in candidates:
        print(f"Building the Classic Model + {name} image...", flush=True)
        dockerfile = (
            f"FROM {BASE_IMAGE}\n"
            f"RUN uv pip install --python .venv/bin/python --no-cache {ONNXRUNTIME}\n"
            f"COPY . models/study/{name}/\n"
            "RUN printf '\\nimport study_deep_cost\\nstudy_deep_cost.register_candidates(MODELS)\\n' >> scripts/predict.py\n"
        )
        tag = f"tag-suggestion:study-{name}"
        # Build context: the candidate's folder only (.dockerignore leaves models/ out of the root).
        subprocess.run(
            ["docker", "build", "-q", "-f", "-", "-t", tag, str(STUDY_DIR / name)],
            input=dockerfile, text=True, check=True, stdout=subprocess.DEVNULL,
        )
        images[f"classic + {name}"] = tag
    return images


def post(path: str, body: dict) -> tuple[float, list]:
    request = urllib.request.Request(
        f"http://127.0.0.1:{HOST_PORT}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=600) as response:
        answer = json.loads(response.read())
    return (time.perf_counter() - started) * 1000, answer


def wait_until_up(container: str) -> float:
    started = time.perf_counter()
    while time.perf_counter() - started < 300:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{HOST_PORT}/api/status", timeout=2).close()
            return time.perf_counter() - started
        except OSError:
            time.sleep(0.5)
    raise SystemExit(f"{container} did not start:\n{docker('logs', container)}")


def memory_mb(container: str) -> float:
    usage = docker("stats", "--no-stream", "--format", "{{.MemUsage}}", container).split("/")[0].strip()
    value, unit = float(usage[:-3]), usage[-3:]
    return value * {"KiB": 1 / 1024, "MiB": 1, "GiB": 1024}[unit]


def load_seconds(container: str, key: str) -> float:
    code = (
        "import sys, time; sys.path.insert(0, 'scripts'); started = time.perf_counter(); "
        f"import predict; predict.MODELS['{key}']().score(['warm up']); print(time.perf_counter() - started)"
    )
    return statistics.median(float(docker("exec", container, "python", "-c", code)) for _ in range(3))


def measure(config: str, image: str, cpus: str, titles: list[str]) -> dict:
    print(f"Measuring {config} ({cpus} CPU)...", flush=True)
    container = f"study-{config.replace(' + ', '-')}"
    subprocess.run(["docker", "rm", "-f", container], capture_output=True)
    docker("run", "-d", "--name", container, "--cpus", cpus, "-p", f"{HOST_PORT}:8501", image)
    try:
        start_seconds = wait_until_up(container)
        first_ms, answer = post("/predict", {"title": titles[0]})
        models = [m["key"] for m in answer if not m.get("missing")]
        predict_ms = [post("/predict", {"title": t})[0] for t in titles[1:51]]
        batch_ms, _ = post("/predict/batch", {"titles": titles})
        result = {
            "config": config,
            "models": models,
            "image_mb": round(int(docker("image", "inspect", "-f", "{{.Size}}", image)) / 2**20),
            "start_s": round(start_seconds, 1),
            "first_predict_s": round(first_ms / 1000, 1),
            "predict_ms": round(statistics.median(predict_ms)),
            "batch_ms": round(batch_ms),
            "batch_titles": len(titles),
            "ram_mb": round(memory_mb(container)),
            "load_s": {key: round(load_seconds(container, key), 1) for key in models},
        }
    finally:
        subprocess.run(["docker", "rm", "-f", container], capture_output=True)
    print(json.dumps(result), flush=True)
    return result


def table(results: list[dict]) -> str:
    lines = [
        "| Deployed models | Image (compressed) | RAM after predictions | Load time (per model) | First /predict | /predict | /predict/batch |",
        "| --- | ---: | ---: | --- | ---: | ---: | ---: |",
    ]
    for r in results:
        loads = ", ".join(f"{k} {v} s" for k, v in r["load_s"].items())
        lines.append(
            f"| {r['config']} | {r['image_mb']} MB | {r['ram_mb']} MB | {loads} | {r['first_predict_s']} s | "
            f"{r['predict_ms']} ms | {r['batch_ms']} ms ({r['batch_ms'] / r['batch_titles']:.1f} ms per Title) |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("candidates", nargs="*", choices=list(NAMES))
    parser.add_argument("--cpus", default="1", help="CPU limit of each container (default 1)")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    candidates = list(dict.fromkeys(args.candidates or list(NAMES)))

    from prepare_data import load_split

    titles, _ = load_split("test")
    images = build_images(candidates)
    results = [measure(config, image, args.cpus, titles) for config, image in images.items()]
    print(f"\n### Production cost ({args.cpus} CPU)\n")
    print(table(results))


if __name__ == "__main__":
    main()
