# Stack Overflow Tag Suggestion — POC

Reads the Title of a Stack Overflow Post and returns a **Tag Suggestion**: at most 5 Tags from the
**Tag Vocabulary**, each with a confidence score, sorted by descending score. The list is empty when
no Tag reaches the model's **Confidence Threshold**, which is tuned so that 85% of suggested Tags
are correct (the **Precision Target**). Two models are compared: a **Classic Model** (TF-IDF +
logistic regression) and a **BERT Model** (a fine-tuned pretrained BERT-family encoder). Terms are defined
in [CONTEXT.md](CONTEXT.md).

The POC succeeds if at least one model reaches, on the test split, precision ≥ 85% and
**Coverage** ≥ 50% (the **Coverage Target**). See the [results](#results).

## Quick start

With [uv](#1-install-uv) installed, from the repository root:

```sh
uv sync
uv run app.py
```

Open <http://127.0.0.1:8000>, click **Télécharger le modèle entraîné** on both cards (Classic Model
and BERT Model), then go to **2. Test des modèles** and type a Title. No other command is needed;
the steps below explain each part and the command-line alternatives.

## Step-by-step guide

Every command runs from the repository root.

### 1. Install uv

[uv](https://docs.astral.sh/uv/getting-started/installation/) manages Python, the virtual
environment and the dependencies.

```powershell
# Windows
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

```sh
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Create the virtual environment and install the dependencies

```sh
uv sync
```

This downloads Python 3.13 if needed, creates `.venv/` and installs the pinned dependencies from
`uv.lock`, including the CPU build of torch.

### 3. Optional: install the CUDA build of torch (NVIDIA GPU only)

The CPU build of torch never uses an NVIDIA GPU. To train the BERT Model on one, replace it with the
CUDA build (Windows and Linux):

```sh
uv pip install --reinstall torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
```

Then add `--no-sync` to every `uv run` below (for example `uv run --no-sync train_bert.py`):
without it, `uv run` restores the CPU build pinned in `uv.lock`. Running `uv run --no-sync hardware_scan.py`
should now report `cuda`.

### 4. Prepare the data

```sh
uv run prepare_data.py
```

Regroups `stackoverflow_posts.csv` into Posts, builds the Tag Vocabulary (Tags on at least 10 Posts),
drops Posts left with no Tag, and saves a fixed 80/10/10 split by Post in `data/`. Both models use
this same split.

### 5. Get the trained models

Either download the trained models, or train them yourself.

**Download (no training needed).** The trained models are attached to the
[`models-v3` release](https://github.com/MaximeMorotti/Poc_to_Prod_lab1/releases/tag/models-v3) as
two zips: `classic_model.zip` (about 45 MB) and `bert_model.zip` (about 400 MB). The simplest way is
the web app's **Télécharger le modèle entraîné** button ([step 8](#8-run-the-web-app)), which
downloads and unzips them into `models/` for you. By hand, unzip both at the repository root:

```sh
gh release download models-v3 --pattern "*.zip"
tar -xf classic_model.zip    # Windows 10+ and macOS; on Linux: unzip classic_model.zip
tar -xf bert_model.zip       # Windows 10+ and macOS; on Linux: unzip bert_model.zip
```

**Train.** First the Classic Model — fits on the train split, tunes the Confidence Threshold on the
validation split, and saves the model to `models/classic_model.joblib` (about a minute):

```sh
uv run train_classic.py
```

Then the BERT Model. Check first which hardware it will train on — the scan prints the device
(CUDA → Intel XPU → Apple MPS → CPU), the BERT variant (`bert-base-uncased` on CUDA,
`distilbert-base-uncased` otherwise), the batch size (from GPU memory or RAM), the CPU thread count
and mixed precision:

```sh
uv run hardware_scan.py
uv run train_bert.py
```

Training prints the scan's choices, fine-tunes the chosen variant as a multi-label classifier on
Titles truncated to 32 tokens for up to 30 epochs with early stopping (it stops once validation
Coverage has not improved for 3 epochs in a row), keeps the epoch with the highest validation
Coverage at the Precision Target, and saves it with its Confidence Threshold and Tag Vocabulary to
`models/bert_model/`. The first run downloads the pretrained weights from Hugging Face.

**No GPU?** Download the trained BERT Model instead: it was trained on a GPU with these same
commands.

The same code, data split, seed and `uv.lock` give the same model on any NVIDIA GPU, give or take
a few tenths of a point: the batch size depends on GPU memory (any GPU with at least 8 GiB gets 128,
the maximum, like Colab's T4), mixed precision is `fp16` on a T4 and `bf16` on recent GPUs (A100,
RTX 30xx and later), and GPU computations are not exactly deterministic from one card to another.

### 6. Evaluate

Evaluate one model on the test split — prints its Confidence Threshold, precision, Coverage, recall
and example Tag Suggestions:

```sh
uv run evaluate.py --model classic
uv run evaluate.py --model bert
```

Compare both models and print the verdict, as Markdown (the comparison, examples and first
verdict paragraph in the [results](#results) below come from it):

```sh
uv run compare.py
```

### 7. Ask for a Tag Suggestion

```sh
uv run predict.py "How do I parse JSON in C#?" --model classic
uv run predict.py "How do I parse JSON in C#?" --model bert
```

### 8. Run the web app

```sh
uv run app.py              # add --no-sync if you installed the CUDA build of torch (step 3)
```

Then open <http://127.0.0.1:8000>. It takes a few seconds to start; stop it with `Ctrl+C`. The
server is a [FastAPI](https://fastapi.tiangolo.com/) app run by uvicorn, and only listens on this
machine (port 8000). If the virtual environment is already activated (`.venv\Scripts\Activate.ps1`
on Windows, `source .venv/bin/activate` elsewhere), `python app.py` works too.

The app has three pages:

- **`/` - Training.** Shows the hardware scan (GPU or CPU, BERT variant, batch size...) and one
  card per model with two buttons, a live progress bar and the last lines of the log:
  - *Télécharger le modèle entraîné* downloads the model's zip from the `models-v3` release and
    unzips it into `models/`. The new model replaces the old one only once fully downloaded and
    unzipped.
  - *Lancer l'entraînement* runs `prepare_data.py` first if `data/` is missing, then
    `train_classic.py` or `train_bert.py`.

  Only one training or download runs at a time, and either overwrites the model in `models/`.
  Steps 4 and 5 are not needed if you use these buttons.
- **`/test` - Test.** Type a Title and get the 5 top-scored Tags of both models side by side, with
  their scores. Greyed Tags are below that model's Confidence Threshold, so they are not part of
  its Tag Suggestion. A model not trained yet shows a link to the training page. The first
  request takes about 20 s because the BERT Model loads; the next ones take under 0.1 s. A model
  retrained from the training page is reloaded automatically.
- **`/docs` - API.** Lists every endpoint with its request and response schemas, and lets you call
  them from the browser (*Try it out*).

The pages call a JSON API, which any client can also use while the app runs:

| Method | Path | Does |
|---|---|---|
| `POST` | `/predict` | Body `{"title": "..."}`: the 5 top-scored Tags of each model, with their scores and whether they are suggested |
| `POST` | `/api/train/{classic\|bert}` | Starts training a model in the background |
| `POST` | `/api/download/{classic\|bert}` | Starts downloading a trained model from the release in the background |
| `GET` | `/api/status` | Progress and last log lines of each training or download |
| `GET` | `/api/scan` | The hardware the BERT Model trains on, and the settings chosen for it |

Errors return `{"error": "..."}` with status 400 (invalid request or empty Title) or 500. For example:

```sh
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"title": "How do I parse JSON in C#?"}'
```

`data/`, `models/` and `.venv/` are git-ignored; they are recreated by the steps above. In
particular, a model trained locally exists only on that machine: upload `models/` as a new release
to share it.

## Results

Each model is measured at its own Confidence Threshold, tuned on the validation split: raw scores
are never compared directly, only Coverage at equal precision. In the `models-v3` release, the
Classic Model was trained on CPU and the BERT Model on a Google Colab T4 GPU with
`train_bert.py`, so it is `bert-base-uncased`. Early stopping
ended its training after epoch 18 and kept the best epoch, the 15th (47.6% validation Coverage).

### Comparison on the test split (441 Posts)

| Model | Confidence Threshold | Precision | Coverage | Recall | Suggested Tags |
| --- | ---: | ---: | ---: | ---: | ---: |
| Classic Model | 0.9212 | 87.9% | 43.8% | 24.3% | 224 |
| BERT Model | 0.6172 | 82.2% | 47.8% | 23.3% | 230 |

### Example Tag Suggestions

| Title | True Tags | Classic Model | BERT Model |
| --- | --- | --- | --- |
| return all results from a mysql row seperated by commas matching a value | mysql, php | mysql (0.93) | php (0.88), mysql (0.80) |
| Should I use a timestamp field in mysql for timezones or other? | mysql, php | mysql (1.00) | mysql (0.94) |
| Error - Web Page Has Expired in PHP? | browser, php, post | php (1.00) | php (0.98) |
| php file upload capitalized filename issue | file, php | php (1.00) | php (0.96) |
| Full stack framework for Java | entity-framework, java | java (0.99) | java (0.95) |
| How to synchronize column widths between two nested datagrids? | wpf | (no Tag above the Confidence Threshold) | (no Tag above the Confidence Threshold) |
| C++ #define in PHP | php | php (1.00), c++ (1.00) | (no Tag above the Confidence Threshold) |
| Is it possible to make an operating system using VB.NET? | vb.net | (no Tag above the Confidence Threshold) | .net (0.62) |

### Verdict

**The POC fails**: no model reaches precision ≥ 85% and Coverage ≥ 50% on test. In detail, the Classic Model reaches the Precision Target (87.9%) but misses the Coverage Target (43.8%); the BERT Model misses the Precision Target (82.2%) and misses the Coverage Target (47.8%).

The two models now trade off: the GPU-trained `bert-base-uncased` gives a non-empty Tag Suggestion
for 47.8% of Posts, against 43.8% for the Classic Model (and 31.1% for the earlier CPU-trained
`distilbert-base-uncased`), but its Confidence Threshold, tuned on validation, does not hold its
precision on test (82.2%). Only the Classic Model keeps the promise made to the Author: 87.9% of its
suggested Tags are correct. Both measures come from 441 test Posts, so a few points of difference
lie within sampling noise.

### What was tried, and next steps

- **Classic Model tuning** (on validation only): the regularisation `C` (1 to 100) barely changes
  Coverage at the Precision Target (35–36%), while balanced class weights raise it by about
  6 points (42.4% on validation). The shipped Classic Model uses `C=10` with balanced class
  weights; on test this took Coverage from 39.5% to 43.8%, still short of the Coverage Target.
- **Next steps**, in order of expected gain: average the Classic Model's and the BERT Model's
  scores and tune one Confidence Threshold on validation; tune one Confidence Threshold per Tag
  instead of a single one; tune the BERT Model's threshold on a larger validation split so its
  precision holds on test.

## How it works

### How the models are saved

Each model is saved with what it needs to make a Tag Suggestion: its trained weights, the Tag
Vocabulary (the Tags it scores, in order) and its Confidence Threshold.

- **Classic Model: one file, `models/classic_model.joblib`.** `train_classic.py` saves a dict
  `{"pipeline", "tag_vocabulary", "confidence_threshold"}` with `joblib.dump`; the pipeline holds the
  fitted TF-IDF vocabularies and the logistic regression coefficients. `joblib.load` returns the same
  dict, ready to predict. Like any pickle, it loads reliably only with the scikit-learn version
  pinned in `uv.lock`.
- **BERT Model: a Hugging Face folder, `models/bert_model/`.** `model.safetensors` holds the weights,
  `config.json` the architecture, `tokenizer*.json` the tokenizer, and `tag_suggestion.json` the
  Confidence Threshold, Tag Vocabulary and best epoch. It is loaded with `from_pretrained`.
  `train_bert.py` saves each new best epoch to `models/bert_model.best/`, then replaces
  `models/bert_model/` with it at the end: a failed training never leaves a half-written model.

### How the web pages talk to the models

```
Browser                                     app.py (FastAPI + uvicorn, 127.0.0.1:8000)
───────                                     ──────────────────────────────────────────
GET /test, /web/*             ────────────► static page from web/ (HTML, CSS, JavaScript)
fetch POST /predict {"title"} ────────────► predict(): Pydantic checks the body
                                              └─ top_tags(): each model scores the Title
table of the top 5 Tags      ◄───────────── JSON: name, threshold, tags [{tag, score, suggested}]

fetch POST /api/train/bert   ─────────────► jobs.py: runs train_bert.py in a background subprocess
fetch POST /api/download/bert ────────────► jobs.py: downloads and unzips bert_model.zip in a thread
fetch GET /api/status (1/s)  ─────────────► jobs.py: progress, step and last log lines of each job
```

- The models are loaded on the first request and then kept in memory. Before each prediction, the
  app compares the modification time of the saved model (`classic_model.joblib`,
  `bert_model/tag_suggestion.json`) with the one it loaded, and reloads the model only if a training
  or a download saved a new one. Meanwhile, the previous model keeps answering.
- Endpoints are plain `def` functions: FastAPI runs them in a thread pool, so a slow prediction does
  not block the progress polling of the training page.

## Code map

| File | Role |
| --- | --- |
| `paths.py` | Where the data and the models live; every other module takes its paths from here |
| `prepare_data.py` | Posts, Tag Vocabulary and the shared split |
| `suggestion.py` | The Tag Suggestion contract shared by every model |
| `evaluation.py` | Confidence Threshold tuning, precision, Coverage and recall |
| `train_classic.py` | Classic Model: TF-IDF word 1–2-grams + char 3–5-grams, one-vs-rest logistic regression |
| `hardware_scan.py` | Device, BERT variant, batch size, threads and mixed precision for BERT Model training |
| `train_bert.py` | BERT Model: fine-tuned BERT-family encoder with one sigmoid output per Tag |
| `evaluate.py` | Test-split report for one trained model |
| `compare.py` | Side-by-side comparison of every trained model and the POC verdict |
| `predict.py` | Command-line Tag Suggestion |
| `app.py` | Web app: FastAPI routes, model loading and `/predict` |
| `jobs.py` | The web app's background jobs: train a model or download it from the release, with progress |
| `web/` | The web app's pages: `train.html` / `train.js` (training and download), `test.html` / `test.js` (side-by-side test), `style.css` |
