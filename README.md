# Stack Overflow Tag Suggestion — POC

Reads the Title of a Stack Overflow Post and returns a **Tag Suggestion**: at most 5 Tags from the
**Tag Vocabulary**, each with a confidence score, sorted by descending score. The list is empty when
no Tag reaches the model's **Confidence Threshold**, which is tuned so that 85% of suggested Tags
are correct (the **Precision Target**). Two models are compared: a **Classic Model** (TF-IDF +
logistic regression) and a **BERT Model** (a fine-tuned pretrained BERT-family encoder). Terms are defined
in [CONTEXT.md](CONTEXT.md).

The POC succeeds if at least one model reaches, on the test split, precision ≥ 85% and
**Coverage** ≥ 50% (the **Coverage Target**). See the [results](#results).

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
[`models-v2` release](https://github.com/MaximeMorotti/Poc_to_Prod_lab1/releases/tag/models-v2) as
two zips:
[`classic_model.zip`](https://github.com/MaximeMorotti/Poc_to_Prod_lab1/releases/download/models-v2/classic_model.zip)
(about 45 MB) and
[`bert_model.zip`](https://github.com/MaximeMorotti/Poc_to_Prod_lab1/releases/download/models-v2/bert_model.zip)
(about 250 MB). Unzip both at the repository root, which creates `models/`. With the
[GitHub CLI](https://cli.github.com/):

```sh
gh release download models-v2 --pattern "*.zip"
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

**No GPU? Train on Colab.** Open [`colab_train_bert.ipynb`](colab_train_bert.ipynb) in
[Google Colab](https://colab.research.google.com/) (*File → Upload notebook*, or *GitHub* with
this repository's URL), select a T4 GPU and run every cell. The notebook holds no training code: it
clones this repository and runs the commands above with the CUDA build of torch (step 3), then
downloads `bert_model.zip`. Unzip it at the repository root (`tar -xf bert_model.zip`), which
replaces `models/bert_model/`.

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
  card per model with a *Lancer l'entraînement* button, a live progress bar and the last lines of
  the training log. It runs `prepare_data.py` first if `data/` is missing, then `train_classic.py`
  or `train_bert.py`. Only one training runs at a time. A new training overwrites the model in
  `models/`. Steps 4 and 5 are not needed if you train from here.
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
| `GET` | `/api/status` | Progress and last log lines of each training |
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
are never compared directly, only Coverage at equal precision. The models in the `models-v2` release were
trained on CPU (Intel i5-1235U, so the BERT Model is `distilbert-base-uncased`; its best epoch was
the 4th).

### Comparison on the test split (441 Posts)

| Model | Confidence Threshold | Precision | Coverage | Recall | Suggested Tags |
| --- | ---: | ---: | ---: | ---: | ---: |
| Classic Model | 0.9212 | 87.9% | 43.8% | 24.3% | 224 |
| BERT Model | 0.5629 | 83.3% | 31.1% | 14.2% | 138 |

### Example Tag Suggestions

| Title | True Tags | Classic Model | BERT Model |
| --- | --- | --- | --- |
| return all results from a mysql row seperated by commas matching a value | mysql, php | mysql (0.93) | mysql (0.67) |
| Should I use a timestamp field in mysql for timezones or other? | mysql, php | mysql (1.00) | mysql (0.70) |
| Error - Web Page Has Expired in PHP? | browser, php, post | php (1.00) | php (0.96) |
| php file upload capitalized filename issue | file, php | php (1.00) | php (0.96) |
| Full stack framework for Java | entity-framework, java | java (0.99) | java (0.92) |
| How to synchronize column widths between two nested datagrids? | wpf | (no Tag above the Confidence Threshold) | (no Tag above the Confidence Threshold) |
| C++ #define in PHP | php | php (1.00), c++ (1.00) | (no Tag above the Confidence Threshold) |
| What happens if your asp.net app is using too much memory? | asp.net, memory | (no Tag above the Confidence Threshold) | asp.net (0.67) |

### Verdict

**The POC fails**: no model reaches precision ≥ 85% and Coverage ≥ 50% on test. In detail, the Classic Model reaches the Precision Target (87.9%) but misses the Coverage Target (43.8%); the BERT Model misses the Precision Target (83.3%) and misses the Coverage Target (31.1%).

The Classic Model is the better of the two: it keeps the promise made to the Author (87.9% of its
suggested Tags are correct) and gives a non-empty Tag Suggestion for 43.8% of Posts, against 31.1%
for the BERT Model. The BERT Model's Confidence Threshold, tuned on validation, does not quite hold
its precision on test. Both measures come from 441 test Posts, so a few points of difference lie
within sampling noise.

### What was tried, and next steps

- **Classic Model tuning** (on validation only): the regularisation `C` (1 to 100) barely changes
  Coverage at the Precision Target (35–36%), while balanced class weights raise it by about
  6 points (42.4% on validation). The shipped Classic Model uses `C=10` with balanced class
  weights; on test this took Coverage from 39.5% to 43.8%, still short of the Coverage Target.
- **Next steps**, in order of expected gain: average the Classic Model's and the BERT Model's
  scores and tune one Confidence Threshold on validation; train the larger `bert-base-uncased` on a
  GPU for more epochs; tune one Confidence Threshold per Tag instead of a single one.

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
GET /test                    ─────────────► HTML + JavaScript of the page
fetch POST /predict {"title"} ────────────► predict(): Pydantic checks the body
                                              └─ compare(): both models score the Title
table of the top 5 Tags      ◄───────────── JSON: name, threshold, tags [{tag, score, suggested}]

fetch POST /api/train/bert   ─────────────► runs train_bert.py in a background subprocess
fetch GET /api/status (1/s)  ─────────────► progress parsed from the training's output
```

- The models are loaded on the first request and then kept in memory. Before each prediction, the
  app compares the modification time of the saved model (`classic_model.joblib`,
  `bert_model/tag_suggestion.json`) with the one it loaded, and reloads the model only if a training
  saved a new one. During a training, the previous model keeps answering.
- Endpoints are plain `def` functions: FastAPI runs them in a thread pool, so a slow prediction does
  not block the progress polling of the training page.

## Code map

| File | Role |
| --- | --- |
| `prepare_data.py` | Posts, Tag Vocabulary and the shared split |
| `suggestion.py` | The Tag Suggestion contract shared by every model |
| `evaluation.py` | Confidence Threshold tuning, precision, Coverage and recall |
| `train_classic.py` | Classic Model: TF-IDF word 1–2-grams + char 3–5-grams, one-vs-rest logistic regression |
| `hardware_scan.py` | Device, BERT variant, batch size, threads and mixed precision for BERT Model training |
| `train_bert.py` | BERT Model: fine-tuned BERT-family encoder with one sigmoid output per Tag |
| `colab_train_bert.ipynb` | Launcher that runs `train_bert.py` on a Google Colab GPU and downloads the model |
| `evaluate.py` | Test-split report for one trained model |
| `compare.py` | Side-by-side comparison of every trained model and the POC verdict |
| `predict.py` | Command-line Tag Suggestion |
| `app.py` | Web app and FastAPI API: training with live progress, side-by-side test of both models, `/predict` |
