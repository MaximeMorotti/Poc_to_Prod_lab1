# Stack Overflow Tag Suggestion — POC

Reads the Title of a Stack Overflow Post and returns a **Tag Suggestion**: at most 5 Tags, each
with a confidence score. The list is empty when no Tag reaches the model's **Confidence
Threshold**, tuned so that 85% of suggested Tags are correct. The deployed model is the **Classic
Model** (TF-IDF + calibrated linear SVM). The **BERT Model** (a fine-tuned BERT-family encoder) it
was compared with is [abandoned in its current state](#the-bert-model-is-abandoned-issue-11): its
code remains and it still runs locally. Terms are defined in [CONTEXT.md](CONTEXT.md).

## Start the app

- **Windows:** double-click **`launcher/launcher.bat`**.
- **macOS / Linux:** run `./launcher/launcher.sh` from a terminal.

The launcher installs [uv](https://docs.astral.sh/uv/) if it is missing, installs Python and the
dependencies on the first run (a few minutes), starts the app and opens
<http://127.0.0.1:8501> in your browser. Close the window (or `Ctrl+C`) to stop the app.

The app is two servers: a **FastAPI** JSON API on <http://127.0.0.1:8000> (it loads the models,
runs trainings and downloads) and a **Streamlit** web app on <http://127.0.0.1:8501> that only
calls that API. Without the launcher, from the repository root: `uv run scripts/app.py` starts
both (add `--open` to open the browser). They can also run separately:
`uv run scripts/api.py` and `uv run streamlit run ui/app.py`; set `TAG_API_URL` to point the
web app at an API running elsewhere.

## Use the app

1. **Training page (*1. Entraînement*).** On each model's card, click **Télécharger le modèle entraîné**: it
   downloads the trained model from the
   [`models-v4` release](https://github.com/MaximeMorotti/Poc_to_Prod_lab1/releases/tag/models-v4)
   (Classic about 25 MB, BERT about 400 MB). You can instead click **Lancer l'entraînement** to
   train it on this machine: about a minute for the Classic Model; the BERT Model needs a GPU to
   train in reasonable time. A progress bar and the last log lines show what is happening. Only
   one download or training runs at a time.
2. **Statistics page (*2. Statistiques*, or *Voir les statistiques*).** Each present model's Confidence
   Threshold, precision, Coverage and recall on the validation and test splits, a chart of
   precision and Coverage at every threshold, and the training history of a model trained here.
   The first opening computes the metrics (up to a minute or two for the BERT Model on CPU).
3. **Test page (*3. Test des modèles*, or *Tester les modèles*).** Type a Title and see the 5 top-scored
   Tags of every present model, side by side. Greyed Tags are below that model's Confidence
   Threshold, so they are not suggested. The first request loads the models: a few seconds, about
   20 s more if the BERT Model is present.
   A toggle replaces every model's Confidence Threshold with one you choose (slider from 0 to 1).
   The *Batch (fichier CSV)* tab takes a CSV of questions (drag and drop, `,` `;` or tab separated,
   up to 10 000 rows): it shows each model's top 5 Tags for the first 5 questions and downloads
   the whole result as a CSV (`<model>_suggested_tags`, `<model>_tag_1..5`, `<model>_score_1..5`).
   API side: `threshold` is optional on `POST /predict`, and `POST /predict/batch` takes `titles`.
4. **API (<http://127.0.0.1:8000/docs>).** Every endpoint, documented and callable from the
   browser.

Each card says whether its model is **présent**, **incomplet** (a file is missing: download it
again) or **absent**.

### Training the BERT Model on an NVIDIA GPU

The default install uses the CPU build of torch. To train on an NVIDIA GPU, install the CUDA build
once, then start the launcher with `--no-sync` so it keeps that build:

```sh
uv sync
uv pip install --reinstall torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
launcher\launcher.bat --no-sync        # or ./launcher/launcher.sh --no-sync
```

The training page then shows `cuda` in its hardware scan.

## Deploy with Docker (Render)

`launcher/Dockerfile` builds the whole app into one image. The trained Classic Model is downloaded
from the release at build time, so the app answers as soon as it starts. Build from the repository
root:

```sh
docker build -f launcher/Dockerfile -t tag-suggestion .
docker run -p 8501:8501 tag-suggestion          # then open http://127.0.0.1:8501
```

One port is exposed, `$PORT` (8501 by default), behind a reverse proxy (Caddy, `launcher/Caddyfile`):
`/` is the web app, and `/docs`, `/openapi.json`, `/api/*` and `/predict` are the API. So on Render the
API's documentation is at `https://<your-service>.onrender.com/docs`.

**On [Render](https://render.com):** *New → Web Service*, pick this repository, then:

| Setting | Value |
| --- | --- |
| Language | Docker |
| Dockerfile Path | `./launcher/Dockerfile` |
| Docker Build Context Directory | `.` |
| Health Check Path | `/_stcore/health` |

Render sets `PORT` itself. The **free plan (512 MB) is enough to serve Tag Suggestions**: the image
deploys the Classic Model only. Measured under that limit, the whole app uses about **320 MB** of
RAM after predictions, and up to **450 MB** once the training page, which is the home page, has
been opened (its hardware scan imports torch).

**Do not start a training on the free plan**, not even the Classic Model's: in a container limited
to 512 MB it ran out of memory and stopped the whole app. Train locally instead.

If the service has a `MODELS` environment variable (Render passes it to the build as a build
argument), delete it or set it to `classic`. `MODELS="classic bert"` adds the abandoned BERT Model:
about 530 MB (measured with the former Classic Model), so a plan with at least 1 GB; downloading it
from the training page costs the same. Render's disk is wiped at each restart, so a model trained
or downloaded there is lost; the ones baked into the image stay.

## Results

The Classic Model is trained on the new dataset (`data/stackoverflow_questions.csv`: 3,589 Posts
kept, 187 Tags in the Tag Vocabulary, split 2871/359/359). On its test split (359 Posts), at its
Confidence Threshold tuned on validation (`uv run scripts/compare.py classic`):

| Model | Confidence Threshold | Precision | Coverage | Recall |
| --- | ---: | ---: | ---: | ---: |
| Classic Model | 0.5451 | 87.5% | 43.7% | 29.0% |

The POC needs precision ≥ 85% and Coverage (share of Posts that get at least one Tag) ≥ 50%:
**the Classic Model keeps the precision promise but misses the Coverage Target**, so the POC
still fails. It serves a request in about 30 ms on CPU.

How it was chosen. Each setting is scored by its validation Coverage at the Precision Target; the
test split is used once per dataset, on the winner. Figures on test:

| Data, model | Test Posts | Precision | Coverage | Recall |
| --- | ---: | ---: | ---: | ---: |
| Old dataset, former Classic Model (`models-v3`) | 441 | 87.9% | 43.8% | 24.3% |
| Old + new merged, former settings | 817 | 82.2% | 44.2% | 23.0% |
| Old + new merged, best setting (logistic regression, C=300, char 2-4-grams) | 817 | 80.2% | 49.7% | 24.8% |
| New dataset, former settings | 359 | 85.9% | 40.4% | 26.1% |
| **New dataset, best setting (calibrated linear SVM, char 2-4-grams)** | 359 | **87.5%** | **43.7%** | **29.0%** |

Merged data gave the most Coverage, but every setting reached 85% precision on validation and fell
to 80-82% on test, so it breaks the promise made to the Author. On the new dataset the Classic
Model matches the former one's precision and Coverage with more recall; its test split is small
(precision ±2.3 points). The BERT Model of the release is still the one trained on the old dataset
(test: 82.2% precision, 47.8% Coverage). Its figures on the statistics page are not comparable:
the new split holds Posts it was trained on, and its Tag Vocabulary is the old one. Whether a
lighter deep model can replace it is studied below.

### Deep learning study: can a light model replace the BERT Model? (issue #10)

The BERT Model is too costly for Render (about 400 MB of weights, 530 MB of RAM with both models,
about 20 s to load). A deep model replaces it only if it fits this production budget **and** does
really better than the Classic Model, judged as the POC judges every model: Coverage at the
Precision Target, on test.

**Budget on Render.** RAM after a prediction ≤ 512 MB for the whole app (API, web app and proxy:
the free plan); the model loaded in about 10 s; about 200 ms per Title on CPU. The free plan gives
0.1 CPU, where the Classic Model alone already answers `/predict` in 203 ms: so the latency target
is read as "at most a few tens of ms more than the Classic Model on one CPU", and the free-plan
figures are given too.

**Candidates.** Both start from `all-MiniLM-L6-v2` (a 22M-parameter sentence encoder, 6 layers)
and run in production with ONNX Runtime and `tokenizers`, without torch or transformers. Each was
trained on the train split, on CPU (this laptop), its weight format (fp32, int8, int8 per channel)
and Confidence Threshold chosen on validation, then measured once on test
(`uv run --with onnxruntime==1.32.0 --with onnx==1.23.2 scripts/study_deep_candidates.py`):

- **Embeddings:** the encoder stays frozen; a one-vs-rest logistic regression (C=10) is trained on
  its mean-pooled Title embeddings. 45 s of training; int8 weights won on validation (22 MB).
- **Fine-tuned MiniLM:** the whole encoder is fine-tuned with one sigmoid output per Tag (the BERT
  Model's recipe, early stopping on validation Coverage): best epoch 12 of 16, 24 min of training.
  fp32 weights won on validation (87 MB); int8 moved scores by up to 0.69 and lost Coverage.

| Model (test split, 359 Posts) | Confidence Threshold | Precision | Coverage | Recall |
| --- | ---: | ---: | ---: | ---: |
| Classic Model | 0.5451 | **87.5%** | 43.7% | 29.0% |
| Embeddings candidate | 0.6143 | 83.4% | 50.1% | 28.0% |
| Fine-tuned MiniLM candidate | 0.8971 | 82.4% | **63.8%** | **40.1%** |

On validation, both candidates reached the Precision Target with more Coverage than the Classic
Model (47.9% and 63.2% against 45.7%); on test, both fall below it.

**Cost**, measured through the API in the Docker image (`uv run scripts/study_deep_cost.py
--cpus 1`, then `--cpus 0.1`): the image is built with the Classic Model only, and a candidate's
image adds ONNX Runtime and the candidate next to it. `/predict` answers for every deployed model;
`/predict/batch` sends the 359 test Titles at once. Load time is a fresh process importing the
code and loading the model (most of it is importing numpy and scikit-learn, shared by every model).

| Deployed models | Image (compressed / on disk) | RAM after predictions | Load time | First `/predict` | `/predict` | `/predict/batch`, per Title |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 CPU: Classic only | 594 MB / 2.77 GB | 319 MB | 2.0 s | 0.3 s | 33 ms | 0.3 ms |
| 1 CPU: Classic + Embeddings | 637 MB / 2.92 GB | 358 MB | 1.8 s | 0.4 s | 36 ms | 6.4 ms |
| 1 CPU: Classic + Fine-tuned MiniLM | 703 MB / 3.06 GB | 445 MB | 2.7 s | 0.6 s | 34 ms | 9.9 ms |
| 0.1 CPU (free plan): Classic only | | 309 MB | 16.4 s | 2.2 s | 203 ms | 2.0 ms |
| 0.1 CPU: Classic + Embeddings | | 359 MB | 13.7 s | 3.2 s | 294 ms | 42 ms |
| 0.1 CPU: Classic + Fine-tuned MiniLM | | 447 MB | 15.8 s | 4.7 s | 299 ms | 88 ms |

Both candidates fit the budget: at most 447 MB of RAM with the Classic Model (the BERT Model needed
530 MB), loaded in under 3 s on one CPU, a few ms more per request than the Classic Model alone.

**Decision: no-go.** No candidate passes, because neither keeps the Precision Target on test (83.4%
and 82.4%, against 85%). The precision promise made to the Author is the reason the merged data
was rejected in issue #9, so the same rule applies here. The fine-tuned MiniLM is the most
promising model of the project: it fits the free plan and suggests Tags for 20 more Posts in 100
than the Classic Model. It misses only the Precision Target, by 2.6 points, on a test split where
precision is measured to about ±2 points. Making its Confidence Threshold hold from validation to
test (a larger validation split, or a threshold tuned by cross-validation) is a possible next
study. Meanwhile, the app deploys the Classic Model only.

### The BERT Model is abandoned (issue #11)

The BERT Model is abandoned in its current state, for three reasons:

- **Too costly in production:** about 400 MB of weights, about 20 s to load, and 530 MB of RAM next
  to the Classic Model, above the free plan's 512 MB.
- **It misses the Precision Target:** 82.2% on the old dataset's test split, for 47.8% Coverage,
  so it misses the Coverage Target too.
- **No lighter candidate replaces it yet:** see the study above.

It is no longer in the default Docker image. The statistics and test pages show only the models that
are present; the training page still offers the BERT Model, marked as abandoned. Its code and its `models-v4` download remain, so it can still be trained, downloaded and
tested locally. It was not retrained on the new dataset.

## Project layout

| Path | Contents |
| --- | --- |
| `launcher/launcher.bat`, `launcher/launcher.sh` | Start the app and open the browser |
| `launcher/Dockerfile` | The app in one Docker image, models included (Render deployment) |
| `scripts/app.py` | Starts the API and the web app together |
| `scripts/api.py` | The JSON API (FastAPI); `scripts/jobs.py` runs its trainings and downloads |
| `scripts/` | Data preparation, both models' training, evaluation, and the paths they share (`paths.py`) |
| `scripts/study_deep_candidates.py`, `scripts/study_deep_cost.py` | The deep learning study (issue #10): train and score the light candidates, then measure their cost in the Docker image |
| `ui/` | The web app (Streamlit): one file per page, `api_client.py` for its calls to the API |
| `data/stackoverflow_posts.csv`, `data/stackoverflow_questions.csv` | The old and new raw datasets; `scripts/paths.py` chooses which one is used (today the new one) and the prepared split is written next to them |
| `models/` | The downloaded or trained models (git-ignored) |
