# Stack Overflow Tag Suggestion — POC

Reads the Title of a Stack Overflow Post and returns a **Tag Suggestion**: at most 5 Tags, each
with a confidence score. The list is empty when no Tag reaches the model's **Confidence
Threshold**, tuned so that 85% of suggested Tags are correct. Two models are compared in a web
app: a **Classic Model** (TF-IDF + logistic regression) and a **BERT Model** (a fine-tuned
BERT-family encoder). Terms are defined in [CONTEXT.md](CONTEXT.md).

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
   [`models-v3` release](https://github.com/MaximeMorotti/Poc_to_Prod_lab1/releases/tag/models-v3)
   (Classic about 45 MB, BERT about 400 MB). You can instead click **Lancer l'entraînement** to
   train it on this machine: about a minute for the Classic Model; the BERT Model needs a GPU to
   train in reasonable time. A progress bar and the last log lines show what is happening. Only
   one download or training runs at a time.
2. **Statistics page (*2. Statistiques*, or *Voir les statistiques*).** Each model's Confidence
   Threshold, precision, Coverage and recall on the validation and test splits, a chart of
   precision and Coverage at every threshold, and the training history of a model trained here.
   The first opening computes the metrics (up to a minute or two for the BERT Model on CPU).
3. **Test page (*3. Test des modèles*, or *Tester les modèles*).** Type a Title and see the 5 top-scored
   Tags of both models side by side. Greyed Tags are below that model's Confidence Threshold, so
   they are not suggested. The first request takes about 20 s while the BERT Model loads.
   A toggle replaces both models' Confidence Threshold with one you choose (slider from 0 to 1).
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

`launcher/Dockerfile` builds the whole app into one image. The trained models are downloaded from
the release at build time, so the app answers as soon as it starts. Build from the repository root:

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

Render sets `PORT` itself. Measured RAM after a prediction: about **530 MB with both models**,
which is more than the free plan's 512 MB, so pick a plan with at least 1 GB. About **275 MB with
the Classic Model only**: add the environment variable `MODELS=classic` (passed to the build as
a build argument) to fit the free plan. Render's disk is wiped at each restart, so a model
trained or downloaded from the training page is lost; the ones baked into the image stay.

## Results

On the test split (441 Posts), each model at its own Confidence Threshold:

| Model | Confidence Threshold | Precision | Coverage | Recall |
| --- | ---: | ---: | ---: | ---: |
| Classic Model | 0.9212 | 87.9% | 43.8% | 24.3% |
| BERT Model | 0.6172 | 82.2% | 47.8% | 23.3% |

The POC needed precision ≥ 85% and Coverage (share of Posts that get at least one Tag) ≥ 50%:
**no model reaches both**. The Classic Model keeps the precision promise; the BERT Model suggests
Tags for more Posts but is less precise on test.

## Project layout

| Path | Contents |
| --- | --- |
| `launcher/launcher.bat`, `launcher/launcher.sh` | Start the app and open the browser |
| `launcher/Dockerfile` | The app in one Docker image, models included (Render deployment) |
| `scripts/app.py` | Starts the API and the web app together |
| `scripts/api.py` | The JSON API (FastAPI); `scripts/jobs.py` runs its trainings and downloads |
| `scripts/` | Data preparation, both models' training, evaluation, and the paths they share (`paths.py`) |
| `ui/` | The web app (Streamlit): one file per page, `api_client.py` for its calls to the API |
| `data/stackoverflow_posts.csv`, `data/stackoverflow_questions.csv` | The old and new raw datasets; `scripts/paths.py` chooses which one is used (today both, merged) and the prepared split is written next to them |
| `models/` | The downloaded or trained models (git-ignored) |
