# Stack Overflow Tag Suggestion — POC

Reads the Title of a Stack Overflow Post and returns a **Tag Suggestion**: at most 5 Tags, each
with a confidence score. The list is empty when no Tag reaches the model's **Confidence
Threshold**. Two models answer: the **Classic Model** (TF-IDF + calibrated linear SVM), tuned so
that 85% of suggested Tags are correct, and the **BERT Model** (a light 3-layer encoder, fine-tuned
on Titles), which suggests Tags for more Posts with a lower target, 75%. Terms are defined in
[CONTEXT.md](CONTEXT.md).

Render serves the models, GitHub Actions trains them, and an Administrator publishes them with buttons:
[docs/workflow.md](docs/workflow.md) (in French) shows how it all fits together, with diagrams.

## Start the app

- **Windows:** double-click **`launcher/launcher.bat`**.
- **macOS / Linux:** run `./launcher/launcher.sh` from a terminal.

The launcher installs [uv](https://docs.astral.sh/uv/) if it is missing, installs Python and the
dependencies on the first run (a few minutes), starts the app and opens
<http://127.0.0.1:8501> in your browser. Close the window (or `Ctrl+C`) to stop the app. The first
time, [get the models](#get-or-train-the-models) too.

The app is two servers: a **FastAPI** JSON API on <http://127.0.0.1:8000> (it loads the models
and signs the Administrators in) and a **Streamlit** web app on <http://127.0.0.1:8501> that only
calls that API. Without the launcher, from the repository root: `uv run scripts/app.py` starts
both (add `--open` to open the browser). They can also run separately:
`uv run scripts/api.py` and `uv run streamlit run ui/app.py`; set `TAG_API_URL` to point the
web app at an API running elsewhere.

## Use the app

1. **Test page (*Test des modèles*, the home page).** Choose the Classic Model (the default) or the
   BERT Model from its precision, Precision Target, Coverage and training date, then type a Title: only
   that model answers, with its 5 top-scored Tags. Greyed Tags are below its Confidence Threshold, so
   they are not suggested. The first request after a change of model loads it: a few seconds. A link
   downloads the file of each model (`GET /api/models/<model>/download`, 5 per minute and visitor).
   Opening a `.joblib` file can run code: only open one you trust.
   A toggle replaces the model's Confidence Threshold with one you choose (slider from 0 to 1).
   The *Batch (fichier CSV)* tab takes a CSV of questions (drag and drop, `,` `;` or tab separated,
   up to 1 000 rows): it shows the chosen model's top 5 Tags for the first 5 questions and downloads
   the whole result as a CSV (`<model>_suggested_tags`, `<model>_tag_1..5`, `<model>_score_1..5`).
   API side: `POST /predict` takes `title`, `POST /predict/batch` takes `titles`; both accept `model`
   (`classic` by default, or `bert`) and `threshold`. An unknown model is refused with a 400, a model
   that is not on the server with a 503.
2. **Statistics page (*Statistiques*).** Each present model's Confidence Threshold, precision,
   Coverage and recall on the validation and test splits, a chart of precision and Coverage at every
   threshold, and its training history. Everything is read from the report saved with the model, so
   opening the page loads no model.
3. **Admin page (*Administration*).** Administrators [sign in with GitHub](#sign-in-of-the-administrators)
   there, then [start a training](#train-from-the-admin-page) and see the state of the last ones,
   [choose a weekly or monthly training](#train-every-week-or-every-month), compare each
   model's Candidates with its Published Version, publish one, or go back to the previous version: see [Publish a Model Version](#publish-a-model-version).
4. **API (<http://127.0.0.1:8000/docs>).** Every endpoint, documented and callable from the
   browser. One visitor may send 30 `/predict` and 5 `/predict/batch` requests per minute, from the web
   app or directly; beyond that the API answers 429 and says when to try again.

### Get or train the models

On your machine, the app serves the files of `models/`. From the repository root:

```sh
uv run scripts/download.py classic bert         # the Published Version of each model
```

To train them yourself instead (a running app loads the new model by itself):

```sh
uv run scripts/prepare_data.py                  # once: the split both models use
uv run scripts/train_classic.py                 # about a minute
uv run --group train scripts/train_bert.py      # CPU only, about 7 minutes
```

Training also measures the model and saves its results next to it (`models/*.report.json`);
`download.py` downloads them with the model. For a model that has no report, or whose file was replaced
since, `uv run scripts/report.py classic bert` writes it.

One model is in memory at a time: asking for the other one releases it. Set the environment variable
`MAX_LOADED_MODELS=2` to keep both, on a server with enough RAM. Requests for Tag Suggestions are
computed one at a time; beyond 10 waiting, the API answers 503.

Serving the BERT Model needs neither torch nor transformers; training it does. They are in the
`train` dependency group, left out of the default install and of the Docker image.

### Sign-in of the Administrators

Administrators sign in with their GitHub account. The API checks every `/api/admin/*` request
itself: a signed cookie, valid for one hour, and an allowlist read again at each request.

1. Create an OAuth app on GitHub (*Settings → Developer settings → OAuth Apps*). Its
   *Authorization callback URL* is `https://<your-service>.onrender.com/api/auth/callback`, or
   `http://127.0.0.1:8000/api/auth/callback` to sign in locally (an OAuth app has one callback: create
   one app for each).
2. Set these environment variables (on Render: *Environment*), never in the repository:

| Variable | Value |
| --- | --- |
| `GITHUB_CLIENT_ID` | The OAuth app's client ID |
| `GITHUB_CLIENT_SECRET` | Its client secret |
| `SESSION_SECRET` | At least 32 random characters: `python -c "import secrets; print(secrets.token_urlsafe(48))"` |
| `ADMIN_ALLOWLIST` | The accepted GitHub accounts, separated by commas: `MaximeMorotti` |

If one is missing, nobody can sign in, the admin routes stay closed and the rest of the app works.
Removing an account from the allowlist ends its access at its next request (on Render, changing the
variable restarts the app). Signing out deletes the browser's cookie; changing
`SESSION_SECRET` signs everybody out.

### Publish a Model Version

Online, the app follows the **registry**: `registry.json`, alone on the `registry` branch of this
repository, so changing it deploys nothing and each change is a commit. It lists the Model Versions with
their SHA-256 fingerprints and metrics, and names the published and previous version of each model. It also holds the frequency of the trainings. Each
Model Version's files (model and report) are in the GitHub release named after it.

| Variable | Value |
| --- | --- |
| `MODEL_REGISTRY` | The repository holding the registry: `MaximeMorotti/Poc_to_Prod_lab1`, already set in the Docker image. Empty: the app serves the files of `models/` |
| `GITHUB_TOKEN` | Needed to publish: a fine-grained token limited to that repository, with the *Contents* permission, read and write, and to start trainings, *Actions*, read and write. Without it the app only reads the registry |

- **Publish, go back:** buttons on the admin page, or `POST /api/admin/publish` and
  `/api/admin/rollback`. The version is downloaded, checked against its fingerprint and loaded *before*
  the registry changes: if anything fails, the version in service stays.
- **Below its Precision Target,** a version is published only with an explicit confirmation, which the
  API requires too (`confirm_below_target`).
- **Two changes at once:** GitHub refuses a write based on an outdated registry; the app then applies its
  change to the new one.
- **GitHub unavailable:** the app keeps serving the last known versions; only publishing is refused. It
  reads the registry again at start and every 5 minutes, and repairs its files then. If it restarts on
  Render while GitHub is down, the last known versions are those of the image, built at the last deployment.

### Train from the admin page

An Administrator chooses the Classic Model, the BERT Model or both and clicks *Lancer l'entraînement*
(`POST /api/admin/trainings`). The app only asks GitHub to run `.github/workflows/train.yml`, with the code
of `main`: one job per model prepares the Posts, trains, evaluates, then adds the result to the registry as
a **Candidate**, with its report in its release (metrics on validation and test, settings, history of the
epochs). Nothing is published. The page lists the last 5 trainings, running, succeeded or failed, with a link to
their run.

Before adding a Candidate, the job checks it (`scripts/register.py`):

| Check | If it fails |
| --- | --- |
| Precision on test, against the model's Precision Target | The Candidate is kept, flagged in the run and on the admin page |
| File size: 75 MB at most for the Classic Model, 30 MB for the BERT Model | The training fails |
| NumPy scores of the BERT Model, at most 0.02 away from the torch model's | The training fails |

A training that fails changes neither the registry nor the Published Versions. When both models are trained
and one fails, the other still becomes a Candidate, and the run is shown as failed.

GitHub starts a workflow by button only if it is on the default branch. On `production-workflow`, pushing a
change of `train.yml` runs it for both models instead, Candidates included.

#### Train every week or every month

On the admin page, an Administrator chooses *Hebdomadaire*, *Mensuel* or *Aucun* (the default), or calls
`PUT /api/admin/schedule`. The choice and the date of the next training are in the registry, so they
survive a restart; the page shows both. The first training comes one week or one month after the choice.
Trainings started by the button do not move that date.

Every day at 3:23 UTC, `.github/workflows/schedule.yml` reads the registry (`scripts/scheduled_training.py`). Before the
date, or without a frequency, it stops there. On the date, it starts `train.yml` for both models, then
writes the next date. The results are Candidates: nothing is published. A training that GitHub refuses to
start is tried again the next day; one that GitHub started without confirming it may run twice, which only adds
Candidates. One that starts and then fails is not tried again before the next date: use the button. If GitHub runs the check late, the training starts late too.

- **Default branch only:** GitHub runs schedules only from `main`. On `production-workflow`, pushing a change of
  `schedule.yml` runs the check once.
- **Disabled after 60 days:** in a public repository, GitHub disables the scheduled workflows when the
  repository has had no activity for 60 days. Nothing is trained any more, and the admin page warns that the
  planned date has passed. To enable it again: on GitHub, *Actions → Schedule → Enable workflow*, or
  `gh workflow enable schedule.yml`. The next daily check then starts one training, however many were missed. The
  button *Lancer l'entraînement* does not depend on the schedule.

#### Candidates from your machine, or another registry

Training on your machine creates no Model Version by itself. To make a Candidate of the models in
`models/` (it creates a public release):

```sh
GITHUB_TOKEN=$(gh auth token) uv run scripts/register.py classic bert
```

To start a registry in another repository, create the branch once, with no other file so that it runs no
workflow, then register the first versions with `--publish`:

```sh
blob=$(echo '{"versions": {}, "models": {}}' | git hash-object -w --stdin)
tree=$(printf '100644 blob %s\tregistry.json\n' "$blob" | git mktree)
git push origin "$(git commit-tree "$tree" -m 'Empty registry'):refs/heads/registry"
```

## Tests

```sh
uv run pytest
```

They call the API over HTTP, with a fake GitHub (`tests/fake_github.py`) and two tiny models
(`tests/small_models.py`). GitHub Actions
runs them at every push (`.github/workflows/tests.yml`).

## Deploy with Docker (Render)

`launcher/Dockerfile` builds the whole app into one image. The Published Versions are downloaded at
build time, so the app can start without GitHub; at start it downloads what was published since. Build
from the repository root:

```sh
docker build -f launcher/Dockerfile -t tag-suggestion .
docker run -p 8501:8501 tag-suggestion          # then open http://127.0.0.1:8501
```

One port is exposed, `$PORT` (8501 by default), behind a reverse proxy (Caddy, `launcher/Caddyfile`):
`/` is the web app, and `/docs`, `/openapi.json`, `/api/*` and `/predict` are the API. So on Render the
API's documentation is at `https://<your-service>.onrender.com/docs`.

### A new deployment on Render

The online deployment and its check are still to be done (issue #20); so far the journey was only
[rehearsed in the image](#measured-in-the-image).

1. **Merge into `main`.** GitHub starts trainings, by button or by schedule, only from the default branch.
2. **Create the service** on [Render](https://render.com): *New → Web Service*, pick this repository, then set
   the [service settings](#service-settings) below. The service gets its address: `https://<your-service>.onrender.com`.
3. **Create the OAuth app** with that address: see [Sign-in of the Administrators](#sign-in-of-the-administrators).
4. **Create the token:** on GitHub, *Settings → Developer settings → Personal access tokens → Fine-grained tokens*.
   Choose *Only select repositories* and this repository alone, then the permissions of
   [`GITHUB_TOKEN`](#publish-a-model-version). Replace it before its expiration date: GitHub refuses an expired
   token even for reading, so the app would stop following the registry, and after a restart it would serve the
   versions of the last deployment. Removing the variable is better than leaving an expired token.
5. **Set the [environment variables](#environment-variables)** on Render. Saving them restarts the app.
6. **[Check the deployment](#check-a-deployment).**

#### Service settings

| Setting | Value |
| --- | --- |
| Branch | `main` |
| Instance Type | Free |
| Language | Docker |
| Dockerfile Path | `./launcher/Dockerfile` |
| Docker Build Context Directory | `.` |
| Health Check Path | `/_stcore/health` |

#### Environment variables

| Variable | Secret | Without it |
| --- | --- | --- |
| `GITHUB_CLIENT_ID` | no | Nobody can sign in |
| `GITHUB_CLIENT_SECRET` | **yes** | Nobody can sign in |
| `SESSION_SECRET` | **yes** | Nobody can sign in |
| `ADMIN_ALLOWLIST` | no | Nobody can sign in |
| `GITHUB_TOKEN` | **yes** | No publication, no training |
| `MODEL_REGISTRY` | no | Already set in the image; change it only for a registry in another repository |
| `MAX_LOADED_MODELS` | no | One model in memory: leave it out on the free plan |

Their values are described in [Sign-in of the Administrators](#sign-in-of-the-administrators),
[Publish a Model Version](#publish-a-model-version) and [Get or train the models](#get-or-train-the-models). Render sets `PORT` itself, and the workflows need no secret:
GitHub gives them a token for each run. Secrets live only in Render's settings. Render also passes these
variables to the Docker build: never declare one as an `ARG` in the Dockerfile, it could stay in the image.

#### Check a deployment

On `https://<your-service>.onrender.com`:

1. Without signing in, `/api/admin/registry` answers 401 (503: a sign-in variable is missing, or
   `SESSION_SECRET` is shorter than 32 characters).
2. On *Administration*, sign in with an account of the allowlist.
3. Start a training of both models, and wait until it has succeeded (about 5 minutes): two new Candidates appear.
4. Publish a Candidate of each model, then get a Tag Suggestion from each one on *Test des modèles*.
5. Go back to the previous version of each model, and get a Tag Suggestion again.
6. On Render, the service's *Events* show no "Ran out of memory" during these steps.

#### What to expect from the free plan

- **Sleep:** after 15 minutes without a visitor Render stops the app; the next visit starts it again, in about a
  minute.
- **Deployments:** each push on `main` deploys again. Trainings and publications do not: they only write to
  releases and to the `registry` branch.

### Measured in the image

The **free plan (512 MB) is enough to serve both models**, one in memory
at a time. Measured in the image (1.35 GB on disk) limited to 512 MB, alternating the models, with the
test and statistics pages open in a browser:

| | 1 CPU | 0.1 CPU (free plan) |
| --- | ---: | ---: |
| Start | 2 s | 35 s |
| Test page, first opening | 2 s | 10 s |
| Statistics page, first opening | 2 s | 12 s |
| `/predict` after a change of model | 0.2-0.3 s | 2.4-3.1 s |
| `/predict`, median, Classic Model / BERT Model | 28 / 30 ms | 205 / 100 ms |
| `/predict/batch`, 1,000 Titles, Classic Model / BERT Model | 0.2 / 9 s | 1.8 / 103 s |
| Peak RAM over these steps, file cache included | 452 MB | 456 MB |

The peak also covers the largest batch accepted: 1,000 Titles of 1,000 characters. Nothing was stopped
and no request failed. These figures are for the default setting; keeping both models in memory
(`MAX_LOADED_MODELS=2`) was not measured.

Publishing was measured in the same limits, with a fake GitHub on the same machine, so almost no download
time, and no page open in a browser. The new version replaces the old one in memory, never next to it:

| | 1 CPU | 0.1 CPU |
| --- | ---: | ---: |
| Start on an empty disk, both versions downloaded | 8 s | 53 s |
| Publish a Candidate | 1.5-3.6 s | 6-7 s |
| Go back to the previous version | 0.4 s | 4-5 s |
| Slowest prediction meanwhile | 0.6 s | 6.9 s |

Every prediction was answered and nothing was stopped. The container reached its 512 MB, but with the
cache of the downloaded files, which the system takes back when it needs room.

The whole journey was also rehearsed in the image, with the same limits (512 MB, 0.1 CPU), the real model files and
a fake GitHub (issue #20): sign-in, start of a training, publication of both models, Tag Suggestions and a
batch of 1,000 Titles with each, then the return to the previous versions. Every request succeeded and the
system stopped nothing for lack of memory. The training itself was simulated, and no page was open in a browser.

The image sets `OPENBLAS_NUM_THREADS=1`: otherwise NumPy starts one thread per core of the host,
and `/predict` took 396 ms on 1 CPU with both models. On the free plan, keep the BERT Model's batches
small: other predictions wait for them.

No training runs on Render, only on GitHub Actions: in a container limited to 512 MB, even the Classic Model's ran out of memory
and stopped the whole app (issue #12).

Render's disk is wiped at each restart: only the versions baked into the image stay, and the app
downloads the Published Versions again if they are more recent.

## Results

Both models are trained on the new dataset (`data/stackoverflow_questions.csv`: 3,589 Posts
kept, 187 Tags in the Tag Vocabulary, split 2871/359/359). On its test split (359 Posts), each at
its own Confidence Threshold tuned on validation (`uv run scripts/compare.py`):

| Model | Confidence Threshold | Precision (target) | Coverage | Recall |
| --- | ---: | ---: | ---: | ---: |
| Classic Model | 0.5451 | 87.5% (85%) | 43.7% | 29.0% |
| BERT Model | 0.6819 | 78.2% (75%) | 56.5% | 32.6% |

The POC needs a model that reaches its Precision Target and a Coverage (share of Posts that get at
least one Tag) ≥ 50%: **the BERT Model reaches both, so the POC succeeds**. The Classic Model keeps
the stricter precision promise but misses the Coverage Target. The BERT Model's target was lowered
to 75% after the study below (issue #13): at 85%, no model reaches both. With 359 Posts, precision
is measured to a few points.

### The light BERT Model (issue #14)

A pretrained 3-layer encoder (`paraphrase-MiniLM-L3-v2`), its token vocabulary reduced from 30,522
to 14,015 tokens, is fine-tuned with one sigmoid output per Tag. Training stopped after 10 epochs
and kept the 5th, the best validation Coverage. Its Confidence Threshold is tuned for 80% precision
on validation, to absorb the drop from validation to test seen in issue #10.

`scripts/light_bert.py` serves it with NumPy and SciPy alone. On the validation Titles its scores
differ from the trained torch model's by 0.00076 at most; training stops without saving above 0.02.

The file is 19 MB, loads in 0.15 s and scores a Title in 7 ms (median, on a laptop CPU), against
24 ms for the Classic Model.

### How the Classic Model was chosen

Each setting is scored by its validation Coverage at the Precision Target; the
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
(precision ±2.3 points).

### Deep learning study: can a light model replace the former BERT Model? (issue #10)

This study came before the light BERT Model above. "BERT Model" here means the former one (about
400 MB, served with torch), and the Precision Target was 85% for every model. Its scripts were
removed; they remain in the Git history (`587f3bd`).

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
study.

The former BERT Model was abandoned (issue #11): too costly in production, and 82.2% precision on
the old dataset's test split. It remains in the Git history and the `models-v4` release.

## Project layout

| Path | Contents |
| --- | --- |
| `launcher/launcher.bat`, `launcher/launcher.sh` | Start the app and open the browser |
| `launcher/Dockerfile`, `launcher/Caddyfile` | The app in one Docker image, models included (Render deployment), and its reverse proxy |
| `scripts/app.py` | Starts the API and the web app together |
| `scripts/api.py` | The JSON API (FastAPI); `scripts/auth.py` holds the sign-in and the guard of the admin routes, `scripts/rate_limit.py` the limit on requests for Tag Suggestions |
| `scripts/model_store.py` | The models in memory: loads the requested one, releases the other |
| `scripts/published.py` | The versions in service: follows the registry, publishes, goes back |
| `scripts/registry.py`, `scripts/github.py` | The registry and its rules; the calls to GitHub |
| `scripts/register.py` | Makes a Candidate of a trained model: a release and a line in the registry |
| `scripts/trainings.py`, `.github/workflows/train.yml` | Starts and lists the trainings; the workflow that runs them on GitHub Actions |
| `scripts/scheduled_training.py`, `.github/workflows/schedule.yml` | Every day, starts the planned training if its date has come |
| `scripts/report.py` | The results of a trained model, saved next to it |
| `scripts/download.py` | Downloads the Published Versions |
| `scripts/` | Data preparation, both models' training, evaluation, and the paths they share (`paths.py`) |
| `scripts/light_bert.py` | The BERT Model's inference in NumPy: tokenizer, encoder and file format |
| `ui/` | The web app (Streamlit): one file per page, `api_client.py` for its calls to the API |
| `docs/workflow.md` | How serving, training and publishing fit together, and the weekly collection of Posts, not built |
| `tests/`, `.github/workflows/tests.yml` | The automatic tests, run at every push, through the HTTP API and the scripts the CI runs |
| `data/stackoverflow_posts.csv`, `data/stackoverflow_questions.csv` | The old and new raw datasets; `scripts/paths.py` chooses which one is used (today the new one) and the prepared split is written next to them |
| `models/` | The downloaded or trained models and their reports (git-ignored) |
