# Stack Overflow Tag Suggestion — POC

Reads the Title of a Stack Overflow Post and returns a **Tag Suggestion**: at most 5 Tags from the
**Tag Vocabulary**, each with a confidence score, sorted by descending score. The list is empty when
no Tag reaches the model's **Confidence Threshold**, which is tuned so that 85% of suggested Tags
are correct (the **Precision Target**). Terms are defined in [CONTEXT.md](CONTEXT.md).

## Quickstart

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/):

   ```powershell
   # Windows
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

   ```sh
   # macOS / Linux
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. Create the virtual environment (Python 3.13, pinned dependencies, CPU build of torch):

   ```sh
   uv sync
   ```

3. Prepare the data — regroups the CSV into Posts, builds the Tag Vocabulary (Tags on at least
   10 Posts), drops Posts left with no Tag, and saves a fixed 80/10/10 split by Post in `data/`:

   ```sh
   uv run prepare_data.py
   ```

4. Train the Classic Model — fits on the train split, tunes the Confidence Threshold on the
   validation split, and saves the model to `models/classic_model.joblib`:

   ```sh
   uv run train_classic.py
   ```

5. Evaluate on the test split — prints the Confidence Threshold, precision, Coverage, recall and
   example Tag Suggestions:

   ```sh
   uv run evaluate.py --model classic
   ```

6. Ask for a Tag Suggestion:

   ```sh
   uv run predict.py "How do I parse JSON in C#?" --model classic
   ```

Check which hardware the BERT Model will train on — prints the device (CUDA → Intel XPU →
Apple MPS → CPU), the BERT variant (`bert-base-uncased` on CUDA, `distilbert-base-uncased`
otherwise), the batch size (from GPU memory or RAM), the CPU thread count and mixed precision:

```sh
uv run hardware_scan.py
```

Train the BERT Model — prints the hardware scan's choices, fine-tunes the chosen variant as a
multi-label classifier on Titles truncated to 32 tokens for 4 epochs, keeps the epoch with the
highest validation Coverage at the Precision Target, and saves it with its Confidence Threshold and
Tag Vocabulary to `models/bert_model/` (the first run downloads the pretrained weights from Hugging
Face). Then evaluate it and ask it for Tag Suggestions like the Classic Model:

```sh
uv run train_bert.py
uv run evaluate.py --model bert
uv run predict.py "How do I parse JSON in C#?" --model bert
```

`data/`, `models/` and `.venv/` are git-ignored; they are recreated by the steps above.

## Code map

| File | Role |
| --- | --- |
| `prepare_data.py` | Posts, Tag Vocabulary and the shared split |
| `suggestion.py` | The Tag Suggestion contract shared by every model |
| `evaluation.py` | Confidence Threshold tuning, precision, Coverage and recall |
| `train_classic.py` | Classic Model: TF-IDF word 1–2-grams + char 3–5-grams, one-vs-rest logistic regression |
| `hardware_scan.py` | Device, BERT variant, batch size, threads and mixed precision for BERT Model training |
| `train_bert.py` | BERT Model: fine-tuned BERT-family encoder with one sigmoid output per Tag |
| `evaluate.py` | Test-split report for a trained model |
| `predict.py` | Command-line Tag Suggestion |
