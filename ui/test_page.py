"""Test page: the top 5 Tags of every model, for one Title or for a CSV of Titles (batch mode),
at each model's Confidence Threshold or at one the user chooses."""

import csv
import io

import pandas as pd
import streamlit as st

import api_client as api

MAX_BATCH_TITLES = 10_000  # the API's limit per /predict/batch request
PREVIEW_ROWS = 5
TOP_TAGS = 5

st.title("Stack Overflow Tag Suggestion — Classic vs BERT")

# ---------------------------------------------------------------- Confidence Threshold

with st.container(border=True):
    custom = st.toggle(
        "Choisir mon propre Confidence Threshold",
        help="Désactivé : chaque modèle utilise le Confidence Threshold choisi à son entraînement.",
    )
    threshold = st.slider(
        "Confidence Threshold (appliqué aux deux modèles)",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.01,
        disabled=not custom,
        help="Un tag est suggéré si son score est supérieur ou égal à ce threshold.",
    )
    threshold = threshold if custom else None


def threshold_caption(model: dict) -> str:
    if threshold is None:
        return f"Confidence Threshold du modèle : {model['threshold']:.3f}"
    return f"Confidence Threshold choisi : {model['threshold']:.3f} (celui du modèle : {model['model_threshold']:.3f})"


single, batch = st.tabs(["Une question", "Batch (fichier CSV)"])

# ---------------------------------------------------------------- one Title

with single:
    with st.form("predict"):
        title = st.text_input("Title de la question", placeholder="ex : How do I parse JSON in C#?")
        submitted = st.form_submit_button("Suggérer les tags", type="primary")

    if submitted and title.strip():
        try:
            with st.spinner("Calcul... (la première requête charge le BERT Model : environ 20 s)"):
                models = api.predict(title.strip(), threshold)
        except api.ApiError as error:
            st.error(f"**Erreur :** {error}")
        else:
            for column, model in zip(st.columns(len(models)), models):
                with column, st.container(border=True):
                    st.subheader(model["name"])
                    if model["missing"]:
                        st.caption("Pas encore entraîné.")
                        st.page_link("train_page.py", label="L'entraîner ou le télécharger →")
                        continue
                    st.caption(threshold_caption(model))
                    for tag in model["tags"]:
                        text = f"`{tag['tag']}` {tag['score']:.1%}"
                        if not tag["suggested"]:
                            text = f":gray[{tag['tag']} {tag['score']:.1%} — sous le threshold]"
                        st.progress(tag["score"], text=text)

    st.caption("Les tags grisés sont dans le top 5 mais sous le Confidence Threshold (non suggérés).")

# ---------------------------------------------------------------- batch: a CSV of Titles


def read_csv(file) -> pd.DataFrame:
    """The uploaded CSV, whatever its separator (, ; tab) and encoding (UTF-8 or Latin-1)."""
    raw = file.getvalue()
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            text = raw.decode(encoding)
        except UnicodeDecodeError:
            continue
        try:
            separator = csv.Sniffer().sniff(text[:10_000], delimiters=",;\t").delimiter
        except csv.Error:  # a single column: no separator to find
            separator = ","
        return pd.read_csv(io.StringIO(text), sep=separator, dtype=str)
    raise ValueError("encodage du fichier non reconnu")


def default_column(columns: list[str]) -> int:
    """The column that most likely holds the Titles: 'title', 'question'..., else the first one."""
    for name in ("title", "titre", "question", "questions", "text"):
        for i, column in enumerate(columns):
            if column.strip().lower() == name:
                return i
    return 0


def results_table(data: pd.DataFrame, models: list[dict]) -> pd.DataFrame:
    """The uploaded rows, plus for each model its suggested Tags and its top 5 Tags with their scores."""
    result = data.copy()
    for model in models:
        if model["missing"]:
            continue
        key = model["key"]
        result[f"{key}_suggested_tags"] = [
            ";".join(tag["tag"] for tag in row if tag["suggested"]) for row in model["rows"]
        ]
        for i in range(TOP_TAGS):
            result[f"{key}_tag_{i + 1}"] = [row[i]["tag"] if i < len(row) else "" for row in model["rows"]]
            result[f"{key}_score_{i + 1}"] = [round(row[i]["score"], 4) if i < len(row) else None for row in model["rows"]]
    return result


def preview(titles: list[str], model: dict):
    """The first rows: the question and its top 5 Tags, grayed when under the threshold."""
    rows = model["rows"][:PREVIEW_ROWS]
    columns = [f"Tag {i + 1}" for i in range(TOP_TAGS)]
    table = pd.DataFrame(
        [[tag["tag"] + f" ({tag['score']:.0%})" for tag in row] + [""] * (TOP_TAGS - len(row)) for row in rows],
        columns=columns,
    )
    table.insert(0, "Question", titles[:PREVIEW_ROWS])
    styles = pd.DataFrame("", index=table.index, columns=table.columns)
    for r, row in enumerate(rows):
        for i, tag in enumerate(row):
            if not tag["suggested"]:
                styles.iloc[r, i + 1] = "color: #9a9a9a"
    return table.style.apply(lambda _: styles, axis=None)


with batch:
    upload = st.file_uploader(
        "Déposez un fichier CSV de questions (une question par ligne)",
        type=["csv"],
        help="Une colonne contient les Titles ; le séparateur (, ; tabulation) est détecté automatiquement.",
    )
    if upload is not None:
        try:
            data = read_csv(upload)
        except Exception as error:  # noqa: BLE001 - shown to the user
            st.error(f"**Impossible de lire le CSV :** {error}")
            data = None

        if data is not None and data.empty:
            st.warning("Le fichier ne contient aucune ligne.")
        elif data is not None:
            columns = list(data.columns)
            column = st.selectbox("Colonne des questions", columns, index=default_column(columns))
            data = data[data[column].fillna("").str.strip() != ""].reset_index(drop=True)
            titles = data[column].str.strip().tolist()
            st.caption(f"{len(titles)} questions non vides dans « {column} ».")

            if len(titles) > MAX_BATCH_TITLES:
                st.error(f"Trop de questions : {MAX_BATCH_TITLES} au maximum par fichier.")
            elif titles:
                # Kept across reruns (the download button reruns the page) as long as nothing changed.
                signature = (upload.file_id, column, threshold)
                if st.button(f"Suggérer les tags pour {len(titles)} questions", type="primary"):
                    try:
                        with st.spinner("Calcul... (BERT sur CPU : environ 1 s pour 20 questions)"):
                            models = api.predict_batch(titles, threshold)
                    except api.ApiError as error:
                        st.error(f"**Erreur :** {error}")
                    else:
                        st.session_state.batch = (signature, titles, models, results_table(data, models))

                stored = st.session_state.get("batch")
                if stored and stored[0] == signature:
                    _, titles, models, result = stored
                    st.download_button(
                        "Télécharger les résultats (CSV)",
                        result.to_csv(index=False).encode("utf-8-sig"),
                        file_name=upload.name.removesuffix(".csv") + "_tags.csv",
                        mime="text/csv",
                        icon=":material/download:",
                    )
                    for model in models:
                        st.subheader(model["name"])
                        if model["missing"]:
                            st.caption("Pas encore entraîné.")
                            st.page_link("train_page.py", label="L'entraîner ou le télécharger →")
                            continue
                        st.caption(threshold_caption(model) + f" — {PREVIEW_ROWS} premières lignes sur {len(titles)}")
                        st.dataframe(preview(titles, model), hide_index=True, width="stretch")
                    st.caption(
                        "En gris : dans le top 5 mais sous le Confidence Threshold. Le CSV contient, pour chaque "
                        "modèle, les tags suggérés (`<modèle>_suggested_tags`, séparés par `;`) et le top 5 avec "
                        "les scores (`<modèle>_tag_1..5`, `<modèle>_score_1..5`)."
                    )
