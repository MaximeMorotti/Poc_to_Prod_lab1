"""Training page: hardware scan, then one card per model, refreshed every second from the API."""

import streamlit as st

import api_client as api

MODELS = {
    "classic": ("Classic Model", "TF-IDF + SVM linéaire calibré"),
    "bert": ("BERT Model", "encodeur fine-tuné — abandonné en l'état : trop lourd pour le plan gratuit de Render "
                           "(environ 530 MB de RAM avec le Classic Model), donc non déployé par défaut"),
}
STATUS_LABELS = {"running": "En cours", "done": "Terminé", "error": "Erreur"}
# What is on disk when no job has run since the API started.
MODEL_LABELS = {
    "present": ":green[✓ Modèle présent]",
    "incomplete": ":red[✗ Modèle incomplet : fichiers manquants ou vides, retéléchargez-le]",
    "absent": "Modèle absent : téléchargez-le ou entraînez-le",
}
BUTTON_LABELS = {
    "train": {True: "Relancer l'entraînement", False: "Lancer l'entraînement"},
    "download": {True: "Retélécharger le modèle", False: "Télécharger le modèle entraîné"},
}


@st.cache_data(show_spinner="Scan matériel en cours...")
def hardware() -> dict:
    return api.scan()


def start(action: str, key: str) -> None:
    st.session_state.pop(f"confirm_{key}", None)
    try:
        result = api.start(action, key)
    except api.ApiError as error:
        st.session_state[f"message_{key}"] = str(error)
        return
    if not result["ok"]:
        st.session_state[f"message_{key}"] = result["message"]


def ask(action: str, key: str, present: bool) -> None:
    """Replacing a model that is already there needs a confirmation."""
    st.session_state.pop(f"message_{key}", None)
    if present:
        st.session_state[f"confirm_{key}"] = action
    else:
        start(action, key)


def show_scan() -> None:
    with st.container(border=True):
        st.subheader("Scan matériel")
        try:
            h = hardware()
        except api.ApiError as error:
            st.error(error)
            return
        st.markdown(f":{'green' if h['gpu'] else 'orange'}-badge[{'GPU' if h['gpu'] else 'CPU'} - {h['device']}]")
        rows = {
            "Appareil": h["device_name"],
            "Mémoire": h["memory"],
            "Variante BERT": h["bert_variant"],
            "Batch size": h["batch_size"],
            "Threads CPU": h["cpu_threads"],
            "Mixed precision": h["mixed_precision"],
        }
        columns = st.columns(3)
        for i, (label, value) in enumerate(rows.items()):
            columns[i % 3].markdown(f"**{label}** : {value}")
        if not h["gpu"]:
            st.caption(
                "Pas de GPU détecté : le BERT Model s'entraînera sur CPU (beaucoup plus long). "
                "Le Classic Model est rapide dans tous les cas."
            )


def model_card(key: str, job: dict, any_running: bool) -> None:
    name, description = MODELS[key]
    present = job["model"] == "present"
    st.subheader(name)
    st.caption(description)

    buttons = st.columns(2)
    for column, action in zip(buttons, ("train", "download")):
        column.button(
            BUTTON_LABELS[action][present],
            key=f"{action}_{key}",
            type="primary" if action == "download" else "secondary",
            disabled=any_running,
            on_click=ask,
            args=(action, key, present),
            width="stretch",
        )

    action = st.session_state.get(f"confirm_{key}")
    if action and not any_running:
        what = "Le réentraîner" if action == "train" else "Le retélécharger"
        st.warning(f"Le modèle est déjà présent. {what} remplacera le modèle actuel. Continuer ?")
        yes, no = st.columns(2)
        yes.button("Confirmer", key=f"yes_{key}", on_click=start, args=(action, key), width="stretch")
        no.button(
            "Annuler", key=f"no_{key}", on_click=st.session_state.pop, args=(f"confirm_{key}", None),
            width="stretch",
        )
    if message := st.session_state.get(f"message_{key}"):
        st.warning(message)

    if job["status"] == "idle":
        label = MODEL_LABELS[job["model"]]
    else:
        label = f"**{STATUS_LABELS[job['status']]}** - {job['progress']:.0%}"
        if job["step"]:
            label += f" - {job['step']}"
    st.progress(min(max(job["progress"], 0.0), 1.0), text=label)
    if job["log"]:
        st.code("\n".join(job["log"]), language=None, height=220)
    if present and job["status"] != "running":
        st.page_link("stats_page.py", label="Voir les statistiques →", icon="📊")


@st.fragment(run_every=1)
def show_jobs() -> None:
    """Only this part reruns every second, like the polling of /api/status."""
    try:
        jobs = api.status()
    except api.ApiError as error:
        st.error(error)
        return
    any_running = any(job["status"] == "running" for job in jobs.values())
    for column, key in zip(st.columns(len(MODELS)), MODELS):
        with column, st.container(border=True):
            model_card(key, jobs[key], any_running)
    if any(job["model"] == "present" for job in jobs.values()):
        st.page_link("test_page.py", label="Tester les modèles →", icon="🏷️")


st.title("Entraînement des modèles")
st.caption(
    "Pas le temps d'entraîner ? « Télécharger le modèle entraîné » récupère le modèle publié sur GitHub. "
    "Si le modèle est déjà présent sur cette machine, inutile de le retélécharger, sauf s'il est corrompu."
)
show_scan()
show_jobs()
