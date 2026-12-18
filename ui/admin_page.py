"""Admin page: sign-in with GitHub, then the trainings (start one, see the last ones, choose how
often the CI starts one) and the Model Versions: compare the Candidates with the Published Version,
publish one, or go back to the previous version. The API decides who is an Administrator and checks
every change; this page only shows them."""

from datetime import UTC, date, datetime

import pandas as pd
import streamlit as st

import api_client as api

SIGN_OUT_URL = f"{api.PUBLIC_API_URL}/api/auth/logout"
SIGN_IN_ERRORS = {
    "not_allowed": "Ce compte GitHub n'est pas autorisé à administrer les modèles.",
    "not_configured": "La connexion n'est pas configurée sur ce serveur.",
    "failed": "La connexion avec GitHub n'a pas abouti. Réessayez.",
}


def same_tab_link(label: str, url: str) -> None:
    """A link to the API's sign-in routes. st.link_button would open another tab."""
    st.markdown(f'<a href="{url}" target="_self">{label}</a>', unsafe_allow_html=True)


GITHUB_LINK = st.column_config.LinkColumn(display_text="Voir sur GitHub")

# ---------------------------------------------------------------- Model Versions


def pct(value: float | None) -> str:
    return "-" if value is None else f"{value:.1%}"


def comparison(model: dict) -> pd.DataFrame:
    """The Published Version first, then the Candidates, the most recent first."""
    previous = (model["previous"] or {}).get("id")
    rows = []
    for version in filter(None, [model["published"], *model["candidates"]]):
        test = version["metrics"]["test"]
        is_published = version is model["published"]
        rows.append({
            "Version": version["id"],
            "État": "Publiée" if is_published else "Précédente" if version["id"] == previous else "Candidate",
            "Entraînée le": datetime.fromisoformat(version["trained_at"]).strftime("%d/%m/%Y %H:%M"),
            "Précision (validation)": pct(version["metrics"]["validation"]["precision"]),
            "Précision (test)": pct(test["precision"]),
            "Precision Target": "⚠️ manqué" if version["below_target"] else "✓ atteint",
            "Coverage (test)": pct(test["coverage"]),
            "Recall (test)": pct(test["recall"]),
            "Confidence Threshold": f"{version['threshold']:.4f}",
            "Réglages et historique": version["url"],
        })
    return pd.DataFrame(rows)


def change(action, *args, done: str, doing: str = "Vérification et mise en service...") -> None:
    """Ask the API for the change, then show the page again with its result."""
    try:
        with st.spinner(doing):
            action(*args)
    except api.ApiError as error:
        st.session_state.admin_message = ("error", str(error))
    else:
        st.session_state.admin_message = ("success", done)
    st.rerun()


def publish_form(key: str, model: dict) -> None:
    candidates = {version["id"]: version for version in model["candidates"]}
    if not candidates:
        st.caption("Aucun Candidate à publier.")
        return
    chosen = st.selectbox("Candidate à publier", list(candidates), key=f"candidate_{key}")
    confirmed = True
    if candidates[chosen]["below_target"]:
        precision = pct(candidates[chosen]["metrics"]["test"]["precision"])
        st.warning(f"Cette version est sous le Precision Target : {precision} au lieu de {model['precision_target']:.0%}.")
        confirmed = st.checkbox("Je confirme vouloir la publier quand même", key=f"confirm_{key}_{chosen}")
    if st.button("Publier", key=f"publish_{key}", type="primary", disabled=not confirmed):
        change(api.publish, chosen, candidates[chosen]["below_target"], done=f"Version {chosen} publiée.")


def model_versions(key: str, model: dict) -> None:
    with st.container(border=True):
        st.subheader(model["name"])
        st.caption(f"Precision Target : {model['precision_target']:.0%}")
        if model["problem"]:
            st.error(f"{model['problem']}. Version en service : {model['serving'] or 'aucune'}.")
        table = comparison(model)
        if table.empty:
            st.info("Aucune version dans le registre.")
            return
        st.dataframe(table, hide_index=True, width="stretch", column_config={"Réglages et historique": GITHUB_LINK})
        publish_form(key, model)
        if model["previous"]:
            previous = model["previous"]["id"]
            if model["previous"]["below_target"]:
                st.caption("⚠️ La version précédente est sous le Precision Target.")
            if st.button(f"Revenir à la version précédente ({previous})", key=f"rollback_{key}"):
                change(api.roll_back, previous, done=f"Retour à la version {previous}.")


def message_of_last_change() -> None:
    if "admin_message" in st.session_state:
        kind, text = st.session_state.pop("admin_message")
        (st.success if kind == "success" else st.error)(text)


def versions_section(state: dict) -> None:
    st.header("Versions des modèles")
    for key, model in state["models"].items():
        model_versions(key, model)


# ---------------------------------------------------------------- trainings

MODEL_NAMES = {"classic": "Classic Model", "bert": "BERT Model"}
MODEL_CHOICES = {**{name: [key] for key, name in MODEL_NAMES.items()}, "Les deux": list(MODEL_NAMES)}
TRAINING_STATES = {"running": "⏳ En cours", "succeeded": "✓ Réussi", "failed": "✗ Échec"}


def trainings_section() -> None:
    st.header("Entraînements")
    st.caption("GitHub Actions entraîne et évalue. Chaque modèle entraîné devient un Candidate : rien n'est publié.")
    chosen = st.radio("Modèle à entraîner", list(MODEL_CHOICES), horizontal=True)
    start, refresh = st.columns(2)
    if start.button("Lancer l'entraînement", type="primary"):
        change(
            api.train, MODEL_CHOICES[chosen],
            done=f"Entraînement demandé ({chosen}). Il apparaît dans la liste après quelques secondes : actualisez.",
            doing="Demande à GitHub...",
        )  # fmt: skip
    refresh.button("Actualiser")  # any click shows the page again, with the state read again
    try:
        trainings = api.trainings()
    except api.ApiError as error:
        st.warning(str(error))
        return
    if not trainings:
        st.info("Aucun entraînement pour le moment.")
        return
    rows = [
        {
            "Modèles": ", ".join(MODEL_NAMES[key] for key in training["models"]) or "-",
            "État": TRAINING_STATES[training["state"]],
            "Lancé le (UTC)": datetime.fromisoformat(training["started_at"]).strftime("%d/%m/%Y %H:%M"),
            "Exécution": training["url"],
        }
        for training in trainings
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={"Exécution": GITHUB_LINK})
    if any(len(training["models"]) > 1 and training["state"] == "failed" for training in trainings):
        st.caption("Quand un des deux modèles échoue, l'autre devient quand même un Candidate.")


FREQUENCIES = {"none": "Aucun", "weekly": "Hebdomadaire", "monthly": "Mensuel"}


def schedule_section(schedule: dict) -> None:
    st.header("Entraînement planifié")
    current, planned = schedule["frequency"], schedule["next_training"]
    if planned is None:
        st.write("Aucun entraînement n'est prévu.")
    else:
        day = date.fromisoformat(planned)
        st.write(f"Fréquence : **{FREQUENCIES[current]}**. Prochain entraînement prévu le **{day:%d/%m/%Y}**.")
        if day < datetime.now(UTC).date():
            st.warning(
                "Cette date est passée : l'entraînement n'a pas démarré, ou GitHub ne l'a pas confirmé. GitHub désactive les planifications après "
                "60 jours sans activité dans le dépôt : vérifiez le workflow « Schedule » dans l'onglet Actions."
            )
    st.caption("Les deux modèles sont entraînés et deviennent des Candidates : rien n'est publié.")
    options = list(FREQUENCIES)
    chosen = st.radio(
        "Entraînement automatique", options, index=options.index(current), format_func=FREQUENCIES.get, horizontal=True
    )
    if st.button("Enregistrer la fréquence", disabled=chosen == current):
        change(api.choose_frequency, chosen, done=f"Choix enregistré : {FREQUENCIES[chosen]}.", doing="Enregistrement...")


# ---------------------------------------------------------------- page


def registry_sections() -> None:
    """What the registry holds: the trainings' frequency and the Model Versions."""
    try:
        state = api.registry()
    except api.ApiError as error:
        st.warning(str(error))
        return
    if state["problem"]:
        st.warning(f"{state['problem']}. Dernier état connu :")
    schedule_section(state["schedule"])
    versions_section(state)


st.title("Administration")
if message := SIGN_IN_ERRORS.get(st.query_params.get("error", "")):
    st.error(message)
try:
    login = api.admin_login()
except api.ApiError as error:
    st.warning(str(error))
    # An account removed from the allowlist is still signed in: let it leave, to use another one.
    if api.has_session():
        same_tab_link("Se déconnecter", SIGN_OUT_URL)
else:
    if login is None:
        st.write("Réservé aux Administrators : les modèles se testent sans compte.")
        same_tab_link("Se connecter avec GitHub", f"{api.PUBLIC_API_URL}/api/auth/login")
    else:
        st.success(f"Connecté en tant que **{login}**.")
        same_tab_link("Se déconnecter", SIGN_OUT_URL)
        message_of_last_change()
        trainings_section()
        registry_sections()
