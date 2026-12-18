"""Statistics page: each present model's metrics on validation and test, its training report and charts."""

from datetime import datetime

import altair as alt
import pandas as pd
import streamlit as st

import api_client as api

NAMES = {"classic": "Classic Model", "bert": "BERT Model"}
COLORS = {"Précision": "#257de0", "Coverage": "#f47230", "Train loss": "#6a4ce2", "Coverage validation": "#f47230"}
SETTING_LABELS = {
    "features": "Features", "classifier": "Classifieur", "C": "Régularisation C", "class_weight": "Poids des classes",
    "bert_variant": "Variante BERT", "batch_size": "Batch size", "mixed_precision": "Mixed precision",
    "max_epochs": "Epochs max", "patience": "Patience (early stopping)", "learning_rate": "Learning rate",
    "max_title_tokens": "Tokens max par Title",
}


def pct(value) -> str:
    return "-" if value is None or value != value else f"{value:.1%}"


def duration(seconds: float) -> str:
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes} min {rest} s" if minutes else f"{rest} s"


# ---------------------------------------------------------------- charts


def line_chart(points: pd.DataFrame, x: str, x_title: str, y_format: str, *, percent: bool, extra=()) -> alt.LayerChart:
    """points: long format with columns x, 'series', 'value'. Hovering shows every series at the nearest x."""
    nearest = alt.selection_point(nearest=True, on="pointerover", fields=[x], empty=False)
    series = sorted(points["series"].unique())
    color = alt.Color(
        "series:N", title=None, legend=alt.Legend(orient="top") if len(series) > 1 else None,
        scale=alt.Scale(domain=series, range=[COLORS[s] for s in series]),
    )
    y = alt.Y("value:Q", title=None, axis=alt.Axis(format=y_format),
              scale=alt.Scale(domain=[0, 1]) if percent else alt.Scale(zero=False))
    base = alt.Chart(points).encode(x=alt.X(f"{x}:Q", title=x_title), y=y, color=color)
    lines = base.mark_line(strokeWidth=2)
    dots = base.mark_point(filled=True, size=60).encode(
        opacity=alt.condition(nearest, alt.value(1), alt.value(0)),
        tooltip=[alt.Tooltip(f"{x}:Q", title=x_title), alt.Tooltip("series:N", title="Série"),
                 alt.Tooltip("value:Q", title="Valeur", format=y_format)],
    ).add_params(nearest)
    cross = alt.Chart(points).mark_rule(color="gray").encode(x=f"{x}:Q").transform_filter(nearest)
    return alt.layer(lines, cross, dots, *extra).properties(height=260)


def h_rule(at: float, label: str) -> alt.LayerChart:
    data = alt.Chart(pd.DataFrame({"y": [at], "label": [label]}))
    return data.mark_rule(strokeDash=[4, 4], color="gray").encode(y="y:Q") + data.mark_text(
        align="left", dx=4, dy=-7, color="gray").encode(y="y:Q", text="label:N", x=alt.value(0))


def v_rule(at: float, label: str) -> alt.LayerChart:
    data = alt.Chart(pd.DataFrame({"x": [at], "label": [label]}))
    return data.mark_rule(strokeDash=[4, 4], color="gray").encode(x="x:Q") + data.mark_text(
        align="left", dx=4, color="gray").encode(x="x:Q", text="label:N", y=alt.value(8))


# ---------------------------------------------------------------- sections


def kpis(s: dict) -> None:
    test, targets = s["metrics"]["test"], s["targets"]
    columns = st.columns(4)
    columns[0].metric("Confidence Threshold", f"{s['threshold']:.4f}", help="Réglé sur validation")
    for column, label, metric in ((columns[1], "Précision (test)", "precision"), (columns[2], "Coverage (test)", "coverage")):
        column.metric(label, pct(test[metric]))
        reached = test[metric] >= targets[metric]
        column.markdown(f":{'green' if reached else 'red'}[{'✓ objectif atteint' if reached else '✗ objectif manqué'} "
                        f"({pct(targets[metric])})]")
    columns[3].metric("Recall (test)", pct(test["recall"]), help="Part des tags vrais retrouvés")


def metrics_table(s: dict) -> None:
    rows = {
        "Précision": lambda m: pct(m["precision"]),
        "Coverage": lambda m: pct(m["coverage"]),
        "Recall": lambda m: pct(m["recall"]),
        "Tags suggérés": lambda m: str(m["n_suggested_tags"]),
        "Posts": lambda m: str(m["n_posts"]),
    }
    table = pd.DataFrame(
        {split.capitalize(): [f(s["metrics"][split]) for f in rows.values()] for split in ("validation", "test")},
        index=pd.Index(list(rows), name="Métrique"),
    )
    st.table(table)


def training_info(report: dict | None) -> None:
    st.markdown("#### Entraînement")
    if not report or not report.get("trained_at"):
        best = f" Meilleure epoch enregistrée : **{report['best_epoch']}**." if report and report.get("best_epoch") else ""
        st.caption(
            "Pas d'historique d'entraînement : modèle téléchargé depuis la release GitHub (ou entraîné avec une "
            "version antérieure de l'app). Entraînez-le ici pour voir sa durée et ses réglages." + best
        )
        return
    rows = {
        "Entraîné le": datetime.fromisoformat(report["trained_at"]).strftime("%d/%m/%Y %H:%M"),
        "Durée": duration(report["seconds"]),
        "Matériel": report["hardware"],
        "Posts d'entraînement": report["train_posts"],
        "Tag Vocabulary": f"{report['tags']} tags",
        **{SETTING_LABELS.get(k, k): "-" if v is None else v for k, v in report["settings"].items()},
    }
    if report.get("best_epoch"):
        rows["Meilleure epoch"] = f"{report['best_epoch']} sur {len(report['history'])} effectuées"
    st.table(pd.DataFrame({"Valeur": [str(v) for v in rows.values()]}, index=pd.Index(list(rows), name="Réglage")))


def history(report: dict | None) -> None:
    if not report or not report.get("history"):
        return
    epochs = pd.DataFrame(report["history"])
    best = report.get("best_epoch")
    st.markdown("#### Historique par epoch")
    left, right = st.columns(2)
    with left:
        st.caption("Train loss")
        loss = epochs.assign(series="Train loss", value=epochs["train_loss"])[["epoch", "series", "value"]]
        st.altair_chart(line_chart(loss, "epoch", "Epoch", ".4f", percent=False), width="stretch")
    with right:
        st.caption("Coverage sur validation (précision ≥ 85%)")
        covered = epochs.dropna(subset=["coverage"])
        if covered.empty:
            st.caption("Aucune epoch n'a atteint la précision cible.")
        else:
            coverage = covered.assign(series="Coverage validation", value=covered["coverage"])[["epoch", "series", "value"]]
            extra = [h_rule(0.5, "objectif 50%")]
            best_row = coverage[coverage["epoch"] == best]
            if not best_row.empty:
                extra.append(alt.Chart(best_row).mark_point(filled=True, size=120, color=COLORS["Coverage"],
                                                             stroke="white").encode(x="epoch:Q", y="value:Q"))
            st.altair_chart(line_chart(coverage, "epoch", "Epoch", ".1%", percent=True, extra=extra),
                            width="stretch")
    with st.expander("Tableau des epochs"):
        table = pd.DataFrame({
            "Epoch": epochs["epoch"],
            "Train loss": epochs["train_loss"].map("{:.4f}".format),
            "Précision val.": epochs["precision"].map(pct),
            "Coverage val.": epochs["coverage"].map(pct),
            "Recall val.": epochs["recall"].map(pct),
            "Threshold": epochs["threshold"].map(lambda t: "-" if t is None or t != t else f"{t:.4f}"),
            "Durée": epochs["seconds"].map(duration),
        })
        st.dataframe(
            table.style.apply(lambda row: ["font-weight: bold"] * len(row) if row["Epoch"] == best else [""] * len(row), axis=1),
            hide_index=True, width="stretch",
        )


def threshold_curve(s: dict) -> None:
    curve = pd.DataFrame(s["threshold_curve"])
    if curve.empty:
        return
    st.markdown("#### Précision et Coverage selon le Confidence Threshold (validation)")
    st.caption("Monter le threshold rend les suggestions plus sûres mais moins fréquentes : le threshold choisi est "
               "le plus bas qui atteint 85% de précision.")
    points = curve.melt(id_vars="threshold", value_vars=["precision", "coverage"], var_name="series", value_name="value")
    points["series"] = points["series"].map({"precision": "Précision", "coverage": "Coverage"})
    extra = [
        h_rule(s["targets"]["precision"], "précision cible 85%"),
        h_rule(s["targets"]["coverage"], "Coverage cible 50%"),
        v_rule(s["threshold"], "threshold choisi"),
    ]
    st.altair_chart(line_chart(points, "threshold", "Confidence Threshold", ".1%", percent=True, extra=extra),
                    width="stretch")


def show_model(key: str) -> None:
    with st.container(border=True):
        st.subheader(NAMES[key])
        try:
            with st.spinner("Calcul... (le premier calcul charge le modèle et score les splits de validation et de test : jusqu'à 1 à 2 min sur CPU)"
                            if key == "bert" else "Calcul..."):
                s = api.stats(key)
        except api.ApiError as error:
            st.error(f"**Erreur :** {error}")
            return
        if s is None:
            st.info("Pas encore entraîné ni téléchargé.")
            st.page_link("train_page.py", label="L'entraîner ou le télécharger →")
            return
        kpis(s)
        metrics_table(s)
        training_info(s.get("training"))
        history(s.get("training"))
        threshold_curve(s)


st.title("Statistiques des modèles")
st.caption("Les métriques sont mesurées sur les splits validation et test au Confidence Threshold de chaque modèle, "
           "que le modèle ait été entraîné ici ou téléchargé. L'historique d'entraînement n'existe que pour un modèle "
           "entraîné avec cette version de l'app.")
try:
    present = api.present_models()
except api.ApiError as error:
    st.error(f"**Erreur :** {error}")
else:
    if not present:
        st.info("Aucun modèle présent.")
        st.page_link("train_page.py", label="Entraîner ou télécharger un modèle →")
    # One after the other: the API measures one model at a time anyway.
    for key in present:
        show_model(key)
st.page_link("test_page.py", label="Tester les modèles →", icon="🏷️")
