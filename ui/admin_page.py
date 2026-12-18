"""Admin page: sign-in with GitHub. The API decides who is an Administrator; this page only shows it."""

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
