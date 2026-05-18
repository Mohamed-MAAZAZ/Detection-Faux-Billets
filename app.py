import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from model import train_model, predict_billet

# =========================
# CONFIG PAGE
# =========================
st.set_page_config(page_title="Détection de Faux Billets", layout="wide")

# =========================
# STYLE
# =========================
st.markdown(
    """
<style>
body {
    background-color: #f5f7fa;
}
h1, h2, h3 {
    color: #2c3e50;
}
.menu-btn {
    width: 100%;
    text-align: left;
    padding: 10px;
    border-radius: 8px;
    border: none;
    background-color: transparent;
}
.menu-btn:hover {
    background-color: #3498db;
    color: white;
}
</style>
""",
    unsafe_allow_html=True,
)

st.title("💸 Détection de Faux Billets")

# =========================
# SESSION
# =========================
if "page" not in st.session_state:
    st.session_state.page = "dataset"

if "model" not in st.session_state:
    st.session_state.model = None

# =========================
# MENU
# =========================
st.sidebar.title("📌 Menu")


def nav(label, key):
    if st.sidebar.button(label):
        st.session_state.page = key


nav("📊 Jeu de données", "dataset")
nav("📈 Visualisation", "viz")
nav("🧠 Entraînement", "train")
nav("🔮 Prédiction", "result")

page = st.session_state.page

# =========================
# PAGE 1
# =========================
if page == "dataset":

    st.header("📊 Jeu de données")

    with st.spinner("Chargement..."):
        df = pd.read_csv("billet_complet.csv")

    st.success("Données chargées ✅")
    st.dataframe(df, use_container_width=True)

# =========================
# PAGE 2
# =========================
elif page == "viz":

    st.header("📈 Visualisation")

    with st.spinner("Chargement des données..."):
        df = pd.read_csv("billet_complet.csv")

    # ✅ Nettoyage robuste
    df["is_genuine"] = df["is_genuine"].replace(
        {
            0: "Faux",
            1: "Authentique",
            False: "Faux",
            True: "Authentique",
            "0": "Faux",
            "1": "Authentique",
            "False": "Faux",
            "True": "Authentique",
        }
    )

    # ✅ Sécurité anti crash
    if df["is_genuine"].isna().all():
        st.error("❌ Colonne 'is_genuine' invalide")
        st.stop()

    st.markdown("---")

    col1, col2 = st.columns(2)

    # ===== Graph 1 =====
    with col1:
        st.subheader("Répartition des billets")

        fig, ax = plt.subplots(figsize=(6, 5))

        df["is_genuine"].value_counts().plot(kind="bar", ax=ax)

        ax.set_xlabel("")
        ax.set_ylabel("Nombre")
        ax.tick_params(axis="x", rotation=0)

        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)

    # ===== Graph 2 =====
    with col2:
        st.subheader("Relation Longueur / Marge basse")

        fig2, ax2 = plt.subplots(figsize=(6, 5))

        sns.scatterplot(data=df, x="length", y="margin_low", hue="is_genuine", ax=ax2)

        ax2.set_xlabel("Longueur")
        ax2.set_ylabel("Marge basse")
        ax2.legend(title="Type")

        plt.tight_layout()
        st.pyplot(fig2, use_container_width=True)

# =========================
# PAGE 3
# =========================
elif page == "train":

    st.header("🧠 Entraîner le modèle")

    if st.button("🚀 Lancer l'entraînement"):

        with st.spinner("Entraînement en cours..."):
            model, df = train_model()
            st.session_state.model = model

        st.success("✅ Modèle prêt !")

# =========================
# PAGE 4
# =========================
elif page == "result":

    st.header("🔮 Prédiction")

    if st.session_state.model is None:
        st.warning("⚠️ Entraîne d'abord le modèle")

    else:
        col1, col2 = st.columns(2)

        with col1:
            height_right = st.number_input("Hauteur droite", value=100.0)
            margin_low = st.number_input("Marge basse", value=100.0)

        with col2:
            margin_up = st.number_input("Marge haute", value=100.0)
            length = st.number_input("Longueur", value=150.0)

        if st.button("🔍 Prédire"):

            with st.spinner("Analyse en cours..."):
                pred, proba = predict_billet(
                    st.session_state.model, height_right, margin_low, margin_up, length
                )

            st.subheader("Résultat")

            if pred == 1:
                st.success("✅ Billet AUTHENTIQUE")
            else:
                st.error("❌ Billet FAUX")

            st.info(f"Probabilité : {proba*100:.2f}%")
