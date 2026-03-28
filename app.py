import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# ─────────────────────────────────────────────
# 1. Configuration de la page
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="CIFAKE Detector · Bernadette Ornella",
    page_icon="🇨🇲",
    layout="centered"
)

# ─────────────────────────────────────────────
# 2. Style CSS — Palette Cameroun (Vert · Rouge · Jaune)
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;600;700&family=IBM+Plex+Mono:wght@400;600&display=swap');

/* ── Reset global ── */
html, body, [class*="css"] {
    font-family: 'Sora', sans-serif;
}

/* ── Fond de page ── */
.stApp {
    background: linear-gradient(145deg, #0d1117 0%, #161b22 60%, #0d1117 100%);
    color: #e6edf3;
}

/* ── Bannière principale ── */
.hero-banner {
    background: linear-gradient(135deg, #007a5e 0%, #005c46 40%, #1a1a1a 100%);
    border-left: 5px solid #fcd116;
    border-radius: 0 16px 16px 0;
    padding: 28px 36px;
    margin-bottom: 28px;
    box-shadow: 0 8px 32px rgba(0,122,94,0.25);
    position: relative;
    overflow: hidden;
}
.hero-banner::after {
    content: "🇨🇲";
    font-size: 90px;
    opacity: 0.08;
    position: absolute;
    right: 20px;
    top: 50%;
    transform: translateY(-50%);
}
.hero-title {
    font-size: 1.8rem;
    font-weight: 700;
    color: #fcd116;
    letter-spacing: -0.5px;
    margin: 0 0 6px 0;
    text-transform: uppercase;
}
.hero-subtitle {
    font-size: 0.9rem;
    color: #a8d5c2;
    margin: 0;
    font-weight: 300;
    letter-spacing: 0.5px;
}

/* ── Carte info expert ── */
.expert-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(252,209,22,0.2);
    border-radius: 12px;
    padding: 18px 24px;
    margin-bottom: 24px;
    display: flex;
    flex-direction: column;
    gap: 6px;
}
.expert-card p {
    margin: 0;
    font-size: 0.85rem;
    color: #8b949e;
}
.expert-card strong {
    color: #fcd116;
}
.expert-card span {
    color: #e6edf3;
}

/* ── Badge statut modèle ── */
.status-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(0,122,94,0.15);
    border: 1px solid #007a5e;
    border-radius: 20px;
    padding: 6px 16px;
    font-size: 0.82rem;
    color: #56d364;
    font-family: 'IBM Plex Mono', monospace;
    margin-bottom: 20px;
}
.status-badge-error {
    background: rgba(206,17,38,0.15);
    border-color: #ce1126;
    color: #f85149;
}

/* ── Zone d'upload ── */
[data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.03) !important;
    border: 2px dashed rgba(252,209,22,0.3) !important;
    border-radius: 12px !important;
    padding: 12px !important;
    transition: border-color 0.3s;
}
[data-testid="stFileUploader"]:hover {
    border-color: rgba(252,209,22,0.7) !important;
}

/* ── Bouton principal ── */
.stButton > button {
    background: linear-gradient(135deg, #ce1126 0%, #a00d1e 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'Sora', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    letter-spacing: 0.5px !important;
    padding: 12px 28px !important;
    width: 100% !important;
    box-shadow: 0 4px 20px rgba(206,17,38,0.35) !important;
    transition: all 0.2s !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 28px rgba(206,17,38,0.5) !important;
}

/* ── Résultat IA ── */
.result-box {
    border-radius: 14px;
    padding: 24px 28px;
    margin-top: 16px;
    text-align: center;
    font-family: 'IBM Plex Mono', monospace;
}
.result-fake {
    background: rgba(206,17,38,0.12);
    border: 2px solid #ce1126;
}
.result-real {
    background: rgba(0,122,94,0.12);
    border: 2px solid #007a5e;
}
.result-label {
    font-size: 1.4rem;
    font-weight: 700;
    margin-bottom: 8px;
}
.result-score {
    font-size: 0.9rem;
    opacity: 0.75;
}
.gauge-bar {
    height: 8px;
    border-radius: 4px;
    background: rgba(255,255,255,0.1);
    margin: 14px 0 6px;
    overflow: hidden;
}
.gauge-fill {
    height: 100%;
    border-radius: 4px;
    transition: width 0.8s ease;
}

/* ── Expander ── */
[data-testid="stExpander"] {
    background: rgba(255,255,255,0.02) !important;
    border: 1px solid rgba(252,209,22,0.15) !important;
    border-radius: 12px !important;
}

/* ── Footer ── */
.footer {
    text-align: center;
    padding: 20px 0 8px;
    font-size: 0.75rem;
    color: #484f58;
    border-top: 1px solid rgba(255,255,255,0.06);
    margin-top: 40px;
    font-family: 'IBM Plex Mono', monospace;
}

/* ── Spinner ── */
[data-testid="stSpinner"] {
    color: #fcd116 !important;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# 3. En-tête
# ─────────────────────────────────────────────
st.markdown("""
<div class="hero-banner">
    <p class="hero-title">🔐 CIFAKE Detector</p>
    <p class="hero-subtitle">Détection de fraude visuelle par Intelligence Artificielle · Deepfakes & Images synthétiques</p>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="expert-card">
    <p><strong>Expert IA :</strong> <span>Fouda Etundi Bernadette Ornella</span></p>
    <p><strong>Structure :</strong> <span>Cellule des Systèmes d'Information et des Statistiques (CSIS)</span></p>
    <p><strong>Domaine :</strong> <span>Sécurité numérique · Vision par ordinateur · Expertise forensique</span></p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# 4. Note d'analyse économique
# ─────────────────────────────────────────────
with st.expander("📊 Note d'analyse · Impact sur la Souveraineté Numérique et le PNB"):
    st.markdown("""
L'intégration de cet outil au sein de l'administration camerounaise génère plusieurs leviers stratégiques :

| Axe | Impact attendu |
|---|---|
| 🔒 **Sécurisation des recettes** | Réduction des fraudes documentaires par images synthétiques |
| 📈 **Attractivité économique** | Renforcement de la confiance numérique pour les investisseurs technologiques |
| ⚙️ **Efficacité administrative** | Automatisation du contrôle d'authenticité des pièces justificatives |
| 🌍 **Souveraineté numérique** | Capacité nationale de détection sans dépendance aux outils étrangers |

> *"La maîtrise des outils d'IA forensique est un pilier de la transformation numérique du Cameroun."*
    """)

# ─────────────────────────────────────────────
# 5. Chargement du modèle
# ─────────────────────────────────────────────
@st.cache_resource
def load_model():
    return tf.keras.models.load_model('model_cifake_tl.h5')

model_loaded = False
try:
    model = load_model()
    st.markdown('<div class="status-badge">⬤ &nbsp; Modèle TL opérationnel — model_cifake_tl.h5</div>', unsafe_allow_html=True)
    model_loaded = True
except Exception:
    st.markdown('<div class="status-badge status-badge-error">⬤ &nbsp; Erreur · Fichier model_cifake_tl.h5 introuvable</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────
# 6. Interface d'analyse
# ─────────────────────────────────────────────
st.subheader("🔍 Analyse d'authenticité")
st.caption("Déposez une image suspecte pour lancer l'expertise forensique par réseau de neurones convolutif.")

file = st.file_uploader("Charger une image (JPG · PNG · JPEG)", type=["jpg", "png", "jpeg"], label_visibility="collapsed")

if file is not None:
    img = Image.open(file).convert("RGB")
    col1, col2, col3 = st.columns([1, 3, 1])
    with col2:
        st.image(img, caption="Image soumise à l'expertise", use_container_width=True)

    img_resized = img.resize((32, 32))
    img_array = tf.keras.utils.img_to_array(img_resized) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    st.write("")
    if st.button("🚀 LANCER L'EXPERTISE FORENSIQUE", disabled=not model_loaded):
        with st.spinner("Analyse des vecteurs de convolution en cours…"):
            prediction = model.predict(img_array)
            score = float(prediction[0])

        st.divider()

        if score > 0.5:
            bar_color = "#ce1126"
            bar_width = f"{score * 100:.1f}%"
            st.markdown(f"""
            <div class="result-box result-fake">
                <div class="result-label" style="color:#f85149;">🚨 IMAGE GÉNÉRÉE PAR IA</div>
                <div class="gauge-bar"><div class="gauge-fill" style="width:{bar_width};background:{bar_color};"></div></div>
                <div class="result-score">Probabilité IA · <strong>{score:.2%}</strong></div>
            </div>
            """, unsafe_allow_html=True)
            st.warning("⚠️ Avis technique : Contenu non authentique détecté. Une alerte de sécurité est recommandée.")
        else:
            bar_color = "#007a5e"
            bar_width = f"{(1 - score) * 100:.1f}%"
            st.markdown(f"""
            <div class="result-box result-real">
                <div class="result-label" style="color:#56d364;">✅ IMAGE AUTHENTIQUE</div>
                <div class="gauge-bar"><div class="gauge-fill" style="width:{bar_width};background:{bar_color};"></div></div>
                <div class="result-score">Indice de confiance · <strong>{1 - score:.2%}</strong></div>
            </div>
            """, unsafe_allow_html=True)
            st.balloons()
            st.success("✔️ L'image analysée présente toutes les caractéristiques d'un contenu photographique réel.")

# ─────────────────────────────────────────────
# 7. Pied de page
# ─────────────────────────────────────────────
st.markdown("""
<div class="footer">
    © 2026 · Fouda Etundi Bernadette Ornella · Expertise IA & Statistiques · 🇨🇲 République du Cameroun
</div>
""", unsafe_allow_html=True)