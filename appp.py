from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import transformations  # noqa: F401
import io
from scipy import stats
from sklearn.metrics import (confusion_matrix, roc_curve, precision_recall_curve,
                             precision_score, recall_score, f1_score)

from styles import CUSTOM_CSS
from components import (
    hero, divider, section_title, info_card,
    objective_card, tech_badge, footer
)
from utils import (
    load_meta, load_vars, load_data_full,
    load_evaluation, load_model, load_clusters
)

# ============================================================
# CONFIG
# ============================================================
st.set_page_config(
    page_title="Ciblage PAPA - Dashboard",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
st.markdown("<style>[data-testid='stSidebarNav'] { display: none; }</style>", unsafe_allow_html=True)

# ============================================================
# SESSION STATE
# ============================================================
if "menu_choice" not in st.session_state:
    st.session_state.menu_choice = "🏠 Accueil"

# ============================================================
# CHARGEMENT GLOBAL
# ============================================================
meta = load_meta()
vars_retenues = load_vars()
df = load_data_full()
evaluation = load_evaluation()
model = load_model()

# --- Normalisation des métriques ---
_raw = meta.get("metrics", meta.get("metriques_evaluation", {}))
m = {
    "accuracy": _raw.get("accuracy", 0),
    "precision": _raw.get("precision", 0),
    "recall": _raw.get("recall", 0),
    "f1": _raw.get("f1", _raw.get("f1_score", 0)),
    "auc": _raw.get("auc", _raw.get("auc_roc", 0)),
}

SEUIL_MODELE = meta.get("seuil_modele", meta.get("seuil_classification", 0.50))
SEUIL_OP = meta.get("seuil_operationnel", 0.40)
SEUIL_PRIO = meta.get("seuil_prioritaire", meta.get("seuil_30_pourcent", 0.690))

dfm = df.copy()

if pd.api.types.is_numeric_dtype(dfm["beneficiaire"]):
    dfm["beneficiaire_norm"] = dfm["beneficiaire"].map({1: "Oui", 0: "Non", 1.0: "Oui", 0.0: "Non"})
else:
    dfm["beneficiaire_norm"] = dfm["beneficiaire"].astype(str).str.strip().str.lower().map({"oui": "Oui", "non": "Non"})

n_total = len(dfm)
n_benef = int((dfm["beneficiaire_norm"] == "Oui").sum())
taux_benef = n_benef / n_total * 100
n_prioritaires = int(dfm["prioritaire"].sum()) if "prioritaire" in dfm else 0
moyenne_nat = dfm["score_ciblage"].mean()

# ============================================================
# PAGE : ACCUEIL
# ============================================================
def home_page():
    st.markdown("""
    <div style='background: linear-gradient(135deg, #1B5E20 0%, #43A047 100%);
                border-radius: 16px; padding: 36px 40px; color: white; margin-bottom: 24px;
                box-shadow: 0 10px 30px rgba(46, 125, 50, 0.2);'>
        <h1 style='color: white; font-size: 2.4rem; margin-bottom: 8px; font-weight: 800;'>
            🌾 Ciblage des subventions agricoles
        </h1>
        <p style='font-size: 1.15rem; opacity: 0.95; max-width: 820px; margin-bottom: 0;'>
            Outil de diagnostic du ciblage actuel : estime la ressemblance d'une exploitation
            au profil des bénéficiaires observés (enquête PAPA 2022).
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style="background:#FFF8E1; border:1px solid #FFE082; border-left:5px solid #F9A825;
                border-radius:10px; padding:12px 16px; margin-bottom:22px;">
        <strong style="color:#5D4037;">⚠️ Outil de diagnostic, pas d'allocation</strong>
        <div style="color:#6D4C41; font-size:0.95rem; margin-top:4px;">
            Cet outil ne remplace ni les critères administratifs du PSIA, ni la validation de terrain.
            Le score mesure une <em>ressemblance au ciblage observé</em>, pas un droit à la subvention.
            Il ne mesure pas la vulnérabilité des ménages.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 🎯 Performance du modèle (jeu de test, seuil 0,50)")
    st.caption(f"Seuil académique : **{SEUIL_MODELE:.2f}** · Seuil opérationnel : **{SEUIL_OP:.2f}** · Priorité (top 30 %) : **{SEUIL_PRIO:.3f}**")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
        <div class='custom-card' style='border-top: 4px solid #2E7D32;'>
            <h4 style='color: #5D6D5D; font-size: 0.85rem;'>RAPPEL</h4>
            <div class='value' style='color: #2E7D32; font-size: 2.4rem;'>{m['recall']:.3f}</div>
            <div style='color: #81C784; font-weight: 600; font-size: 0.8rem;'>Ressemblance détectée</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class='custom-card' style='border-top: 4px solid #F9A825;'>
            <h4 style='color: #5D6D5D; font-size: 0.85rem;'>F1-SCORE</h4>
            <div class='value' style='color: #F9A825; font-size: 2.4rem;'>{m['f1']:.3f}</div>
            <div style='color: #FBC02D; font-weight: 600; font-size: 0.8rem;'>Équilibre global</div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class='custom-card' style='border-top: 4px solid #1976D2;'>
            <h4 style='color: #5D6D5D; font-size: 0.85rem;'>AUC-ROC</h4>
            <div class='value' style='color: #1976D2; font-size: 2.4rem;'>{m['auc']:.3f}</div>
            <div style='color: #64B5F6; font-weight: 600; font-size: 0.8rem;'>Discrimination</div>
        </div>
        """, unsafe_allow_html=True)
    with c4:
        st.markdown(f"""
        <div class='custom-card' style='border-top: 4px solid #6A1B9A;'>
            <h4 style='color: #5D6D5D; font-size: 0.85rem;'>PRÉCISION</h4>
            <div class='value' style='color: #6A1B9A; font-size: 2.4rem;'>{m['precision']:.3f}</div>
            <div style='color: #BA68C8; font-weight: 600; font-size: 0.8rem;'>Fiabilité des positifs</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("### 📌 Périmètre de la base")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Exploitations", f"{n_total:,}")
    k2.metric("Bénéficiaires observés", f"{n_benef:,}", f"{taux_benef:.1f}%")
    k3.metric("Profils prioritaires (top 30%)", f"{n_prioritaires:,}")
    k4.metric("Score moyen", f"{moyenne_nat:.3f}")

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("### 🚀 Guide d'utilisation (3 étapes)")
    g1, g2, g3 = st.columns(3)
    with g1:
        st.markdown("""
        <div style='background: white; border-radius: 12px; padding: 24px; 
                    box-shadow: 0 4px 10px rgba(0,0,0,0.05); height: 100%; border-top: 4px solid #1976D2;'>
            <div style='font-size: 2.5rem; text-align: center;'>1️⃣</div>
            <h4 style='color: #1976D2; text-align: center; margin-top: 10px;'>Explorer</h4>
            <p style='color: #444; font-size: 0.9rem; line-height: 1.6; text-align: center;'>
                Rendez-vous dans l'onglet <strong>Analyse Exploratoire</strong> pour découvrir les profils des ménages et la segmentation K-Means.
            </p>
        </div>
        """, unsafe_allow_html=True)
    with g2:
        st.markdown("""
        <div style='background: white; border-radius: 12px; padding: 24px; 
                    box-shadow: 0 4px 10px rgba(0,0,0,0.05); height: 100%; border-top: 4px solid #F9A825;'>
            <div style='font-size: 2.5rem; text-align: center;'>2️⃣</div>
            <h4 style='color: #F9A825; text-align: center; margin-top: 10px;'>Prédire</h4>
            <p style='color: #444; font-size: 0.9rem; line-height: 1.6; text-align: center;'>
                Utilisez l'onglet <strong>Prédiction & Modélisation</strong> pour estimer la ressemblance d'un ménage au ciblage observé.
            </p>
        </div>
        """, unsafe_allow_html=True)
    with g3:
        st.markdown("""
        <div style='background: white; border-radius: 12px; padding: 24px; 
                    box-shadow: 0 4px 10px rgba(0,0,0,0.05); height: 100%; border-top: 4px solid #2E7D32;'>
            <div style='font-size: 2.5rem; text-align: center;'>3️⃣</div>
            <h4 style='color: #2E7D32; text-align: center; margin-top: 10px;'>Comprendre</h4>
            <p style='color: #444; font-size: 0.9rem; line-height: 1.6; text-align: center;'>
                Consultez l'onglet <strong>Valeurs SHAP</strong> pour visualiser les facteurs qui expliquent la prédiction.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown(f"""
    <div style='background: #FFF8E1; border-radius: 12px; padding: 20px; 
                border-left: 5px solid #F9A825;'>
        <h4 style='color: #5D4037; margin-top: 0;'>⚖️ Règles de décision appliquées</h4>
        <ul style='color: #6D4C41; line-height: 1.8; margin-bottom: 0;'>
            <li><strong>Seuil opérationnel ({SEUIL_OP:.2f})</strong> : Si le score est supérieur ou égal à {SEUIL_OP:.2f}, le ménage présente un <em>profil similaire aux bénéficiaires observés</em>.</li>
            <li><strong>Seuil de priorité ({SEUIL_PRIO:.3f})</strong> : Les ménages ayant un score dans les 30 % les plus élevés sont marqués comme <em>profils prioritaires pour diagnostic</em>.</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("### 🧭 Accès rapide")
    b1, b2, b3, b4 = st.columns(4)
    with b1:
        if st.button("🔍 Exploration", use_container_width=True):
            st.session_state.menu_choice = "🔍 Analyse Exploratoire"
            st.rerun()
    with b2:
        if st.button("🎯 Prédiction", use_container_width=True):
            st.session_state.menu_choice = "🤖 Prédiction & Modélisation"
            st.rerun()
    with b3:
        if st.button("📊 Dashboard", use_container_width=True):
            st.session_state.menu_choice = "📊 Dashboard"
            st.rerun()
    with b4:
        if st.button("👥 À propos", use_container_width=True):
            st.session_state.menu_choice = "👥 À propos"
            st.rerun()


# ============================================================
# PAGE : ANALYSE EXPLORATOIRE
# ============================================================
def exploration_page():
    hero("Analyse Exploratoire", "Décrire les exploitations et étudier les associations", emoji="🔍")

    current = dfm.copy().dropna(subset=["beneficiaire_norm"])

    excluded_numeric = {"key", "beneficiaire", "score_ciblage", "rang_ciblage", "prioritaire"}
    numeric_cols = [
        c for c in current.select_dtypes(include=[np.number]).columns
        if c not in excluded_numeric and current[c].nunique(dropna=True) > 1
    ]

    excluded_cat = {"key", "score_ciblage", "rang_ciblage", "prioritaire", "cluster_nom"}
    categorical_cols = [
        c for c in current.select_dtypes(include=["object", "category", "bool", "string"]).columns
        if c not in excluded_cat and 1 < current[c].nunique(dropna=True) <= 30
    ]
    if "beneficiaire" not in categorical_cols:
        categorical_cols.insert(0, "beneficiaire")
    if "type_subvention" in current.columns and "type_subvention" not in categorical_cols:
        categorical_cols.insert(1, "type_subvention")

    priorite_num = [c for c in [
        "superficie_totale_cultivees", "nb_equipements_total", "nb_actifs",
        "nombre_membre", "nb_cultures", "age_cm", "nbre_h_trav_cm"
    ] if c in numeric_cols]
    autres_num = [c for c in numeric_cols if c not in priorite_num]
    numeric_cols_ordered = priorite_num + autres_num

    priorite_cat = [c for c in [
        "beneficiaire", "type_subvention", "mem_org", "credit_recu", "appui_conseil", "sexe_cm", "Semoir", "Arachide"
    ] if c in categorical_cols]
    autres_cat = [c for c in categorical_cols if c not in priorite_cat]
    categorical_cols_ordered = priorite_cat + autres_cat

    tab_desc, tab_uni, tab_bi, tab_typo = st.tabs([
        "📋 Statistique descriptive",
        "📊 Analyse univariée",
        "🔗 Analyse bivariée",
        "👥 Typologie des exploitations",
    ])

    with tab_desc:
        st.markdown("### Description générale de l'échantillon")
        n_b = int((current["beneficiaire_norm"] == "Oui").sum())
        k1, k2, k3 = st.columns(3)
        k1.metric("Exploitations", f"{len(current):,}")
        k2.metric("Bénéficiaires", f"{n_b:,}", f"{n_b / len(current) * 100:.1f}%")
        k3.metric("Non-bénéficiaires", f"{len(current) - n_b:,}", f"{100 - (n_b / len(current) * 100):.1f}%")

        if numeric_cols_ordered:
            st.markdown("**Résumé statistique des variables quantitatives**")
            desc = current[numeric_cols_ordered].describe().T
            desc = desc.rename(columns={
                "count": "Effectif", "mean": "Moyenne", "std": "Écart-type",
                "min": "Min", "25%": "Q1", "50%": "Médiane", "75%": "Q3", "max": "Max"
            })
            st.dataframe(desc.round(2), use_container_width=True)

    with tab_uni:
        st.markdown("### Analyse univariée")
        type_var = st.radio("Type de variable", ["Quantitative", "Qualitative"], horizontal=True, key="uni_type")

        if type_var == "Quantitative" and numeric_cols_ordered:
            var = st.selectbox("Variable quantitative", numeric_cols_ordered, key="uni_num")
            serie = current[var].dropna()
            c1, c2 = st.columns([1.5, 1])
            with c1:
                fig, ax = plt.subplots(figsize=(7, 4))
                ax.hist(serie, bins="auto", color="#26734D", edgecolor="white")
                ax.set_xlabel(var)
                ax.set_ylabel("Effectif")
                st.pyplot(fig); plt.close()
            with c2:
                st.dataframe(serie.describe().round(2), use_container_width=True)

        elif type_var == "Qualitative" and categorical_cols_ordered:
            var = st.selectbox("Variable qualitative", categorical_cols_ordered, key="uni_cat")
            freq = current[var].value_counts().reset_index()
            freq.columns = [var, "Effectif"]
            freq["%"] = (freq["Effectif"] / len(current) * 100).round(1)

            c1, c2 = st.columns([1.5, 1])
            with c1:
                fig, ax = plt.subplots(figsize=(8, max(4, min(12, len(freq) * 0.3))))
                sns.barplot(data=freq.head(15), y=var, x="Effectif", ax=ax, color="#26734D")
                for i, p in enumerate(ax.patches):
                    ax.text(p.get_width() + 1, p.get_y() + p.get_height()/2,
                            f"{freq['%'].iloc[i]}%", va='center', fontsize=10)
                st.pyplot(fig); plt.close()
            with c2:
                st.dataframe(freq.head(15), use_container_width=True, hide_index=True)
        else:
            st.info("Aucune variable disponible pour ce type.")

    with tab_bi:
        st.markdown("### Analyse bivariée (lien avec le statut de bénéficiaire)")
        type_var = st.radio("Type de variable explicative", ["Quantitative", "Qualitative"], horizontal=True, key="bi_type")

        if type_var == "Quantitative" and numeric_cols_ordered:
            var = st.selectbox("Variable quantitative", numeric_cols_ordered, key="bi_num")
            fig, ax = plt.subplots(figsize=(8, 4))
            sns.boxplot(
                data=current, x="beneficiaire_norm", y=var, ax=ax,
                order=["Non", "Oui"],
                palette={"Non": "#D1495B", "Oui": "#2E7D32"}
            )
            ax.set_xlabel("Bénéficiaire")
            st.pyplot(fig); plt.close()

            g1 = current.loc[current["beneficiaire_norm"] == "Non", var].dropna()
            g2 = current.loc[current["beneficiaire_norm"] == "Oui", var].dropna()
            if len(g1) > 2 and len(g2) > 2:
                stat, p = stats.ttest_ind(g1, g2, equal_var=False)
                st.info(f"Test t de Welch — Statistique = {stat:.3f} · p-value = {p:.4g}")

        elif type_var == "Qualitative":
            cat_cols_bi = [c for c in categorical_cols_ordered if c not in ["beneficiaire", "type_subvention"]]

            if cat_cols_bi:
                var = st.selectbox("Variable qualitative", cat_cols_bi, key="bi_cat")

                cross = pd.crosstab(current[var], current["beneficiaire_norm"], normalize="index") * 100
                for col in ["Non", "Oui"]:
                    if col not in cross.columns:
                        cross[col] = 0
                cross = cross[["Non", "Oui"]]

                fig, ax = plt.subplots(figsize=(8, max(4, min(12, len(cross) * 0.3))))
                cross.plot(kind="barh", stacked=True, ax=ax, color={"Non": "#D1495B", "Oui": "#2E7D32"})
                ax.set_xlabel("Pourcentage (%)")
                ax.legend(title="Bénéficiaire")
                st.pyplot(fig); plt.close()

                ct = pd.crosstab(current[var], current["beneficiaire_norm"])
                if ct.shape[0] >= 2 and ct.shape[1] >= 2 and ct.to_numpy().sum() > 0:
                    _, p, _, _ = stats.chi2_contingency(ct)
                    st.info(f"Test du Khi-2 — p-value = {p:.4g}")
            else:
                st.info("Aucune variable qualitative disponible pour ce type.")

    with tab_typo:
        st.markdown("### Typologie des exploitations (K-Means)")
        st.caption("Segmentation en 3 profils issue de l'analyse de clustering réalisée dans le mémoire.")

        clusters_df = load_clusters()
        ordre_clusters = [
            "Grandes exploitations",
            "Exploitations intermédiaires",
            "Petites exploitations",
        ]
        alias = {
            "Grandes exploitations": "Grandes exploitations",
            "Exploitations de taille intermédiaire": "Exploitations intermédiaires",
            "Exploitations intermédiaires": "Exploitations intermédiaires",
            "Petites exploitations": "Petites exploitations",
        }

        if clusters_df is None:
            st.error("Fichier `clusters.csv` introuvable.")
            return

        current_typo = current.merge(clusters_df, on="key", how="left")
        if "cluster_nom" not in current_typo.columns:
            st.error("La colonne `cluster_nom` est absente de `clusters.csv`.")
            return

        current_typo["cluster_nom"] = (
            current_typo["cluster_nom"].astype(str).str.strip().map(lambda x: alias.get(x, x))
        )
        current_typo = current_typo.dropna(subset=["cluster_nom"])
        if current_typo.empty:
            st.warning("Aucun cluster disponible.")
            return

        present = [c for c in ordre_clusters if c in current_typo["cluster_nom"].unique()]
        if not present:
            present = sorted(current_typo["cluster_nom"].unique().tolist())

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Répartition des ménages**")
            counts = current_typo["cluster_nom"].value_counts().reindex(present)
            fig, ax = plt.subplots(figsize=(6, 4))
            counts.plot(kind="bar", color=["#1B5E20", "#4CAF50", "#A5D6A7"][:len(present)], ax=ax, edgecolor="white")
            ax.set_ylabel("Nombre de ménages")
            ax.set_xlabel("")
            ax.set_xticklabels(ax.get_xticklabels(), rotation=15, ha="right")
            st.pyplot(fig); plt.close()

        with c2:
            st.markdown("**Taux de bénéficiaires par profil**")
            taux = (
                current_typo.groupby("cluster_nom")["beneficiaire_norm"]
                .apply(lambda x: (x == "Oui").mean() * 100)
                .reindex(present)
            )
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.barplot(x=taux.index, y=taux.values, ax=ax, palette="Greens")
            ax.axhline(
                current_typo["beneficiaire_norm"].eq("Oui").mean() * 100,
                color="red", linestyle="--", label="Moyenne globale"
            )
            ax.set_ylabel("% Bénéficiaires")
            ax.set_xlabel("")
            ax.set_xticklabels(ax.get_xticklabels(), rotation=15, ha="right")
            ax.legend()
            st.pyplot(fig); plt.close()

        st.markdown("---")
        st.markdown("#### Profil moyen par cluster")
        profil = current_typo.groupby("cluster_nom", observed=False).agg(
            Nombre=("beneficiaire_norm", "size"),
            Taux_Benef=("beneficiaire_norm", lambda x: (x == "Oui").mean() * 100),
            Superficie_Moy=("superficie_totale_cultivees", "mean"),
            Equipements_Moy=("nb_equipements_total", "mean"),
            Actifs_Moy=("nb_actifs", "mean")
        ).reindex(present).round(2)

        profil["Taux_Benef"] = profil["Taux_Benef"].map(lambda x: f"{x:.1f}%")
        st.dataframe(profil, use_container_width=True)

        st.info(
            """
**Lecture des profils (K-Means)**  
- **Grandes exploitations** : surfaces, équipements et actifs plus élevés ; taux de bénéficiaires le plus fort (~67 %).  
- **Exploitations intermédiaires** : profil moyen ; taux de bénéficiaires proche de la moyenne (~51 %).  
- **Petites exploitations** : capital productif plus faible ; taux de bénéficiaires le plus bas (~39 %).  

Le lien entre typologie et statut de bénéficiaire est statistiquement significatif (test du Khi-2).
            """
        )


# ============================================================
# PAGE : PRÉDICTION & MODÉLISATION
# ============================================================
def prediction_page():
    hero("Prédiction & Modélisation", "Scorer, évaluer et comprendre le modèle", emoji="🤖")

    tab_pred, tab_shap, tab_perf, tab_masse = st.tabs([
        "🎯 Prédiction Individuelle",
        "🔍 Valeurs SHAP",
        "📈 Performance",
        "📁 Ciblage de masse"
    ])

    # --------------------------------------------------------
    # SOUS-ONGLET 1 : PRÉDICTION
    # --------------------------------------------------------
    with tab_pred:
        col_btn, _ = st.columns([1, 4])
        with col_btn:
            if st.button("🔄 Nouvelle prédiction"):
                for key in ["has_prediction", "proba", "X_input"]:
                    st.session_state.pop(key, None)
                st.rerun()

        st.markdown("### 🗺️ Localisation du ménage")
        col_r1, col_r2 = st.columns(2)
        with col_r1:
            region = st.selectbox("Région", sorted(df["regions"].dropna().unique().tolist()) if "regions" in df else [], key="sel_region")
        with col_r2:
            dep_options = sorted(df.loc[df["regions"] == region, "departements"].dropna().unique().tolist()) if "departements" in df and "regions" in df else []
            departement = st.selectbox("Département", dep_options if dep_options else ["—"], key="sel_departement")

        other_features = [v for v in vars_retenues if v not in ["regions", "departements"]]
        with st.form("form_pred"):
            st.markdown("### 📋 Caractéristiques du ménage")
            inputs = {"regions": region, "departements": departement}
            cols = st.columns(3)
            for i, col in enumerate(other_features):
                with cols[i % 3]:
                    s = df[col]
                    if pd.api.types.is_numeric_dtype(s):
                        inputs[col] = st.number_input(col, value=float(s.median()), key=f"input_{col}")
                    else:
                        inputs[col] = st.selectbox(col, sorted(s.dropna().astype(str).unique().tolist()), key=f"input_{col}")
            submitted = st.form_submit_button("🔮 Estimer la ressemblance", use_container_width=True)

        if submitted:
            X = pd.DataFrame([inputs])[vars_retenues]
            st.session_state["proba"] = float(model.predict_proba(X)[0, 1])
            st.session_state["X_input"] = X
            st.session_state["has_prediction"] = True

        if st.session_state.get("has_prediction", False):
            proba = st.session_state["proba"]
            divider()

            st.markdown("<div style='background: #2E7D32; padding: 15px; border-radius: 8px; color: white;'><h4>Modèle final (Seuil 0,50)</h4></div>", unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            c1.metric("Décision", "Profil similaire" if proba >= SEUIL_MODELE else "Profil non similaire")
            c2.metric("Ressemblance", f"{proba:.1%}")

            st.markdown("<br><div style='background: #F9A825; padding: 15px; border-radius: 8px; color: #1B2E1B;'><h4>Score de ciblage (Seuil 0,40)</h4></div>", unsafe_allow_html=True)
            s1, s2 = st.columns(2)
            s1.metric("Décision opérationnelle", "Profil similaire" if proba >= SEUIL_OP else "Profil non similaire")
            s2.metric("Statut prioritaire", "OUI" if proba >= SEUIL_PRIO else "NON")
            st.progress(min(proba, 1.0), text=f"Score : {proba:.1%}")

            st.info("💡 Allez dans l'onglet **🔍 Valeurs SHAP** ci-dessus pour comprendre cette prédiction.")

    # --------------------------------------------------------
    # SOUS-ONGLET 2 : SHAP
    # --------------------------------------------------------
    with tab_shap:
        if not st.session_state.get("has_prediction", False):
            st.warning("⚠️ Veuillez d'abord faire une prédiction dans l'onglet **🎯 Prédiction Individuelle**.")
        else:
            proba = st.session_state["proba"]
            X = st.session_state["X_input"]

            st.markdown(f"#### Pourquoi cette prédiction de **{proba:.1%}** ?")
            with st.spinner("Calcul SHAP..."):
                try:
                    import shap
                    background = df[vars_retenues].sample(min(50, len(df)), random_state=42)
                    def predict_fn(data):
                        if isinstance(data, np.ndarray):
                            data = pd.DataFrame(data, columns=vars_retenues)
                        return model.predict_proba(data)[:, 1]
                    explainer = shap.KernelExplainer(predict_fn, background)
                    shap_values = explainer.shap_values(X, nsamples=100)
                    sv = shap_values[1][0] if isinstance(shap_values, list) else shap_values[0]
                    contrib = pd.Series(sv, index=vars_retenues)
                    top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(12)

                    fig, ax = plt.subplots(figsize=(10, 6))
                    colors = ["#2E7D32" if v > 0 else "#D1495B" for v in top.values[::-1]]
                    ax.barh(top.index[::-1], top.values[::-1], color=colors)
                    ax.set_xlabel("Impact sur la probabilité")
                    st.pyplot(fig); plt.close()
                except Exception as e:
                    st.error(f"Erreur SHAP : {e}")

    # --------------------------------------------------------
    # SOUS-ONGLET 3 : PERFORMANCE (seuil standard 0,50)
    # --------------------------------------------------------
    with tab_perf:
        st.markdown("<div style='background: #E8F5E9; border-radius: 8px; padding: 16px; border-left: 4px solid #2E7D32; margin-bottom: 16px;'><p style='margin: 0; color: #1B2E1B;'>📌 <strong>Seuil standard 0,50</strong> — référence académique</p></div>", unsafe_allow_html=True)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rappel", f"{m['recall']:.3f}")
        c2.metric("F1", f"{m['f1']:.3f}")
        c3.metric("AUC", f"{m['auc']:.3f}")
        c4.metric("Précision", f"{m['precision']:.3f}")

        # ✅ Matrice de confusion du seuil standard (0,50)
        cm = np.asarray(
            evaluation.get(
                "matrice_confusion",
                evaluation.get("confusion_matrix", [[0, 0], [0, 0]])
            ),
            dtype=int
        )
        if cm.shape == (2, 2):
            fig, ax = plt.subplots(figsize=(5, 3))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                        xticklabels=["Prédit Non", "Prédit Oui"],
                        yticklabels=["Réel Non", "Réel Oui"])
            ax.set_title("Matrice de confusion (seuil 0,50)")
            st.pyplot(fig); plt.close()

        st.markdown("### Courbes de discrimination")
        col1, col2 = st.columns(2)

        with col1:
            if "roc_fpr" in evaluation and "roc_tpr" in evaluation:
                fig, ax = plt.subplots()
                ax.plot(evaluation["roc_fpr"], evaluation["roc_tpr"],
                        color="#2E86AB", label=f"AUC = {m['auc']:.3f}")
                ax.plot([0, 1], [0, 1], "--", color="gray")
                ax.set_xlabel("FPR")
                ax.set_ylabel("TPR")
                ax.legend()
                st.pyplot(fig); plt.close()
            else:
                st.info("Courbe ROC non disponible dans le fichier d'évaluation.")

        with col2:
            if "pr_recall" in evaluation and "pr_precision" in evaluation:
                fig, ax = plt.subplots()
                ax.plot(evaluation["pr_recall"], evaluation["pr_precision"], color="#D1495B")
                ax.set_xlabel("Rappel")
                ax.set_ylabel("Précision")
                st.pyplot(fig); plt.close()
            else:
                st.info("Courbe Précision-Rappel non disponible.")

    # --------------------------------------------------------
    # SOUS-ONGLET 4 : CIBLAGE DE MASSE
    # --------------------------------------------------------
    with tab_masse:
        if "df_masse" not in st.session_state:
            st.session_state.df_masse = None

        col_up, col_demo = st.columns([3, 1])
        with col_up:
            uploaded = st.file_uploader("Fichier CSV", type=["csv"], key="uploader_masse")
        with col_demo:
            st.write(" ")
            st.write(" ")
            if st.button("🎲 Démo (500 ménages)"):
                demo = df.sample(min(500, len(df)), random_state=42)
                st.session_state.df_masse = demo.copy()
                st.rerun()

        if uploaded is not None and st.session_state.df_masse is None:
            try:
                df_upload = pd.read_csv(uploaded)
                st.session_state.df_masse = df_upload
                st.rerun()
            except Exception as e:
                st.error(f"Erreur de lecture du fichier : {e}")

        if st.session_state.df_masse is not None:
            if st.button("❌ Effacer les données en mémoire"):
                st.session_state.df_masse = None
                st.rerun()

        if st.session_state.df_masse is not None:
            df_in = st.session_state.df_masse.copy()
            st.success(f"✅ {len(df_in):,} lignes en mémoire")

            cols_derivees = ["score_ciblage", "rang_ciblage", "prioritaire"]
            df_in = df_in.drop(columns=[c for c in cols_derivees if c in df_in.columns], errors="ignore")

            for c in vars_retenues:
                if c not in df_in.columns:
                    df_in[c] = np.nan
            X = df_in[vars_retenues]

            with st.spinner("Calcul des probabilités..."):
                probas = model.predict_proba(X)[:, 1]

            df_out = df_in.copy()
            df_out["score_ciblage"] = probas.round(4)
            df_out["decision"] = np.where(probas >= SEUIL_OP, "Profil similaire", "Profil non similaire")
            df_out["prioritaire"] = (probas >= SEUIL_PRIO).astype(int)

            divider()
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Ménages", f"{len(df_out):,}")
            c2.metric("Profils similaires (0.40)", f"{(probas >= SEUIL_OP).sum():,}")
            c3.metric("Prioritaires", f"{df_out['prioritaire'].sum():,}")
            c4.metric("Seuil priorité", f"{SEUIL_PRIO:.3f}")

            fig, ax = plt.subplots(figsize=(9, 4))
            ax.hist(probas, bins=30, color="#2E86AB", edgecolor="white")
            ax.axvline(SEUIL_OP, color="red", ls="--", label=f"Seuil Op. {SEUIL_OP}")
            ax.axvline(SEUIL_PRIO, color="green", ls="--", label=f"Top 30% {SEUIL_PRIO:.3f}")
            ax.legend(); st.pyplot(fig); plt.close()

            st.subheader("🏆 Top profils prioritaires")

            n = st.number_input(
                "Nombre de ménages à afficher",
                min_value=10,
                max_value=len(df_out),
                value=min(50, len(df_out)),
                step=5,
                key="input_n_masse"
            )

            cols_show = [c for c in ["key", "regions", "departements", "score_ciblage", "decision", "prioritaire"] if c in df_out]
            st.dataframe(df_out.sort_values("score_ciblage", ascending=False).head(n)[cols_show], use_container_width=True, hide_index=True)

            divider()
            st.download_button("⬇️ Toutes les prédictions", df_out.to_csv(index=False).encode("utf-8-sig"), file_name="predictions_papa.csv", mime="text/csv")
            if (probas >= SEUIL_OP).sum() > 0:
                st.download_button(f"⬇️ {(probas >= SEUIL_OP).sum():,} profils similaires", df_out[probas >= SEUIL_OP].to_csv(index=False).encode("utf-8-sig"), file_name="profils_similaires.csv", mime="text/csv")


# ============================================================
# PAGE : DASHBOARD
# ============================================================
COULEURS_STATUT = {"Non": "#D1495B", "Oui": "#2E7D32"}


def _countplot_statut(current, colonne, xlabel, figsize=(6, 4)):
    fig, ax = plt.subplots(figsize=figsize)
    sns.countplot(data=current, x=colonne, hue="beneficiaire_norm",
                  palette=COULEURS_STATUT, ax=ax)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Nombre de ménages")
    ax.legend(title="Bénéficiaire")
    ax.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig)
    plt.close(fig)


def _barh_compte(serie, palette, figsize=(8, 4)):
    fig, ax = plt.subplots(figsize=figsize)
    sns.barplot(x=serie.values, y=serie.index.astype(str), hue=serie.index.astype(str),
                palette=palette, legend=False, ax=ax)
    for conteneur in ax.containers:
        ax.bar_label(conteneur, padding=3)
    ax.set_xlabel("Nombre de ménages")
    ax.set_ylabel("")
    ax.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig)
    plt.close(fig)


def dashboard_page():
    manquants = [nom for nom in ("dfm", "m", "evaluation", "SEUIL_OP", "SEUIL_PRIO")
                 if nom not in globals()]
    if manquants:
        st.error(f"Éléments introuvables : {', '.join(manquants)}.")
        return
    colonnes_requises = {"regions", "beneficiaire_norm", "score_ciblage"}
    if not colonnes_requises.issubset(dfm.columns):
        st.error(f"Colonnes manquantes : {sorted(colonnes_requises - set(dfm.columns))}")
        return

    hero("Tableau de bord décisionnel national",
         "Suivi des bénéficiaires et analyse des scores — PAPA 2022", emoji="📊")

    st.markdown("""
    <div style="background:#EAF3ED;border:1px solid #D5E5D9;border-left:5px solid #26734D;
                border-radius:12px;padding:14px 18px;margin:12px 0 20px 0;">
      <strong style="color:#174B35;">Note de lecture</strong>
      <div style="color:#40564A;font-size:.93rem;margin-top:5px;">
        Le modèle estime la ressemblance d'une exploitation au profil des bénéficiaires observés.
        Le score ne mesure pas la vulnérabilité et ne constitue pas une décision d'attribution :
        c'est un outil de diagnostic du ciblage actuel.
      </div>
    </div>
    """, unsafe_allow_html=True)

    data = dfm.copy()
    data["score_ciblage"] = pd.to_numeric(data["score_ciblage"], errors="coerce")
    avant = len(data)
    data = data.dropna(subset=["regions", "beneficiaire_norm", "score_ciblage"])
    n_exclus = avant - len(data)
    if n_exclus:
        st.caption(f"{n_exclus:,} ménages exclus (valeur manquante sur région, statut ou score).")
    if data.empty:
        st.warning("Aucune donnée exploitable.")
        return

    section_title("Filtres d'analyse", "Les indicateurs se recalculent selon votre sélection.", "⚙️")
    with st.container(border=True):
        f1, f2, f3 = st.columns([1.4, 1, 1])
        regions = sorted(data["regions"].astype(str).unique().tolist())
        with f1:
            selected_regions = st.multiselect("Région(s)", options=regions, default=regions)
        with f2:
            selected_status = st.selectbox("Statut observé",
                                           ["Tous", "Bénéficiaires", "Non-bénéficiaires"])
        with f3:
            selected_priority = st.selectbox("Niveau de priorité",
                                             ["Tous", "Au-dessus du seuil de priorité",
                                              "Sous le seuil de priorité"])
        score_range = st.slider("Plage du score", 0.0, 1.0, (0.0, 1.0), 0.01)

    current = data[data["regions"].astype(str).isin(selected_regions)].copy()
    if selected_status == "Bénéficiaires":
        current = current[current["beneficiaire_norm"] == "Oui"]
    elif selected_status == "Non-bénéficiaires":
        current = current[current["beneficiaire_norm"] == "Non"]
    if selected_priority.startswith("Au-dessus"):
        current = current[current["score_ciblage"] >= SEUIL_PRIO]
    elif selected_priority.startswith("Sous"):
        current = current[current["score_ciblage"] < SEUIL_PRIO]
    current = current[current["score_ciblage"].between(*score_range, inclusive="both")]

    if current.empty:
        st.warning("Aucun ménage ne correspond aux filtres sélectionnés.")
        return
    if selected_status != "Tous":
        st.caption("Le filtre « Statut observé » modifie la distribution des scores : "
                   "le score moyen affiché ne représente pas toute la population.")

    n_scope = len(current)
    n_obs_benef = int((current["beneficiaire_norm"] == "Oui").sum())
    n_prior = int((current["score_ciblage"] >= SEUIL_PRIO).sum())
    rate_benef = n_obs_benef / n_scope * 100
    mean_score = current["score_ciblage"].mean()

    section_title("Indicateurs clés", "Valeurs calculées sur le périmètre filtré.", "📌")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Exploitations analysées", f"{n_scope:,}")
    k2.metric("Bénéficiaires observés", f"{n_obs_benef:,}",
              f"{rate_benef:.1f}% du périmètre", delta_color="off")
    k3.metric("Au-dessus du seuil de priorité", f"{n_prior:,}",
              f"{n_prior / n_scope * 100:.1f}% du périmètre", delta_color="off")
    k4.metric("Score moyen", f"{mean_score:.3f}")
    divider()

    c1, c2 = st.columns(2)
    with c1:
        section_title("Distribution des scores", "Répartition des probabilités prédites", "📈")
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(current["score_ciblage"], bins=30, color="#2E86AB", edgecolor="white")
        ax.axvline(SEUIL_OP, color="red", ls="--", label=f"Seuil opérationnel {SEUIL_OP:.3f}")
        ax.axvline(SEUIL_PRIO, color="green", ls="--", label=f"Seuil de priorité (top 30 %) {SEUIL_PRIO:.3f}")
        ax.set_xlabel("Score de ciblage")
        ax.set_ylabel("Nombre de ménages")
        ax.legend()
        ax.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig)
        plt.close(fig)

    with c2:
        section_title("Types de subventions", "Répartition (hors 'Aucune')", "🎁")
        if "type_subvention" in current.columns:
            subv = current["type_subvention"].value_counts()
            subv = subv[subv.index != "Aucune"]
            if not subv.empty:
                _barh_compte(subv, "Set2")
            else:
                st.info("Aucune subvention spécifique sur ce périmètre.")
        else:
            st.info("Colonne « type_subvention » indisponible.")
    divider()

    c3, c4 = st.columns(2)
    with c3:
        section_title("Typologie des exploitations", "Segmentation K-Means", "👥")
        clusters_df = load_clusters() if "load_clusters" in globals() else None
        if clusters_df is not None and "key" in current.columns:
            df_typo = current.merge(clusters_df, on="key", how="inner")
            perdus = n_scope - len(df_typo)
            if "cluster_nom" in df_typo.columns and not df_typo.empty:
                _barh_compte(df_typo["cluster_nom"].value_counts(), "YlGn")
                if perdus > 0:
                    st.caption(f"{perdus:,} ménages sans typologie disponible.")
            else:
                st.info("Typologie indisponible sur ce périmètre.")
        else:
            st.info("Typologie indisponible.")

    with c4:
        section_title("Accès au crédit", "Répartition des ménages", "💰")
        if "credit_recu" in current.columns:
            _countplot_statut(current, "credit_recu", "A reçu un crédit")
        else:
            st.info("Colonne « credit_recu » indisponible.")
    divider()

    c5, c6 = st.columns(2)
    with c5:
        section_title("Genre du chef de ménage", "Répartition par statut", "👤")
        if "sexe_cm" in current.columns:
            _countplot_statut(current, "sexe_cm", "Sexe")
        else:
            st.info("Colonne « sexe_cm » indisponible.")
    with c6:
        section_title("Membres d'une organisation", "Appartenance à une coopérative", "🤝")
        if "mem_org" in current.columns:
            _countplot_statut(current, "mem_org", "Membre d'une organisation")
        else:
            st.info("Colonne « mem_org » indisponible.")
    divider()

    section_title("Analyse régionale", "Comparaison des régions selon le statut observé.", "🗺️")
    reg = (current.assign(_benef=(current["beneficiaire_norm"] == "Oui").astype(int))
           .groupby("regions", as_index=False)
           .agg(effectif=("_benef", "size"), beneficiaires=("_benef", "sum"),
                taux=("_benef", "mean"), score_moyen=("score_ciblage", "mean")))
    reg["non_beneficiaires"] = reg["effectif"] - reg["beneficiaires"]

    rc, rt = st.columns([1.3, 1])
    with rc:
        reg_sorted = reg.sort_values("effectif", ascending=True)
        fig, ax = plt.subplots(figsize=(8, max(4, 0.38 * len(reg))))
        ax.barh(reg_sorted["regions"], reg_sorted["beneficiaires"],
                color="#2E7D32", label="Bénéficiaires")
        ax.barh(reg_sorted["regions"], reg_sorted["non_beneficiaires"],
                left=reg_sorted["beneficiaires"], color="#D1495B", label="Non-bénéficiaires")
        ax.set_xlabel("Nombre de ménages")
        ax.legend(loc="lower right")
        ax.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig)
        plt.close(fig)
    with rt:
        show = reg.sort_values("taux", ascending=False).copy()
        show["Taux"] = show["taux"].map(lambda x: f"{x:.1%}")
        show["Score moyen"] = show["score_moyen"].map(lambda x: f"{x:.3f}")
        show = show.rename(columns={"regions": "Région", "effectif": "Effectif",
                                    "beneficiaires": "Bénéf."})
        st.dataframe(show[["Région", "Effectif", "Bénéf.", "Taux", "Score moyen"]],
                     use_container_width=True, hide_index=True)
    divider()

    section_title("Performance du modèle",
                  f"Évaluation fixe sur le jeu de test — seuil de décision : {SEUIL_MODELE:.3f}.", "🎯")

    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Rappel", f"{m['recall']:.3f}")
    p2.metric("Précision", f"{m['precision']:.3f}")
    p3.metric("F1-score", f"{m['f1']:.3f}")
    p4.metric("AUC-ROC", f"{m['auc']:.3f}")
    if m.get("accuracy"):
        st.caption(f"Exactitude : {m['accuracy']:.3f} (à interpréter avec prudence si les classes sont déséquilibrées).")

    cm = np.asarray(
        evaluation.get(
            "matrice_confusion",
            evaluation.get("confusion_matrix", [])
        ),
        dtype=int
    )
    if cm.shape == (2, 2):
        cmat, cmnote = st.columns([1.15, 1])
        with cmat:
            fig, ax = plt.subplots(figsize=(5, 3.5))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", cbar=False, ax=ax,
                        xticklabels=["Prédit Non", "Prédit Oui"],
                        yticklabels=["Réel Non", "Réel Oui"])
            st.pyplot(fig)
            plt.close(fig)
        with cmnote:
            st.markdown(f"""
**Détail de la classification (jeu de test) :**
- ✅ Vrais négatifs (bien exclus) : **{cm[0, 0]:,}**
- ⚠️ Faux positifs (inclus à tort) : **{cm[0, 1]:,}**
- ❌ Faux négatifs (exclus à tort) : **{cm[1, 0]:,}**
- 🎯 Vrais positifs (bien ciblés) : **{cm[1, 1]:,}**
""")


# ============================================================
# PAGE : À PROPOS
# ============================================================
def about_page():
    hero("À propos du projet", "Contexte, méthodologie et informations sur l'étude", emoji="👥")

    st.markdown("""
    <div style='background: white; border-radius: 12px; padding: 30px; box-shadow: 0 4px 10px rgba(0,0,0,0.05); margin-bottom: 20px;'>
        <h3 style='color: #2E7D32; margin-top: 0;'>🎯 Objectif de l'étude</h3>
        <p style='color: #444; line-height: 1.6; font-size: 1.05rem;'>
        Ce projet vise à <strong>diagnostiquer le ciblage actuel des subventions en intrants agricoles</strong> au Sénégal. 
        À partir des données de l'enquête <strong>PAPA 2022</strong> (4 533 ménages), l'étude propose un modèle de Machine Learning 
        capable d'identifier les profils similaires aux bénéficiaires observés, comme outil de diagnostic et non comme mécanisme d'allocation.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 🛠️ Notre approche méthodologique")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        <div class='custom-card' style='border-top: 4px solid #1976D2; height: 100%;'>
            <h4 style='color: #1976D2; margin-top: 0;'>1. Données & Nettoyage</h4>
            <p style='color: #5D6D5D; font-size: 0.9rem; line-height: 1.5;'>
            Fusion de 22 bases secondaires, filtrage des cultures pluviales, traitement des valeurs manquantes et sélection des 47 variables les plus pertinentes.
            </p>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class='custom-card' style='border-top: 4px solid #F9A825; height: 100%;'>
            <h4 style='color: #F9A825; margin-top: 0;'>2. Modélisation</h4>
            <p style='color: #5D6D5D; font-size: 0.9rem; line-height: 1.5;'>
            Comparaison de 10 algorithmes. Le modèle final est une <strong>Régression Logistique</strong> optimisée avec un seuil opérationnel de 0,40 pour maximiser le Rappel.
            </p>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div class='custom-card' style='border-top: 4px solid #2E7D32; height: 100%;'>
            <h4 style='color: #2E7D32; margin-top: 0;'>3. Déploiement</h4>
            <p style='color: #5D6D5D; font-size: 0.9rem; line-height: 1.5;'>
            Création d'une application web interactive avec Streamlit, intégrant les explications SHAP pour la transparence et un module de diagnostic de masse.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_author, col_info = st.columns(2)
    with col_author:
        st.markdown("""
        <div style='background: #F1F8E9; border-radius: 12px; padding: 25px; border-left: 5px solid #2E7D32;'>
            <h3 style='color: #2E7D32; margin-top: 0;'>👩‍🎓 Auteur du projet</h3>
            <ul style='color: #444; line-height: 1.8; list-style-type: none; padding-left: 0;'>
                <li><strong>Nom :</strong> Ngone NDAO</li>
                <li><strong>Formation :</strong> Master Statistique et Informatique Décisionnelle (SID)</li>
                <li><strong>Année :</strong> 2025 / 2026</li>
                <li><strong>Cadre :</strong> Mémoire de fin d'études</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    with col_info:
        st.markdown("""
        <div style='background: #E3F2FD; border-radius: 12px; padding: 25px; border-left: 5px solid #1976D2;'>
            <h3 style='color: #1976D2; margin-top: 0;'>📚 Source des données</h3>
            <ul style='color: #444; line-height: 1.8; list-style-type: none; padding-left: 0;'>
                <li><strong>Enquête :</strong> PAPA (Projet d'Appui aux Politiques Agricoles)</li>
                <li><strong>Collecte :</strong> Campagne agricole 2022</li>
                <li><strong>Institution :</strong> DAPSA / Ministère de l'Agriculture du Sénégal</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    # ✅ AJOUT : Limites et perspectives (PMT)
    st.markdown("---")
    st.markdown("""
    <div style='background: #FFF3E0; border-radius: 12px; padding: 20px; border-left: 5px solid #EF6C00;'>
        <h4 style='color: #E65100; margin-top: 0;'>📌 Limites et perspectives</h4>
        <p style='color: #5D4037; line-height: 1.6;'>
        Le score produit par le modèle traduit la probabilité estimée d'appartenir au profil 
        des bénéficiaires observés dans les données ; il ne constitue pas une mesure directe 
        de la vulnérabilité des exploitations ni de leur éligibilité aux subventions. 
        En perspective, un critère d'éligibilité fondé sur la vulnérabilité (par exemple via 
        le <em>Proxy Means Testing</em> ou un indicateur de pauvreté) pourrait compléter cet 
        outil de diagnostic pour orienter les décisions d'allocation.
        </p>
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# SIDEBAR
# ============================================================
def create_sidebar():
    with st.sidebar:
        st.markdown("""<div style='text-align: center;'><h2 style='color: #F9A825;'>🌾 PAPA 2022</h2></div>""", unsafe_allow_html=True)
        st.markdown("---")
        st.markdown("### 🧭 Navigation")

        menu_options = {
            "🏠 Accueil": "home",
            "🔍 Analyse Exploratoire": "exploration",
            "🤖 Prédiction & Modélisation": "prediction",
            "📊 Dashboard": "dashboard",
            "👥 À propos": "about",
        }

        for label, key in menu_options.items():
            is_active = st.session_state.menu_choice == label
            if st.button(label, key=key, use_container_width=True, type="primary" if is_active else "secondary"):
                st.session_state.menu_choice = label
                st.rerun()


# ============================================================
# ROUTAGE
# ============================================================
def main():
    if "menu_choice" not in st.session_state:
        st.session_state.menu_choice = "🏠 Accueil"

    create_sidebar()

    choice = st.session_state.menu_choice
    if choice == "🏠 Accueil":
        home_page()
    elif choice == "🔍 Analyse Exploratoire":
        exploration_page()
    elif choice == "🤖 Prédiction & Modélisation":
        prediction_page()
    elif choice == "📊 Dashboard":
        dashboard_page()
    else:
        about_page()

    footer()


if __name__ == "__main__":
    main()