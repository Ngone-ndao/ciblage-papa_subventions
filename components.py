"""Composants HTML réutilisables pour une interface cohérente."""
import html
import streamlit as st


def hero(title: str, subtitle: str, emoji: str = "🌾", eyebrow: str = "PAPA 2022"):
    """Bannière premium commune à toutes les pages."""
    title_safe = html.escape(str(title))
    subtitle_safe = html.escape(str(subtitle))
    eyebrow_safe = html.escape(str(eyebrow))
    st.markdown(f"""
    <section class="hero">
      <div class="hero-eyebrow">{eyebrow_safe}</div>
      <h1>{emoji} {title_safe}</h1>
      <p>{subtitle_safe}</p>
    </section>
    """, unsafe_allow_html=True)


def divider():
    st.markdown('<hr style="border:0;height:1px;background:#DFE8E0;margin:28px 0;">',
                unsafe_allow_html=True)


def section_title(title: str, subtitle: str = "", emoji: str = ""):
    st.markdown(f"## {emoji} {title}".strip())
    if subtitle:
        st.caption(subtitle)


def info_card(title: str, value: str, label: str, color: str = "#26734D"):
    title, value, label = map(lambda x: html.escape(str(x)), (title, value, label))
    st.markdown(f"""
    <div class="info-card" style="border-top-color:{color};">
      <h4>{title}</h4><div class="value" style="color:{color};">{value}</div>
      <div class="label">{label}</div>
    </div>""", unsafe_allow_html=True)


def objective_card(emoji: str, title: str, text: str, color: str = "#26734D"):
    title, text = html.escape(str(title)), html.escape(str(text))
    st.markdown(f"""
    <div class="custom-card" style="border-left-color:{color};">
      <h3 style="color:{color};margin:0 0 8px;">{emoji} {title}</h3>
      <p style="color:#52645A;margin:0;">{text}</p>
    </div>""", unsafe_allow_html=True)


def tech_badge(emoji: str, name: str, color: str):
    name = html.escape(str(name))
    st.markdown(f"""
    <div style="background:{color};color:white;padding:18px 12px;border-radius:13px;
                text-align:center;min-height:105px;display:flex;flex-direction:column;
                justify-content:center;box-shadow:0 5px 15px rgba(0,0,0,.10);">
      <div style="font-size:1.8rem;">{emoji}</div>
      <div style="margin-top:8px;font-weight:750;font-size:.95rem;">{name}</div>
    </div>""", unsafe_allow_html=True)


def footer():
    st.markdown("""
    <footer class="footer">
      <div style="text-align:center;">
        <p style="margin:0;font-size:1rem;font-weight:750;color:white;">
          🌾 Aide à la décision pour le ciblage des subventions agricoles
        </p>
        <p style="margin:7px 0 0;font-size:.85rem;">
          Projet PAPA · Enquête 2022 · Master Statistique et Informatique Décisionnelle
        </p>
        <p style="margin:10px 0 0;font-size:.78rem;opacity:.75;">
          Outil d'appui à l'analyse — les résultats ne remplacent pas les critères officiels d'éligibilité.
        </p>
      </div>
    </footer>
    """, unsafe_allow_html=True)
