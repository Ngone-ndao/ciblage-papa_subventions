"""Identité visuelle professionnelle de l'application PAPA."""

CUSTOM_CSS = r"""
<style>
:root {
  --forest: #174B35;
  --green: #26734D;
  --leaf: #4D956B;
  --mint: #EAF3ED;
  --gold: #D6A642;
  --ink: #20312A;
  --muted: #718078;
  --paper: #F5F7F4;
  --line: #E1E9E2;
  --white: #FFFFFF;
  --shadow: 0 8px 26px rgba(23, 75, 53, .07);
}

html, body, [class*="css"] { font-family: "Inter", "Segoe UI", sans-serif; }
.stApp { background: var(--paper); color: var(--ink); }
[data-testid="stAppViewContainer"] > .main { background: var(--paper); }
.block-container { padding-top: 2rem; padding-bottom: 2.5rem; max-width: 1500px; }

/* Header Streamlit */
header[data-testid="stHeader"] { background: rgba(245,247,244,.92); }
[data-testid="stToolbar"] { right: 1rem; }

/* Hiérarchie éditoriale */
h1 { color: var(--forest); font-weight: 800; letter-spacing: -.035em; line-height: 1.15; }
h2 { color: var(--forest); font-weight: 750; letter-spacing: -.02em; margin-top: 1.6rem; }
h3 { color: var(--green); font-weight: 700; }
p, li { color: var(--ink); line-height: 1.65; }
.stCaption, [data-testid="stCaptionContainer"] { color: var(--muted); }

/* Bannière de page */
.hero {
  position: relative; overflow: hidden;
  background: linear-gradient(115deg, #143F2D 0%, #1E6243 58%, #347D56 100%);
  color: white; border-radius: 22px; padding: 34px 40px;
  margin: 0 0 28px; box-shadow: 0 14px 34px rgba(20,63,45,.18);
}
.hero:after {
  content: ""; position: absolute; width: 270px; height: 270px;
  border: 1px solid rgba(255,255,255,.13); border-radius: 50%;
  right: -55px; top: -105px; box-shadow: 0 0 0 28px rgba(255,255,255,.035), 0 0 0 58px rgba(255,255,255,.025);
}
.hero h1 { color: #fff !important; border: 0 !important; padding: 0 !important;
  margin: 0 0 10px !important; font-size: clamp(1.65rem, 3vw, 2.35rem) !important;
  line-height: 1.18 !important; position: relative; z-index: 1; }
.hero p { color: rgba(255,255,255,.86); margin: 0; font-size: 1.02rem; max-width: 780px; position: relative; z-index: 1; }
.hero .hero-eyebrow { color: #E8C879; text-transform: uppercase; letter-spacing: .13em;
  font-size: .72rem; font-weight: 800; margin-bottom: 12px; }

/* KPI Streamlit */
[data-testid="stMetric"] {
  background: var(--white); border: 1px solid var(--line); border-radius: 16px;
  padding: 18px 20px; box-shadow: var(--shadow); min-height: 112px;
}
[data-testid="stMetricLabel"] { color: var(--muted) !important; font-size: .78rem !important;
  font-weight: 700 !important; text-transform: uppercase; letter-spacing: .055em; }
[data-testid="stMetricValue"] { color: var(--forest) !important; font-weight: 800 !important; }
[data-testid="stMetricDelta"] { font-size: .78rem !important; }

/* Cartes réutilisables */
.custom-card, .info-card {
  background: var(--white); border: 1px solid var(--line); border-radius: 16px;
  padding: 22px; box-shadow: var(--shadow); height: 100%;
  transition: transform .18s ease, box-shadow .18s ease;
}
.custom-card { border-left: 4px solid var(--green); }
.custom-card:hover, .info-card:hover { transform: translateY(-3px); box-shadow: 0 12px 30px rgba(23,75,53,.11); }
.info-card { border-top: 4px solid var(--green); }
.info-card h4 { color: var(--muted); font-size: .78rem; text-transform: uppercase; letter-spacing: .06em; margin: 0 0 10px; }
.info-card .value { color: var(--forest); font-size: 2rem; font-weight: 800; line-height: 1.2; }
.info-card .label { color: var(--muted); font-size: .86rem; margin-top: 6px; }

/* Sidebar */
[data-testid="stSidebar"] { background: linear-gradient(180deg, #143F2D 0%, #1B563B 100%); }
[data-testid="stSidebar"] > div:first-child { background: transparent; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li,
[data-testid="stSidebar"] .stCaption { color: rgba(255,255,255,.78) !important; }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 { color: #F0D58E !important; }
[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.16); }
[data-testid="stSidebar"] .stButton > button {
  background: rgba(255,255,255,.075); color: #F7FAF7 !important;
  border: 1px solid rgba(255,255,255,.13); border-radius: 11px;
  text-align: left; justify-content: flex-start; padding: .68rem .85rem;
  font-weight: 600; box-shadow: none; transition: all .18s ease;
}
[data-testid="stSidebar"] .stButton > button:hover {
  background: rgba(255,255,255,.16); border-color: rgba(240,213,142,.65);
  transform: translateX(2px);
}
[data-testid="stSidebar"] .stButton > button[kind="primary"] {
  background: #F0D58E !important; color: #183F2D !important;
  border-color: #F0D58E !important; font-weight: 800;
}

/* Boutons et champs */
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {
  border-radius: 10px; font-weight: 700; transition: all .18s ease;
  min-height: 2.65rem;
}
.stButton > button[kind="primary"], .stFormSubmitButton > button {
  background: var(--green); border: 1px solid var(--green); color: white;
}
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button:hover {
  background: var(--forest); border-color: var(--forest); box-shadow: 0 5px 14px rgba(23,75,53,.18);
}
.stDownloadButton > button { background: #F1E5C8; color: #59451D; border: 1px solid #E7D5AA; }
.stDownloadButton > button:hover { background: #E9D7AC; color: #463515; }
[data-testid="stTextInput"] input, [data-testid="stNumberInput"] input,
[data-testid="stSelectbox"] > div, [data-testid="stMultiSelect"] > div,
[data-testid="stDateInput"] input { border-radius: 9px; }
[data-testid="stForm"] { background: white; border: 1px solid var(--line);
  border-radius: 16px; padding: 22px; box-shadow: var(--shadow); }

/* Onglets */
[data-testid="stTabs"] [data-baseweb="tab-list"] { gap: 7px; border-bottom: 1px solid var(--line); }
[data-testid="stTabs"] [data-baseweb="tab"] { border-radius: 9px 9px 0 0; padding: 10px 16px; font-weight: 650; }
[data-testid="stTabs"] [aria-selected="true"] { color: var(--forest) !important; border-bottom-color: var(--gold) !important; }

/* Tableaux, graphiques et alertes */
[data-testid="stDataFrame"], [data-testid="stTable"] { border: 1px solid var(--line); border-radius: 13px; overflow: hidden; }
[data-testid="stPlotlyChart"], [data-testid="stPyplot"] { background: white; border: 1px solid var(--line); border-radius: 14px; padding: 8px; }
[data-testid="stAlert"] { border-radius: 12px; }

/* Pied de page */
.footer { background: #173F2E; color: white; padding: 25px 28px; border-radius: 16px;
  margin-top: 34px; border-top: 3px solid var(--gold); }
.footer p { color: rgba(255,255,255,.82); }

/* Séparateur et badges */
.badge { display:inline-block; padding:5px 11px; border-radius:30px; font-size:.73rem; font-weight:800; }
.badge-success { background:#E3F2E8; color:#205D3D; }
.badge-warning { background:#FBF1D8; color:#805D16; }
.badge-danger { background:#FBE7E5; color:#9B332B; }

@media (max-width: 768px) {
  .block-container { padding: 1rem 1rem 2rem; }
  .hero { padding: 26px 22px; border-radius: 16px; }
  [data-testid="stMetric"] { padding: 14px; min-height: 96px; }
}
</style>
"""
