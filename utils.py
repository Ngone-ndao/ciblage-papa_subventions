"""Utilitaires de chargement des artefacts de l'application."""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import transformations  # noqa: F401

ROOT = Path(__file__).parent
APP = ROOT / "ciblage_app"


def _path(nom):
    chemin = APP / nom
    if not chemin.exists():
        raise FileNotFoundError(f"Fichier introuvable : {chemin}")
    return chemin


@st.cache_resource
def load_model():
    return joblib.load(_path("modele_final.pkl"))


@st.cache_data
def load_vars():
    with open(_path("vars.json"), "r", encoding="utf-8") as fichier:
        variables = json.load(fichier)
    if isinstance(variables, dict):
        variables = variables.get("variables_retenues", variables.get("vars_retenues", []))
    return variables


@st.cache_data
def load_meta():
    with open(_path("meta.json"), "r", encoding="utf-8") as fichier:
        return json.load(fichier)


@st.cache_data
def load_data_full():
    return pd.read_csv(_path("base_avec_scores.csv"))


@st.cache_data
def load_evaluation():
    return joblib.load(_path("evaluation_model.pkl"))


@st.cache_data
def load_clusters():
    chemin = APP / "clusters.csv"
    return pd.read_csv(chemin) if chemin.exists() else None