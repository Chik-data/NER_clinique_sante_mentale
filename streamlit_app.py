# -*- coding: utf-8 -*-
# Démo d'analyse d'erreurs NER — visualise, dialogue par dialogue, les entités
# prédites par d4data/biomedical-ner-all sur des dialogues de santé mentale,
# colorées selon leur statut TP / FN / FP (matching span-level strict).
# Accompagne l'étude de faisabilité (cf. notebook et README du dépôt).

import os
import json
import html
from typing import List, Dict

import streamlit as st
import streamlit.components.v1 as components


# -------------------------
# Fonctions utilitaires
# -------------------------
def normalize_spans(raw_spans: List) -> List[Dict]:
    """Uniformise le format des spans : [start, end, label, text, status]."""
    normalized = []
    for s in raw_spans:
        if not s:
            continue
        try:
            start, end, label, text, status = s
        except ValueError:
            start, end, label, text = s
            status = ""
        normalized.append({
            "start": int(start), "end": int(end),
            "label": label, "text": text, "status": status,
        })
    return normalized


def build_html(text: str, spans: List[Dict],
               colors: Dict[str, str] = None,
               show_tp=True, show_fn=True, show_fp=True,
               text_color="black") -> str:
    """Construit un fragment HTML avec surlignage selon TP / FN / FP."""
    if colors is None:
        colors = {"TP": "#a6e3a1", "FN": "#ffd2a6", "FP": "#c7d2ff"}

    # Filtrage des spans selon les cases cochées
    allowed = {s for s, v in zip(("TP", "FN", "FP"), (show_tp, show_fn, show_fp)) if v}
    spans = [s for s in spans if s["status"] in allowed]

    # Positions de coupe
    boundaries = {0, len(text)}
    for s in spans:
        boundaries |= {s["start"], s["end"]}
    boundaries = sorted(boundaries)

    priority = {"TP": 3, "FN": 2, "FP": 1}

    parts = []
    for i in range(len(boundaries) - 1):
        a, b = boundaries[i], boundaries[i + 1]
        segment = text[a:b]
        # spans couvrant ce segment (gère aussi les chevauchements partiels)
        covering = [s for s in spans if s["start"] <= a and b <= s["end"]]
        if covering:
            chosen = max(covering, key=lambda x: priority.get(x["status"], 0))
            color = colors.get(chosen["status"], "#fff")
            label = chosen["label"]                       # BUG corrigé
            status = chosen["status"]
            tip = html.escape(f"{status} · {label}")
            parts.append(
                f'<span title="{tip}" '
                f'style="background:{color}; padding:2px 4px; border-radius:4px;">'
                f'{html.escape(segment)}</span>'
            )
        else:
            parts.append(html.escape(segment))

    # Légende construite UNE fois, hors de la boucle (BUG corrigé)
    legend = (
        '<div style="margin-bottom:8px;">'
        + "".join(
            f'<span style="background:{colors[s]};padding:4px;border-radius:4px;'
            f'margin-right:6px">{s}</span>'
            for s in ["TP", "FN", "FP"]
        )
        + "</div>"
    )
    return (
        f'<div style="font-family: sans-serif; font-size:14px; line-height:1.6; '
        f'color:{text_color};">{legend}{"".join(parts)}</div>'
    )


def charger_json_liste(json_path: str):
    with open(json_path, mode="r", encoding="utf-8") as f:
        return json.load(f)


def metriques_globales(all_spans: List[List[Dict]]) -> Dict[str, float]:
    """Précision / rappel / F1 (strict) agrégés sur tous les dialogues,
    recalculés depuis les statuts — doivent correspondre au notebook."""
    TP = FP = FN = 0
    for spans in all_spans:
        for s in spans:
            if s["status"] == "TP":
                TP += 1
            elif s["status"] == "FP":
                FP += 1
            elif s["status"] == "FN":
                FN += 1
    precision = TP / (TP + FP) if (TP + FP) else 0.0
    recall = TP / (TP + FN) if (TP + FN) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"TP": TP, "FP": FP, "FN": FN, "P": precision, "R": recall, "F1": f1}


# -------------------------
# Chargement des données
# -------------------------
base = os.path.dirname(__file__)
texts_gold = charger_json_liste(os.path.join(base, "texts_gold.json"))
clinical_ents_with_status = charger_json_liste(
    os.path.join(base, "clinical_ents_with_status.json"))

# -------------------------
# Interface
# -------------------------
st.set_page_config(page_title="Analyse d'erreurs NER — TP / FN / FP", layout="wide")
st.title("Analyse d'erreurs NER clinique sur dialogues de santé mentale")
st.caption(
    "Étude de faisabilité : un NER biomédical pré-entraîné (d4data/biomedical-ner-all) "
    "appliqué à des dialogues de soutien psychologique. Chaque entité est colorée selon "
    "son statut — vrai positif (TP), faux négatif (FN), faux positif (FP) — par matching "
    "d'empans strict contre une annotation de référence."
)

if not texts_gold or not clinical_ents_with_status:
    st.error("Aucun texte ou entité chargé. Vérifie texts_gold.json et clinical_ents_with_status.json.")
    st.stop()

# --- Panneau de métriques global (cohérent avec le notebook) ---
all_spans = [normalize_spans(e) for e in clinical_ents_with_status]
g = metriques_globales(all_spans)
st.subheader("Résultat global (10 dialogues, matching strict)")
c1, c2, c3 = st.columns(3)
c1.metric("Précision", f"{g['P']:.1%}")
c2.metric("Rappel", f"{g['R']:.1%}")
c3.metric("F1", f"{g['F1']:.1%}")
st.caption(f"TP = {g['TP']} · FP = {g['FP']} · FN = {g['FN']}  →  "
           f"rappel très faible : le modèle ne transfère pas au domaine conversationnel.")

st.divider()

# --- Inspection dialogue par dialogue ---
idx = st.sidebar.number_input("Index du dialogue", min_value=0,
                              max_value=len(texts_gold) - 1, value=0, step=1)
show_tp = st.sidebar.checkbox("Afficher TP", value=True)
show_fn = st.sidebar.checkbox("Afficher FN", value=True)
show_fp = st.sidebar.checkbox("Afficher FP", value=True)

theme = st.get_option("theme.base")
text_color = "white" if theme == "dark" else "black"

spans = all_spans[idx]
html_code = build_html(texts_gold[idx], spans,
                       show_tp=show_tp, show_fn=show_fn, show_fp=show_fp,
                       text_color=text_color)
components.html(html_code, height=320, scrolling=True)

# Compteurs du dialogue sélectionné
tp = sum(1 for s in spans if s["status"] == "TP")
fn = sum(1 for s in spans if s["status"] == "FN")
fp = sum(1 for s in spans if s["status"] == "FP")
st.subheader("Statistiques du dialogue sélectionné")
st.write(f"- **Total entités affichées** : {len(spans)}")
st.write(f"- **Vrais positifs (TP)** : {tp}")
st.write(f"- **Faux négatifs (FN)** : {fn}")
st.write(f"- **Faux positifs (FP)** : {fp}")
