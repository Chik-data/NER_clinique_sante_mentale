"""
Évaluation NER au niveau entité (span-based) par matching d'offsets de caractères.

Convention suivie : évaluation au niveau ENTITÉ (CoNLL / seqeval), où une entité
est un empan (start, end, label). C'est le standard pour rapporter un F1 de NER.
On fournit 2 régimes de matching :

  - STRICT (mesure principale) : un vrai positif exige des offsets ET un label
    tous 2 strictement identiques entre prédiction et référence (gold).
  - RELÂCHÉ par chevauchement (mesure secondaire) : un vrai positif exige un
    label identique et un CHEVAUCHEMENT des offsets (frontières non exactes
    tolérées). L'écart entre matchning strict et matching relâché sépare les
    vraies omissions des simples erreurs de frontière (tokenisation).

Contrat de données :
  gold_per_doc : list[list[tuple]]  — une liste par dialogue ; chaque entité = (start, end, label)
  pred_per_doc : list[list[tuple]]  — idem pour les prédictions du modèle
  Les offsets suivent la convention Python : start inclus, end exclu (texte[start:end]).
"""

from collections import Counter, defaultdict


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _prf(tp, fp, fn):
    """Précision, rappel, F1 à partir des comptes. Renvoie (P, R, F1)."""
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def _overlap(a, b):
    """Deux empans (start, end) se chevauchent-ils ? (end exclu)."""
    return a[0] < b[1] and b[0] < a[1]


# --------------------------------------------------------------------------- #
# Matching STRICT (ensembliste) — un seul dialogue
# --------------------------------------------------------------------------- #
def _match_strict_doc(gold, pred):
    """
    gold, pred : listes de tuples (start, end, label) pour UN dialogue.
    Renvoie (tp_set, fp_set, fn_set, mismatch_count).

    - TP  : empan (start, end, label) identique des deux côtés.
    - FP  : empan prédit absent du gold.
    - FN  : empan gold absent des prédictions.
    - Mismatch (diagnostic) : mêmes (start, end) des deux côtés mais label différent.
      Un mismatch est DÉJÀ compté comme 1 FP (côté prédiction) + 1 FN (côté gold) ;
      on le recense séparément uniquement pour l'analyse d'erreurs.
    """
    gold_set = set(gold)
    pred_set = set(pred)

    tp = gold_set & pred_set
    fp = pred_set - gold_set
    fn = gold_set - pred_set

    # Mismatch : (start, end) en commun mais label divergent
    gold_spans_only = {(s, e): l for (s, e, l) in gold}
    mismatch = 0
    for (s, e, l) in fp:                       # parmi les prédictions fausses
        if (s, e) in gold_spans_only and gold_spans_only[(s, e)] != l:
            mismatch += 1

    return tp, fp, fn, mismatch


# --------------------------------------------------------------------------- #
# Matching RELÂCHÉ (chevauchement, greedy) — un seul dialogue
# --------------------------------------------------------------------------- #
def _match_relaxed_doc(gold, pred):
    """
    Matching glouton : pour chaque empan gold, on cherche un empan prédit NON
    encore apparié, de même label, dont les offsets chevauchent. Choix glouton
    documenté (suffisant car peu de chevauchements multiples par label en pratique).
    Renvoie (tp_count, fp_count, fn_count, tp_pairs).
    """
    pred_used = [False] * len(pred)
    tp_pairs = []
    fn_count = 0

    for (gs, ge, gl) in gold:
        found = False
        for k, (ps, pe, pl) in enumerate(pred):
            if not pred_used[k] and pl == gl and _overlap((gs, ge), (ps, pe)):
                pred_used[k] = True
                tp_pairs.append(((gs, ge, gl), (ps, pe, pl)))
                found = True
                break
        if not found:
            fn_count += 1

    tp_count = len(tp_pairs)
    fp_count = pred_used.count(False)          # prédictions jamais appariées
    return tp_count, fp_count, fn_count, tp_pairs


# --------------------------------------------------------------------------- #
# Agrégation sur tout le corpus (micro) + détail par label
# --------------------------------------------------------------------------- #
def compute_ner_metrics(gold_per_doc, pred_per_doc):
    """
    Calcule les métriques NER strictes et relâchées, en micro-moyenne (poolées
    sur tous les dialogues) et par label.

    Renvoie un dict :
      {
        "strict":  {"micro": (P,R,F1), "counts": {TP,FP,FN}, "mismatch": int,
                    "per_label": {label: {"P","R","F1","TP","FP","FN"}},
                    "macro_f1": float},
        "relaxed": {"micro": (P,R,F1), "counts": {TP,FP,FN}},
        "n_docs": int, "n_gold": int, "n_pred": int
      }
    """
    assert len(gold_per_doc) == len(pred_per_doc), "gold et pred : nombre de dialogues différent"

    # --- STRICT : comptes globaux et par label ---
    TP = FP = FN = MIS = 0
    per_label = defaultdict(lambda: Counter())   # label -> Counter(TP/FP/FN)

    for gold, pred in zip(gold_per_doc, pred_per_doc):
        tp, fp, fn, mis = _match_strict_doc(gold, pred)
        TP += len(tp); FP += len(fp); FN += len(fn); MIS += mis
        for (_, _, l) in tp:
            per_label[l]["TP"] += 1
        for (_, _, l) in fp:
            per_label[l]["FP"] += 1
        for (_, _, l) in fn:
            per_label[l]["FN"] += 1

    strict_micro = _prf(TP, FP, FN)

    per_label_out, f1s = {}, []
    for label, c in sorted(per_label.items()):
        p, r, f = _prf(c["TP"], c["FP"], c["FN"])
        per_label_out[label] = {"P": p, "R": r, "F1": f,
                                "TP": c["TP"], "FP": c["FP"], "FN": c["FN"]}
        # macro : on ne moyenne que sur les labels présents dans le gold
        if c["TP"] + c["FN"] > 0:
            f1s.append(f)
    macro_f1 = sum(f1s) / len(f1s) if f1s else 0.0

    # --- RELÂCHÉ : comptes globaux ---
    rTP = rFP = rFN = 0
    for gold, pred in zip(gold_per_doc, pred_per_doc):
        tp, fp, fn, _ = _match_relaxed_doc(gold, pred)
        rTP += tp; rFP += fp; rFN += fn
    relaxed_micro = _prf(rTP, rFP, rFN)

    return {
        "strict": {"micro": strict_micro,
                   "counts": {"TP": TP, "FP": FP, "FN": FN},
                   "mismatch": MIS,
                   "per_label": per_label_out,
                   "macro_f1": macro_f1},
        "relaxed": {"micro": relaxed_micro,
                    "counts": {"TP": rTP, "FP": rFP, "FN": rFN}},
        "n_docs": len(gold_per_doc),
        "n_gold": sum(len(g) for g in gold_per_doc),
        "n_pred": sum(len(p) for p in pred_per_doc),
    }


def print_report(m):
    """Affichage lisible du dict renvoyé par compute_ner_metrics."""
    sp, sr, sf = m["strict"]["micro"]
    rp, rr, rf = m["relaxed"]["micro"]
    sc = m["strict"]["counts"]
    print(f"Corpus : {m['n_docs']} dialogues | {m['n_gold']} entités gold | {m['n_pred']} prédites")
    print("-" * 64)
    print(f"STRICT  (micro) : P={sp:.1%}  R={sr:.1%}  F1={sf:.1%}   "
          f"[TP={sc['TP']} FP={sc['FP']} FN={sc['FN']}]")
    print(f"        mismatch (bon empan, mauvais label) : {m['strict']['mismatch']}")
    print(f"        macro-F1 (labels du gold)           : {m['strict']['macro_f1']:.1%}")
    print(f"RELÂCHÉ (micro) : P={rp:.1%}  R={rr:.1%}  F1={rf:.1%}")
    print("-" * 64)
    print("Par label (strict) :")
    rows = sorted(m["strict"]["per_label"].items(),
                  key=lambda kv: kv[1]["TP"] + kv[1]["FN"], reverse=True)
    print(f"  {'label':24s} {'P':>6} {'R':>6} {'F1':>6}  {'TP':>3} {'FP':>3} {'FN':>3}")
    for label, d in rows:
        print(f"  {label:24s} {d['P']:6.1%} {d['R']:6.1%} {d['F1']:6.1%}  "
              f"{d['TP']:3d} {d['FP']:3d} {d['FN']:3d}")


# --------------------------------------------------------------------------- #
# Préparation des empans à partir des données réelles
# --------------------------------------------------------------------------- #
def reconstruct_gold_spans(text, gold_terms, case_insensitive=True):
    """
    Reconstruit les empans (start, end, label) d'annotations faites au niveau
    du TERME, en localisant chaque terme dans le texte du dialogue.

    text       : str — le dialogue annoté
    gold_terms : list[(word, label)] — annotations gold (format terme + label)
    Renvoie (spans, not_found) :
      spans     = list[(start, end, label)]  (1ère occurrence du terme)
      not_found = list[(word, label)] non localisés (à documenter honnêtement)
    """
    hay = text.lower() if case_insensitive else text
    spans, not_found = [], []
    for (w, l) in gold_terms:
        needle = w.lower() if case_insensitive else w
        idx = hay.find(needle)
        if idx == -1:
            not_found.append((w, l))
        else:
            spans.append((idx, idx + len(w), l))
    return spans, not_found


def pred_to_spans(preds, labels_a_exclure=frozenset()):
    """Convertit la sortie du pipeline HF (aggregation_strategy='simple')
    en empans (start, end, label), en filtrant les labels malformés."""
    return [(e["start"], e["end"], e["entity_group"]) for e in preds
            if e.get("entity_group") not in labels_a_exclure]
