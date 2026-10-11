## 1. Contexte et motivation

Dans le cadre du NLP, l'information disponible nécessaire à l'analyse exploratoire des données ou à l'alimentation de modèles de langage est souvent hétérogène et sous une forme non structurée où la donnée brute ne présente pas de schéma prédéfini avec des attributs clairs, des relations explicites et un format fixe standardisé. Cet état rend l'information difficile à analyser de façon automatique sans traitement manuel préalable parfois fastidieux et chronophage lorsque le volume de données est conséquent.

Or un des moyens de minimiser ce coût de traitement manuel peut être d'appliquer aux données brutes une couche automatisée capable de reconnaître une donnée structurée comme une personne et à la classer comme telle dans une base de données. C'est précisément ce que la tâche de *Named Entity Recognition* (NER) se propose de faire. Celle-ci consiste à identifier des segments textuels (mots, phrases, ou sous-séquences) puis à les catégoriser dans un schéma prédéfini d'entités selon le type sémantique auquel ils correspondent par rapport au contexte.

Formellement, étant donné une séquence de tokens x = (x₁, ..., x_T), la tâche de NER consiste à apprendre une fonction :

f_θ : X → Y

où Y est un ensemble de séquences d'étiquettes appartenant à un ensemble fini de labels L.

Elle est rendue possible grâce au fine-tuning sur des données annotées d'un modèle de langage pré-entraîné sur un large corpus textuel. Toutefois, la NER est une tâche d'apprentissage supervisée intrinsèquement dépendante du domaine auquel elle s'applique, puisque le schéma d'entités (= vocabulaire des labels (ou ensemble des catégories sémantiques) défini par une ontologie) se compose d'un nombre fini de labels spécifiques à ce domaine. Une ontologie courante standard en NER est par exemple l'ontologie CoNLL-2003 pour extraire des entités dans des articles de presse.

De plus, certaines données issues de thèmes comme la médecine imposent une annotation experte, ce qui peut rendre l'annotation d'un corpus d'entraînement longue et coûteuse, sans garantie d'obtenir un volume suffisant. C'est notamment le cas dans le domaine de la psychiatrie.

Dans ce contexte, une question naturelle se pose : est-il possible d'exploiter un modèle de NER entraîné sur un domaine source (ici biomédical) pour l'appliquer à un domaine cible connexe mais différent (ici des interactions psychothérapeutiques) ?

Formellement, un domaine peut être défini comme un couple :

D = (X, P(X))

où X est l'espace des entrées et P(X) la distribution des données.

Un **domain shift** correspond alors à une situation où :

P_S(X) ≠ P_T(X)

entre un domaine source D_S et un domaine cible D_T.

Dans ce cas, le modèle est confronté à une distribution différente de celle utilisée lors de son apprentissage, ce qui peut dégrader ses performances.

Les approches de **domain adaptation** visent précisément à réduire cet écart, par exemple en cherchant à apprendre une représentation φ(X) telle que :

P_S(φ(X)) ≈ P_T(φ(X))

Dans le cadre de ce projet, l'objectif n'est pas d'implémenter ces méthodes, mais d'évaluer en amont si un transfert direct est envisageable. Il s'agit donc de produire un diagnostic sur la transférabilité d'un modèle NER biomédical vers des dialogues en santé mentale.



## 2. Problématique

L'objectif du projet est d'évaluer la capacité d'un modèle de NER fine-tuné sur des données biomédicales à reconnaître des entités pertinentes dans des dialogues de soutien psychologique.

Ces données présentent plusieurs spécificités : un langage plus informel, une structure conversationnelle et une présence accrue de notions implicites liées au vécu et à l'accompagnement.

On cherche donc à estimer la performance du modèle sur une distribution cible différente :

E_{(X,Y) ~ P_T} [ ℓ(f_θ(X), Y) ]

La question centrale est la suivante :

> Un modèle NER biomédical peut-il être utilisé tel quel dans un domaine conversationnel en santé mentale, ou le domain shift rend-il ce transfert non pertinent ?



## 3. Données et modèle

Pour répondre à cette question, le projet repose sur :

* un modèle pré-entraîné de NER biomédical (`d4data/biomedical-ner-all`) ;
* un sous-ensemble annoté de dialogues.

Le modèle est appris sur une distribution source P_S(X,Y), tandis que l'évaluation est réalisée sur une distribution cible P_T(X,Y), avec P_S ≠ P_T.

Les annotations constituent un référentiel (*gold standard*) permettant d'approximer la distribution cible réelle.



## 4. Méthodologie

L'évaluation est réalisée au niveau des entités, chaque entité étant définie comme un triplet :

e = (start, end, label)

On définit alors un ensemble d'entités prédites Ê et un ensemble d'entités réelles E.

Les métriques sont définies comme :

Precision = |Ê ∩ E| / |Ê|
Recall = |Ê ∩ E| / |E|

F1 = 2 × (Precision × Recall) / (Precision + Recall)

Deux critères de correspondance sont utilisés :

* stricte : égalité exacte des triplets
* relâchée : intersection non vide des segments avec même label



## 5. Résultats

Sur un ensemble de taille |E| = 138 :

* |Ê| = 43
* Recall ≈ 0.058

Ce faible rappel indique que :

|Ê ∩ E| << |E|

L'erreur dominante est donc une erreur de type faux négatif, ce qui correspond à une incapacité du modèle à détecter une grande partie des entités présentes.

Le détail par label (matching strict, labels les plus fréquents dans le gold) révèle un clivage net entre le vocabulaire clinique et le vocabulaire thérapeutique :

| Label | Précision | Rappel | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| `Therapeutic_procedure` | 0,0 % | 0,0 % | **0,0 %** | 0 | 4 | 47 |
| `Sign_symptom` | 33,3 % | 20,8 % | 25,6 % | 5 | 10 | 19 |
| `Subject` | 0,0 % | 0,0 % | 0,0 % | 0 | 9 | 17 |
| `Administration` | 0,0 % | 0,0 % | 0,0 % | 0 | 0 | 13 |
| `Qualitative_concept` | 0,0 % | 0,0 % | 0,0 % | 0 | 0 | 8 |
| `Disease_disorder` | 40,0 % | 28,6 % | **33,3 %** | 2 | 3 | 5 |



## 6. Interprétation

Le domain shift observé peut être interprété comme une modification de la distribution conditionnelle :

P_S(Y|X) ≠ P_T(Y|X)

En particulier :

* certaines entités présentes dans P_T n'existent pas dans P_S
* certaines relations entre contexte et label sont modifiées

Cela explique pourquoi le modèle, bien qu'ayant appris une fonction f_θ pertinente sur P_S, ne généralise pas correctement sur P_T.



## 7. Conclusion

Le modèle testé n'est pas exploitable en l'état dans le domaine cible, car :

E_{P_T}[ ℓ(f_θ(X), Y) ] >> E_{P_S}[ ℓ(f_θ(X), Y) ]

Ce résultat met en évidence la nécessité d'une adaptation du modèle.



## 8. Contenu du projet

* notebook "etude_faisabilite_ner_clinique_sante_mentale.ipynb": pipeline complet et analyse ;
* module "ner_metrics.py" : implémentation des métriques ;
* application streamlit "streamlit_app.py" : visualisation des prédictions ;
* fichier d'échantillon annoté manuellement "texts_gold.json" : données utilisées pour l'évaluation.



## 9. Limites

L'échantillon réduit implique une estimation bruitée des métriques :

R̂ ≈ R ± ε avec une variance non négligeable.



## 10. Perspectives

Les pistes futures consistent à réduire le domain shift en rapprochant P_S et P_T, notamment via :

* fine-tuning sur données cibles
* apprentissage de représentations invariantes
* redéfinition du label space L
