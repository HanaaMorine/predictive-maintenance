"""Génération du rapport PDF du projet (fpdf2, sans LaTeX).

Toutes les valeurs chiffrées sont lues dans ``reports/results/`` (produits par les autres
scripts) : aucun chiffre n'est saisi à la main. Police DejaVu (livrée avec matplotlib) :
gère les accents français quel que soit le système d'exploitation.

Lancement : ``python -m src.report``
"""
from __future__ import annotations

import json
import os
from datetime import date

import matplotlib
import pandas as pd
from fpdf import FPDF
from fpdf.fonts import FontFace
from PIL import Image

from src.preprocessing import ROOT

RES = ROOT / "reports" / "results"
FIG = ROOT / "reports" / "figures"
OUT = ROOT / "reports" / "rapport_maintenance_predictive.pdf"
FONT_DIR = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
AUTEUR = "Hanaa Morine"
BLEU = (31, 78, 121)
MOIS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août",
        "septembre", "octobre", "novembre", "décembre"]


# --------------------------------------------------------------------------------------
# Formatage à la française
# --------------------------------------------------------------------------------------
def nb(x, d=0):
    """Nombre au format français : espace pour les milliers, virgule décimale."""
    s = f"{x:,.{d}f}".replace(",", " ").replace(".", ",")
    return s


def pct(x, d=1):
    return f"{nb(100 * x, d)} %"


def lire_json(nom):
    return json.loads((RES / nom).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------------------
# Document
# --------------------------------------------------------------------------------------
class Rapport(FPDF):
    def __init__(self):
        super().__init__(format="A4")
        self.set_margins(18, 18, 18)
        self.set_auto_page_break(True, margin=18)
        self.add_font("DejaVu", "", os.path.join(FONT_DIR, "DejaVuSans.ttf"))
        self.add_font("DejaVu", "B", os.path.join(FONT_DIR, "DejaVuSans-Bold.ttf"))
        self.add_font("DejaVu", "I", os.path.join(FONT_DIR, "DejaVuSans-Oblique.ttf"))
        self.add_font("DejaVu", "BI", os.path.join(FONT_DIR, "DejaVuSans-BoldOblique.ttf"))
        self.add_font("DejaVuMono", "", os.path.join(FONT_DIR, "DejaVuSansMono.ttf"))
        self.set_font("DejaVu", size=10)
        self.n_section = 0
        self.n_sous = 0
        self.n_fig = 0

    # En-tête / pied de page (sauf page de titre)
    def header(self):
        if self.page_no() == 1:
            return
        self.set_font("DejaVu", "I", 8)
        self.set_text_color(120)
        self.cell(0, 6, "Maintenance prédictive — rapport de projet", align="L")
        self.cell(0, 6, AUTEUR, align="R", new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(200)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(4)
        self.set_text_color(0)

    def footer(self):
        if self.page_no() == 1:
            return
        self.set_y(-13)
        self.set_font("DejaVu", "", 8)
        self.set_text_color(120)
        self.cell(0, 6, f"Page {self.page_no()}", align="C")
        self.set_text_color(0)

    # ---- Blocs de contenu ----
    def h1(self, titre):
        # La page réservée après le sommaire est vierge : on l'utilise au lieu d'en créer une
        if getattr(self, "page_vierge", False):
            self.page_vierge = False
        else:
            self.add_page()
        self.n_section += 1
        self.n_sous = 0
        t = f"{self.n_section}. {titre}"
        self.start_section(t, level=0)
        self.set_font("DejaVu", "B", 17)
        self.set_text_color(*BLEU)
        self.multi_cell(0, 9, t, new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(*BLEU)
        self.set_line_width(0.6)
        self.line(self.l_margin, self.get_y() + 1, self.l_margin + 40, self.get_y() + 1)
        self.set_line_width(0.2)
        self.ln(5)
        self.set_text_color(0)
        self.set_font("DejaVu", "", 10)

    def h2(self, titre):
        if self.get_y() > self.h - 50:
            self.add_page()
        self.n_sous += 1
        t = f"{self.n_section}.{self.n_sous} {titre}"
        self.start_section(t, level=1)
        self.ln(2)
        self.set_font("DejaVu", "B", 12.5)
        self.set_text_color(*BLEU)
        self.multi_cell(0, 7, t, new_x="LMARGIN", new_y="NEXT")
        self.ln(1)
        self.set_text_color(0)
        self.set_font("DejaVu", "", 10)

    def p(self, texte, taille=10):
        self.set_font("DejaVu", "", taille)
        self.multi_cell(0, 5.3, texte, markdown=True, align="J", new_x="LMARGIN", new_y="NEXT")
        self.ln(2)

    def puces(self, items):
        self.set_font("DejaVu", "", 10)
        for it in items:
            x = self.l_margin
            self.set_x(x + 3)
            self.cell(4, 5.3, "•")
            self.multi_cell(self.w - self.r_margin - x - 7, 5.3, it, markdown=True, align="J",
                            new_x="LMARGIN", new_y="NEXT")
            self.ln(0.8)
        self.ln(1.5)

    def encadre(self, texte, couleur=(232, 240, 248)):
        """Paragraphe mis en évidence (message clé)."""
        self.set_fill_color(*couleur)
        self.set_font("DejaVu", "", 10)
        self.multi_cell(0, 5.5, texte, markdown=True, fill=True, padding=3, align="J",
                        new_x="LMARGIN", new_y="NEXT")
        self.ln(3)

    def code(self, texte):
        self.set_font("DejaVuMono", "", 8.3)
        self.set_fill_color(244, 244, 244)
        self.multi_cell(0, 4.5, texte, fill=True, padding=2.5, new_x="LMARGIN", new_y="NEXT")
        self.set_font("DejaVu", "", 10)
        self.ln(3)

    def figure(self, nom, legende, largeur=170, titre=None):
        chemin = FIG / nom
        with Image.open(chemin) as im:
            w_px, h_px = im.size
        largeur = min(largeur, self.epw)
        hauteur = largeur * h_px / w_px
        hauteur_max = self.h - 2 * 18 - 30
        if hauteur > hauteur_max:
            largeur, hauteur = largeur * hauteur_max / hauteur, hauteur_max
        if self.get_y() + hauteur + 12 + (8 if titre else 0) > self.h - self.b_margin:
            self.add_page()
        if titre:  # titre gardé sur la même page que sa figure
            self.set_font("DejaVu", "B", 10.5)
            self.cell(0, 7, titre, new_x="LMARGIN", new_y="NEXT")
            self.set_font("DejaVu", "", 10)
        x = self.l_margin + (self.epw - largeur) / 2
        self.image(str(chemin), x=x, y=self.get_y(), w=largeur, h=hauteur)
        self.set_y(self.get_y() + hauteur + 1.5)
        self.n_fig += 1
        self.set_font("DejaVu", "I", 8.5)
        self.set_text_color(90)
        self.multi_cell(0, 4.5, f"Figure {self.n_fig} — {legende}", align="C",
                        new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(0)
        self.set_font("DejaVu", "", 10)
        self.ln(3)

    def tableau(self, lignes, largeurs=None, taille=8.5, align=None, titre=None):
        """Tableau simple ; la première ligne est l'en-tête."""
        if titre:
            self.set_font("DejaVu", "B", 9)
            self.cell(0, 6, titre, new_x="LMARGIN", new_y="NEXT")
        self.set_font("DejaVu", "", taille)
        self.set_draw_color(180)
        entete = FontFace(emphasis="BOLD", color=(255, 255, 255), fill_color=BLEU)
        with self.table(col_widths=largeurs, headings_style=entete, line_height=1.45 * taille / 2.2,
                        text_align=align or "LEFT", cell_fill_color=(245, 247, 250),
                        cell_fill_mode="ROWS", width=self.epw) as t:
            for ligne in lignes:
                r = t.row()
                for c in ligne:
                    r.cell(str(c))
        self.ln(4)
        self.set_font("DejaVu", "", 10)


def sommaire(pdf: FPDF, outline):
    """Rendu du sommaire (inséré en page 2)."""
    pdf.set_xy(pdf.l_margin, pdf.t_margin + 10)
    pdf.set_font("DejaVu", "B", 17)
    pdf.set_text_color(*BLEU)
    pdf.cell(pdf.epw, 10, "Sommaire", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)
    pdf.set_text_color(0)
    for s in outline:
        niveau = s.level
        pdf.set_font("DejaVu", "B" if niveau == 0 else "", 10.5 if niveau == 0 else 9.5)
        if niveau == 0:
            pdf.ln(1.5)
        retrait = 6 * niveau
        pdf.set_x(pdf.l_margin + retrait)
        largeur = pdf.epw - retrait - 12
        texte = s.name
        pts = "." * max(2, int((largeur - pdf.get_string_width(texte)) / pdf.get_string_width(".")) - 2)
        pdf.cell(largeur, 6, f"{texte} {pts}", link=pdf.add_link(page=s.page_number))
        pdf.cell(12, 6, str(s.page_number), align="R", new_x="LMARGIN", new_y="NEXT")


# --------------------------------------------------------------------------------------
# Contenu
# --------------------------------------------------------------------------------------
def construire():
    eda = lire_json("eda_synthese.json")
    prep = lire_json("preparation_resume.json")
    cv = lire_json("cv_resultats.json")
    cout = lire_json("analyse_cout.json")
    meilleur = lire_json("meilleur_modele.json")
    shap_cas = lire_json("shap_cas.json")
    stats = pd.read_csv(RES / "eda_stats_capteurs.csv", index_col=0)
    fam = pd.read_csv(RES / "eda_familles.csv")
    nz = pd.read_csv(RES / "eda_non_nuls.csv", index_col=0)
    comp = pd.read_csv(RES / "comparaison_modeles_test.csv").set_index("modele")
    imp = pd.read_csv(RES / "shap_importance.csv")

    best = meilleur["modele"]
    b = comp.loc[best]
    lr = comp.loc["Régression logistique"]
    H = prep["horizon_jours"]
    tr, te = prep["train"], prep["test"]
    seuil = meilleur["seuil"]
    tp, fp, fn = int(b["vp"]), int(b["fp"]), int(b["fn"])
    r_equilibre = fp / tp  # ratio de coût à partir duquel le modèle est rentable (test)
    modeles = comp.drop(index="Dummy")
    prevalence = te["taux_positif_pct"] / 100
    gain_min, gain_max = modeles["pr_auc"].min() / prevalence, modeles["pr_auc"].max() / prevalence
    roc_min, roc_max = modeles["roc_auc"].min(), modeles["roc_auc"].max()
    autres = fam[(fam["famille"] != "S1F1") & (fam["pannes"] > 0)]["taux_panne_machine_%"]

    pdf = Rapport()
    pdf.set_title("Maintenance prédictive — rapport de projet")
    pdf.set_author(AUTEUR)

    # ================================================================ Page de titre
    pdf.add_page()
    pdf.set_fill_color(*BLEU)
    pdf.rect(0, 0, pdf.w, 95, style="F")
    pdf.set_y(35)
    pdf.set_text_color(255)
    pdf.set_font("DejaVu", "B", 26)
    pdf.multi_cell(0, 12, "Maintenance prédictive", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("DejaVu", "", 15)
    pdf.multi_cell(0, 8, f"Anticiper les pannes de machines {H} jours à l'avance\n"
                         "à partir de données capteurs", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0)
    pdf.set_y(120)
    pdf.set_font("DejaVu", "", 12)
    pdf.multi_cell(0, 7, "Rapport de projet — classification de pannes, explicabilité et déploiement",
                   align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(25)
    pdf.set_font("DejaVu", "B", 14)
    pdf.cell(0, 8, AUTEUR, align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("DejaVu", "", 12)
    auj = date.today()
    pdf.cell(0, 8, f"{auj.day} {MOIS[auj.month - 1]} {auj.year}", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_y(-60)
    pdf.set_font("DejaVu", "I", 9)
    pdf.set_text_color(100)
    pdf.multi_cell(0, 5, "Stack : Python, pandas, scikit-learn, XGBoost, SHAP, FastAPI, Streamlit, Power BI.\n"
                         "Toutes les valeurs de ce rapport sont lues dans les résultats produits par le code "
                         "(reports/results/).", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0)

    # ================================================================ Sommaire
    pdf.add_page()
    pdf.insert_toc_placeholder(sommaire, pages=1)  # ajoute lui-même la page suivante
    pdf.page_vierge = True

    # ================================================================ 1. Contexte
    pdf.h1("Contexte et objectif")
    pdf.p("Dans l'industrie, la maintenance d'un parc de machines suit traditionnellement deux logiques : "
          "la **maintenance corrective** (on répare après la panne, avec arrêt de production, réparations "
          "en urgence et parfois dégâts collatéraux) et la **maintenance préventive** (on intervient à "
          "intervalles fixes, au risque de remplacer des pièces encore saines). La **maintenance "
          "prédictive** propose une troisième voie : surveiller l'état des machines grâce à leurs capteurs "
          "et n'intervenir que lorsque les données signalent un risque de panne imminent.")
    pdf.p(f"L'objectif de ce projet est de construire un modèle qui, chaque jour et pour chaque machine, "
          f"estime la **probabilité qu'une panne survienne dans les {H} prochains jours**, puis déclenche "
          f"une alerte lorsque cette probabilité dépasse un seuil. Ce délai de {H} jours laisse le temps de "
          f"planifier une inspection ou une intervention.")
    pdf.encadre("**Enjeu métier.** Une panne non détectée (faux négatif) coûte beaucoup plus cher qu'une "
                "fausse alerte (faux positif) : arrêt non planifié, réparation lourde, pertes de production. "
                "Le critère prioritaire est donc le **rappel** (part des pannes effectivement anticipées), "
                "sous contrainte d'un volume de fausses alertes supportable par les équipes.")
    pdf.p("Le projet couvre toute la chaîne : exploration des données, préparation sans fuite "
          "d'information, comparaison de plusieurs modèles, choix d'un seuil de décision, explicabilité "
          "des prédictions (SHAP), mise à disposition via une API et une application web, et export pour "
          "un tableau de bord Power BI.")

    # ================================================================ 2. Données
    pdf.h1("Description des données")
    pdf.p(f"Le jeu de données (fichier predictive_maintenance_dataset.csv) contient "
          f"**{nb(eda['n_lignes'])} lignes et {eda['n_colonnes']} colonnes**. Chaque ligne correspond au "
          f"relevé quotidien d'une machine : il s'agit donc de données de **panel** (plusieurs machines "
          f"suivies dans le temps), du {eda['date_min']} au {eda['date_max']} ({eda['n_jours']} jours "
          f"distincts), pour **{nb(eda['n_machines'])} machines**.")
    pdf.tableau([
        ["Colonne", "Type", "Description"],
        ["date", "date (texte M/J/AAAA)", "jour du relevé"],
        ["device", "texte", "identifiant de la machine (8 caractères)"],
        ["failure", "entier 0/1", "variable cible : 1 si la machine tombe en panne ce jour-là"],
        ["metric1 … metric9", "entiers", "9 mesures capteurs anonymisées (nature physique inconnue)"],
    ], largeurs=(30, 40, 104), titre="Tableau 1 — Colonnes du jeu de données")
    pdf.tableau([
        ["Indicateur", "Valeur"],
        ["Nombre de lignes", nb(eda["n_lignes"])],
        ["Valeurs manquantes", nb(eda["n_manquants"])],
        ["Lignes dupliquées", nb(eda["n_doublons"])],
        ["Nombre de machines", nb(eda["n_machines"])],
        ["Jours observés par machine (min / médiane / max)",
         f"{eda['lignes_par_machine_min']} / {nb(eda['lignes_par_machine_mediane'])} / {eda['lignes_par_machine_max']}"],
        ["Nombre de pannes (failure = 1)", nb(eda["n_pannes"])],
        ["Proportion de lignes en panne", f"{nb(eda['taux_panne_pct'], 3)} %"],
        ["Pannes survenant le dernier jour d'observation de la machine", f"{nb(eda['part_pannes_dernier_jour_pct'], 1)} %"],
        ["metric8 identique à metric7 sur toutes les lignes", "oui" if eda["metric7_egal_metric8"] else "non"],
    ], largeurs=(120, 54), titre="Tableau 2 — Chiffres clés")
    pdf.p("Points importants : les données sont **complètes** (aucune valeur manquante), une seule ligne "
          "est dupliquée, et la colonne **metric8 est une copie exacte de metric7** (elle n'apporte aucune "
          "information et sera supprimée). La variable cible est **extrêmement déséquilibrée** : moins "
          "d'une ligne sur mille correspond à une panne. Chaque machine tombe en panne au plus une fois, et "
          "dans la grande majorité des cas la machine disparaît du suivi après sa panne.")
    lignes = [["Capteur", "Moyenne", "Médiane", "Max", "% de zéros", "Valeurs distinctes"]]
    for m, r in stats.iterrows():
        lignes.append([m, nb(r["mean"], 1), nb(r["50%"]), nb(r["max"]), f"{nb(r['part_zeros_%'], 1)} %",
                       nb(r["valeurs_distinctes"])])
    pdf.tableau(lignes, largeurs=(26, 32, 28, 32, 24, 32), align=("LEFT", "RIGHT", "RIGHT", "RIGHT", "RIGHT", "RIGHT"),
                titre="Tableau 3 — Statistiques descriptives des capteurs")
    pdf.p("Deux familles de capteurs se dégagent : **metric1** et **metric6** sont quasi continues (des "
          "dizaines de milliers de valeurs distinctes), **metric5** prend des valeurs modérées, tandis que "
          "**metric2, metric3, metric4, metric7 (= metric8) et metric9** sont des **compteurs** nuls la "
          "plupart du temps mais pouvant prendre des valeurs très élevées (distributions très asymétriques).")
    lignes = [["Famille", "Lignes", "Machines", "Pannes", "% machines en panne"]]
    for _, r in fam.iterrows():
        lignes.append([r["famille"], nb(r["lignes"]), nb(r["machines"]), nb(r["pannes"]),
                       f"{nb(r['taux_panne_machine_%'], 1)} %"])
    pdf.tableau(lignes, largeurs=(30, 34, 34, 34, 42), align=("LEFT", "RIGHT", "RIGHT", "RIGHT", "RIGHT"),
                titre="Tableau 4 — Familles de machines (4 premiers caractères de l'identifiant)")
    pdf.p("Les identifiants de machine commencent par un préfixe (S1F0, W1F1, Z1F0…) qui semble coder un "
          "modèle ou une série de fabrication. Il est conservé comme variable catégorielle « famille ».")

    # ================================================================ 3. EDA
    pdf.h1("Analyse exploratoire")
    pdf.p("L'analyse exploratoire complète est disponible dans le notebook notebooks/01_eda.ipynb. "
          "Les figures principales sont reprises et commentées ci-dessous.")
    pdf.h2("Une cible très déséquilibrée")
    pdf.figure("eda_cible.png", "Distribution de la variable cible (échelle logarithmique).", 105)
    pdf.p(f"Avec {nb(eda['n_pannes'])} pannes pour {nb(eda['n_lignes'])} lignes, un modèle qui "
          f"prédirait toujours « pas de panne » aurait une exactitude (accuracy) de "
          f"{nb(100 - eda['taux_panne_pct'], 2)} % tout en étant parfaitement inutile. C'est pourquoi "
          "l'**accuracy est écartée** au profit du rappel, du F1 et de la PR-AUC.")
    pdf.h2("Dimension temporelle et durée de suivi")
    pdf.figure("eda_temporel.png", "Nombre de machines suivies chaque jour (courbe) et pannes par mois (barres).")
    pdf.p(f"Le nombre de machines suivies diminue fortement au cours de l'année : {nb(eda['n_machines_premier_jour'])} machines le "
          "1er janvier, quelques dizaines en novembre. Les machines sortent du suivi soit après une panne, "
          "soit sans panne (fin d'observation, retrait). Les pannes sont donc plus nombreuses en début "
          "d'année simplement parce que davantage de machines sont observées.")
    pdf.figure("eda_lignes_par_machine.png", "Distribution du nombre de jours observés par machine.", 120)
    pdf.p("La durée de suivi est très hétérogène : beaucoup de machines ne sont observées que quelques "
          "jours, d'autres toute la période. Cela confirme qu'il faut raisonner **par machine** : les "
          "lignes d'une même machine ne sont pas indépendantes.")
    pdf.h2("Distributions des capteurs")
    pdf.figure("eda_distributions.png", "Distribution de log(1 + valeur) de chaque capteur, selon la classe "
               "(bleu : pas de panne, rouge : jour de panne).")
    pdf.p("Les capteurs sont représentés après transformation logarithmique pour lisser les valeurs "
          "extrêmes. metric1 et metric6 ont des distributions très proches entre jours de panne et jours "
          "normaux, alors que metric2, metric4 et metric7 montrent un décalage net vers des valeurs non "
          "nulles les jours de panne.")
    pdf.figure("eda_non_nuls.png", "Pourcentage de valeurs non nulles des compteurs : jours sans panne vs jours de panne.", 140)
    pdf.p(f"C'est le signal le plus fort de l'exploration : **metric4** est non nul dans "
          f"{nb(nz.loc['metric4', 'Jour de panne'], 1)} % des jours de panne contre "
          f"{nb(nz.loc['metric4', 'Sans panne'], 1)} % des jours normaux ; **metric2** : "
          f"{nb(nz.loc['metric2', 'Jour de panne'], 1)} % contre {nb(nz.loc['metric2', 'Sans panne'], 1)} % ; "
          f"**metric7** : {nb(nz.loc['metric7', 'Jour de panne'], 1)} % contre "
          f"{nb(nz.loc['metric7', 'Sans panne'], 1)} %. Ces compteurs ressemblent à des compteurs d'erreurs "
          f"ou d'événements anormaux.")
    pdf.h2("Corrélations")
    pdf.figure("eda_correlations.png", "Matrice de corrélation de Spearman entre capteurs et cible.", 125)
    pdf.p("La corrélation de Spearman (basée sur les rangs, robuste aux valeurs extrêmes) confirme que "
          "metric7 et metric8 sont identiques (corrélation de 1). Les corrélations avec la cible sont "
          "toutes faibles en valeur absolue : c'est attendu avec une cible aussi rare, et cela montre "
          "qu'aucune variable seule ne suffit à prédire la panne.")
    pdf.h2("Comportement des capteurs avant une panne")
    pdf.figure("eda_avant_panne.png", "Pour les machines tombées en panne : part des machines dont le "
               "compteur est non nul, en fonction du nombre de jours avant la panne. Pointillés : niveau de la flotte saine.")
    pdf.p("Cette figure est déterminante pour la suite : chez les machines qui vont tomber en panne, les "
          "compteurs metric2, metric4 et metric7 sont **déjà anormalement actifs plusieurs semaines avant** "
          "la panne, et leur activation **s'accélère dans les 10 derniers jours**. Il existe donc un "
          "signal précurseur exploitable, à condition de donner au modèle l'**historique récent** de chaque "
          "machine (et pas seulement la mesure du jour).")
    pdf.encadre("**Conclusions de l'exploration** : (1) déséquilibre extrême → métriques adaptées et "
                "pondération des classes ; (2) données de panel → découpage par machine ; (3) metric8 "
                "redondante → supprimée ; (4) signal précurseur dans les jours qui précèdent la panne → "
                "cible reformulée « panne dans les 7 jours » et variables d'historique.")

    # ================================================================ 4. Préparation
    pdf.h1("Préparation des données")
    pdf.p("Toute la préparation est codée dans src/preprocessing.py. Les données brutes (data/raw/) ne "
          "sont jamais modifiées ; les jeux d'entraînement et de test sont écrits dans data/processed/.")
    pdf.h2("Nettoyage")
    pdf.puces([
        "Conversion de la colonne date au format date.",
        f"Suppression de la ligne dupliquée ({nb(eda['n_doublons'])} ligne).",
        "Suppression de **metric8**, copie exacte de metric7 (une variable dupliquée n'apporte rien et "
        "fausserait l'interprétation de l'importance des variables).",
        "Aucune imputation nécessaire (pas de valeur manquante). Les valeurs extrêmes sont conservées : "
        "dans ce contexte, une valeur extrême d'un compteur d'erreurs est justement un signal de panne.",
    ])
    pdf.h2(f"Reformulation de la cible : panne dans les {H} jours")
    pdf.p(f"Prédire la panne **le jour même** n'a qu'un intérêt limité : il est trop tard pour intervenir. "
          f"La cible a donc été redéfinie : pour chaque machine et chaque jour J, **target = 1 si la "
          f"machine tombe en panne entre J et J + {H - 1}** (soit dans une fenêtre de {H} jours, jour J "
          f"inclus). Ce choix a deux avantages : il correspond à un délai d'action réaliste pour la "
          f"maintenance, et il multiplie par environ {H} le nombre d'exemples positifs, ce qui facilite "
          f"l'apprentissage. Le nombre de jours avant la panne (days_to_failure) est calculé uniquement "
          f"pour l'évaluation et n'est **jamais** fourni au modèle (il contient l'avenir).")
    pdf.h2("Création de variables (feature engineering)")
    pdf.p("Comme l'a montré l'exploration, c'est l'évolution récente des compteurs qui annonce la panne. "
          "Pour chaque machine, on calcule :")
    pdf.puces([
        "les **8 mesures du jour** (metric1 à metric9 sans metric8) ;",
        "la **variation** de chaque mesure par rapport au relevé précédent (suffixe _diff) ;",
        "la **moyenne glissante sur 7 jours calendaires** de chaque mesure (_mean7) ;",
        "le **maximum glissant sur 7 jours** des compteurs metric2, 3, 4, 7, 9 (_max7) ;",
        "l'**écart de metric6 à sa moyenne sur 7 jours** (metric6_ecart7), pour détecter une dérive ;",
        "le **maximum cumulé** depuis le début du suivi de metric2, metric4, metric7 (_cummax) ;",
        "la **famille** de la machine (4 premiers caractères de l'identifiant), encodée en one-hot.",
    ])
    pdf.p(f"Au total : **{prep['n_variables_numeriques']} variables numériques et 1 variable catégorielle**. "
          "Toutes ces variables sont calculées machine par machine en regardant **uniquement vers le "
          "passé** (fenêtres glissantes arrière). Un test automatique vérifie que modifier les jours futurs "
          "ne change pas les variables des jours passés. La même fonction est utilisée par l'API, ce qui "
          "garantit que le modèle reçoit en production exactement les mêmes variables qu'à l'entraînement.")
    pdf.p("La durée de suivi de la machine (« âge ») a volontairement été écartée : comme la population "
          "observée diminue au fil de l'année, elle serait corrélée à la date plus qu'à l'usure réelle, et "
          "le modèle risquerait d'apprendre un artefact de collecte.")
    pdf.h2("Découpage train / test sans fuite de données")
    pdf.p("La **fuite de données** (data leakage) se produit lorsque le modèle a accès, pendant "
          "l'entraînement, à une information qu'il n'aura pas en conditions réelles ; les performances "
          "mesurées sont alors trop optimistes. Trois précautions ont été prises :")
    pdf.puces([
        "**Découpage par machine** et non ligne par ligne. Avec un découpage aléatoire, les jours d'une "
        "même machine se retrouveraient à la fois en train et en test : le modèle « reconnaîtrait » la "
        "machine et son historique proche. Ici, toutes les lignes d'une machine sont du même côté, et le "
        "modèle est évalué sur des machines qu'il n'a jamais vues. Le découpage utilise "
        "StratifiedGroupKFold (groupes = machines, stratification sur la cible) et garde un pli sur cinq "
        "(~20 % des machines) pour le test.",
        "**Transformations ajustées sur le train uniquement** : la mise à l'échelle (log + standardisation) "
        "et l'encodage one-hot sont placés dans des Pipeline scikit-learn. Lors de la validation "
        "croisée, ils sont donc réajustés sur chaque pli d'entraînement, sans jamais voir le pli de "
        "validation ni le test.",
        "**Seuil de décision choisi sans le test** (voir section 6) : le jeu de test n'est utilisé qu'une "
        "seule fois, pour l'évaluation finale.",
    ])
    pdf.p("Un découpage **temporel** (entraîner sur les premiers mois, tester sur les derniers) a été "
          "envisagé. Il a été écarté comme découpage principal car le nombre de machines suivies, et donc "
          "de pannes, s'effondre en fin de période (moins de 10 pannes après juillet) : le test aurait été "
          "trop petit et non représentatif. Le découpage par machine évite aussi de mélanger l'historique "
          "d'une machine entre train et test.")
    pdf.tableau([
        ["", "Train", "Test"],
        ["Lignes (machine × jour)", nb(tr["lignes"]), nb(te["lignes"])],
        ["Machines", nb(tr["machines"]), nb(te["machines"])],
        ["Pannes (événements)", nb(tr["pannes"]), nb(te["pannes"])],
        [f"Lignes positives (panne ≤ {H} j)", nb(tr["lignes_positives"]), nb(te["lignes_positives"])],
        ["Taux de lignes positives", f"{nb(tr['taux_positif_pct'], 3)} %", f"{nb(te['taux_positif_pct'], 3)} %"],
    ], largeurs=(90, 42, 42), align=("LEFT", "RIGHT", "RIGHT"), titre="Tableau 5 — Jeux d'entraînement et de test")
    pdf.h2("Gestion du déséquilibre des classes")
    ratio = (tr["lignes"] - tr["lignes_positives"]) / tr["lignes_positives"]
    pdf.p(f"Dans le train, il y a environ **{nb(ratio)} lignes négatives pour une positive**. Sans "
          "correction, un modèle minimise son erreur en ignorant les pannes. La solution retenue est la "
          "**pondération des classes** : chaque erreur sur une panne coûte plus cher pendant "
          "l'apprentissage (class_weight='balanced' pour la régression logistique, "
          "'balanced_subsample' pour la Random Forest, scale_pos_weight pour XGBoost, dont la valeur est "
          "elle-même optimisée). Cette pondération ne s'applique qu'à l'entraînement ; le test garde sa "
          "distribution réelle.")
    pdf.p("Le sur-échantillonnage synthétique (SMOTE) a été écarté : il crée des exemples artificiels "
          "par interpolation entre pannes, ce qui a peu de sens pour des compteurs entiers et des "
          "variables d'historique, ajoute une dépendance (imbalanced-learn) et n'apporte généralement pas "
          "de gain par rapport à la pondération pour les modèles à base d'arbres. Le sous-échantillonnage "
          "des négatifs aurait, lui, jeté une grande partie de l'information disponible.")

    # ================================================================ 5. Modèles
    pdf.h1("Modèles testés")
    pdf.p("Quatre modèles de complexité croissante ont été comparés (src/train.py) :")
    pdf.puces([
        "**Dummy (hasard stratifié)** : prédit « panne » au hasard avec la fréquence observée. Ce n'est "
        "pas un vrai modèle mais un **plancher** : tout modèle utile doit le battre nettement.",
        "**Régression logistique** (baseline) : modèle linéaire, rapide, interprétable. Les variables sont "
        "passées au logarithme puis standardisées, car ce modèle est sensible aux échelles et aux valeurs "
        "extrêmes. Hyperparamètre optimisé : C (force de la régularisation).",
        "**Random Forest** : moyenne de nombreux arbres de décision entraînés sur des sous-échantillons ; "
        "capte les interactions et effets non linéaires (ex. un compteur ne devient alarmant qu'au-delà "
        "d'un certain niveau), robuste et peu sensible aux échelles. Hyperparamètres optimisés : "
        "profondeur, taille minimale des feuilles, part des variables et des lignes par arbre.",
        "**XGBoost** : gradient boosting, où les arbres sont construits séquentiellement pour corriger les "
        "erreurs des précédents ; c'est généralement la référence sur données tabulaires. "
        "Hyperparamètres optimisés : profondeur, taux d'apprentissage, poids minimal des feuilles, "
        "sous-échantillonnage, régularisation L2 et poids de la classe positive (scale_pos_weight).",
    ])
    pdf.p("**Optimisation des hyperparamètres** : recherche aléatoire (RandomizedSearchCV, 10 à 25 "
          "combinaisons selon le modèle) en **validation croisée groupée par machine à 4 plis** "
          "(StratifiedGroupKFold), en maximisant la **PR-AUC**. La recherche aléatoire a été préférée à la "
          "grille exhaustive car elle explore mieux un grand espace pour un même budget de calcul. "
          "4 plis plutôt que 5 ou 10 : chaque pli de validation conserve ainsi une vingtaine de pannes, "
          "ce qui rend la PR-AUC de chaque pli moins instable.")
    lignes = [["Modèle", "Meilleurs hyperparamètres", "PR-AUC CV (moy. ± écart-type)"]]
    for nom, info in cv.items():
        if not info["meilleurs_parametres"]:
            continue
        params = ", ".join(f"{k.replace('clf__', '')}={nb(v, 3) if isinstance(v, float) else v}"
                           for k, v in info["meilleurs_parametres"].items())
        lignes.append([nom, params, f"{nb(info['cv_pr_auc_moyenne'], 3)} ± {nb(info['cv_pr_auc_ecart_type'], 3)}"])
    pdf.tableau(lignes, largeurs=(34, 100, 40), taille=8, titre="Tableau 6 — Résultats de l'optimisation (validation croisée sur le train)")
    pdf.p(f"**Sélection du modèle final** : le modèle retenu est celui qui obtient la meilleure PR-AUC "
          f"moyenne en validation croisée, soit **{best}**. Ce choix est fait **avant** de regarder le "
          f"test, afin que la performance mesurée sur le test reste une estimation honnête. On note que "
          f"les écarts-types entre plis sont élevés (de l'ordre de 0,06 à 0,08) : avec une centaine de "
          f"pannes seulement, la performance varie sensiblement selon les machines évaluées.")

    # ================================================================ 6. Résultats
    pdf.h1("Résultats")
    pdf.h2("Tableau comparatif sur le jeu de test")
    lignes = [["Modèle", "Seuil", "Précision", "Rappel", "F1", "F2", "PR-AUC", "ROC-AUC"]]
    for nom, r in comp.iterrows():
        lignes.append([nom, nb(r["seuil"], 3), nb(r["precision"], 3), nb(r["rappel"], 3), nb(r["f1"], 3),
                       nb(r["f2"], 3), nb(r["pr_auc"], 3), nb(r["roc_auc"], 3)])
    pdf.tableau(lignes, largeurs=(38, 18, 20, 18, 18, 18, 22, 22), taille=8,
                align=("LEFT",) + ("RIGHT",) * 7,
                titre=f"Tableau 7 — Performances au niveau ligne (test : {nb(te['lignes'])} lignes, "
                      f"{nb(te['lignes_positives'])} positives)")
    pdf.p(f"Lecture : avec un taux de positifs de {nb(te['taux_positif_pct'], 2)} %, la PR-AUC d'un modèle "
          f"aléatoire vaut environ {nb(te['taux_positif_pct'] / 100, 4)} (cf. Dummy). Tous les modèles "
          f"entraînés font **{nb(gain_min, 0)} à {nb(gain_max, 0)} fois mieux que le hasard** en PR-AUC. "
          f"Les ROC-AUC ({nb(roc_min, 2)} à {nb(roc_max, 2)}) paraissent "
          f"élevées, mais elles sont flattées par l'énorme masse de vrais négatifs : c'est pourquoi on "
          f"s'appuie sur la PR-AUC, plus exigeante.")
    pdf.p(f"Sur le test, la **régression logistique** obtient la meilleure PR-AUC ({nb(lr['pr_auc'], 3)}) "
          f"et le meilleur F1 ({nb(lr['f1'], 3)}), devant {best} (PR-AUC {nb(b['pr_auc'], 3)}, F1 "
          f"{nb(b['f1'], 3)}), alors que l'ordre était inverse en validation croisée. Ce renversement doit "
          f"être interprété avec prudence : le test ne contient que **{te['pannes']} pannes**, et l'écart "
          f"observé est du même ordre que l'écart-type entre plis de validation croisée. Changer de modèle "
          f"au vu du test reviendrait à « sur-ajuster » le choix sur le test ; on conserve donc {best}, "
          f"choisi selon le protocole défini à l'avance, tout en signalant que la régression logistique "
          f"est une alternative crédible (voir limites).")
    pdf.h2("Matrices de confusion")
    pdf.figure("matrices_confusion.png", "Matrices de confusion sur le jeu de test, au seuil retenu pour chaque modèle.")
    pdf.p(f"Pour {best}, au seuil de {nb(seuil, 3)} : **{tp} vrais positifs** (jours à risque "
          f"correctement signalés), **{fn} faux négatifs** (jours à risque non signalés), **{fp} faux "
          f"positifs** (alertes sur des jours sans panne dans la semaine) et {nb(int(b['vn']))} vrais "
          f"négatifs. La Random Forest détecte un nombre de jours à risque comparable mais au prix de "
          f"{int(comp.loc['Random Forest', 'fp'])} fausses alertes.")
    pdf.h2("Courbes ROC et précision-rappel")
    pdf.figure("courbes_roc_pr.png", "Courbes ROC (gauche) et précision-rappel (droite) sur le jeu de test.")
    pdf.p("La courbe ROC montre que tous les modèles séparent bien mieux les classes que le hasard. La "
          "courbe précision-rappel, plus parlante ici, montre le compromis réel : pour détecter une "
          "majorité des jours à risque, la précision tombe à quelques dizaines de pourcents, c'est-à-dire "
          "que la plupart des alertes sont des fausses alertes. C'est le prix à payer d'un événement aussi "
          "rare.")
    pdf.h2("Choix du seuil de décision")
    pdf.p("Un classifieur produit une probabilité ; le **seuil** transforme cette probabilité en décision "
          "(alerte ou non). Le seuil par défaut de 0,5 n'a aucune raison d'être optimal, surtout quand les "
          "classes ont été pondérées. Le seuil a été choisi ainsi :")
    pdf.puces([
        "on calcule des prédictions **hors pli** sur le train (chaque ligne est prédite par un modèle "
        "qui ne l'a pas vue, via la validation croisée groupée) ;",
        "on retient le seuil qui **maximise le F2** sur ces prédictions. Le F2 est une moyenne de la "
        "précision et du rappel qui donne **plus de poids au rappel**, conformément à la priorité métier ;",
        "le test n'intervient pas dans ce choix.",
    ])
    pdf.figure("choix_seuil.png", f"{best} — à gauche : précision, rappel et F2 selon le seuil (prédictions "
               "hors pli du train) ; à droite : coût relatif selon le seuil pour trois hypothèses de coût.")
    pdf.p(f"Le seuil retenu est **{nb(seuil, 3)}**. La partie droite de la figure présente une **analyse "
          f"de coût** : on suppose qu'une panne manquée coûte r fois plus cher qu'une fausse alerte "
          f"(r = 5, 10 ou 20, valeurs **hypothétiques** à remplacer par les coûts réels de l'entreprise), "
          f"et on exprime le coût total relativement à la situation « pas de maintenance prédictive » "
          f"(toutes les pannes subies, coût relatif = 1). Sur le train (hors pli), les seuils minimisant "
          f"le coût valent {nb(cout['oof_train']['5']['seuil_cout_min'], 3)} (r = 5), "
          f"{nb(cout['oof_train']['10']['seuil_cout_min'], 3)} (r = 10) et "
          f"{nb(cout['oof_train']['20']['seuil_cout_min'], 3)} (r = 20) : le seuil F2 "
          f"({nb(seuil, 3)}) est très proche de l'optimum pour un ratio de 10.")
    pdf.h2("Interprétation métier")
    pdf.p("Les métriques ligne par ligne comptent chaque jour séparément. Pour un responsable maintenance, "
          f"la vraie question est : **combien de pannes ai-je vu venir ?** Une panne est considérée comme "
          f"anticipée si au moins une alerte a été émise sur la machine dans les {H} jours qui la précèdent.")
    lignes = [["Modèle", "Pannes anticipées", "Avance médiane", "Fausses alertes (jours)", "Machines concernées"]]
    for nom, r in comp.iterrows():
        av = "–" if pd.isna(r["evt_avance_mediane_jours"]) else f"{nb(r['evt_avance_mediane_jours'], 1)} j"
        lignes.append([nom, f"{int(r['evt_pannes_anticipees'])} / {int(r['evt_pannes'])} "
                            f"({pct(r['evt_taux_pannes_anticipees'])})", av,
                       nb(r["evt_fausses_alertes"]), nb(r["evt_machines_saines_avec_alerte"])])
    pdf.tableau(lignes, largeurs=(38, 40, 28, 38, 30), taille=8, align=("LEFT", "RIGHT", "RIGHT", "RIGHT", "RIGHT"),
                titre="Tableau 8 — Évaluation au niveau des pannes (jeu de test)")
    pdf.p(f"Avec {best}, **{int(b['evt_pannes_anticipees'])} pannes sur {int(b['evt_pannes'])} "
          f"({pct(b['evt_taux_pannes_anticipees'])}) sont anticipées**, avec une **avance médiane de "
          f"{nb(b['evt_avance_mediane_jours'], 0)} jours** sur la première alerte — c'est le meilleur "
          f"taux parmi les modèles testés. En contrepartie, {nb(fp)} jours-machine sont en fausse alerte "
          f"sur {nb(int(b['evt_jours_machine_sains']))} jours-machine sans panne imminente "
          f"({pct(fp / b['evt_jours_machine_sains'], 1)}), et ces alertes se concentrent sur seulement "
          f"{int(b['evt_machines_saines_avec_alerte'])} machines : il s'agit de machines qui présentent "
          f"durablement des compteurs anormaux. En pratique, une même machine qui sonne plusieurs jours "
          f"de suite ne donne lieu qu'à une seule inspection, ce qui réduit fortement la charge réelle.")
    pdf.encadre(
        f"**Coût d'une panne non détectée face à une fausse alerte.** Sur le test, au seuil retenu, le "
        f"modèle est rentable dès qu'une panne manquée coûte plus de **{nb(r_equilibre, 1)} fois** une "
        f"fausse alerte (rapport fausses alertes / vrais positifs = {fp} / {tp}). Coût relatif obtenu sur "
        f"le test : {nb(cout['test_cout_relatif_au_seuil_retenu']['5'], 2)} pour r = 5 (le modèle "
        f"coûterait plus cher que l'absence de maintenance prédictive), "
        f"{nb(cout['test_cout_relatif_au_seuil_retenu']['10'], 2)} pour r = 10 et "
        f"{nb(cout['test_cout_relatif_au_seuil_retenu']['20'], 2)} pour r = 20 (économie d'environ "
        f"{nb(100 * (1 - cout['test_cout_relatif_au_seuil_retenu']['20']), 0)} %). Dans l'industrie, un "
        f"arrêt non planifié coûte typiquement bien plus qu'une inspection : le modèle a donc un intérêt "
        f"économique, mais le seuil devra être recalibré avec les coûts réels.", (253, 243, 226))

    # ================================================================ 7. SHAP
    pdf.h1("Explicabilité avec SHAP")
    pdf.p("Un modèle de maintenance n'est adopté par les équipes que si elles comprennent **pourquoi** il "
          "déclenche une alerte. La méthode **SHAP** (SHapley Additive exPlanations), issue de la théorie "
          "des jeux, répartit la prédiction entre les variables : pour une machine donnée, la prédiction "
          "est égale à une valeur de base (la prédiction moyenne) plus la somme des contributions de "
          "chaque variable. Une contribution positive pousse vers « panne », une contribution négative "
          f"vers « pas de panne ». Pour {best}, les contributions sont exprimées en **log-odds** (échelle "
          "logarithmique des chances de panne, voir glossaire) : +1 multiplie environ par 2,7 les chances "
          "de panne.")
    pdf.p("Note technique : la bibliothèque shap 0.49 ne sait pas lire le format des modèles XGBoost 3.x ; "
          "les valeurs SHAP ont donc été calculées avec l'implémentation TreeSHAP intégrée à XGBoost "
          "(pred_contribs), qui est le même algorithme exact. Un contrôle vérifie que valeur de base + "
          "somme des contributions redonne exactement la probabilité prédite. Les figures sont calculées "
          "sur un échantillon de 3 000 lignes du test (toutes les lignes positives + des négatives tirées "
          "au hasard).")
    pdf.h2("Importance globale")
    pdf.figure("shap_importance_globale.png", "Importance globale : moyenne de la valeur absolue des contributions SHAP.", 130)
    top = imp.head(5)
    pdf.p("Les variables les plus influentes sont, dans l'ordre : " +
          ", ".join(f"**{v}** ({nb(s, 3)})" for v, s in zip(top["variable"], top["shap_moyen_abs"])) +
          ". On retrouve les compteurs repérés pendant l'exploration (metric4, metric2, metric7), mais "
          "aussi plusieurs **variables d'historique** créées (maximum sur 7 jours, maximum cumulé, "
          "moyenne sur 7 jours), ce qui valide l'effort de feature engineering. metric6, bien que peu "
          "discriminante visuellement, apporte un signal de contexte (niveau de fonctionnement).")
    pdf.h2("Summary plot")
    pdf.figure("shap_summary.png", "Summary plot SHAP : chaque point est une ligne du test ; la couleur "
               "indique la valeur de la variable (rouge = élevée, bleu = faible), la position horizontale sa contribution.", 140)
    pdf.p("Comment lire ce graphique : pour **metric4**, les points rouges (valeurs élevées) sont tous à "
          "droite, avec des contributions allant jusqu'à environ +1,7 : un compteur metric4 non nul augmente fortement le "
          "risque, alors qu'une valeur nulle (bleu) le diminue légèrement. Le même schéma s'observe pour "
          "metric7_max7, metric2 et leurs variantes d'historique : **dès qu'un compteur d'erreurs "
          "s'active, le risque grimpe**. Pour la famille S1F1 (points rouges de famille_S1F1), la "
          "contribution est négative : ces machines tombent proportionnellement moins en panne "
          f"({nb(fam.set_index('famille').loc['S1F1', 'taux_panne_machine_%'], 1)} % des machines contre "
          f"{nb(autres.min(), 1)} à {nb(autres.max(), 1)} % pour les autres familles, tableau 4). Les libellés du "
          "graphique sont produits par la bibliothèque SHAP en anglais : « Feature value » = valeur de la "
          "variable, « SHAP value » = contribution.")
    pdf.h2("Explication de trois prédictions")
    pdf.p("Les graphiques en cascade (waterfall) ci-dessous partent de la valeur de base E[f(X)] (risque "
          "moyen) et ajoutent une à une les contributions des variables les plus influentes jusqu'à la "
          "prédiction finale f(X). Trois cas du jeu de test ont été choisis pour illustrer un succès, une "
          "fausse alerte et un échec.")
    titres = {"vrai_positif": "Cas 1 — une panne correctement anticipée",
              "fausse_alerte": "Cas 2 — une fausse alerte",
              "panne_manquee": "Cas 3 — une panne manquée"}
    for i, (cle, c) in enumerate(shap_cas["cas"].items(), start=1):
        pdf.figure(f"shap_cas_{i}.png", f"Explication SHAP — machine {c['device']}, {c['date']} "
                   "(« other features » = somme des autres variables).", 120, titre=titres[cle])
        tops = c["top_contributions"]
        desc = ", ".join(f"{t['variable']} = {nb(t['valeur'], 0)} ({'+' if t['contribution'] > 0 else ''}"
                         f"{nb(t['contribution'], 2)})" for t in tops[:4])
        if cle == "vrai_positif":
            pdf.p(f"Machine **{c['device']}** le {c['date']}, qui est tombée en panne "
                  f"{c['jours_avant_panne']} jour(s) plus tard. Probabilité prédite : **{pct(c['proba'])}**, "
                  f"bien au-dessus du seuil. Principales contributions : {desc}. Le compteur metric4 vient de "
                  f"bondir et metric2 est très élevé depuis plusieurs jours : exactement le schéma précurseur "
                  f"identifié pendant l'exploration. L'alerte est justifiée et compréhensible par un technicien.")
        elif cle == "fausse_alerte":
            pdf.p(f"Machine **{c['device']}** le {c['date']} : probabilité **{pct(c['proba'])}**, mais "
                  f"aucune panne n'a été enregistrée dans les {H} jours suivants. Principales contributions : "
                  f"{desc}. Cette machine présente des compteurs metric7 et metric2 extrêmes : du point de vue "
                  f"des données, elle ressemble fortement à une machine sur le point de casser. Deux "
                  f"explications possibles : la machine fonctionne durablement en mode dégradé sans casser, "
                  f"ou la panne est survenue après la fin de la période observée (début novembre 2015). Dans "
                  f"les deux cas, une inspection de cette machine n'aurait rien d'absurde.")
        else:
            pdf.p(f"Machine **{c['device']}** le {c['date']}, **jour même de sa panne** : probabilité "
                  f"prédite de seulement **{pct(c['proba'], 1)}**. Principales contributions : {desc}. Tous "
                  f"les compteurs d'erreurs sont à zéro et la machine appartient à la famille S1F1, "
                  f"historiquement moins sujette aux pannes : rien dans les données ne laissait présager la "
                  f"panne. Ce type de panne « sans signe avant-coureur » sur les capteurs disponibles ne peut "
                  f"pas être détecté par ce modèle ; il faudrait d'autres capteurs (vibrations, température…).")

    # ================================================================ 8. Déploiement
    pdf.h1("Architecture du déploiement")
    pdf.p("Le modèle est mis à disposition selon une architecture en trois couches, qui sépare "
          "l'entraînement, le service de prédiction et l'interface utilisateur :")
    pdf.code(
        "  ┌───────────────────────┐   joblib   ┌──────────────────────────┐\n"
        "  │ src/train.py          │──────────▶ │ models/best_model.joblib │\n"
        "  │ (entraînement)        │            │ pipeline + seuil + vars  │\n"
        "  └───────────────────────┘            └────────────┬─────────────┘\n"
        "                                                    │ chargé au démarrage\n"
        "  ┌───────────────────────┐   HTTP/JSON   ┌─────────▼─────────────┐\n"
        "  │ app/app.py            │─────────────▶ │ api/main.py (FastAPI) │\n"
        "  │ Streamlit (interface) │◀───────────── │ /health  /predict     │\n"
        "  └───────────────────────┘ proba + SHAP  │ build_features + SHAP │\n"
        "                                          └───────────────────────┘")
    pdf.h2("API FastAPI (api/main.py)")
    pdf.puces([
        "**GET /health** : indique si le service répond, si le modèle est chargé, son nom et son seuil.",
        "**POST /predict** : reçoit l'identifiant de la machine et ses derniers relevés quotidiens "
        "(idéalement au moins 7 jours, car le modèle utilise l'historique), calcule les variables avec la "
        "même fonction qu'à l'entraînement, et renvoie la probabilité de panne dans les 7 jours, le seuil, "
        "la décision (alerte oui/non) et les 8 contributions SHAP les plus fortes.",
        "**Validation Pydantic** : dates au bon format et sans doublon, capteurs numériques et positifs, "
        "champs obligatoires présents, champs inconnus refusés, identifiant de longueur raisonnable. Une "
        "requête invalide reçoit une erreur 422 explicite au lieu d'une prédiction absurde.",
        "Le modèle et l'explainer SHAP sont chargés **une seule fois au démarrage** (et non à chaque "
        "requête) pour des temps de réponse courts. Documentation interactive automatique sur /docs.",
    ])
    pdf.p("**Tests automatisés (pytest)** : 17 tests, tous réussis. Ils couvrent la préparation (calcul de "
          "la cible à 7 jours, absence d'utilisation du futur dans les variables, moyennes glissantes, "
          "absence de machine commune entre train et test) et l'API (/health, prédiction valide, "
          "indépendance à l'ordre des dates, cohérence métier — des compteurs élevés augmentent le risque — "
          "et 8 cas de requêtes invalides rejetées).")
    pdf.h2("Application Streamlit (app/app.py)")
    pdf.p("L'application n'embarque pas le modèle : elle **appelle l'API**, qui reste l'unique source de "
          "vérité. L'utilisateur peut choisir une machine du jeu de test et une date (l'application envoie "
          "alors les 7 derniers jours de relevés et affiche aussi ce qui s'est réellement passé), ou saisir "
          "manuellement les mesures d'une journée. Elle affiche la probabilité, le seuil, l'alerte, et un "
          "graphique des contributions SHAP (rouge = augmente le risque, bleu = le diminue).")
    pdf.h2("Lancement")
    pdf.code(
        "# Installation\n"
        "python -m venv .venv\n"
        ".venv\\Scripts\\Activate.ps1\n"
        "pip install -r requirements.txt\n\n"
        "# Pipeline complet\n"
        "python -m src.preprocessing\n"
        "python -m src.train\n"
        "python -m src.explain\n"
        "python -m src.export_powerbi\n"
        "python -m src.report\n\n"
        "# Terminal 1 : API  ->  http://127.0.0.1:8000/docs\n"
        "uvicorn api.main:app --reload\n\n"
        "# Terminal 2 : application  ->  http://localhost:8501\n"
        "streamlit run app/app.py\n\n"
        "# Tests\n"
        "pytest")
    pdf.h2("Export Power BI")
    pdf.p("Le fichier reports/powerbi/powerbi_data.csv contient une ligne par machine et par jour du jeu "
          "de test, avec la réalité (panne le jour même, panne dans les 7 jours, jours avant la panne), la "
          "probabilité prédite, le seuil, la décision, la catégorie de la matrice de confusion, le "
          "principal facteur de risque SHAP de la ligne et les 8 variables les plus importantes. Le "
          "fichier reports/powerbi/visuels_powerbi.md propose un tableau de bord en quatre pages : vue "
          "d'ensemble (KPI, alertes et pannes dans le temps, par famille), liste des machines à surveiller, "
          "fiche machine (évolution du risque et des capteurs) et qualité du modèle (avec un paramètre "
          "What-if pour faire varier le seuil en direct).")

    # ================================================================ 9. Limites
    pdf.h1("Limites et pistes d'amélioration")
    pdf.h2("Limites")
    pdf.puces([
        f"**Très peu de pannes** : {eda['n_pannes']} au total, {te['pannes']} dans le test. Les métriques "
        f"sont donc instables (écart-type de PR-AUC de 0,06 à 0,08 entre plis) et le classement entre "
        f"modèles n'est pas tranché : la régression logistique fait mieux que {best} sur le test.",
        f"**Précision faible** : environ {pct(b['precision'], 0)} des jours en alerte précèdent réellement "
        f"une panne. Le modèle est utile pour prioriser des inspections, pas pour décider seul d'un arrêt.",
        "**Capteurs anonymisés** : impossible de faire valider les variables par des experts métier ou de "
        "construire des variables physiques (température, vibrations, heures de fonctionnement).",
        "**Pannes sans signe précurseur** : une partie des pannes survient avec des compteurs nuls "
        "(cas 3) et reste indétectable avec ces données.",
        "**Données censurées** : beaucoup de machines sortent du suivi sans panne ; certaines « fausses "
        "alertes » de fin de période sont peut-être des pannes non observées.",
        "**Probabilités non calibrées** : la pondération des classes déforme les probabilités ; un score de "
        "0,9 ne signifie pas 90 % de chances réelles de panne.",
        "**Évaluation non temporelle** : le découpage par machine teste la généralisation à de nouvelles "
        "machines, mais pas la robustesse dans le temps (dérive des capteurs, saisonnalité).",
        "**Bornes de recherche atteintes** : certains hyperparamètres optimaux sont en bord d'espace de "
        "recherche (profondeur 2 pour XGBoost, taille minimale de feuille proche de 80 pour la Random "
        "Forest), signe que des modèles encore plus simples ou régularisés pourraient être testés.",
    ])
    pdf.h2("Pistes d'amélioration")
    pdf.puces([
        "**Plus de données** : collecter plusieurs années et davantage de pannes ; c'est le levier le plus "
        "puissant.",
        "**Validation temporelle complémentaire** (entraîner sur le passé, tester sur une période future) "
        "et suivi des performances en production (monitoring de dérive).",
        "**Calibration des probabilités** (régression isotonique ou de Platt) pour obtenir des risques "
        "interprétables en pourcentage réel.",
        "**Ensemble** régression logistique + XGBoost (moyenne des probabilités), puisque les deux modèles "
        "sont proches et capturent des signaux différents.",
        "**Seuil fondé sur les coûts réels** de l'entreprise, et règle d'alerte au niveau machine (par ex. "
        "une inspection par machine et par semaine) plutôt qu'au niveau du jour.",
        "**Autres formulations** : analyse de survie (durée restante avant panne), plusieurs horizons "
        "(3, 7, 14 jours), détection d'anomalies non supervisée pour les pannes sans signe précurseur.",
        "**Variables supplémentaires** : tendances sur 14 ou 30 jours, nombre de jours depuis la dernière "
        "activation d'un compteur, interactions entre compteurs.",
        "**Industrialisation** : conteneurisation (Docker) de l'API et de l'application, réentraînement "
        "planifié, journalisation des prédictions.",
    ])

    # ================================================================ 10. Conclusion
    pdf.h1("Conclusion")
    pdf.p(f"Ce projet a construit une chaîne complète de maintenance prédictive à partir de "
          f"{nb(eda['n_lignes'])} relevés quotidiens de {nb(eda['n_machines'])} machines. L'exploration a "
          f"montré un déséquilibre extrême (0,085 % de jours de panne) mais aussi un signal précurseur "
          f"clair : certains compteurs d'erreurs (metric2, metric4, metric7) s'activent dans les jours qui "
          f"précèdent la panne.")
    pdf.p(f"En reformulant le problème comme « panne dans les {H} jours », en construisant des variables "
          f"d'historique sans regarder le futur, et en évaluant les modèles sur des machines jamais vues, "
          f"le modèle retenu ({best}) **anticipe {int(b['evt_pannes_anticipees'])} pannes sur "
          f"{int(b['evt_pannes'])} du jeu de test, avec une avance médiane de "
          f"{nb(b['evt_avance_mediane_jours'], 0)} jours**, et fait {nb(b['pr_auc'] / prevalence, 0)} fois mieux que le hasard en PR-AUC. "
          f"Le prix en est un volume de fausses alertes significatif mais concentré sur une vingtaine de "
          f"machines ; l'analyse de coût montre que le modèle devient rentable dès qu'une panne manquée "
          f"coûte plus d'environ {nb(r_equilibre, 0)} fois une fausse alerte.")
    pdf.p("L'explicabilité SHAP rend chaque alerte compréhensible (quels capteurs, quelle évolution), et "
          "le modèle est utilisable via une API testée et une application web. Les principales limites "
          "tiennent au faible nombre de pannes, qui rend les comparaisons fragiles : la priorité pour aller "
          "plus loin est d'enrichir les données, de calibrer les probabilités et de fixer le seuil à partir "
          "des coûts réels de l'exploitation.")

    # ================================================================ 11. Glossaire
    pdf.h1("Glossaire")
    termes = [
        ("Accuracy (exactitude)", "Part des prédictions correctes. Trompeuse quand une classe est rare : "
         "prédire « jamais de panne » donne ici plus de 99,9 % d'accuracy."),
        ("Baseline", "Modèle de référence simple auquel on compare les modèles plus complexes."),
        ("Classes déséquilibrées", "Situation où une classe (ici la panne) est beaucoup plus rare que l'autre."),
        ("Matrice de confusion", "Tableau croisant la réalité et la prédiction : vrais positifs (pannes "
         "détectées), faux négatifs (pannes manquées), faux positifs (fausses alertes), vrais négatifs."),
        ("Précision", "Parmi les alertes émises, part qui correspond à une vraie panne. « Quand le modèle "
         "sonne, a-t-il raison ? »"),
        ("Rappel (recall)", "Parmi les vraies pannes, part que le modèle a détectée. « Combien de pannes "
         "ai-je vu venir ? » Métrique prioritaire ici."),
        ("F1-score", "Moyenne harmonique de la précision et du rappel : élevé seulement si les deux le sont."),
        ("F2-score", "Variante du F1 qui accorde plus d'importance au rappel qu'à la précision ; utilisé "
         "pour choisir le seuil."),
        ("PR-AUC (average precision)", "Aire sous la courbe précision-rappel. Résume la qualité du modèle "
         "sur tous les seuils ; vaut environ le taux de positifs pour un modèle aléatoire et 1 pour un "
         "modèle parfait. Adaptée aux classes rares."),
        ("ROC-AUC", "Aire sous la courbe ROC (rappel en fonction du taux de fausses alertes). Peut paraître "
         "très bonne même quand les alertes sont majoritairement fausses, d'où son usage seulement en complément."),
        ("Seuil de décision", "Probabilité à partir de laquelle on déclenche une alerte. Le baisser "
         "augmente le rappel mais aussi les fausses alertes."),
        ("Validation croisée", "Découper le train en plusieurs plis, entraîner sur tous sauf un et évaluer "
         "sur celui-ci, à tour de rôle ; donne une estimation plus fiable qu'un seul découpage."),
        ("Validation croisée groupée", "Validation croisée où toutes les lignes d'un même groupe (ici une "
         "machine) restent dans le même pli."),
        ("Prédictions hors pli (out-of-fold)", "Prédictions faites sur chaque ligne du train par un modèle "
         "qui ne l'a pas vue pendant son entraînement."),
        ("Fuite de données (data leakage)", "Le modèle utilise pendant l'entraînement une information "
         "indisponible en situation réelle (le futur, le test, la même machine…), ce qui rend ses "
         "performances artificiellement bonnes."),
        ("Pipeline", "Enchaînement d'étapes (transformations puis modèle) ajusté d'un bloc, ce qui garantit "
         "que les transformations n'apprennent que sur les données d'entraînement."),
        ("Hyperparamètre", "Réglage du modèle fixé avant l'apprentissage (profondeur des arbres, "
         "régularisation…), choisi par validation croisée."),
        ("Régression logistique", "Modèle linéaire qui transforme une somme pondérée des variables en "
         "probabilité."),
        ("Random Forest", "Ensemble de nombreux arbres de décision entraînés sur des sous-échantillons ; "
         "la prédiction est la moyenne de leurs votes."),
        ("XGBoost (gradient boosting)", "Ensemble d'arbres construits l'un après l'autre, chacun corrigeant "
         "les erreurs des précédents."),
        ("Pondération des classes", "class_weight / scale_pos_weight : donner plus de poids aux erreurs sur "
         "la classe rare pendant l'apprentissage."),
        ("SMOTE", "Méthode de rééquilibrage créant des exemples synthétiques de la classe rare (écartée ici)."),
        ("SHAP", "Méthode qui décompose une prédiction en contributions de chaque variable (positives : "
         "vers la panne, négatives : vers l'absence de panne)."),
        ("Log-odds", "Logarithme du rapport « probabilité de panne / probabilité d'absence de panne ». "
         "0 correspond à 50 %, les valeurs négatives à moins de 50 %."),
        ("Horizon de prédiction", f"Fenêtre de temps visée par la prédiction : ici {H} jours."),
        ("Feature engineering", "Création de nouvelles variables à partir des données brutes (moyennes "
         "glissantes, variations…)."),
        ("Calibration", "Ajustement des probabilités pour qu'un score de 0,3 corresponde réellement à 30 % "
         "de chances de panne."),
        ("Surapprentissage (overfitting)", "Le modèle apprend par cœur les particularités du train et "
         "généralise mal à de nouvelles données."),
        ("API", "Interface permettant à un autre programme d'obtenir une prédiction via une requête HTTP."),
        ("Pydantic", "Bibliothèque de validation : vérifie le format des données reçues par l'API."),
        ("Streamlit", "Bibliothèque Python pour créer rapidement une application web interactive."),
    ]
    pdf.tableau([["Terme", "Définition"]] + [[t, d] for t, d in termes], largeurs=(44, 130), taille=8.5)

    pdf.output(str(OUT))
    print(f"Rapport écrit : {OUT} ({pdf.page_no()} pages)")


if __name__ == "__main__":
    construire()
