"""Construit les livrables du cas 2 à partir des tableaux produits par analysis.py.

    1. le support de restitution PowerPoint (et sa version PDF) ;
    2. la note d'une page pour le comité des risques, en PDF ;
    3. le tableau de suivi du risque de concentration, en Excel (seuils modifiables, formules,
       feuille « Données brutes » et feuille « Données nettoyées »).

Aucun chiffre du support ni de la note n'est saisi à la main : tout vient de tables/.
Les feuilles de données de l'Excel sont lues dans data/raw (les 12 derniers mois complets).
Prérequis : Node.js et `npm install` dans scripts/support/ ; PowerPoint (version PDF du support) ;
Microsoft Edge (note PDF) ; Microsoft Excel (calcul des formules du tableau de suivi).
Lancer depuis la racine du dépôt :
    python case_02_portfolio_concentration/build_deliverables.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import win32com.client
from openpyxl import Workbook
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.formula import ArrayFormula

CASE = Path(__file__).resolve().parent
ROOT = CASE.parent
sys.path.insert(0, str(ROOT / "scripts" / "support"))
from livrables import NAVY, build_deck, build_memo, chart_png, num, pct  # noqa: E402

T = CASE / "tables"
OUT = CASE / "livrables"
RAW = ROOT / "data" / "raw"
DECK = OUT / "Kiva_Afrique_risque_de_concentration.pptx"
NOTE = OUT / "Note_comite_des_risques_concentration.pdf"
XLSX = OUT / "Tableau_de_suivi_concentration.xlsx"

BLEU, ROUGE = "#1F4E79", "#C0392B"
M = "−"   # vrai signe moins


def as_number(v):
    try:
        return float(v)
    except ValueError:
        return v


f = {k: as_number(v) for k, v in pd.read_csv(T / "00_key_facts.csv", index_col=0).value.items()}
countries = pd.read_csv(T / "02_country_shares_12m.csv", index_col=0).share
partners = pd.read_csv(T / "03_partner_shares_12m.csv", index_col=0)
dep = pd.read_csv(T / "05_country_dependence_on_one_partner.csv", index_col=0)
quarterly = pd.read_csv(T / "06_quarterly_concentration.csv")
silent = pd.read_csv(T / "07_partners_silent_since.csv").set_index("silent_for_at_least_months")
events = pd.read_csv(T / "08_countries_after_main_partner_stops.csv")
switch = pd.read_csv(T / "08b_mali_by_partner.csv", index_col=0)
alerts = pd.read_csv(T / "09_alert_table.csv")

NOMS = {"KEN": "Kenya", "RWA": "Rwanda", "COD": "RD Congo", "UGA": "Ouganda", "MLI": "Mali", "SEN": "Sénégal",
        "TZA": "Tanzanie", "GHA": "Ghana", "SLE": "Sierra Leone", "NGA": "Nigeria", "BDI": "Burundi",
        "ZWE": "Zimbabwe", "MDG": "Madagascar", "MOZ": "Mozambique", "BFA": "Burkina Faso", "MWI": "Malawi",
        "TGO": "Togo", "LBR": "Liberia", "ZMB": "Zambie", "CMR": "Cameroun", "ZAF": "Afrique du Sud",
        "LSO": "Lesotho", "BEN": "Bénin", "CIV": "Côte d'Ivoire", "SSD": "Soudan du Sud", "SOM": "Somalie",
        "NAM": "Namibie", "COG": "Congo", "ETH": "Éthiopie"}
DEVISES = {"KES": "shilling kényan", "RWF": "franc rwandais", "USD": "dollar américain", "XOF": "franc CFA (Afrique de l'Ouest)"}
q_fr = lambda q: q.replace("Q", "\u00a0T")
liste = lambda xs: ", ".join(xs[:-1]) + " et " + xs[-1]

judged = dep[dep.judged.astype(bool)]
alerted = judged[judged.alert.astype(bool)]
alert_names = [NOMS[i] for i in alerted.index]
borderline = NOMS[f["borderline_countries"]] if isinstance(f["borderline_countries"], str) else None
top = f["window_top_partner"]
mali = NOMS[f["largest_stopped_partner_country"]]
relay = "le RMCR" if f["relay_partner"].endswith("(RMCR)") else f["relay_partner"]
last_post_mali = pd.Timestamp(f["largest_stopped_partner_last_post"]).strftime("%d/%m/%Y")
stop_countries = [NOMS[c] for c in events.country]
BASE = (f"Source : prêts Kiva publiés en Afrique subsaharienne (Kaggle, licence CC0), {num(f['loans'])} prêts de janvier 2014 "
        f"à juillet 2017 ; calculs de l'auteur.")
SRC = BASE + f" Parts de l'argent demandé, 12 derniers mois complets ({f['window']})."
SRC_Q = BASE + " Argent demandé par trimestre de publication, du 1er trimestre 2014 au 2e trimestre 2017 (le 3e trimestre 2017 s'arrête au 26 juillet)."
FOOT = "Risque de concentration | prêts Kiva en Afrique subsaharienne | décembre 2026"

# ------------------------------------------------------------------ support PowerPoint
top8 = countries.head(8)
k = switch.loc["2014Q1":"2017Q2"]
spec = {
    "meta": {"title": "Portefeuille Kiva en Afrique subsaharienne : le risque de concentration",
             "author": "Ronald Oladé Dossou-Kohi", "footer": FOOT},
    "slides": [
        {"type": "title",
         "title": "Microcrédit en Afrique subsaharienne : où se cache le risque de concentration",
         "subtitle": f"De {num(f['loans'])} prêts Kiva à un tableau de suivi trimestriel pour un comité des risques",
         "note": "Étude personnelle sur données publiques, réalisée comme une mission de conseil fictive. "
                 "Ronald Oladé Dossou-Kohi, décembre 2026."},
        {"type": "stats", "title": "Quatre chiffres résument le risque",
         "stats": [
             {"value": pct(f["window_top_country_share"], 1), "label": f"de l'argent va au Kenya, pour un seuil proposé de {pct(f['limit_country'])}", "tone": "mauvais"},
             {"value": pct(f["window_top_partner_share"], 1), "label": f"de l'argent va à un seul partenaire, {top} au Rwanda (seuil proposé : {pct(f['limit_partner'])})", "tone": "mauvais"},
             {"value": pct(f["portfolio_share_in_alert_countries"]), "label": f"de l'argent est dans {int(f['countries_one_partner_alert'])} pays où un seul partenaire porte plus de {pct(f['limit_one_partner_in_country'])} de l'argent du pays", "tone": "mauvais"},
             {"value": f"{M}{pct(-f['country_money_change_after_exit'])}", "label": f"d'argent publié au {mali} dans les deux trimestres après le dernier prêt de son premier partenaire (région : {M}{pct(-f['region_change_after_exit'])})", "tone": "nuit"},
         ],
         "takeaway": f"Au total, le portefeuille paraît diversifié : il se comporte comme {num(f['window_equivalent_partners'], 1)} partenaires "
                     f"de même taille. Le risque se cache dans les pays : dans {int(f['countries_one_partner_alert'])} des {int(f['countries_judged'])} "
                     f"pays qui pèsent plus de {pct(f['country_min_weight'])}, l'argent repose surtout sur un seul partenaire."},
        {"type": "process", "title": "La démarche : mesurer, comparer à des seuils, puis éprouver",
         "steps": [
             {"h": "Mesurer", "t": "Part de chaque pays, partenaire, monnaie et secteur ; indice de Herfindahl et nombre équivalent."},
             {"h": "Comparer", "t": "Chaque part face à un seuil proposé, à fixer par le comité des risques."},
             {"h": "Suivre", "t": f"Les mêmes indicateurs sur {int(f['quarters'])} trimestres, de 2014 à juin 2017."},
             {"h": "Éprouver", "t": "L'argent des pays dont le premier partenaire a cessé de publier, comparé à la région.", "focus": True},
             {"h": "Outiller", "t": "Un tableau de suivi Excel : seuils modifiables, alertes, données brutes et nettoyées."}],
         "source": SRC},
        {"type": "chart", "title": f"Le Kenya pèse {pct(f['window_top_country_share'], 1)} du portefeuille, au-dessus du seuil de {pct(f['limit_country'])}",
         "chart": {"kind": "barH", "pct": True, "format": "0.0%", "labels": [NOMS[i] for i in top8.index][::-1],
                   "series": [{"name": "Part de l'argent, 12 derniers mois", "values": [round(v, 4) for v in top8.values][::-1]}],
                   "highlight": ["Kenya"], "highlightTone": "mauvais", "valMin": 0, "valMax": 0.3},
         "heading": "Ce qu'il faut retenir",
         "bullets": [f"Le Kenya dépasse {pct(f['limit_country'])} dans {int(f['quarters_kenya_over_limit'])} trimestres sur {int(f['quarters'])} ({pct(f['kenya_share_whole_period'])} sur 2014 à 2017).",
                     f"Le portefeuille vaut {num(f['window_equivalent_countries'], 1)} pays de même taille, sur {int(f['window_countries'])}.",
                     f"En encours estimé, le Kenya pèse {pct(f['outstanding_kenya_share'])} : ses prêts sont plus longs ({num(f['avg_term_months_kenya_12m'])} mois contre {num(f['avg_term_months_others_12m'])}).",
                     f"L'argent du Kenya est réparti entre {int(f['kenya_partners_12m'])} partenaires : son risque est surtout celui du pays (hypothèse)."],
         "source": SRC},
        {"type": "chart", "title": f"{top} dépasse {pct(f['limit_partner'])} de l'argent dans {int(f['quarters_top_partner_over_limit'])} trimestres sur {int(f['quarters'])}, dont les {int(f['quarters_top_partner_over_limit_last_4'])} derniers",
         "chart": {"kind": "line", "pct": True, "format": "0.0%", "labels": [q_fr(q) for q in quarterly.quarter],
                   "series": [{"name": top, "values": [round(v, 4) for v in quarterly.top_partner_12m_share], "tone": "nuit"},
                              {"name": f"Seuil proposé ({pct(f['limit_partner'])})", "values": [f["limit_partner"]] * len(quarterly), "tone": "neutre"}],
                   "valMin": 0, "valMax": 0.2, "labelsLow": True},
         "heading": "Ce qu'il faut retenir",
         "bullets": [f"Premier prêt en janvier 2014 ; {pct(f['top_partner_share_2014Q2'], 1)} au 2e trimestre 2014.",
                     f"Il porte {pct(dep.loc['RWA', 'top_partner_share_in_country'])} de l'argent du Rwanda ; le Rwanda est passé de {pct(f['rwanda_share_first_quarter'], 1)} à {pct(f['rwanda_share_last_quarter'], 1)} du portefeuille.",
                     f"Sa part dépend des mois retenus : {pct(f['top_partner_share_2016'], 1)} en 2016, {pct(f['top_partner_share_2017H1'], 1)} au 1er semestre 2017.",
                     f"L'indice d'ensemble varie ({num(f['equivalent_partners_min'], 1)} à {num(f['equivalent_partners_max'], 1)} partenaires équivalents) sans dire qui le fait bouger."],
         "source": SRC_Q},
        {"type": "chart", "title": f"Dans {int(f['countries_one_partner_alert'])} pays, un seul partenaire porte plus de {pct(f['limit_one_partner_in_country'])} de l'argent",
         "chart": {"kind": "barH", "pct": True, "format": "0.0%", "labels": [NOMS[i] for i in judged.sort_values('top_partner_share_in_country').index],
                   "series": [{"name": "Part du premier partenaire dans l'argent du pays", "values": [round(v, 4) for v in judged.sort_values('top_partner_share_in_country').top_partner_share_in_country]}],
                   "highlight": alert_names, "highlightTone": "mauvais", "valMin": 0, "valMax": 1.15},
         "heading": "Ce qu'il faut retenir",
         "bullets": [f"Graphique : les {int(f['countries_judged'])} pays qui pèsent plus de {pct(f['country_min_weight'])} du portefeuille.",
                     f"Ces {int(f['countries_one_partner_alert'])} pays : {pct(f['portfolio_share_in_alert_countries'])} de l'argent ({pct(f['portfolio_share_in_alert_countries_without_borderline'])} sans le {borderline}, juste au seuil).",
                     f"La part portée par ces seuls partenaires : {pct(f['portfolio_share_on_single_partners_in_alert_countries'])} du portefeuille.",
                     f"{mali} : {pct(dep.loc['MLI', 'top_partner_share_in_country'], 1)} sur {relay}, qui a pris le relais du partenaire silencieux depuis 2015."],
         "source": SRC},
        {"type": "chart", "title": f"Au {mali}, l'argent baisse de {pct(-f['country_money_change_after_exit'])} dans les deux trimestres après le dernier prêt du premier partenaire",
         "chart": {"kind": "bar", "stacked": True, "format": "0", "labels": [q_fr(q) for q in k.index],
                   "series": [{"name": "Partenaire n° 78 (milliers de $)", "values": [round(v / 1e3) for v in k.stopped_partner], "tone": "mauvais"},
                              {"name": relay.replace("le ", ""), "values": [round(v / 1e3) for v in k.relay_partner], "tone": "nuit"},
                              {"name": "Autres", "values": [round(v / 1e3) for v in k.other_partners], "tone": "neutre"}],
                   "labelsLow": True},
         "heading": "Ce qu'il faut retenir",
         "bullets": [f"Le partenaire n° 78 portait {pct(f['exit_partner_share_of_country_before'])} de l'argent du pays ; dernier prêt le {last_post_mali}.",
                     f"Deux trimestres suivants : {M}{pct(-f['country_money_change_after_exit'])} contre {M}{pct(-f['region_change_after_exit'])} pour la région ; {M}{pct(-f['country_change_vs_same_quarters_year_before'])} sur un an.",
                     f"Même règle ailleurs : {liste(stop_countries[1:])}, de {M}{pct(-f['stop_events_change_min'])} à {M}{pct(-f['stop_events_change_max'])}.",
                     f"{int(f['partners_silent_12m'])} des {int(f['partners_active_2014'])} partenaires actifs en 2014 n'ont rien publié depuis au moins un an."],
         "source": BASE + f" Argent demandé par trimestre. Règle : partenaire sans prêt depuis 12 mois, qui portait plus de la moitié de l'argent du pays ; 2 trimestres après son dernier prêt contre les 4 d'avant."},
        {"type": "table", "title": f"Le tableau d'alerte : deux seuils dépassés, et {int(f['countries_one_partner_alert'])} pays portés par un seul partenaire",
         "header": ["Indicateur (12 derniers mois)", "Valeur", "Seuil proposé", "État"],
         "colW": [4.4, 1.6, 1.6, 1.4], "levelCols": [3],
         "rows": [[f"Premier pays : {NOMS[f['window_top_country']]}", pct(f["window_top_country_share"], 1), f"au plus {pct(f['limit_country'])}", alerts.status[0]],
                  [f"Premier partenaire : {top}", pct(f["window_top_partner_share"], 1), f"au plus {pct(f['limit_partner'])}", alerts.status[1]],
                  ["Les 5 premiers partenaires", pct(f["window_top5_partners_share"], 1), f"au plus {pct(f['limit_top5_partners'])}", alerts.status[2]],
                  [f"Première monnaie : {DEVISES.get(f['window_top_currency'], f['window_top_currency'])}", pct(f["window_top_currency_share"], 1), f"au plus {pct(f['limit_currency'])}", alerts.status[3]],
                  ["Nombre équivalent de partenaires", num(f["window_equivalent_partners"], 1), f"au moins {num(f['limit_equivalent_partners'])}", alerts.status[4]],
                  [f"Pays portés à plus de {pct(f['limit_one_partner_in_country'])} par un seul partenaire (dont le {borderline}, juste au seuil)", f"{int(f['countries_one_partner_alert'])} sur {int(f['countries_judged'])}", "aucun", "Dépassement" if f["countries_one_partner_alert"] else "Conforme"],
                  ["Ouganda : part du premier partenaire", pct(f["uganda_top_partner_share_in_country"], 1), f"au plus {pct(f['limit_one_partner_in_country'])}", alerts.set_index("who").status.filter(like="UGA").iloc[0]]],
         "fontSize": 12,
         "source": "Seuils proposés par l'analyste, à fixer par le comité des risques. Orange : vigilance, au-delà de 80 % du seuil. "
                   "Le tableau de suivi Excel recalcule les états quand on change un seuil."},
        {"type": "table", "title": "Le plan d'action",
         "header": ["Action", "Pour qui", "Délai", "Indicateur de suivi"],
         "colW": [4.6, 1.5, 1.0, 1.9],
         "rows": [["1. Adopter les seuils et le tableau de suivi ; le revoir chaque trimestre", "Comité des risques", "Prochain comité", "Nombre de dépassements"],
                  [f"2. Orienter le nouvel argent hors du Kenya jusqu'à repasser sous {pct(f['limit_country'])}, sans couper les prêts en cours", "Investissements", "2 trimestres", "Part du Kenya"],
                  [f"3. Plafonner le nouvel argent vers {top} et demander ses chiffres de remboursement", "Risques", "1 trimestre", f"Part du partenaire, sous {pct(f['limit_partner'])}"],
                  [f"4. Pour {liste(alert_names)} : un deuxième partenaire ou un plafond par pays", "Investissements", "1 an", f"Part du premier partenaire, sous {pct(f['limit_one_partner_in_country'])}"],
                  [f"5. Demander à Kiva pourquoi {int(f['partners_silent_12m'])} partenaires n'ont rien publié depuis un an, et les retards de remboursement par partenaire", "Risques", "1 trimestre", "Données reçues"]],
         "fontSize": 11,
         "source": "Sans données de remboursement, ce tableau mesure l'exposition, pas encore le risque de perte."},
        {"type": "bullets", "title": "Limites et prochaines étapes",
         "bullets": [
             {"text": "Limites", "bold": True},
             "Ni remboursements ni défauts dans le fichier : on mesure où est l'argent, pas ce qu'il risque de perdre.",
             f"Avec le montant financé plutôt que demandé, rien ne change (Kenya {pct(f['window_kenya_share_funded'], 1)}, {top} {pct(f['window_top_partner_share_funded'], 1)}). L'encours est estimé.",
             f"Un partenaire silencieux n'a pas forcément fait défaut : {int(f['active_partners_with_pause_over_1_year'])} partenaires encore actifs ont déjà fait une pause de plus d'un an.",
             f"Seuils proposés par l'analyste, pas des normes. Les baisses dans les pays sont des associations ({int(f['stop_events'])} cas), pas une preuve de cause.",
             {"text": "Prochaines étapes", "bold": True},
             "Ajouter le portefeuille à risque à 30 jours de chaque partenaire, quand Kiva le fournit.",
             "Relancer le tableau chaque trimestre avec les nouvelles données (arrêtées ici en juillet 2017)."],
         "source": SRC},
    ],
}
build_deck(spec, DECK, "contenu_support_cas2.json")

# ------------------------------------------------------------------ note d'une page
d = judged.sort_values("top_partner_share_in_country")
fig, ax = plt.subplots(figsize=(4.2, 3.0))
ax.barh([NOMS[i] for i in d.index], d.top_partner_share_in_country * 100,
        color=[ROUGE if a else BLEU for a in d.alert.astype(bool)], height=0.6)
ax.axvline(f["limit_one_partner_in_country"] * 100, color=BLEU, ls="--", lw=0.8)
for i, v in enumerate(d.top_partner_share_in_country):
    ax.text(v * 100 + 1.5, i, f"{v * 100:.1f}".replace(".", ",") + " %", va="center", fontsize=7.5, color="#1F2733")
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.set_xlim(0, 115)
ax.tick_params(labelsize=8, length=0)
ax.set_xlabel("Part de l'argent du pays portée par son premier partenaire (%)", fontsize=7)
fig.tight_layout()

build_memo(
    NOTE,
    title="Note : le portefeuille dépend-il trop de quelques pays ou partenaires ?",
    topic="Risque de concentration d'un portefeuille de microcrédit", date="14 décembre 2026",
    to="Comité des risques d'un fonds qui finance du microcrédit en Afrique subsaharienne (mission fictive)",
    sender="Ronald Oladé Dossou-Kohi, analyste",
    subject="Concentration du portefeuille Kiva en Afrique subsaharienne, juillet 2016 à juin 2017",
    bottom_line=(f"Oui, et pas là où on l'attend. Au total, l'argent paraît bien réparti (l'équivalent de {num(f['window_equivalent_partners'], 1)} "
                 f"partenaires de même taille). Mais <b class=\"o\">{pct(f['portfolio_share_in_alert_countries'])} de l'argent est dans {int(f['countries_one_partner_alert'])} pays où un seul "
                 f"partenaire porte plus de {pct(f['limit_one_partner_in_country'])} de l'argent du pays</b>, et deux seuils sont dépassés : le Kenya ({pct(f['window_top_country_share'], 1)}) et {top} "
                 f"({pct(f['window_top_partner_share'], 1)})."),
    findings=[
        ("Un pays pèse trop.", f"Le Kenya reçoit {pct(f['window_top_country_share'], 1)} de l'argent (seuil proposé : {pct(f['limit_country'])}) "
         f"et dépasse le seuil dans {int(f['quarters_kenya_over_limit'])} trimestres sur {int(f['quarters'])}. En encours estimé, il pèse {pct(f['outstanding_kenya_share'])} : "
         f"ses prêts sont plus longs et plus souvent remboursés en une fois. L'argent y est réparti entre {int(f['kenya_partners_12m'])} partenaires."),
        ("Un partenaire dépasse son seuil.", f"{top} (Rwanda) reçoit plus de {pct(f['limit_partner'])} de l'argent dans "
         f"{int(f['quarters_top_partner_over_limit'])} trimestres sur {int(f['quarters'])}, tous depuis 2015, dont les {int(f['quarters_top_partner_over_limit_last_4'])} derniers. "
         f"Il porte {pct(dep.loc['RWA', 'top_partner_share_in_country'])} de l'argent du Rwanda, deuxième pays du portefeuille."),
        ("Le risque se cache dans les pays.", f"{liste(alert_names)} dépendent d'un seul partenaire pour plus de "
         f"{pct(f['limit_one_partner_in_country'])} de leur argent (le {borderline} juste au seuil). Dans les {int(f['stop_events'])} pays où le premier partenaire a cessé de publier, "
         f"l'argent du pays a baissé de {pct(-f['stop_events_change_min'])} à {pct(-f['stop_events_change_max'])} les deux trimestres suivants, contre environ "
         f"{pct(-f['region_change_after_exit'])} pour la région. Au {mali} : {M}{pct(-f['country_money_change_after_exit'])}."),
    ],
    chart=chart_png(fig),
    chart_caption=f"Pays de plus de {pct(f['country_min_weight'])} du portefeuille : part de leur argent portée par leur premier partenaire. "
                  f"En rouge : au-dessus du seuil proposé de {pct(f['limit_one_partner_in_country'])}.",
    recommendations=[
        ("Adopter les seuils et le tableau de suivi trimestriel", "joint à cette note (seuils modifiables, alertes recalculées)."),
        ("Orienter le nouvel argent hors du Kenya", f"jusqu'à repasser sous {pct(f['limit_country'])}, sans couper les prêts en cours."),
        (f"Plafonner le nouvel argent vers {top}", "et demander ses chiffres de remboursement."),
        ("Dans les pays portés par un seul partenaire,", "chercher un deuxième partenaire ou fixer un plafond par pays."),
        ("Demander à Kiva", f"pourquoi {int(f['partners_silent_12m'])} des {int(f['partners_active_2014'])} partenaires actifs en 2014 n'ont rien publié depuis un an, et les retards de remboursement par partenaire."),
    ],
    base_and_limits=(f"Prêts Kiva publiés en Afrique subsaharienne (Kaggle, CC0) : {num(f['window_loans'])} prêts et "
                     f"{num(f['window_amount_usd'] / 1e6, 1)} millions de dollars sur les 12 derniers mois complets ; {num(f['loans'])} prêts depuis 2014. "
                     "Le fichier ne donne ni remboursements ni défauts : on mesure l'exposition, pas la perte. L'encours est estimé. "
                     "Les baisses après l'arrêt d'un partenaire sont des associations sur peu de cas. "
                     "Les seuils sont des propositions à fixer par le comité. Données arrêtées en juillet 2017. "
                     "Analyse et code : github.com/Oladk/kiva-inclusion-analysis."),
)

# ------------------------------------------------------------------ tableau de suivi Excel
loans = pd.read_csv(RAW / "kiva_loans.csv",
                    usecols=["id", "loan_amount", "sector", "country_code", "country", "currency", "partner_id", "posted_time"])
wb_countries = pd.read_csv(RAW / "wb_countries.csv", keep_default_na=False)
wb_countries["wb_region"] = wb_countries.wb_region.str.strip()
names = (pd.read_csv(RAW / "loan_themes_by_region.csv", usecols=["Partner ID", "Field Partner Name"])
         .drop_duplicates("Partner ID").set_index("Partner ID")["Field Partner Name"].str.replace("Í©", "é", regex=False))

# Données brutes : les lignes du fichier Kiva, telles quelles, pour l'Afrique subsaharienne et les 12 derniers mois.
ssa_codes = set(wb_countries.loc[wb_countries.wb_region == "Sub-Saharan Africa", "iso2"])
posted = pd.to_datetime(loans.posted_time.str[:10])
in_window = (posted >= "2016-07-01") & (posted < "2017-07-01")
in_ssa = loans.country_code.isin(ssa_codes) | loans.country.eq("Namibia")
raw = loans[in_window & in_ssa].copy()

# Données nettoyées : une copie, avec le code de la Namibie remis, le code ISO à trois lettres, le nom du partenaire.
clean = raw.copy()
clean.loc[clean.country.eq("Namibia"), "country_code"] = "NA"
clean = clean.merge(wb_countries[["iso2", "iso3"]], left_on="country_code", right_on="iso2", how="left")
clean["date"] = pd.to_datetime(clean.posted_time.str[:10])
clean["trimestre"] = clean.date.dt.to_period("Q").astype(str).str.replace("Q", " T")
clean["partner"] = clean.partner_id.fillna(-1).astype(int)


def nom_partenaire(p):
    if p == -1:
        return "Prêts directs de Kiva (sans partenaire)"
    nom = names.get(p)
    return nom if isinstance(nom, str) else f"Partenaire n° {p} (nom absent du fichier)"


clean["partenaire"] = clean.partner.map(nom_partenaire)
clean["pays"] = clean.iso3.map(NOMS).fillna(clean.country)
clean = clean[["id", "date", "trimestre", "iso3", "pays", "partner", "partenaire", "currency", "sector", "loan_amount"]]
clean.columns = ["id_pret", "date_publication", "trimestre", "code_pays", "pays", "id_partenaire", "partenaire",
                 "monnaie", "secteur", "montant_usd"]
assert abs(clean.montant_usd.sum() - f["window_amount_usd"]) < 1, "Les données nettoyées ne retrouvent pas le total du cas."

POLICE = "Calibri"
GRAS, TITRE = Font(name=POLICE, bold=True), Font(name=POLICE, bold=True, size=14)
ENTREE = Font(name=POLICE, color="0000FF", bold=True)       # cellules modifiables en bleu
ENTETE = PatternFill("solid", fgColor="1F4E79")
BLANC = Font(name=POLICE, bold=True, color="FFFFFF")
ROUGE_CLAIR, AMBRE_CLAIR, VERT_CLAIR = (PatternFill("solid", fgColor=c) for c in ("F4CCCC", "FCE5CD", "D9EAD3"))
POURCENT = "0.0%"


def entete(ws, row, values, widths=None):
    for j, v in enumerate(values, start=1):
        c = ws.cell(row, j, v)
        c.font, c.fill = BLANC, ENTETE
        c.alignment = Alignment(wrap_text=True, vertical="center")
    if widths:
        for j, w in enumerate(widths, start=1):
            ws.column_dimensions[get_column_letter(j)].width = w


def couleurs_etat(ws, ref):
    ws.conditional_formatting.add(ref, FormulaRule(formula=[f'{ref.split(":")[0]}="Dépassement"'], fill=ROUGE_CLAIR))
    ws.conditional_formatting.add(ref, FormulaRule(formula=[f'{ref.split(":")[0]}="Vigilance"'], fill=AMBRE_CLAIR))
    ws.conditional_formatting.add(ref, FormulaRule(formula=[f'{ref.split(":")[0]}="Conforme"'], fill=VERT_CLAIR))


wb = Workbook()
n = len(clean) + 1
DN = f"'Données nettoyées'!$J$2:$J${n}"        # montants
DP = f"'Données nettoyées'!$D$2:$D${n}"        # codes pays
DI = f"'Données nettoyées'!$F$2:$F${n}"        # identifiants partenaires
DM = f"'Données nettoyées'!$H$2:$H${n}"        # monnaies

# --- Lisez-moi
ws = wb.active
ws.title = "Lisez-moi"
ws["A1"] = "Tableau de suivi du risque de concentration : prêts Kiva en Afrique subsaharienne"
ws["A1"].font = TITRE
lignes = [
    "À quoi il sert : voir chaque trimestre si le portefeuille dépend trop d'un pays, d'un partenaire ou d'une monnaie.",
    f"Période : les 12 derniers mois complets des données ({f['window']}), {num(len(clean))} prêts, {num(f['window_amount_usd'] / 1e6, 1)} millions de dollars demandés.",
    "Source : Kiva, jeu public « Data Science for Good: Kiva Crowdfunding » (Kaggle, licence CC0). Données arrêtées en juillet 2017.",
    "",
    "Les feuilles :",
    "Tableau de bord : les indicateurs, le seuil, l'état (Conforme, Vigilance au-delà de 80 % du seuil, Dépassement).",
    "Seuils : les seuils proposés, en bleu. On peut les changer : tout le classeur se recalcule.",
    "Pays, Partenaires, Monnaies : les parts calculées par formule à partir des données nettoyées.",
    "Trimestres : l'évolution de 2014 à juin 2017 (valeurs calculées par analysis.py).",
    "Données nettoyées : une copie des données brutes, corrigée et complétée (voir plus bas).",
    "Données brutes : les lignes du fichier kiva_loans.csv telles quelles, jamais modifiées, limitées à l'Afrique subsaharienne, aux 12 derniers mois et aux 8 colonnes utiles.",
    "",
    "Ce qui change entre brutes et nettoyées :",
    "1. Namibie : son code pays (« NA ») est lu comme vide ; il est remis.",
    "2. Code pays à trois lettres ajouté (liste de la Banque mondiale) et nom du pays en français.",
    "3. Prêts sans partenaire (prêts directs de Kiva) : identifiant -1.",
    "4. Nom du partenaire ajouté depuis loan_themes_by_region.csv ; le « é » mal codé du fichier est corrigé.",
    "",
    "Limites : le fichier donne les prêts publiés, pas les remboursements ni les défauts. Ce tableau mesure l'exposition, pas la perte.",
    "Les seuils sont des propositions de l'analyste, à fixer par le comité des risques.",
    "Mise à jour : coller les nouvelles lignes dans les deux feuilles de données, puis étendre les plages, ou relancer le script build_deliverables.py.",
]
for i, t in enumerate(lignes, start=3):
    ws.cell(i, 1, t).font = GRAS if t.endswith(":") and len(t) < 45 else Font(name=POLICE)
ws.column_dimensions["A"].width = 130

# --- Seuils
se = wb.create_sheet("Seuils")
entete(se, 1, ["Seuil", "Valeur", "Explication"], [42, 12, 80])
seuils = [
    ("Un pays, au plus", f["limit_country"], "Part de l'argent des 12 derniers mois"),
    ("Un partenaire, au plus", f["limit_partner"], "Part de l'argent des 12 derniers mois"),
    ("Les 5 premiers partenaires, au plus", f["limit_top5_partners"], "Somme des 5 plus grandes parts"),
    ("Une monnaie, au plus", f["limit_currency"], "Risque de change pour les partenaires et les prêteurs"),
    ("Nombre équivalent de partenaires, au moins", f["limit_equivalent_partners"], "1 divisé par l'indice de Herfindahl"),
    ("Pays porté par un seul partenaire, au plus", f["limit_one_partner_in_country"], "Part de l'argent du pays portée par son premier partenaire"),
    ("Poids minimum d'un pays pour juger sa dépendance", f["country_min_weight"], "En dessous, le pays est trop petit pour être jugé"),
    ("Vigilance à partir de", 0.8, "Part du seuil à partir de laquelle on passe en vigilance"),
]
for i, (a, v, e) in enumerate(seuils, start=2):
    se.cell(i, 1, a)
    c = se.cell(i, 2, v)
    c.font, c.number_format = ENTREE, ("0.0" if a.startswith("Nombre") else "0%")
    se.cell(i, 3, e)

# --- Pays
pays_list = list(countries.index)
pa = wb.create_sheet("Pays")
entete(pa, 1, ["Code", "Pays", "Argent (USD)", "Part du portefeuille", "Premier partenaire (USD)",
               "Part du premier partenaire dans le pays", "État du pays", "Part au-dessus du seuil pays"],
       [8, 18, 15, 14, 18, 20, 16, 14])
pc = clean.groupby(["code_pays", "id_partenaire"]).montant_usd.sum().reset_index()
for i, code in enumerate(pays_list, start=2):
    pa.cell(i, 1, code)
    pa.cell(i, 2, NOMS.get(code, code))
    pa.cell(i, 3, f"=SUMIFS({DN},{DP},A{i})").number_format = "#,##0"
    pa.cell(i, 4, f"=C{i}/SUM($C$2:$C${len(pays_list) + 1})").number_format = POURCENT
    pa.cell(i, 5, f"=_xlfn.MAXIFS('Pays et partenaires'!$C:$C,'Pays et partenaires'!$A:$A,A{i})").number_format = "#,##0"
    pa.cell(i, 6, f"=E{i}/C{i}").number_format = POURCENT
    pa.cell(i, 7, f'=IF(D{i}<Seuils!$B$8,"Trop petit",IF(F{i}>Seuils!$B$7,"Dépassement",IF(F{i}>Seuils!$B$9*Seuils!$B$7,"Vigilance","Conforme")))')
    pa.cell(i, 8, f'=IF(D{i}>Seuils!$B$2,"Dépassement",IF(D{i}>Seuils!$B$9*Seuils!$B$2,"Vigilance","Conforme"))')
couleurs_etat(pa, f"G2:G{len(pays_list) + 1}")
couleurs_etat(pa, f"H2:H{len(pays_list) + 1}")
pa.freeze_panes = "A2"

ppp = wb.create_sheet("Pays et partenaires")
entete(ppp, 1, ["Code pays", "Identifiant partenaire", "Argent (USD)"], [12, 20, 15])
for i, r in enumerate(pc.itertuples(), start=2):
    ppp.cell(i, 1, r.code_pays)
    ppp.cell(i, 2, int(r.id_partenaire))
    ppp.cell(i, 3, f"=SUMIFS({DN},{DP},A{i},{DI},B{i})").number_format = "#,##0"

# --- Partenaires
part_ids = list(partners.index)
pt = wb.create_sheet("Partenaires")
entete(pt, 1, ["Identifiant", "Partenaire", "Pays principal", "Argent (USD)", "Part du portefeuille", "État"], [11, 52, 14, 15, 14, 14])
for i, pid in enumerate(part_ids, start=2):
    pt.cell(i, 1, int(pid))
    pt.cell(i, 2, partners.loc[pid, "partner_name"])
    pt.cell(i, 3, NOMS.get(partners.loc[pid, "country"], partners.loc[pid, "country"]))
    pt.cell(i, 4, f"=SUMIFS({DN},{DI},A{i})").number_format = "#,##0"
    pt.cell(i, 5, f"=D{i}/SUM($D$2:$D${len(part_ids) + 1})").number_format = POURCENT
    pt.cell(i, 6, f'=IF(E{i}>Seuils!$B$3,"Dépassement",IF(E{i}>Seuils!$B$9*Seuils!$B$3,"Vigilance","Conforme"))')
couleurs_etat(pt, f"F2:F{len(part_ids) + 1}")
pt.freeze_panes = "A2"

# --- Monnaies
cur = pd.read_csv(T / "04_currency_shares_12m.csv", index_col=0).share
mo = wb.create_sheet("Monnaies")
entete(mo, 1, ["Monnaie", "Argent (USD)", "Part du portefeuille", "État"], [10, 15, 14, 14])
for i, c in enumerate(cur.index, start=2):
    mo.cell(i, 1, c)
    mo.cell(i, 2, f"=SUMIFS({DN},{DM},A{i})").number_format = "#,##0"
    mo.cell(i, 3, f"=B{i}/SUM($B$2:$B${len(cur) + 1})").number_format = POURCENT
    mo.cell(i, 4, f'=IF(C{i}>Seuils!$B$5,"Dépassement",IF(C{i}>Seuils!$B$9*Seuils!$B$5,"Vigilance","Conforme"))')
couleurs_etat(mo, f"D2:D{len(cur) + 1}")

# --- Tableau de bord
tb = wb.create_sheet("Tableau de bord", 1)
tb["A1"] = "Risque de concentration : 12 derniers mois complets"
tb["A1"].font = TITRE
tb["A2"] = f"Prêts Kiva en Afrique subsaharienne, {f['window']}. Seuils modifiables dans la feuille Seuils."
NP, NPA, NM = len(pays_list) + 1, len(part_ids) + 1, len(cur) + 1
entete(tb, 4, ["Indicateur", "Qui", "Valeur", "Seuil", "État"], [46, 44, 12, 12, 14])
etat = lambda r, s, sens=">": (f'=IF(C{r}{sens}D{r},"Dépassement",IF(C{r}{sens}Seuils!$B$9*D{r},"Vigilance","Conforme"))' if sens == ">"
                               else f'=IF(C{r}<D{r},"Dépassement",IF(C{r}<D{r}/Seuils!$B$9,"Vigilance","Conforme"))')
rows = [
    ("Premier pays", f"=INDEX(Pays!$B$2:$B${NP},MATCH(MAX(Pays!$D$2:$D${NP}),Pays!$D$2:$D${NP},0))",
     f"=MAX(Pays!$D$2:$D${NP})", "=Seuils!$B$2", ">", POURCENT),
    ("Premier partenaire", f"=INDEX(Partenaires!$B$2:$B${NPA},MATCH(MAX(Partenaires!$E$2:$E${NPA}),Partenaires!$E$2:$E${NPA},0))",
     f"=MAX(Partenaires!$E$2:$E${NPA})", "=Seuils!$B$3", ">", POURCENT),
    ("Les 5 premiers partenaires", "", f"=SUM(LARGE(Partenaires!$E$2:$E${NPA},{{1,2,3,4,5}}))", "=Seuils!$B$4", ">", POURCENT),
    ("Première monnaie", f"=INDEX(Monnaies!$A$2:$A${NM},MATCH(MAX(Monnaies!$C$2:$C${NM}),Monnaies!$C$2:$C${NM},0))",
     f"=MAX(Monnaies!$C$2:$C${NM})", "=Seuils!$B$5", ">", POURCENT),
    ("Nombre équivalent de partenaires", "1 / somme des parts au carré",
     f"=1/SUMPRODUCT(Partenaires!$E$2:$E${NPA},Partenaires!$E$2:$E${NPA})", "=Seuils!$B$6", "<", "0.0"),
    ("Nombre équivalent de pays", "information, sans seuil",
     f"=1/SUMPRODUCT(Pays!$D$2:$D${NP},Pays!$D$2:$D${NP})", None, None, "0.0"),
    ("Pays portés à plus du seuil par un seul partenaire", ArrayFormula("B11", f'=_xlfn.TEXTJOIN(", ",TRUE,IF(Pays!$G$2:$G${NP}="Dépassement",Pays!$B$2:$B${NP},""))'),
     f'=COUNTIF(Pays!$G$2:$G${NP},"Dépassement")', 0, "count", "0"),
    ("Part du portefeuille dans ces pays", "", f'=SUMIF(Pays!$G$2:$G${NP},"Dépassement",Pays!$D$2:$D${NP})', None, None, POURCENT),
]
for i, (label, who, value, limit, sens, fmt) in enumerate(rows, start=5):
    tb.cell(i, 1, label)
    tb.cell(i, 2, who)
    tb.cell(i, 3, value).number_format = fmt
    if limit is not None:
        tb.cell(i, 4, limit).number_format = fmt if sens != "count" else "0"
    if sens in (">", "<"):
        tb.cell(i, 5, etat(i, None, sens))
    elif sens == "count":
        tb.cell(i, 5, f'=IF(C{i}>0,"Dépassement","Conforme")')
couleurs_etat(tb, f"E5:E{4 + len(rows)}")
tb.cell(5 + len(rows) + 1, 1, "Vigilance : au-delà de 80 % du seuil (modifiable). Les valeurs viennent des feuilles Pays, Partenaires et Monnaies.").font = Font(name=POLICE, italic=True, size=9)

# --- Trimestres
tr = wb.create_sheet("Trimestres")
entete(tr, 1, ["Trimestre", "Argent (USD)", "Nombre équivalent de pays", "Nombre équivalent de partenaires",
               "Part du Kenya", f"Part de {top}", "Premier partenaire du trimestre"], [11, 15, 14, 16, 12, 18, 44])
for i, r in enumerate(quarterly.itertuples(), start=2):
    vals = [q_fr(r.quarter), r.amount_usd, r.equivalent_countries, r.equivalent_partners, r.kenya_share,
            r.top_partner_12m_share, r.largest_partner]
    for j, v in enumerate(vals, start=1):
        c = tr.cell(i, j, v)
        c.number_format = ["@", "#,##0", "0.0", "0.0", POURCENT, POURCENT, "@"][j - 1]

# --- Données nettoyées et brutes
dn = wb.create_sheet("Données nettoyées")
entete(dn, 1, list(clean.columns), [12, 14, 10, 10, 16, 12, 44, 9, 14, 12])
for r in clean.itertuples(index=False):
    dn.append([r[0], r[1].date(), r[2], r[3], r[4], int(r[5]), r[6], r[7], r[8], float(r[9])])
for c in dn["B"][1:]:
    c.number_format = "dd/mm/yyyy"
dn.freeze_panes = "A2"

db = wb.create_sheet("Données brutes")
entete(db, 1, list(raw.columns), [12, 12, 14, 12, 14, 9, 11, 26])
for r in raw.itertuples(index=False):
    db.append([None if (isinstance(v, float) and np.isnan(v)) else v for v in r])
db.freeze_panes = "A2"

OUT.mkdir(exist_ok=True)
wb.save(XLSX)

# Excel calcule les formules et les enregistre ; on vérifie qu'il retrouve les chiffres du cas.
excel = win32com.client.DispatchEx("Excel.Application")
excel.Visible = False
excel.DisplayAlerts = False
try:
    book = excel.Workbooks.Open(str(XLSX))
    excel.CalculateFull()
    sheet = book.Worksheets("Tableau de bord")
    got = {sheet.Cells(r, 1).Value: (sheet.Cells(r, 3).Value, sheet.Cells(r, 5).Value) for r in range(5, 5 + len(rows))}
    book.Worksheets("Tableau de bord").Activate()
    book.Save()
    book.Close()
finally:
    excel.Quit()

checks = [("Premier pays", f["window_top_country_share"]), ("Premier partenaire", f["window_top_partner_share"]),
          ("Les 5 premiers partenaires", f["window_top5_partners_share"]), ("Première monnaie", f["window_top_currency_share"]),
          ("Nombre équivalent de partenaires", f["window_equivalent_partners"]),
          ("Pays portés à plus du seuil par un seul partenaire", f["countries_one_partner_alert"]),
          ("Part du portefeuille dans ces pays", f["portfolio_share_in_alert_countries"])]
for label, expected in checks:
    value, state = got[label]
    assert abs(value - expected) < 1e-6 * max(1, abs(expected)), f"{label} : Excel {value}, analyse {expected}"
    print(f"Contrôle Excel OK : {label} = {value:.4f} ({state})")
print("Livrables écrits dans", OUT)
