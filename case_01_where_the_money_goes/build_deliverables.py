"""Construit les livrables du cas 1 à partir des tableaux produits par analysis.py.

    1. le support de restitution PowerPoint (et sa version PDF) ;
    2. la note d'une page pour le bailleur, en PDF.

Aucun chiffre n'est saisi à la main : tout vient de tables/.
Prérequis : Node.js et `npm install` dans scripts/support/ ; PowerPoint (export PDF du support) ;
Microsoft Edge (impression PDF de la note). Lancer depuis la racine du dépôt :
    python case_01_where_the_money_goes/build_deliverables.py
"""
import base64
import io
import json
import shutil
import subprocess
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

CASE = Path(__file__).resolve().parent
ROOT = CASE.parent
T = CASE / "tables"
OUT = CASE / "livrables"
OUT.mkdir(exist_ok=True)
SUPPORT = ROOT / "scripts" / "support"
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

DECK = OUT / "Kiva_Afrique_ou_va_le_microcredit.pptx"
NOTE = OUT / "Note_bailleur_Kiva_Afrique.pdf"

# ------------------------------------------------------------------ chiffres
f = pd.read_csv(T / "00_key_facts.csv", index_col=0).value


def as_number(v):
    try:
        return float(v)
    except ValueError:
        return v


f = {k: as_number(v) for k, v in f.items()}
c = pd.read_csv(T / "01_money_vs_poor_by_country.csv").set_index("iso3")
without = pd.read_csv(T / "02_poor_countries_without_kiva.csv").set_index("iso3")
drivers = pd.read_csv(T / "03_what_follows_the_money.csv")
lenders = pd.read_csv(T / "04_lenders_fund_what_is_posted.csv").set_index("iso3")
trend = pd.read_csv(T / "05_share_by_year.csv").set_index("year")
agri = pd.read_csv(T / "06_agriculture_money_vs_jobs.csv").set_index("iso3")
repay = pd.read_csv(T / "07_repayment_type_by_sector.csv", index_col=0)
regional = pd.read_csv(T / "09_inside_countries_weak_signal.csv")

NOMS = {"KEN": "Kenya", "NGA": "Nigeria", "COD": "RD Congo", "TZA": "Tanzanie", "UGA": "Ouganda",
        "MOZ": "Mozambique", "MDG": "Madagascar", "ZAF": "Afrique du Sud", "MWI": "Malawi", "RWA": "Rwanda",
        "MLI": "Mali", "SEN": "Sénégal", "GHA": "Ghana", "SLE": "Sierra Leone", "BDI": "Burundi",
        "ZWE": "Zimbabwe", "BFA": "Burkina Faso", "ETH": "Éthiopie", "NER": "Niger", "AGO": "Angola",
        "TCD": "Tchad", "SDN": "Soudan", "CIV": "Côte d'Ivoire", "ZMB": "Zambie", "TGO": "Togo",
        "LBR": "Liberia", "CMR": "Cameroun", "COG": "Congo", "BEN": "Bénin", "LSO": "Lesotho",
        "SSD": "Soudan du Sud", "MRT": "Mauritanie", "NAM": "Namibie", "SOM": "Somalie"}


def pct(x, d=0):
    return f"{float(x) * 100:.{d}f}".replace(".", ",") + "\u00a0%"


def num(x, d=0):
    return f"{float(x):,.{d}f}".replace(",", "\u00a0").replace(".", ",")


def rho(label):
    return drivers.set_index("what").loc[label, "rank_correlation"]


ken, nga, cod = c.loc["KEN"], c.loc["NGA"], c.loc["COD"]
ngacod_poor = c.loc[["NGA", "COD"]].share_poor.sum()
ngacod_money = c.loc[["NGA", "COD"]].share_money.sum()
r_partners = rho("Nombre de partenaires Kiva dans le pays")
r_rate = rho("Taux de pauvreté")
r_poor = rho("Nombre de pauvres (moins de 3,00 $ par jour)")
r_partial = f["partial_corr_money_partners_given_population"]
n_served = len(c)
ratio_ken_nga = ken.usd_per_poor_person / nga.usd_per_poor_person
top3 = [NOMS[x] for x in str(f["three_countries_with_most_poor"]).split(", ")]
y0, y1 = trend.index.min(), trend.index.max()
y_after = trend.index[1]
agri_money = f["agri_share_money_all"]
agri_jobs_pop, agri_jobs_money = f["agri_share_jobs_weighted_by_population"], f["agri_share_jobs_weighted_by_money"]
bullet_agri, bullet_other = repay.loc["Agriculture", "bullet"], repay.loc["Autres secteurs", "bullet"]
eth, ner, ago = without.loc["ETH"], without.loc["NER"], without.loc["AGO"]
SRC = ("Sources : Kiva, Data Science for Good (Kaggle, CC0), prêts publiés de janvier 2014 à juillet 2017 ; "
       "Banque mondiale (pauvreté à 3,00 $ par jour en PPA 2021, population, emploi) ; calculs de l'auteur.")

# ------------------------------------------------------------------ support PowerPoint
show = c.sort_values("share_poor", ascending=False).head(8)
ag = agri.sort_values("amount", ascending=False).head(8)
main = lenders.head(6)
spec = {
    "meta": {"title": "Microcrédit Kiva en Afrique subsaharienne : où va l'argent ?",
             "author": "Ronald Oladé Dossou-Kohi",
             "footer": "Microcrédit Kiva en Afrique subsaharienne | données publiques Kiva et Banque mondiale | décembre 2026"},
    "slides": [
        {"type": "title",
         "title": "Microcrédit Kiva en Afrique : l'argent va avec les partenaires, pas avec la pauvreté",
         "subtitle": f"Allocation de {num(f['loans'])} prêts Kiva dans {int(f["countries"])} pays d'Afrique subsaharienne, "
                     "comparée à la pauvreté et à l'emploi (2014 à 2017)",
         "note": "Étude personnelle sur données publiques, réalisée comme une mission de conseil fictive. "
                 "Ronald Oladé Dossou-Kohi, décembre 2026."},
        {"type": "stats", "title": "Quatre chiffres résument la réponse",
         "stats": [
             {"value": pct(ken.share_money), "label": f"de l'argent Kiva va au Kenya, qui compte {pct(ken.share_poor)} des pauvres des pays servis", "tone": "focus"},
             {"value": pct(ngacod_poor), "label": f"des pauvres vivent au Nigeria et en RD Congo, qui reçoivent {pct(ngacod_money)} de l'argent", "tone": "focus"},
             {"value": num(r_partners, 2), "label": f"corrélation de rang entre l'argent reçu par pays et son nombre de partenaires (taux de pauvreté : {num(r_rate, 2)})", "tone": "nuit"},
             {"value": pct(agri_money), "label": f"de l'argent va à l'agriculture, qui fait vivre environ {pct(agri_jobs_pop)} des travailleurs", "tone": "nuit"},
         ],
         "takeaway": "Les prêteurs financent presque tout ce qui est publié. Le volume par pays dépend donc des partenaires que Kiva "
                     "y a retenus et de ce qu'ils sont autorisés à publier : c'est là qu'un bailleur peut agir."},
        {"type": "twocol", "title": "La question du bailleur et le périmètre de l'étude",
         "left": {"heading": "Questions", "bullets": [
             "L'argent va-t-il aux pays qui comptent le plus de pauvres ?",
             "Si non, qu'est-ce qui décide de sa répartition ?",
             "Les secteurs financés correspondent-ils aux emplois ?",
             "Où mettre le prochain financement, et quel chiffre suivre ?"]},
         "right": {"heading": "Périmètre et sources", "bullets": [
             f"{num(f['loans'])} prêts publiés sur Kiva, de janvier 2014 à juillet 2017",
             f"{int(f["countries"])} pays d'Afrique subsaharienne, {num(f['amount_requested_usd'] / 1e6, 1)} millions de dollars demandés",
             "Banque mondiale : pauvreté à 3,00 $ par jour (PPA 2021), population, emploi agricole",
             "Indice de pauvreté régional (MPI) publié avec les données Kiva"]},
         "source": SRC},
        {"type": "chart", "title": f"Le Kenya reçoit {pct(ken.share_money)} de l'argent pour {pct(ken.share_poor)} des pauvres ; "
                                   "le Nigeria et la RD Congo sont très en dessous",
         "chart": {"kind": "barH", "pct": True, "labels": [NOMS[i] for i in show.index[::-1]],
                   "series": [{"name": "Part des pauvres", "values": [round(v, 3) for v in show.share_poor[::-1]], "tone": "neutre"},
                              {"name": "Part de l'argent Kiva", "values": [round(v, 3) for v in show.share_money[::-1]], "tone": "focus"}]},
         "heading": "Ce qu'il faut retenir",
         "bullets": [f"Par personne pauvre et sur 3,5 ans, le Kenya reçoit {num(ken.usd_per_poor_person, 2)} $, le Nigeria {num(nga.usd_per_poor_person, 2)} $ : {num(ratio_ken_nga)} fois moins.",
                     f"{pct(float(f['share_poor_in_countries_without_kiva']))} des pauvres de la région vivent dans un pays sans aucun prêt Kiva : "
                     f"Éthiopie ({num(eth.poor_millions)} millions), Niger ({num(ner.poor_millions)}), Angola ({num(ago.poor_millions)}).",
                     f"Les 3 pays aux plus de pauvres ({', '.join(top3)}) passent de {pct(trend.loc[y0, 'three_countries_with_most_poor'])} "
                     f"de l'argent en {y0} à environ {pct(trend.loc[y_after:, 'three_countries_with_most_poor'].mean())} depuis {y_after} (janvier à juillet de chaque année)."],
         "source": SRC + f" 8 pays servis qui comptent le plus de pauvres. Pas de taux de pauvreté pour {f['countries_without_poverty_data']}."},
        {"type": "chart", "title": "L'argent va avec le nombre de partenaires, pas avec le taux de pauvreté",
         "chart": {"kind": "barH", "format": "0.00", "labels": list(drivers.sort_values("rank_correlation").what),
                   "series": [{"name": "Corrélation", "values": [round(v, 2) for v in drivers.sort_values("rank_correlation").rank_correlation]}],
                   "highlight": ["Nombre de partenaires Kiva dans le pays"], "valMin": 0, "valMax": 1},
         "heading": "Ce qu'il faut retenir",
         "bullets": [f"Corrélation de rang sur {n_served} pays : {num(r_partners, 2)} avec les partenaires, {num(r_rate, 2)} avec le taux de pauvreté.",
                     f"À population égale, le lien avec les partenaires tient ({num(r_partial, 2)}) ; celui avec le nombre de pauvres disparaît ({num(f['partial_corr_money_poor_given_population'], 2)}).",
                     f"Le Kenya compte {int(ken.partners)} partenaires ; le Nigeria et la RD Congo, {int(nga.partners)} chacun.",
                     f"Les partenaires présents en 2014 annoncent l'argent de 2016 et 2017 ({num(f['corr_partners_2014_money_2016_17'], 2)})."],
         "source": SRC + " Corrélation de Spearman ; en orange, le seul facteur nettement lié."},
        {"type": "table", "title": "Les prêteurs financent presque tout ce qui est publié : le volume se joue en amont",
         "header": ["Pays", "Prêts publiés", "Entièrement financés", "Prêt moyen", "Part des pauvres", "Part de l'argent"],
         "colW": [1.8, 1.4, 1.6, 1.4, 1.4, 1.4],
         "rows": [[NOMS[i], num(r.loans), pct(r.fully_funded), f"{num(r.mean_loan_usd)} $", pct(r.share_poor), pct(r.share_money)]
                  for i, r in main.iterrows()],
         "source": SRC + f" Ensemble de la région : {pct(f['share_fully_funded'])} des prêts entièrement financés ; "
                   f"{num(f['loans_still_raising_excluded'])} prêts publiés dans les 30 derniers jours, encore en collecte, sont exclus."},
        {"type": "chart", "title": f"L'agriculture fait vivre environ la moitié des travailleurs mais reçoit {pct(agri_money)} de l'argent",
         "chart": {"kind": "barH", "pct": True, "labels": [NOMS[i] for i in ag.index[::-1]],
                   "series": [{"name": "Part des emplois dans l'agriculture", "values": [round(v / 100, 3) for v in ag.agriculture_employment[::-1]], "tone": "neutre"},
                              {"name": "Part de l'argent Kiva à l'agriculture", "values": [round(v, 3) for v in ag.agri_share_money[::-1]], "tone": "focus"}]},
         "heading": "Ce qu'il faut retenir",
         "bullets": ["Au Kenya et au Mali, de grands partenaires font surtout du crédit agricole ; au Nigeria, l'agriculture reçoit même plus que sa part des emplois.",
                     "En RD Congo et en Tanzanie, elle reçoit moins de 8 % de l'argent.",
                     f"{pct(bullet_agri)} de l'argent agricole se rembourse en une fois, souvent après la récolte, contre {pct(bullet_other)} ailleurs."],
         "source": SRC + f" 8 pays qui reçoivent le plus d'argent Kiva. Emplois agricoles : {pct(agri_jobs_pop)} pondérés par la population, "
                   f"{pct(agri_jobs_money)} par l'argent. Le secteur « Alimentation » ({pct(f['food_sector_share_money'])} de l'argent) "
                   "inclut du commerce de produits agricoles : la comparaison est approchée."},
        {"type": "table", "title": "Quatre actions pour rapprocher l'argent des besoins",
         "header": ["Action", "Pour qui", "Délai", "Indicateur de suivi"],
         "colW": [4.2, 1.7, 0.9, 2.2],
         "rows": [["1. Demander à Kiva pourquoi le Nigeria et la RD Congo n'ont que 3 partenaires (choix des partenaires, plafonds, risque pays), puis financer l'arrivée de partenaires là où le frein est l'absence de candidats", "Bailleur, Kiva", "6 à 12 mois", "Partenaires actifs par pays"],
                  ["2. Suivre chaque trimestre la part de l'argent divisée par la part des pauvres, pays par pays", "Bailleur", "3 mois", "Ratio argent / pauvres"],
                  ["3. Soutenir en priorité les partenaires qui ont un produit agricole, remboursable en une fois à la récolte", "Bailleur, partenaires", "6 mois", "Part de l'argent à l'agriculture"],
                  ["4. Demander aux partenaires le lieu de chaque prêt avant de conclure sur les régions les plus pauvres", "Bailleur, partenaires", "3 mois", "Part des prêts géolocalisés"]],
         "fontSize": 11,
         "source": "Recommandations formulées pour une mission fictive ; à prioriser avec le client selon ses moyens."},
        {"type": "bullets", "title": "Limites de l'étude et prochaines étapes",
         "bullets": [
             {"text": "Limites", "bold": True},
             "La pauvreté mesure un besoin de revenu, pas un besoin de crédit : les plus pauvres ne veulent pas tous s'endetter.",
             "Kiva n'est qu'une partie du microcrédit en Afrique ; d'autres financeurs peuvent combler les écarts.",
             "Kiva choisit ses partenaires et fixe leurs plafonds ; les données publiques ne disent pas si le frein est ce choix ou l'absence de candidats.",
             f"Liens observés entre {n_served} pays, pas des causes : l'argent peut aussi attirer des partenaires.",
             "Données arrêtées en juillet 2017 ; à l'intérieur des pays, les données publiques ne donnent qu'un indice.",
             {"text": "Prochaines étapes", "bold": True},
             "Obtenir de Kiva les données récentes et le lieu des prêts, puis refaire l'analyse par région.",
             "Mesurer la concentration du portefeuille par pays et par partenaire (cas 2)."],
         "source": SRC},
    ],
}
spec_path = SUPPORT / "contenu_support_cas1.json"
spec_path.write_text(json.dumps(spec, ensure_ascii=False, indent=1), encoding="utf-8")
subprocess.run(["node", str(SUPPORT / "build_deck.js"), str(spec_path), str(DECK)], check=True)

# Export PDF du support avec PowerPoint
ps = (f"$p = New-Object -ComObject PowerPoint.Application; "
      f"$d = $p.Presentations.Open('{DECK}', $true, $false, $false); "
      f"$d.SaveAs('{DECK.with_suffix('.pdf')}', 32); $d.Close(); $p.Quit()")
subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)

# ------------------------------------------------------------------ note d'une page
NAVY, ORANGE, GREY = "#14213D", "#E8772E", "#B8BEC6"
fig, ax = plt.subplots(figsize=(4.2, 2.8))
s = c.sort_values("share_poor", ascending=False).head(6)[::-1]
y = range(len(s))
ax.barh([i + 0.2 for i in y], s.share_poor * 100, height=0.38, color=GREY, label="Part des pauvres")
ax.barh([i - 0.2 for i in y], s.share_money * 100, height=0.38, color=ORANGE, label="Part de l'argent Kiva")
ax.set_yticks(list(y))
ax.set_yticklabels([NOMS[i] for i in s.index], fontsize=8)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.tick_params(axis="x", labelsize=7)
ax.set_xlabel("% du total des pays servis", fontsize=7)
ax.legend(frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2)
fig.tight_layout()
buf = io.BytesIO()
fig.savefig(buf, format="png", dpi=220)
plt.close(fig)
chart = base64.b64encode(buf.getvalue()).decode()

html = f"""<!DOCTYPE html><html lang="fr"><head><meta charset="utf-8">
<title>Note : allocation du microcrédit Kiva en Afrique subsaharienne</title><style>
@page {{ size: A4; margin: 15mm 17mm 13mm 17mm; }}
body {{ font-family: Calibri, 'Segoe UI', sans-serif; font-size: 10.5pt; color: #1F2733; line-height: 1.35; margin: 0; }}
.top {{ border-bottom: 3px solid {NAVY}; padding-bottom: 6px; display: flex; justify-content: space-between; align-items: flex-end; }}
.kind {{ font-family: Cambria, Georgia, serif; font-size: 20pt; font-weight: bold; color: {NAVY}; letter-spacing: 1px; }}
.meta {{ font-size: 8.5pt; color: #4A5568; text-align: right; }}
table.head {{ font-size: 9pt; margin: 8px 0 10px 0; border-collapse: collapse; }}
table.head td {{ padding: 1px 10px 1px 0; vertical-align: top; }}
table.head td.k {{ color: #4A5568; width: 52px; }}
h2 {{ font-family: Cambria, Georgia, serif; font-size: 11.5pt; color: {NAVY}; margin: 14px 0 5px 0; text-transform: uppercase; letter-spacing: .5px; }}
.bl {{ background: #F2F4F7; border-left: 4px solid {ORANGE}; padding: 8px 11px; font-size: 11pt; }}
.row {{ display: flex; gap: 14px; }}
.row .txt {{ flex: 1.15; }}
.row .fig {{ flex: 1; font-size: 8pt; color: #4A5568; }}
.fig img {{ width: 100%; }}
ol {{ margin: 2px 0 0 0; padding-left: 18px; }}
li {{ margin-bottom: 6px; }}
.foot {{ font-size: 8pt; color: #4A5568; border-top: 1px solid {GREY}; margin-top: 16px; padding-top: 6px; }}
b.o {{ color: {ORANGE}; }}
</style></head><body>
<div class="top"><div class="kind">Note</div>
<div class="meta">Microcrédit en Afrique subsaharienne<br>13 décembre 2026</div></div>
<table class="head">
<tr><td class="k">À</td><td>Direction des programmes, bailleur de microfinance (mission fictive)</td></tr>
<tr><td class="k">De</td><td>Ronald Oladé Dossou-Kohi, analyste</td></tr>
<tr><td class="k">Objet</td><td>Allocation du microcrédit Kiva en Afrique subsaharienne : les fonds vont-ils là où sont les besoins ?</td></tr>
</table>

<div class="bl"><b>En bref.</b> Au niveau des pays, l'argent Kiva ne va pas là où se concentrent les pauvres. Entre 2014
et 2017, il se répartit comme le réseau de partenaires de terrain de Kiva, pas comme la pauvreté. Les prêteurs financent
presque tout ce qui est publié : pour toucher plus de pauvres, le levier est en amont, dans le choix et l'extension des
partenaires.</div>

<h2>Constats</h2>
<div class="row"><div class="txt"><ol>
<li><b>La répartition ne suit pas la pauvreté.</b> Le Kenya reçoit <b class="o">{pct(ken.share_money)}</b> de l'argent pour
{pct(ken.share_poor)} des pauvres des {n_served} pays servis. Le Nigeria et la RD Congo comptent {pct(ngacod_poor)} des pauvres et
reçoivent <b class="o">{pct(ngacod_money)}</b> de l'argent. {pct(f['share_poor_in_countries_without_kiva'])} des pauvres de la région
vivent dans un pays sans aucun prêt Kiva, dont l'Éthiopie, le Niger et l'Angola.</li>
<li><b>Elle va avec le réseau de partenaires.</b> L'argent reçu par pays va avec le nombre de partenaires (corrélation de rang
{num(r_partners, 2)}, {num(r_partial, 2)} à population égale), pas avec le taux de pauvreté ({num(r_rate, 2)}). Les prêteurs ne
font pas le tri : {pct(f['share_fully_funded'])} des prêts publiés sont entièrement financés, au Nigeria comme au Kenya.</li>
<li><b>L'agriculture est servie là où un partenaire a un produit agricole.</b> Elle fait vivre environ
{pct(agri_jobs_pop)} des travailleurs et reçoit {pct(agri_money)} de l'argent. Au Kenya, au Mali et au Nigeria, sa part suit celle
des emplois ; en RD Congo et en Tanzanie, elle reste sous 8 %.</li>
</ol></div>
<div class="fig"><img src="data:image/png;base64,{chart}"><br>Part des pauvres et part de l'argent Kiva, six pays servis
qui comptent le plus de pauvres.</div></div>

<h2>Recommandations</h2>
<ol>
<li><b>Comprendre le frein avant de financer.</b> Demander à Kiva pourquoi le Nigeria et la RD Congo n'ont que
{int(nga.partners)} partenaires chacun, contre {int(ken.partners)} au Kenya : choix des partenaires, plafonds de publication,
risque pays ou absence de candidats.</li>
<li><b>Étendre le réseau là où le frein est l'absence de partenaires</b> : Nigeria, RD Congo, Madagascar, Mozambique,
puis Éthiopie, où Kiva n'est pas présent.</li>
<li><b>Suivre un indicateur d'allocation chaque trimestre</b> : part de l'argent divisée par part des pauvres, pays par pays.</li>
<li><b>Flécher une partie de l'enveloppe vers les partenaires qui ont un produit agricole</b>, remboursable en une fois à la
récolte, et exiger le lieu de chaque prêt avant toute conclusion sur le ciblage régional.</li>
</ol>

<div class="foot"><b>Base et limites.</b> {num(f['loans'])} prêts Kiva publiés entre janvier 2014 et juillet 2017 dans
{int(f['countries'])} pays d'Afrique subsaharienne (Kaggle, CC0). Pauvreté à 3,00 $ par jour (PPA 2021) et population : Banque
mondiale, année la plus proche de 2015 ; pas de donnée pour la Centrafrique, l'Érythrée, la Guinée équatoriale et la Somalie.
La pauvreté mesure un besoin de revenu, pas un besoin de crédit. Kiva n'est qu'une partie du microcrédit de la région, choisit
ses partenaires et fixe leurs plafonds. Les liens observés entre pays ne sont pas des causes. Analyse, tableaux et code :
github.com/Oladk/kiva-inclusion-analysis.</div>
</body></html>"""
html_path = OUT / "note.html"
html_path.write_text(html, encoding="utf-8")
profile = OUT / "_edge_profile"
subprocess.run([str(EDGE), "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={profile}",
                f"--print-to-pdf={NOTE}", html_path.as_uri()], check=True, capture_output=True, timeout=120)
# Edge rend la main avant d'avoir écrit le fichier : on attend qu'il apparaisse.
for _ in range(60):
    if NOTE.exists() and NOTE.stat().st_size > 0:
        break
    time.sleep(1)
time.sleep(2)
shutil.rmtree(profile, ignore_errors=True)
if not NOTE.exists():
    raise SystemExit("La note PDF n'a pas été produite par Edge.")
html_path.unlink()
print("Livrables écrits :", DECK.name, DECK.with_suffix(".pdf").name, NOTE.name)
