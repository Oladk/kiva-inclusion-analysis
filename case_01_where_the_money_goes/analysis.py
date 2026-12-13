"""Cas 1 : le microcrédit Kiva va-t-il là où sont les besoins, en Afrique subsaharienne ?

Avant de lancer :
    python scripts/get_world_bank.py        (indicateurs Banque mondiale, API publique)
    kaggle datasets download kiva/data-science-for-good-kiva-crowdfunding
        -f kiva_loans.csv, -f kiva_mpi_region_locations.csv, -f loan_themes_by_region.csv
        (fichiers dézippés dans data/raw)

Lancer depuis la racine du dépôt :
    python case_01_where_the_money_goes/analysis.py

Le script écrit les tableaux dans tables/ et les graphiques dans figures/.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CASE = Path(__file__).resolve().parent
TABLES = CASE / "tables"
FIGURES = CASE / "figures"
TABLES.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

RED, GREY, GREEN, DARK, ORANGE = "#C8323F", "#B8BEC6", "#2A9D8F", "#3A3F45", "#E8772E"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- données
loans = pd.read_csv(RAW / "kiva_loans.csv",
                    usecols=["id", "loan_amount", "funded_amount", "sector", "country_code", "country",
                             "partner_id", "posted_time", "funded_time", "borrower_genders",
                             "repayment_interval"])
# La Namibie (code ISO "NA") a un code pays vide dans le fichier Kiva : on le remet.
loans.loc[loans.country.eq("Namibia"), "country_code"] = "NA"
countries = pd.read_csv(RAW / "wb_countries.csv", keep_default_na=False)
countries["wb_region"] = countries.wb_region.str.strip()
indicators = pd.read_csv(RAW / "wb_indicators.csv")

loans = loans.merge(countries[["iso2", "iso3", "wb_region"]], left_on="country_code", right_on="iso2", how="left")
ssa = loans[loans.wb_region == "Sub-Saharan Africa"].copy()
genders = ssa.borrower_genders.fillna("")
ssa["borrowers"] = genders.str.count("male")          # "male" est contenu dans "female"
ssa["women"] = genders.str.count("female")
ssa["agriculture"] = ssa.sector.eq("Agriculture")
ssa["year"] = ssa.posted_time.str[:4]

# Pour chaque pays et indicateur : la valeur la plus proche de 2015 (milieu de la période des prêts).
indicators["distance"] = (indicators.year - 2015).abs()
closest = indicators.sort_values(["distance", "year"]).groupby(["iso3", "indicator"]).first().reset_index()
wide = closest.pivot(index="iso3", columns="indicator", values="value")
year_used = closest.pivot(index="iso3", columns="indicator", values="year")

africa = countries[countries.wb_region == "Sub-Saharan Africa"].set_index("iso3")[["wb_name"]].join(wide)
africa["poor_millions"] = africa.poverty_rate_300 / 100 * africa.population / 1e6
per_country = ssa.groupby("iso3").agg(loans=("id", "count"), amount=("loan_amount", "sum"),
                                      borrowers=("borrowers", "sum"), partners=("partner_id", "nunique"))
africa = africa.join(per_country)
africa[["loans", "amount", "borrowers", "partners"]] = africa[["loans", "amount", "borrowers", "partners"]].fillna(0)

facts = {
    "loans": len(ssa),
    "countries": ssa.iso3.nunique(),
    "amount_requested_usd": ssa.loan_amount.sum(),
    "first_post": ssa.posted_time.min()[:10],
    "last_post": ssa.posted_time.max()[:10],
    "borrowers": int(ssa.borrowers.sum()),
    "share_women_borrowers": ssa.women.sum() / ssa.borrowers.sum(),
}
# Les prêts publiés dans les 30 derniers jours étaient encore en collecte à la date de l'extraction :
# on les retire du taux de financement.
last = pd.to_datetime(ssa.posted_time, utc=True).max()
mature = pd.to_datetime(ssa.posted_time, utc=True) <= last - pd.Timedelta(days=30)
facts["share_fully_funded"] = (ssa.funded_amount >= ssa.loan_amount)[mature].mean()
facts["loans_still_raising_excluded"] = int((~mature).sum())
facts["direct_loans_without_partner"] = int(ssa.partner_id.isna().sum())
facts["direct_loans_amount_usd"] = ssa.loc[ssa.partner_id.isna(), "loan_amount"].sum()
facts["countries_without_poverty_data"] = ", ".join(
    sorted(countries[(countries.wb_region == "Sub-Saharan Africa")].iso3.pipe(lambda x: x[~x.isin(wide.dropna(subset=["poverty_rate_300"]).index)])))

# ---------------------------------------------------------------- 1. argent contre pauvres
known = africa.dropna(subset=["poor_millions"])
facts["poor_in_ssa_millions"] = known.poor_millions.sum()
facts["share_poor_in_countries_without_kiva"] = known[known.amount == 0].poor_millions.sum() / known.poor_millions.sum()

served = known[known.amount > 0].copy()
served["share_money"] = served.amount / served.amount.sum()
served["share_borrowers"] = served.borrowers / served.borrowers.sum()
served["share_poor"] = served.poor_millions / served.poor_millions.sum()
served["usd_per_poor_person"] = served.amount / (served.poor_millions * 1e6)   # cumul sur 3,5 ans
served["poverty_year"] = year_used.loc[served.index, "poverty_rate_300"]
served.sort_values("share_poor", ascending=False).round(4).to_csv(TABLES / "01_money_vs_poor_by_country.csv")

without = known[known.amount == 0].sort_values("poor_millions", ascending=False)
without[["wb_name", "poverty_rate_300", "poor_millions"]].round(2).to_csv(TABLES / "02_poor_countries_without_kiva.csv")

# ---------------------------------------------------------------- 2. pourquoi : ce qui suit l'argent
rows = []
for column, label in [("partners", "Nombre de partenaires Kiva dans le pays"),
                      ("population", "Population"),
                      ("poor_millions", "Nombre de pauvres (moins de 3,00 $ par jour)"),
                      ("account_ownership", "Part des adultes avec un compte"),
                      ("poverty_rate_300", "Taux de pauvreté")]:
    ok = served[["amount", column]].dropna()
    rho, p = stats.spearmanr(ok.amount, ok[column])
    rows.append({"what": label, "rank_correlation": rho, "p_value": p, "countries": len(ok)})
drivers = pd.DataFrame(rows)
drivers.round(4).to_csv(TABLES / "03_what_follows_the_money.csv", index=False)

without_kenya = served.drop("KEN")
facts["rank_corr_money_poor_without_kenya"] = stats.spearmanr(without_kenya.amount, without_kenya.poor_millions)[0]
# Fragilité : le lien avec le nombre de pauvres tient-il sans la Namibie (8 prêts) ?
no_namibia = served.drop("NAM")
facts["p_value_money_poor_without_namibia"] = stats.spearmanr(no_namibia.amount, no_namibia.poor_millions).pvalue
facts["p_value_money_poor"] = stats.spearmanr(served.amount, served.poor_millions).pvalue


def partial_rank_corr(data, x, y, control):
    """Corrélation de rang entre x et y une fois retiré l'effet de control (sur les rangs)."""
    r = data[[x, y, control]].dropna().rank()
    res = {}
    for col in (x, y):
        slope, intercept = np.polyfit(r[control], r[col], 1)
        res[col] = r[col] - (slope * r[control] + intercept)
    return np.corrcoef(res[x], res[y])[0, 1]


# Le lien avec les partenaires n'est-il qu'un effet de taille du pays ?
facts["partial_corr_money_partners_given_population"] = partial_rank_corr(served, "amount", "partners", "population")
facts["partial_corr_money_poor_given_population"] = partial_rank_corr(served, "amount", "poor_millions", "population")
# Les partenaires présents en 2014 annoncent-ils l'argent de 2016 et 2017 ?
p2014 = ssa[ssa.year == "2014"].groupby("iso3").partner_id.nunique()
m1617 = ssa[ssa.year.isin(["2016", "2017"])].groupby("iso3").loan_amount.sum()
both = pd.concat([p2014, m1617], axis=1, keys=["p", "m"]).fillna(0).loc[served.index]
facts["corr_partners_2014_money_2016_17"] = stats.spearmanr(both.p, both.m)[0]
# Compter en prêts ou en emprunteurs plutôt qu'en dollars change-t-il le tableau ?
served["share_loans"] = served.loans / served.loans.sum()
facts["kenya_share_loans"] = served.loc["KEN", "share_loans"]
facts["nga_cod_share_loans"] = served.loc[["NGA", "COD"], "share_loans"].sum()
facts["nga_cod_share_borrowers"] = served.loc[["NGA", "COD"], "share_borrowers"].sum()

# Les prêteurs financent-ils moins les prêts des pays les plus pauvres ?
ssa["fully_funded"] = ssa.funded_amount >= ssa.loan_amount
lenders = ssa[mature].groupby("iso3").agg(loans=("id", "count"), fully_funded=("fully_funded", "mean"),
                                          mean_loan_usd=("loan_amount", "mean"))
lenders = lenders.join(served[["wb_name", "share_poor", "share_money"]]).sort_values("loans", ascending=False)
lenders.round(3).to_csv(TABLES / "04_lenders_fund_what_is_posted.csv")

# L'écart s'est-il réduit dans le temps ? 2017 s'arrête fin juillet et l'argent a un pic au second semestre :
# on compare donc janvier à juillet de chaque année.
month = ssa.posted_time.str[5:7].astype(int)
by_year = ssa[month <= 7].groupby(["year", "iso3"]).loan_amount.sum().unstack(fill_value=0)
by_year = by_year.div(by_year.sum(axis=1), axis=0)
most_poor = served.sort_values("poor_millions", ascending=False).head(3).index.tolist()
trend = pd.DataFrame({"kenya": by_year["KEN"], "three_countries_with_most_poor": by_year[most_poor].sum(axis=1)})
trend = trend.join(by_year[most_poor])
trend.round(3).to_csv(TABLES / "05_share_by_year.csv")
facts["three_countries_with_most_poor"] = ", ".join(most_poor)
facts["trend_months"] = "janvier à juillet de chaque année"

# ---------------------------------------------------------------- 3. agriculture contre emploi
agri = ssa.groupby("iso3").apply(lambda g: (g.loan_amount * g.agriculture).sum() / g.loan_amount.sum(),
                                 include_groups=False)
served["agri_share_money"] = agri
facts["agri_share_money_all"] = (ssa.loan_amount * ssa.agriculture).sum() / ssa.loan_amount.sum()
ok = served.dropna(subset=["agriculture_employment"])
facts["agri_share_jobs_weighted_by_money"] = np.average(ok.agriculture_employment, weights=ok.amount) / 100
facts["agri_share_jobs_weighted_by_population"] = np.average(ok.agriculture_employment, weights=ok.population) / 100
facts["food_sector_share_money"] = (ssa.loan_amount * ssa.sector.eq("Food")).sum() / ssa.loan_amount.sum()
ok[["wb_name", "amount", "agri_share_money", "agriculture_employment"]].sort_values("amount", ascending=False) \
    .round(3).to_csv(TABLES / "06_agriculture_money_vs_jobs.csv")

repay = pd.crosstab(ssa.agriculture, ssa.repayment_interval, values=ssa.loan_amount, aggfunc="sum",
                    normalize="index")
repay.index = ["Autres secteurs", "Agriculture"]
repay.round(3).to_csv(TABLES / "07_repayment_type_by_sector.csv")

partners = ssa.groupby(["iso3", "partner_id"]).apply(
    lambda g: pd.Series({"amount": g.loan_amount.sum(),
                         "agri_share": (g.loan_amount * g.agriculture).sum() / g.loan_amount.sum()}),
    include_groups=False).sort_values("amount", ascending=False)
partners["share_of_africa_money"] = partners.amount / ssa.loan_amount.sum()
partners.head(15).round(3).to_csv(TABLES / "08_largest_partners.csv")
by_partner = ssa.groupby("partner_id").loan_amount.sum().sort_values(ascending=False)
facts["share_money_top5_partners"] = by_partner.head(5).sum() / ssa.loan_amount.sum()
facts["partners"] = len(by_partner)

# ---------------------------------------------------------------- 4. à l'intérieur des pays (indice faible)
themes = pd.read_csv(RAW / "loan_themes_by_region.csv")
mpi = pd.read_csv(RAW / "kiva_mpi_region_locations.csv").dropna(subset=["MPI"])
themes = themes[themes.ISO.isin(africa.index)]
themes = themes.merge(mpi[["LocationName", "MPI"]].drop_duplicates("LocationName"),
                      left_on="mpi_region", right_on="LocationName", how="left")
facts["regional_rows_matched"] = themes.MPI.notna().mean()
facts["regional_amount_not_kiva_specific"] = themes.loc[themes.forkiva.eq("No"), "amount"].sum() / themes.amount.sum()
themes = themes.dropna(subset=["MPI"])
regional = []
for iso, g in themes.groupby("ISO"):
    regions = mpi[mpi.ISO == iso]
    if len(regions) < 4 or g.amount.sum() == 0:
        continue
    regional.append({"iso3": iso, "regions": len(regions), "mean_regional_mpi": regions.MPI.mean(),
                     "mpi_where_partners_lend": np.average(g.MPI, weights=g.amount), "amount": g.amount.sum()})
regional = pd.DataFrame(regional).sort_values("amount", ascending=False)
regional["less_poor_than_average"] = regional.mpi_where_partners_lend < regional.mean_regional_mpi
regional.round(3).to_csv(TABLES / "09_inside_countries_weak_signal.csv", index=False)
facts["countries_regional_test"] = len(regional)
facts["countries_lending_in_less_poor_regions"] = int(regional.less_poor_than_average.sum())
facts["wilcoxon_p_regional"] = stats.wilcoxon(regional.mpi_where_partners_lend - regional.mean_regional_mpi).pvalue
facts["sign_test_p_regional"] = stats.binomtest(int(regional.less_poor_than_average.sum()), len(regional)).pvalue

pd.Series(facts).to_csv(TABLES / "00_key_facts.csv", header=["value"])

# ---------------------------------------------------------------- graphiques
# 1. Part de l'argent contre part des pauvres, pays qui comptent le plus de pauvres ou d'argent
show = served[(served.share_poor >= 0.02) | (served.share_money >= 0.03)].sort_values("share_poor")
fig, ax = plt.subplots(figsize=(8, 6))
for i, (_, r) in enumerate(show.iterrows()):
    under = r.share_poor - r.share_money >= 0.005
    ax.plot([r.share_poor * 100, r.share_money * 100], [i, i], color=RED if under else GREY, lw=2, zorder=1)
    ax.scatter(r.share_poor * 100, i, color=DARK, s=40, zorder=2)
    ax.scatter(r.share_money * 100, i, color=RED if under else ORANGE, s=40, zorder=2)
ax.set_yticks(range(len(show)))
ax.set_yticklabels(show.wb_name)
ax.set_xlabel(f"% du total des {len(served)} pays africains servis par Kiva (et dont la pauvreté est mesurée)")
ax.scatter([], [], color=DARK, label="Part des pauvres")
ax.scatter([], [], color=RED, label="Part de l'argent Kiva, en dessous d'au moins 0,5 point")
ax.scatter([], [], color=ORANGE, label="Part de l'argent Kiva, au dessus ou proche")
ax.legend(frameon=False, loc="lower right")
ax.set_title("La part de l'argent Kiva ne va pas avec la part des pauvres", loc="left", fontweight="bold")
save(fig, "01_money_vs_poor.png")

# 2. Ce qui suit l'argent
d = drivers.sort_values("rank_correlation")
fig, ax = plt.subplots(figsize=(8, 3.6))
colors = [DARK if p < 0.05 else GREY for p in d.p_value]
ax.barh(d.what, d.rank_correlation, color=colors)
for y, (v, p) in enumerate(zip(d.rank_correlation, d.p_value)):
    ax.text(v + 0.01, y, f"{v:.2f}" + ("" if p < 0.05 else "  (pas significatif)"), va="center")
ax.set_xlim(0, 1)
ax.set_xlabel(f"Corrélation de rang avec l'argent reçu par pays ({len(served)} pays)")
ax.set_title("L'argent va avec le nombre de partenaires, pas avec la pauvreté", loc="left", fontweight="bold")
save(fig, "02_what_follows_the_money.png")

# 3. Agriculture : part de l'argent contre part des emplois
a = ok.sort_values("amount", ascending=False).head(12).sort_values("agriculture_employment")
fig, ax = plt.subplots(figsize=(8, 6.3))
for i, (_, r) in enumerate(a.iterrows()):
    money, jobs = r.agri_share_money * 100, r.agriculture_employment
    ax.plot([jobs, money], [i, i], color=RED if money < jobs - 10 else GREY, lw=2, zorder=1)
    ax.scatter(jobs, i, color=DARK, s=40, zorder=2)
    ax.scatter(money, i, color=RED if money < jobs - 10 else GREEN, s=40, zorder=2)
ax.set_yticks(range(len(a)))
ax.set_yticklabels(a.wb_name)
ax.set_xlabel("% (12 pays qui reçoivent le plus d'argent Kiva)")
ax.scatter([], [], color=DARK, label="Part des emplois dans l'agriculture")
ax.scatter([], [], color=RED, label="Part de l'argent Kiva à l'agriculture, 10 points ou plus en dessous")
ax.scatter([], [], color=GREEN, label="Part de l'argent Kiva à l'agriculture, proche des emplois")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.4, -0.12), fontsize=8)
ax.set_title("L'agriculture fait vivre environ la moitié des travailleurs,\n"
             "elle reçoit un quart de l'argent", loc="left", fontweight="bold")
save(fig, "03_agriculture_money_vs_jobs.png")

print(pd.Series(facts).to_string())
