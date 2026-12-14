"""Cas 2 : le portefeuille Kiva en Afrique subsaharienne dépend-il trop de quelques pays ou partenaires ?

Avant de lancer (mêmes données que le cas 1) :
    python scripts/get_world_bank.py        (liste des pays et régions de la Banque mondiale)
    kaggle datasets download kiva/data-science-for-good-kiva-crowdfunding -f kiva_loans.csv
    kaggle datasets download kiva/data-science-for-good-kiva-crowdfunding -f loan_themes_by_region.csv
        (fichiers dézippés dans data/raw)

Lancer depuis la racine du dépôt :
    python case_02_portfolio_concentration/analysis.py

Le script écrit les tableaux dans tables/ et les graphiques dans figures/.
Les seuils d'alerte sont des propositions de l'analyste, à fixer par le comité des risques.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CASE = Path(__file__).resolve().parent
TABLES = CASE / "tables"
FIGURES = CASE / "figures"
TABLES.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

NAVY, LIGHT, RED, GREEN = "#1F4E79", "#A9C1DA", "#C0392B", "#2E7D32"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

# Seuils proposés (part de l'argent publié sur les 12 derniers mois complets).
LIMITS = {
    "country": 0.20,              # un pays
    "partner": 0.10,              # un partenaire
    "top5_partners": 0.40,        # les 5 premiers partenaires
    "currency": 0.25,             # une monnaie
    "equivalent_partners": 15,    # nombre équivalent de partenaires, au moins
    "one_partner_in_country": 0.60,  # part d'un pays portée par son premier partenaire
}
COUNTRY_MIN_WEIGHT = 0.03         # on ne juge la dépendance que pour les pays d'au moins 3 % du portefeuille
WINDOW = ("2016-07-01", "2017-07-01")   # 12 derniers mois complets : juillet 2016 à juin 2017


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=150)
    plt.close(fig)


def hhi(amounts):
    """Indice de Herfindahl : somme des parts au carré (1 = tout sur un seul nom)."""
    w = amounts / amounts.sum()
    return float((w ** 2).sum())


# ---------------------------------------------------------------- données
loans = pd.read_csv(RAW / "kiva_loans.csv",
                    usecols=["id", "loan_amount", "funded_amount", "sector", "country_code", "country", "currency", "partner_id",
                             "posted_time", "disbursed_time", "term_in_months", "repayment_interval"])
# La Namibie (code ISO "NA") a un code pays vide dans le fichier Kiva : on le remet.
loans.loc[loans.country.eq("Namibia"), "country_code"] = "NA"
countries = pd.read_csv(RAW / "wb_countries.csv", keep_default_na=False)
countries["wb_region"] = countries.wb_region.str.strip()
loans = loans.merge(countries[["iso2", "iso3", "wb_region"]], left_on="country_code", right_on="iso2", how="left")
ssa = loans[loans.wb_region == "Sub-Saharan Africa"].copy()

ssa["posted"] = pd.to_datetime(ssa.posted_time.str[:10])
ssa["quarter"] = ssa.posted.dt.to_period("Q").astype(str)
# Prêts sans partenaire : prêts directs de Kiva (Kenya), comptés comme un « partenaire » à part.
ssa["partner"] = ssa.partner_id.fillna(-1).astype(int)

names = (pd.read_csv(RAW / "loan_themes_by_region.csv", usecols=["Partner ID", "Field Partner Name"], encoding="utf-8")
         .drop_duplicates("Partner ID").set_index("Partner ID")["Field Partner Name"])
# Le fichier code mal le « é » (« RÍ©seau ») : on le corrige à la lecture, le fichier brut ne change pas.
names = names.str.replace("Í©", "é", regex=False)


def partner_name(pid):
    if pid == -1:
        return "Prêts directs de Kiva (sans partenaire)"
    name = names.get(pid)
    return name if isinstance(name, str) else f"Partenaire n° {pid} (nom absent du fichier)"


recent = ssa[(ssa.posted >= WINDOW[0]) & (ssa.posted < WINDOW[1])]
total_recent = recent.loan_amount.sum()
facts = {
    "loans": len(ssa),
    "amount_usd": ssa.loan_amount.sum(),
    "first_post": ssa.posted.min().date(),
    "last_post": ssa.posted.max().date(),
    "window": "juillet 2016 à juin 2017",
    "window_loans": len(recent),
    "window_amount_usd": total_recent,
    "countries": ssa.iso3.nunique(),
    "window_countries": recent.iso3.nunique(),
    "partners": ssa.loc[ssa.partner >= 0, "partner"].nunique(),
    "window_partners": recent.loc[recent.partner >= 0, "partner"].nunique(),
}
for key, value in LIMITS.items():
    facts[f"limit_{key}"] = value
facts["country_min_weight"] = COUNTRY_MIN_WEIGHT

# ---------------------------------------------------------------- 1. concentration par dimension
rows = []
for dim, label in [("iso3", "Pays"), ("partner", "Partenaire"), ("currency", "Monnaie"), ("sector", "Secteur")]:
    for period, data in [("2014 à juillet 2017", ssa), ("12 derniers mois", recent)]:
        g = data.groupby(dim).loan_amount.sum().sort_values(ascending=False)
        top = g.index[0]
        rows.append({"dimension": label, "period": period, "names": len(g),
                     "hhi": hhi(g), "equivalent_names": 1 / hhi(g),
                     "largest": partner_name(top) if dim == "partner" else top,
                     "largest_share": g.iloc[0] / g.sum(), "top5_share": g.iloc[:5].sum() / g.sum()})
by_dim = pd.DataFrame(rows)
by_dim.round(4).to_csv(TABLES / "01_concentration_by_dimension.csv", index=False)

# Parts des 12 derniers mois, par pays, partenaire et monnaie (servent au tableau d'alerte).
country_share = recent.groupby("iso3").loan_amount.sum().sort_values(ascending=False) / total_recent
partner_share = recent.groupby("partner").loan_amount.sum().sort_values(ascending=False) / total_recent
currency_share = recent.groupby("currency").loan_amount.sum().sort_values(ascending=False) / total_recent
country_share.rename("share").round(4).to_csv(TABLES / "02_country_shares_12m.csv")
pd.DataFrame({"partner_name": [partner_name(p) for p in partner_share.index],
              "country": recent.groupby("partner").iso3.agg(lambda x: x.mode()[0]).reindex(partner_share.index),
              "share": partner_share.round(4)}).to_csv(TABLES / "03_partner_shares_12m.csv")
currency_share.rename("share").round(4).to_csv(TABLES / "04_currency_shares_12m.csv")

facts["window_hhi_country"] = hhi(country_share)
facts["window_equivalent_countries"] = 1 / hhi(country_share)
facts["window_hhi_partner"] = hhi(partner_share)
facts["window_equivalent_partners"] = 1 / hhi(partner_share)
facts["window_top_country"] = country_share.index[0]
facts["window_top_country_share"] = country_share.iloc[0]
facts["window_top5_countries_share"] = country_share.iloc[:5].sum()
facts["window_top_partner_id"] = int(partner_share.index[0])
facts["window_top_partner"] = partner_name(partner_share.index[0])
facts["window_top_partner_country"] = recent[recent.partner == partner_share.index[0]].iso3.mode()[0]
facts["window_top_partner_share"] = partner_share.iloc[0]
facts["window_top5_partners_share"] = partner_share.iloc[:5].sum()
facts["window_top_currency"] = currency_share.index[0]
facts["window_top_currency_share"] = currency_share.iloc[0]
facts["window_usd_share"] = currency_share.get("USD", 0)
facts["window_cfa_share"] = currency_share.reindex(["XOF", "XAF"]).fillna(0).sum()   # francs CFA, liés à l'euro
facts["window_other_local_share"] = 1 - facts["window_usd_share"] - facts["window_cfa_share"]

# ---------------------------------------------------------------- 2. dépendance d'un pays à un seul partenaire
w = recent.groupby(["iso3", "partner"]).loan_amount.sum()
dep = pd.DataFrame({
    "share_of_portfolio": w.groupby(level=0).sum() / total_recent,
    "partners": w.groupby(level=0).size(),
    "top_partner_id": w.groupby(level=0).idxmax().map(lambda t: t[1]),
    "top_partner_share_in_country": w.groupby(level=0).max() / w.groupby(level=0).sum(),
}).sort_values("share_of_portfolio", ascending=False)
dep["top_partner"] = dep.top_partner_id.map(partner_name)
dep["portfolio_share_on_one_partner"] = dep.share_of_portfolio * dep.top_partner_share_in_country
dep["judged"] = dep.share_of_portfolio >= COUNTRY_MIN_WEIGHT
dep["alert"] = dep.judged & (dep.top_partner_share_in_country > LIMITS["one_partner_in_country"])
dep.round(4).to_csv(TABLES / "05_country_dependence_on_one_partner.csv")
alerted = dep[dep.alert]
facts["countries_judged"] = int(dep.judged.sum())
facts["countries_one_partner_alert"] = int(len(alerted))
facts["countries_one_partner_alert_list"] = ", ".join(alerted.index)
facts["portfolio_share_in_alert_countries"] = alerted.share_of_portfolio.sum()
# Ce qui repose vraiment sur ces partenaires uniques (part du pays multipliée par la part du premier partenaire).
facts["portfolio_share_on_single_partners_in_alert_countries"] = alerted.portfolio_share_on_one_partner.sum()
# Le Ghana est juste au-dessus du seuil : le chiffre sans lui.
borderline = alerted[alerted.top_partner_share_in_country < LIMITS["one_partner_in_country"] + 0.01]
facts["borderline_countries"] = ", ".join(borderline.index)
facts["portfolio_share_in_alert_countries_without_borderline"] = alerted.drop(borderline.index).share_of_portfolio.sum()
facts["uganda_top_partner_share_in_country"] = dep.loc["UGA", "top_partner_share_in_country"]
facts["kenya_partners_12m"] = int(dep.loc["KEN", "partners"])
facts["kenya_top_partner_share_in_country"] = dep.loc["KEN", "top_partner_share_in_country"]

# ---------------------------------------------------------------- 3. évolution par trimestre
full_quarters = ssa[ssa.posted < WINDOW[1]]    # le 3e trimestre 2017 s'arrête au 26 juillet : on l'exclut
rows = []
for q, data in full_quarters.groupby("quarter"):
    c = data.groupby("iso3").loan_amount.sum()
    p = data.groupby("partner").loan_amount.sum()
    rows.append({"quarter": q, "amount_usd": data.loan_amount.sum(),
                 "hhi_country": hhi(c), "equivalent_countries": 1 / hhi(c),
                 "hhi_partner": hhi(p), "equivalent_partners": 1 / hhi(p),
                 "largest_country": c.idxmax(), "largest_country_share": c.max() / c.sum(),
                 "largest_partner": partner_name(p.idxmax()), "largest_partner_share": p.max() / p.sum(),
                 "kenya_share": c.get("KEN", 0) / c.sum(),
                 "top_partner_12m_share": p.get(facts["window_top_partner_id"], 0) / p.sum()})
quarterly = pd.DataFrame(rows)
quarterly.round(4).to_csv(TABLES / "06_quarterly_concentration.csv", index=False)
facts["quarters"] = len(quarterly)
facts["first_quarter"] = quarterly.quarter.iloc[0]
facts["last_quarter"] = quarterly.quarter.iloc[-1]
facts["top_partner_share_first_quarter"] = quarterly.top_partner_12m_share.iloc[0]
facts["top_partner_share_last_quarter"] = quarterly.top_partner_12m_share.iloc[-1]
over = quarterly.top_partner_12m_share > LIMITS["partner"]
facts["quarters_top_partner_over_limit"] = int(over.sum())
facts["quarters_top_partner_over_limit_last_4"] = int(over.iloc[-4:].sum())
facts["quarters_kenya_over_limit"] = int((quarterly.kenya_share > LIMITS["country"]).sum())
facts["equivalent_countries_min"] = quarterly.equivalent_countries.min()
facts["equivalent_countries_max"] = quarterly.equivalent_countries.max()
facts["equivalent_partners_min"] = quarterly.equivalent_partners.min()
facts["equivalent_partners_max"] = quarterly.equivalent_partners.max()
rwa = full_quarters[full_quarters.iso3 == "RWA"].groupby("quarter").loan_amount.sum() / full_quarters.groupby("quarter").loan_amount.sum()
facts["rwanda_share_first_quarter"] = rwa.iloc[0]
facts["rwanda_share_last_quarter"] = rwa.iloc[-1]
# Le partenaire Urwego commence à publier en janvier 2014 : son premier trimestre complet est le 2e de 2014.
facts["top_partner_first_post"] = ssa[ssa.partner == facts["window_top_partner_id"]].posted.min().date()
facts["top_partner_share_2014Q2"] = quarterly.set_index("quarter").top_partner_12m_share["2014Q2"]
facts["top_partner_first_quarter_over_limit"] = quarterly.quarter[over].iloc[0]
# Sensibilité à la fenêtre : la part du partenaire dépend des mois retenus.
for label, (a, b) in {"2016": ("2016-01-01", "2017-01-01"), "2017H1": ("2017-01-01", "2017-07-01")}.items():
    ww = ssa[(ssa.posted >= a) & (ssa.posted < b)]
    facts[f"top_partner_share_{label}"] = ww[ww.partner == facts["window_top_partner_id"]].loan_amount.sum() / ww.loan_amount.sum()
# Un partenaire au-dessus de 10 % n'est pas nouveau : premier partenaire de chaque trimestre.
facts["quarters_any_partner_over_limit"] = int((quarterly.largest_partner_share > LIMITS["partner"]).sum())
# Robustesse : la même lecture avec le montant effectivement financé par les prêteurs.
facts["window_kenya_share_funded"] = recent[recent.iso3 == "KEN"].funded_amount.sum() / recent.funded_amount.sum()
facts["window_top_partner_share_funded"] = recent[recent.partner == facts["window_top_partner_id"]].funded_amount.sum() / recent.funded_amount.sum()
facts["kenya_share_whole_period"] = ssa[ssa.iso3 == "KEN"].loan_amount.sum() / ssa.loan_amount.sum()

# ---------------------------------------------------------------- 4. les partenaires qui cessent de publier
# On ne sait pas si un partenaire s'est « arrêté » : on sait seulement depuis quand il n'a rien publié.
# Fin des données : 26 juillet 2017. Des partenaires encore actifs ont déjà fait des pauses de plus d'un an.
end_of_data = ssa.posted.max()
last_post = ssa.groupby("partner").posted.max()
first_post = ssa.groupby("partner").posted.min()
money_2014 = ssa[(ssa.posted.dt.year == 2014) & (ssa.partner >= 0)].groupby("partner").loan_amount.sum()
silence_months = ((end_of_data - last_post.reindex(money_2014.index)).dt.days / 30.44)
rows = []
for months in (12, 18, 24):
    quiet = money_2014[silence_months >= months]
    rows.append({"silent_for_at_least_months": months, "partners": len(quiet),
                 "share_of_2014_money": quiet.sum() / money_2014.sum()})
pd.DataFrame(rows).round(4).to_csv(TABLES / "07_partners_silent_since.csv", index=False)
silent = money_2014[silence_months >= 12].sort_values(ascending=False)
exits = pd.DataFrame({"partner_name": [partner_name(p) for p in silent.index],
                      "country": ssa.groupby("partner").iso3.agg(lambda x: x.mode()[0]).reindex(silent.index),
                      "money_2014_usd": silent, "share_of_2014_money": silent / money_2014.sum(),
                      "last_post": last_post.reindex(silent.index).dt.date,
                      "months_without_post": silence_months.reindex(silent.index).round(1)})
exits.round(4).to_csv(TABLES / "07b_partners_silent_12_months.csv")
facts["partners_active_2014"] = len(money_2014)
facts["partners_silent_12m"] = len(silent)
facts["share_2014_money_with_silent_partners"] = silent.sum() / money_2014.sum()
facts["partners_silent_24m"] = int((silence_months >= 24).sum())
still = money_2014.index[silence_months < 12]
gaps = ssa[ssa.partner.isin(still)].sort_values("posted").groupby("partner").posted.apply(lambda x: x.diff().dt.days.max())
facts["active_partners_with_pause_over_1_year"] = int((gaps > 365).sum())
new = first_post[(first_post >= "2015-01-01") & (first_post.index >= 0)].index
facts["partners_new_since_2015"] = len(new)
facts["window_share_partners_new_since_2015"] = recent[recent.partner.isin(new)].loan_amount.sum() / total_recent

# Ce qui se passe dans un pays quand son premier partenaire cesse de publier.
# Règle : partenaire silencieux depuis au moins 12 mois, qui portait plus de la moitié de l'argent du pays
# dans les 4 trimestres avant son dernier prêt (ces 4 trimestres doivent être dans les données).
# On compare l'argent du pays dans les 2 trimestres suivants à la moyenne des 4 trimestres d'avant,
# et on fait le même calcul pour toute l'Afrique subsaharienne (la région) aux mêmes dates.
quarters = pd.period_range("2014Q1", "2017Q2", freq="Q")
by_country_q = full_quarters.groupby(["iso3", full_quarters.posted.dt.to_period("Q")]).loan_amount.sum()
region_q = full_quarters.groupby(full_quarters.posted.dt.to_period("Q")).loan_amount.sum().reindex(quarters, fill_value=0)
rows = []
for pid in silent.index:
    iso = exits.loc[pid, "country"]
    q_last = pd.Period(pd.Timestamp(exits.loc[pid, "last_post"]), freq="Q")
    before = [q_last - k for k in range(4, 0, -1)]
    after = [q_last + 1, q_last + 2]
    if before[0] < quarters[0] or after[-1] > quarters[-1]:
        continue
    country = by_country_q[iso].reindex(quarters, fill_value=0)
    own = full_quarters[full_quarters.partner == pid].groupby(full_quarters.posted.dt.to_period("Q")).loan_amount.sum().reindex(quarters, fill_value=0)
    share = own[before].sum() / country[before].sum()
    if share <= 0.5:
        continue
    rows.append({"partner": pid, "partner_name": partner_name(pid), "country": iso, "last_post": exits.loc[pid, "last_post"],
                 "share_of_country_before": share,
                 "country_money_4q_before": country[before].mean(), "country_money_2q_after": country[after].mean(),
                 "country_change": country[after].mean() / country[before].mean() - 1,
                 "region_change": region_q[after].mean() / region_q[before].mean() - 1})
events = pd.DataFrame(rows).sort_values("country_money_4q_before", ascending=False)
events.round(4).to_csv(TABLES / "08_countries_after_main_partner_stops.csv", index=False)
facts["stop_events"] = len(events)
facts["stop_events_countries"] = ", ".join(events.country)
facts["stop_events_change_min"] = events.country_change.max()     # la plus petite baisse
facts["stop_events_change_max"] = events.country_change.min()     # la plus forte baisse
facts["stop_events_region_change_min"] = events.region_change.max()
facts["stop_events_region_change_max"] = events.region_change.min()

# Le plus gros de ces cas, en détail : le Mali (2015).
main = events.iloc[0]
pid, iso = int(main.partner), main.country
facts["largest_stopped_partner_id"] = pid
facts["largest_stopped_partner_country"] = iso
facts["largest_stopped_partner_last_post"] = main.last_post
facts["exit_partner_share_of_country_before"] = main.share_of_country_before
facts["country_money_4q_before"] = main.country_money_4q_before
facts["country_money_2q_after"] = main.country_money_2q_after
facts["country_money_change_after_exit"] = main.country_change
facts["region_change_after_exit"] = main.region_change
country_q = full_quarters[full_quarters.iso3 == iso].groupby(["quarter", "partner"]).loan_amount.sum().unstack(fill_value=0)
country_q = country_q.reindex(quarterly.quarter, fill_value=0)
relay = int(dep.loc[iso, "top_partner_id"])                 # le partenaire qui porte le pays aujourd'hui
switch = pd.DataFrame({"stopped_partner": country_q.get(pid, 0), "relay_partner": country_q.get(relay, 0)})
switch["other_partners"] = country_q.drop(columns=[pid, relay]).sum(axis=1)
switch["total"] = switch.sum(axis=1)
switch.to_csv(TABLES / "08b_mali_by_partner.csv")
q_last = pd.Period(pd.Timestamp(main.last_post), freq="Q")
facts["exit_quarter"] = str(q_last)
facts["relay_partner"] = partner_name(relay)
facts["relay_partner_first_post"] = ssa[ssa.partner == relay].posted.min().date()
facts["relay_partner_share_of_country_12m"] = dep.loc[iso, "top_partner_share_in_country"]
# Contrôle de saison : les deux mêmes trimestres un an plus tôt.
same_last_year = switch.loc[[str(q_last - 3), str(q_last - 2)], "total"].mean()
facts["country_change_vs_same_quarters_year_before"] = main.country_money_2q_after / same_last_year - 1

# ---------------------------------------------------------------- 5. contrôle : encours estimé au 30 juin 2017
# Le fichier ne donne ni les remboursements ni les défauts. On estime ce qui reste dû au 30 juin 2017 :
# remboursement linéaire sur la durée (mensuel, irrégulier, hebdomadaire), en une fois à l'échéance (« bullet »).
at = pd.Timestamp("2017-06-30")
s = ssa.dropna(subset=["disbursed_time"]).copy()
s["disbursed"] = pd.to_datetime(s.disbursed_time.str[:10])
s = s[(s.disbursed <= at) & (s.posted <= at)]          # seulement les prêts déjà versés au 30 juin 2017
elapsed = (at - s.disbursed).dt.days / 30.44
linear = np.clip(1 - elapsed / s.term_in_months, 0, 1)
bullet = (elapsed < s.term_in_months).astype(float)
s["outstanding"] = s.loan_amount * np.where(s.repayment_interval.eq("bullet"), bullet, linear)
out_country = s.groupby("iso3").outstanding.sum().sort_values(ascending=False)
out_partner = s.groupby("partner").outstanding.sum().sort_values(ascending=False)
facts["outstanding_estimate_usd"] = s.outstanding.sum()
facts["loans_without_disbursement_date"] = int(ssa.disbursed_time.isna().sum())
facts["loans_disbursed_after_30_june_excluded"] = int((pd.to_datetime(ssa.disbursed_time.str[:10]) > at).sum())
facts["outstanding_kenya_share"] = out_country.get("KEN", 0) / out_country.sum()
facts["outstanding_equivalent_countries"] = 1 / hhi(out_country)
facts["outstanding_top_partner"] = partner_name(out_partner.index[0])
facts["outstanding_top_partner_share"] = out_partner.iloc[0] / out_partner.sum()
facts["outstanding_equivalent_partners"] = 1 / hhi(out_partner)
# Pourquoi le Kenya pèse plus en encours : durée moyenne des prêts (pondérée par le montant).
term = recent.assign(w=recent.loan_amount * recent.term_in_months)
facts["avg_term_months_kenya_12m"] = term[term.iso3 == "KEN"].w.sum() / term[term.iso3 == "KEN"].loan_amount.sum()
facts["avg_term_months_others_12m"] = term[term.iso3 != "KEN"].w.sum() / term[term.iso3 != "KEN"].loan_amount.sum()
facts["kenya_bullet_share_12m"] = recent[(recent.iso3 == "KEN") & recent.repayment_interval.eq("bullet")].loan_amount.sum() / recent[recent.iso3 == "KEN"].loan_amount.sum()
facts["others_bullet_share_12m"] = recent[(recent.iso3 != "KEN") & recent.repayment_interval.eq("bullet")].loan_amount.sum() / recent[recent.iso3 != "KEN"].loan_amount.sum()

# ---------------------------------------------------------------- 6. tableau d'alerte
def status(value, limit, higher_is_bad=True):
    ratio = value / limit if higher_is_bad else limit / value
    return "Dépassement" if ratio > 1 else ("Vigilance" if ratio > 0.8 else "Conforme")


alert_rows = [
    ("Premier pays", f"{facts['window_top_country']}", facts["window_top_country_share"], LIMITS["country"], True),
    ("Premier partenaire", facts["window_top_partner"], facts["window_top_partner_share"], LIMITS["partner"], True),
    ("Les 5 premiers partenaires", "", facts["window_top5_partners_share"], LIMITS["top5_partners"], True),
    ("Première monnaie", facts["window_top_currency"], facts["window_top_currency_share"], LIMITS["currency"], True),
    ("Nombre équivalent de partenaires", "", facts["window_equivalent_partners"], LIMITS["equivalent_partners"], False),
]
for code, r in dep[dep.judged].iterrows():
    alert_rows.append(("Pays porté par un seul partenaire", f"{code} : {r.top_partner}",
                       r.top_partner_share_in_country, LIMITS["one_partner_in_country"], True))
alerts = pd.DataFrame(alert_rows, columns=["indicator", "who", "value", "limit", "higher_is_bad"])
alerts["status"] = [status(v, l, h) for v, l, h in zip(alerts.value, alerts.limit, alerts.higher_is_bad)]
alerts.round(4).to_csv(TABLES / "09_alert_table.csv", index=False)
facts["alerts_over"] = int((alerts.status == "Dépassement").sum())
facts["alerts_watch"] = int((alerts.status == "Vigilance").sum())

pd.Series(facts, name="value").to_csv(TABLES / "00_key_facts.csv")

# ---------------------------------------------------------------- graphiques
NOMS = {"KEN": "Kenya", "RWA": "Rwanda", "COD": "RD Congo", "UGA": "Ouganda", "MLI": "Mali", "SEN": "Sénégal",
        "TZA": "Tanzanie", "GHA": "Ghana", "SLE": "Sierra Leone", "NGA": "Nigeria", "BDI": "Burundi",
        "ZWE": "Zimbabwe", "MDG": "Madagascar", "MOZ": "Mozambique", "BFA": "Burkina Faso", "MWI": "Malawi",
        "TGO": "Togo", "LBR": "Liberia", "ZMB": "Zambie", "CMR": "Cameroun", "ZAF": "Afrique du Sud"}
fr = lambda x, d=0: f"{x * 100:.{d}f}".replace(".", ",") + " %"

# 1. Parts des pays sur 12 mois, contre le seuil.
top = country_share.head(10)[::-1]
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.barh([NOMS.get(i, i) for i in top.index], top.values * 100,
        color=[RED if v > LIMITS["country"] else NAVY for v in top.values], height=0.6)
ax.axvline(LIMITS["country"] * 100, color=NAVY, ls="--", lw=1)
ax.text(LIMITS["country"] * 100 + 0.3, 0.2, f"seuil proposé : {fr(LIMITS['country'])}", color=NAVY, fontsize=8.5)
for i, v in enumerate(top.values):
    ax.text(v * 100 + 0.3, i, fr(v, 1), va="center", fontsize=8.5)
ax.set_xlabel("Part de l'argent publié, juillet 2016 à juin 2017")
ax.set_title(f"Le Kenya pèse {fr(country_share.iloc[0])} du portefeuille, au-dessus du seuil de {fr(LIMITS['country'])}",
             loc="left", fontsize=11)
ax.tick_params(length=0)
save(fig, "01_country_shares.png")

# 2. Part du premier partenaire, par trimestre.
fig, ax = plt.subplots(figsize=(7, 3.8))
x = np.arange(len(quarterly))
y = quarterly.top_partner_12m_share.values * 100
ax.plot(x, y, color=NAVY, lw=2)
ax.scatter(x, y, color=[RED if v > LIMITS["partner"] * 100 else NAVY for v in y], zorder=3, s=28)
ax.axhline(LIMITS["partner"] * 100, color=NAVY, ls="--", lw=1)
ax.text(0, LIMITS["partner"] * 100 + 0.4, f"seuil proposé : {fr(LIMITS['partner'])}", color=NAVY, fontsize=8.5)
ax.set_xticks(x, [q.replace("Q", " T") for q in quarterly.quarter], rotation=45, fontsize=8)
ax.set_ylabel("Part de l'argent du trimestre (%)")
ax.set_ylim(0, max(y) * 1.2)
ax.set_title(f"{facts['window_top_partner']} (Rwanda) dépasse {fr(LIMITS['partner'])} de l'argent\n"
             f"dans {int(over.sum())} trimestres sur {len(quarterly)}, dont les {int(over.iloc[-4:].sum())} derniers", loc="left", fontsize=11)
ax.tick_params(length=0)
save(fig, "02_urwego_by_quarter.png")

# 3. Dépendance des pays à leur premier partenaire.
d = dep[dep.judged].sort_values("top_partner_share_in_country")
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.barh([NOMS.get(i, i) for i in d.index], d.top_partner_share_in_country * 100,
        color=[RED if a else NAVY for a in d.alert], height=0.6)
ax.axvline(LIMITS["one_partner_in_country"] * 100, color=NAVY, ls="--", lw=1)
for i, (v, n) in enumerate(zip(d.top_partner_share_in_country, d.partners)):
    near = " : juste au seuil" if LIMITS["one_partner_in_country"] < v < LIMITS["one_partner_in_country"] + 0.01 else ""
    ax.text(v * 100 + 1, i, f"{fr(v, 1)} ({n} partenaires){near}", va="center", fontsize=8.5)
ax.set_xlim(0, 125)
ax.set_xlabel("Part de l'argent du pays portée par son premier partenaire (12 derniers mois)")
ax.set_title(f"Dans {len(alerted)} pays, un seul partenaire porte plus de {fr(LIMITS['one_partner_in_country'])} de l'argent",
             loc="left", fontsize=11)
ax.tick_params(length=0)
save(fig, "03_country_dependence.png")

# 4. Ce qui arrive quand le premier partenaire d'un pays s'arrête.
fig, ax = plt.subplots(figsize=(7, 3.8))
k = switch.loc["2014Q1":"2017Q2"]
x = np.arange(len(k))
ax.bar(x, k.stopped_partner / 1e3, color=RED, width=0.65, label="Premier partenaire jusqu'en 2015 (n° 78)")
ax.bar(x, k.relay_partner / 1e3, bottom=k.stopped_partner / 1e3, color=NAVY, width=0.65, label=facts["relay_partner"][:40] + "…")
ax.bar(x, k.other_partners / 1e3, bottom=(k.stopped_partner + k.relay_partner) / 1e3, color=LIGHT, width=0.65, label="Autres partenaires")
ax.set_xticks(x, [q.replace("Q", " T") for q in k.index], rotation=45, fontsize=8)
ax.set_ylabel("Argent publié (milliers de $)")
ax.legend(frameon=False, fontsize=8.5)
ax.set_title(f"{NOMS.get(iso, iso)} : dans les deux trimestres qui suivent le dernier prêt de son premier\n"
             f"partenaire, l'argent publié baisse de {fr(-facts['country_money_change_after_exit'])} (région : {fr(-facts['region_change_after_exit'])})",
             loc="left", fontsize=11)
ax.tick_params(length=0)
save(fig, "04_when_a_partner_stops.png")

print(pd.Series(facts).to_string())
