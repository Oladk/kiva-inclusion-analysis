# Cas 2 : le risque de concentration se cache dans les pays

Données réelles publiques : prêts Kiva (Kaggle, licence CC0) et liste des pays de la Banque mondiale.

**Question d'un comité des risques :** notre portefeuille de microcrédit en Afrique subsaharienne dépend-il trop de quelques pays ou partenaires ?

**Réponse :**

- Au total, l'argent paraît bien réparti : sur les 12 derniers mois complets (juillet 2016 à juin 2017), il se comporte comme 22,7 partenaires de même taille.
- Deux seuils sont pourtant dépassés : le Kenya reçoit 24,6 % de l'argent (seuil proposé : 20 %) et un seul partenaire, Urwego Opportunity Bank au Rwanda, 12,7 % (seuil proposé : 10 %). Ce partenaire dépasse 10 % de l'argent dans 8 trimestres sur 14, tous depuis 2015, dont les 4 derniers.
- Le risque se cache dans les pays : 45 % de l'argent est dans 6 pays où un seul partenaire porte plus de 60 % de l'argent du pays (Rwanda, RD Congo, Mali, Sénégal, Ghana juste au seuil, Tanzanie). Dans les 4 pays où un tel partenaire a cessé de publier, l'argent du pays a baissé de 30 % à 100 % dans les deux trimestres suivants, contre environ 12 % pour la région. Au Mali, la baisse est de 68 %.

![Dépendance des pays à leur premier partenaire](figures/03_country_dependence.png)

**Recommandation :** adopter des seuils et un tableau de suivi trimestriel ; orienter le nouvel argent hors du Kenya et hors d'Urwego jusqu'à repasser sous les seuils ; dans les 6 pays portés par un seul partenaire, chercher un deuxième partenaire ou fixer un plafond ; demander à Kiva les retards de remboursement par partenaire, absents de ces données.

**Livrables :**

- [note d'une page pour le comité des risques (PDF)](livrables/Note_comite_des_risques_concentration.pdf) ;
- [support de restitution PowerPoint](livrables/Kiva_Afrique_risque_de_concentration.pptx), aussi en [version PDF](livrables/Kiva_Afrique_risque_de_concentration.pdf) ;
- [tableau de suivi Excel](livrables/Tableau_de_suivi_concentration.xlsx) : seuils modifiables, états recalculés par formule, feuille « Données brutes » et feuille « Données nettoyées ».

**In brief (English).** Kiva's Sub-Saharan Africa portfolio (July 2016 to June 2017, 52,512 loans, USD 40.9 million) looks diversified overall: it behaves like 22.7 equal-sized partners. Yet two proposed limits are breached: Kenya takes 24.6% of the money (limit 20%) and one partner, Urwego Opportunity Bank in Rwanda, 12.7% (limit 10%); it has been above 10% in 8 of 14 quarters, all since 2015, including the last four. The real risk sits inside countries: 45% of the money is in six countries where a single partner carries more than 60% of the country's lending. In the four countries where such a partner stopped posting, lending in the country fell 30% to 100% over the next two quarters, against about 12% for the region. The data has no repayment or default figures, so this measures exposure, not expected loss.

---

## 1. Contexte

Kiva publie les prêts de ses partenaires de terrain (institutions de microfinance, coopératives, ONG) et des prêteurs en ligne les financent. Un fonds qui finance ce portefeuille, ou le garantit, prend un risque sur chaque partenaire (s'il cesse de rembourser) et sur chaque pays (crise, monnaie, règles). Le cas 1 a montré que l'argent suit les partenaires plutôt que la pauvreté. Ce cas 2 regarde le même portefeuille avec les yeux d'un responsable des risques.

Le cas 1 donne 26 % de l'argent au Kenya sur toute la période (2014 à juillet 2017) ; ce cas donne 24,6 % sur les 12 derniers mois complets. Les deux chiffres sont justes, sur deux bases différentes.

## 2. Question et décision

- **Question :** le portefeuille dépend-il trop d'un pays, d'un partenaire ou d'une monnaie, et cela s'aggrave-t-il ?
- **Décision éclairée :** quels seuils adopter, où orienter le nouvel argent, quels pays et partenaires surveiller en premier.

## 3. Données

| Source | Contenu | Période |
|---|---|---|
| `kiva_loans.csv` (Kaggle, *Data Science for Good: Kiva Crowdfunding*, CC0) | Un prêt par ligne : montants demandé et financé, secteur, pays, monnaie, partenaire, dates de publication et de versement, durée, rythme de remboursement | Prêts publiés du 1er janvier 2014 au 26 juillet 2017 |
| `loan_themes_by_region.csv` (même jeu) | Nom des partenaires | Partenaires actifs en 2017 |
| API de la Banque mondiale (`scripts/get_world_bank.py`) | Liste des pays et région « Afrique subsaharienne » | Liste actuelle |

Périmètre : 171 399 prêts dans 29 pays, 133,6 millions de dollars demandés, 154 partenaires. Les indicateurs d'alerte portent sur les 12 derniers mois complets : 52 512 prêts, 40,9 millions de dollars, 27 pays, 107 partenaires.

Ce qui manque : les remboursements, les retards et les défauts. On mesure donc où est l'argent (l'exposition), pas ce qu'il risque de perdre.

## 4. Méthode

1. **Mesurer.** Pour chaque pays, partenaire, monnaie et secteur : sa part de l'argent demandé, l'indice de Herfindahl (somme des parts au carré) et le nombre équivalent (1 divisé par cet indice). 22,7 partenaires équivalents veut dire que le portefeuille est aussi concentré que s'il était réparti à parts égales entre 22,7 partenaires.
2. **Comparer à des seuils.** Un pays au plus 20 %, un partenaire au plus 10 %, les 5 premiers partenaires au plus 40 %, une monnaie au plus 25 %, au moins 15 partenaires équivalents. Pour chaque pays de plus de 3 % du portefeuille : son premier partenaire au plus 60 % de l'argent du pays. Vigilance au-delà de 80 % du seuil. Ces seuils sont des propositions de l'analyste, faciles à changer dans le tableau Excel : c'est au comité de les fixer.
3. **Suivre.** Les mêmes indicateurs pour chacun des 14 trimestres complets, du 1er trimestre 2014 au 2e trimestre 2017.
4. **Éprouver.** On ne sait pas si un partenaire s'est « arrêté » : on sait depuis quand il n'a rien publié. Règle retenue : partenaire sans aucun prêt publié depuis au moins 12 mois à la fin des données, qui portait plus de la moitié de l'argent de son pays dans les 4 trimestres avant son dernier prêt. Pour chacun, on compare l'argent du pays dans les 2 trimestres suivants à la moyenne des 4 trimestres d'avant, et on fait le même calcul pour toute la région aux mêmes dates.
5. **Contrôler.** La même lecture en montant financé plutôt que demandé, puis en encours estimé au 30 juin 2017.

## 5. Contrôles et règles qui changent les chiffres

- Comme au cas 1, le code pays de la Namibie (« NA ») est lu comme vide : il est remis.
- Les prêts sans partenaire (prêts directs de Kiva, au Kenya) comptent comme un partenaire à part. Il n'y en a plus après août 2015.
- Le fichier des partenaires code mal le « é » (« RÍ©seau ») : il est corrigé à la lecture.
- Le 3e trimestre 2017 s'arrête au 26 juillet : il est exclu des évolutions par trimestre et de la fenêtre des 12 derniers mois.
- Encours estimé : seulement les prêts versés au plus tard le 30 juin 2017 (376 versés après sont exclus, 381 n'ont pas de date de versement) ; remboursement régulier sur la durée du prêt, ou en une fois à l'échéance pour les prêts « bullet ».
- Le tableau Excel recalcule les parts par formule à partir des données nettoyées ; le script vérifie qu'Excel retrouve les chiffres de l'analyse.

## 6. Résultats

| Résultat | Chiffre | Tableau |
|---|---|---|
| Partenaires équivalents, puis pays équivalents (12 derniers mois) | 22,7 sur 107 ; 8,5 sur 27 | `01_concentration_by_dimension.csv` |
| Part du Kenya ; trimestres où elle dépasse 20 % | 24,6 % ; 12 sur 14 | `02`, `06` |
| Part des 5 premiers pays | 64,1 % | `01` |
| Kenya : partenaires, part du premier partenaire dans le pays | 23 ; 24,1 % | `05_country_dependence_on_one_partner.csv` |
| Part d'Urwego Opportunity Bank (12 mois ; 2016 ; 1er semestre 2017) | 12,7 % ; 9,6 % ; 14,0 % | `00_key_facts.csv` |
| Urwego au 2e trimestre 2014 (son premier trimestre complet), puis au dernier trimestre | 7,1 % puis 14,5 % | `06_quarterly_concentration.csv` |
| Trimestres où Urwego dépasse 10 % | 8 sur 14, tous depuis 2015, dont les 4 derniers | `06` |
| Trimestres où un partenaire, quel qu'il soit, dépasse 10 % | 12 sur 14 | `06` |
| Part du Rwanda au premier et au dernier trimestre ; part d'Urwego dans le Rwanda | 2,4 % puis 16,4 % ; 72,3 % | `00`, `05` |
| Pays de plus de 3 % portés à plus de 60 % par un seul partenaire ; leur part du portefeuille ; sans le Ghana | 6 sur 9 ; 44,6 % ; 40,6 % | `05` |
| Part du portefeuille portée par ces seuls partenaires | 34,9 % | `00` |
| Les 5 premiers partenaires | 36,6 % (vigilance) | `01` |
| Première monnaie (shilling kényan) ; dollar ; francs CFA ; autres monnaies locales | 23,5 % ; 14,8 % ; 16,2 % ; 68,9 % | `04_currency_shares_12m.csv` |
| Partenaires actifs en 2014 sans prêt depuis au moins 12, 18, 24 mois | 40, 33, 28 sur 92 (18,6 %, 17,6 %, 16,6 % de l'argent de 2014) | `07_partners_silent_since.csv` |
| Partenaires encore actifs qui ont déjà fait une pause de plus d'un an | 8 | `00` |
| Pays dont le premier partenaire a cessé de publier : baisse de l'argent du pays sur 2 trimestres ; même calcul pour la région | Mali −68 %, Congo −100 %, Togo −30 %, Soudan du Sud −100 % ; région −11 % à −13 % | `08_countries_after_main_partner_stops.csv` |
| Mali : part du partenaire n° 78 avant son dernier prêt ; baisse comparée aux deux mêmes trimestres un an plus tôt | 88,8 % ; −70,8 % | `08b_mali_by_partner.csv`, `00` |
| Montant financé au lieu de demandé : Kenya, Urwego | 24,3 % ; 12,5 % | `00` |
| Encours estimé au 30 juin 2017 : part du Kenya | 35,0 % | `00` |
| Durée moyenne des prêts (12 mois, pondérée par le montant) ; part remboursée en une fois : Kenya, autres pays | 14,2 et 10,2 mois ; 24 % et 11 % | `00` |

Tous les chiffres sont dans `tables/00_key_facts.csv` ou dans les tableaux cités. Le tableau d'alerte complet est `09_alert_table.csv`.

## 7. Graphiques

![Parts des pays et seuil](figures/01_country_shares.png)

![Part d'Urwego Opportunity Bank par trimestre](figures/02_urwego_by_quarter.png)

![Mali : argent publié par partenaire](figures/04_when_a_partner_stops.png)

## 8. Interprétation

Un indice d'ensemble ne suffit pas. Le portefeuille compte 107 partenaires et vaut 22,7 partenaires équivalents. Cet indice varie d'un trimestre à l'autre (de 16,7 à 27,8), mais il ne dit pas qui le fait bouger. Un partenaire au-dessus de 10 % n'est pas nouveau : c'est le cas dans 12 trimestres sur 14. Ce qui est nouveau, c'est que depuis 2015 c'est presque toujours le même, Urwego, et qu'avec lui le Rwanda est devenu le deuxième pays du portefeuille.

Le Kenya et le Rwanda ne posent pas le même problème. Au Kenya, l'argent est réparti entre 23 partenaires ; on peut penser que l'arrêt de l'un d'eux pèserait moins, mais ces données ne permettent pas de le tester. Le risque du Kenya est surtout celui du pays : son économie, le shilling, ses règles. En encours estimé, il pèse même 35 % : ses prêts sont plus longs (14,2 mois contre 10,2) et plus souvent remboursés en une fois (24 % de l'argent contre 11 %), ils restent donc plus longtemps dans le portefeuille. Au Rwanda, en RD Congo ou au Sénégal, c'est l'inverse : le pays pèse moins, mais il repose sur un seul partenaire.

Ce que l'on observe quand un tel partenaire cesse de publier va dans le même sens. Dans les 4 pays concernés, l'argent du pays baisse nettement dans les deux trimestres suivants (de 30 % à 100 %), bien plus que dans la région (11 % à 13 %). Au Mali, le partenaire n° 78 portait 89 % de l'argent du pays ; il publie son dernier prêt le 5 juin 2015. L'argent publié au Mali baisse ensuite de 68 %, alors qu'un autre partenaire, le RMCR, y prêtait déjà depuis décembre 2014. La baisse tient si l'on compare aux mêmes trimestres un an plus tôt (−71 %). Deux ans plus tard, le RMCR porte à son tour 99,7 % de l'argent du Mali : le pays dépend de nouveau d'un seul partenaire.

Ces cas sont peu nombreux et ce sont des associations : ils ne prouvent pas que l'arrêt du partenaire est la seule cause de la baisse. Ces données ne disent pas non plus pourquoi les partenaires cessent de publier : fermeture, difficultés de remboursement, pause décidée par Kiva ou fin du contrat. C'est la première question à poser à Kiva.

## 9. Limites

- **Exposition, pas perte.** Sans remboursements ni défauts, on ne peut pas dire quel partenaire est risqué, seulement où l'argent est concentré.
- **Argent publié, pas encours.** L'indicateur principal est l'argent demandé sur 12 mois. Le montant financé donne les mêmes conclusions ; l'encours, estimé avec des hypothèses simples, aussi.
- **La fenêtre compte.** La part d'Urwego est de 9,6 % sur l'année 2016 et de 14,0 % sur le 1er semestre 2017 : le choix des 12 derniers mois change le chiffre, pas la tendance.
- **Seuils proposés.** Ils ne viennent pas d'une norme : le comité les fixe selon ses fonds propres et sa politique. Le Ghana est juste au-dessus du seuil de dépendance (60,2 % pour 60 %).
- **Un silence n'est pas un défaut.** Un partenaire peut cesser de publier sans rien devoir aux prêteurs, et 8 partenaires encore actifs ont déjà fait une pause de plus d'un an.
- **Noms manquants.** Le fichier des partenaires ne liste que ceux encore actifs en 2017 : les partenaires silencieux, comme celui du Mali, n'ont qu'un numéro.
- **Les données s'arrêtent en juillet 2017.** Kiva a changé depuis.

## 10. Relecture critique

Avant publication, une relecture indépendante a recalculé les chiffres clés depuis les données brutes : tous justes, et la feuille « Données brutes » de l'Excel est identique au fichier Kiva sur ses 52 512 lignes. Corrections apportées ensuite :
- la hausse d'Urwego se mesure depuis son premier trimestre complet, et la sensibilité à la fenêtre est indiquée ;
- « s'est arrêté » est remplacé par « sans prêt publié depuis au moins 12 mois », avec la sensibilité à 18 et 24 mois ;
- le cas du Mali est présenté comme une association, comparé à la région et aux mêmes trimestres de l'année d'avant, et complété par les 3 autres pays qui suivent la même règle ;
- l'encours exclut les prêts versés après le 30 juin 2017 ;
- le Ghana est signalé comme juste au seuil, avec le chiffre sans lui ;
- les phrases non testées sur le Kenya sont présentées comme des hypothèses ;
- les légendes, les sources et la mise en page du support sont corrigées.

## 11. Relancer

Depuis la racine du dépôt, avec les mêmes données que le cas 1 :

```
pip install -r case_02_portfolio_concentration/requirements.txt
python scripts/get_world_bank.py
kaggle datasets download kiva/data-science-for-good-kiva-crowdfunding -f kiva_loans.csv -p data/raw
kaggle datasets download kiva/data-science-for-good-kiva-crowdfunding -f loan_themes_by_region.csv -p data/raw
python case_02_portfolio_concentration/analysis.py
python case_02_portfolio_concentration/build_deliverables.py
```

Les fichiers Kaggle arrivent zippés : les dézipper dans `data/raw`. Un compte Kaggle et sa clé API sont nécessaires. Les livrables demandent en plus Node.js (`npm install` dans `scripts/support/`), PowerPoint pour la version PDF du support, Microsoft Edge pour la note et Microsoft Excel pour calculer les formules du tableau de suivi.

## 12. Outils

Python (pandas, NumPy, Matplotlib) pour l'analyse : `analysis.py` produit tous les tableaux et graphiques. `build_deliverables.py` construit le support PowerPoint (pptxgenjs), la note PDF et le tableau Excel (openpyxl, puis calcul par Excel), à partir des tableaux, sans chiffre saisi à la main.
