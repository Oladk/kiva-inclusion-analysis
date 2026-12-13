# Cas 1 : l'argent Kiva va avec les partenaires, pas avec la pauvreté

Données réelles publiques : prêts Kiva (Kaggle, licence CC0) et indicateurs de la Banque mondiale.

**Question d'un bailleur :** nos fonds de microcrédit vont-ils là où sont les besoins ?

**Réponse :**

- Au niveau des pays, non. Le Kenya reçoit 26 % de l'argent Kiva en Afrique subsaharienne et compte 5 % des pauvres des 28 pays servis. Le Nigeria et la RD Congo comptent 35 % des pauvres et reçoivent 10 % de l'argent.
- L'argent reçu par pays va avec le nombre de partenaires de terrain (corrélation de rang 0,78, encore 0,70 à population égale), pas avec le taux de pauvreté (0,14). Les prêteurs financent 94 % des prêts publiés, au Nigeria comme au Kenya.
- L'agriculture fait vivre environ la moitié des travailleurs de ces pays et reçoit 27 % de l'argent.

![Part de l'argent contre part des pauvres](figures/01_money_vs_poor.png)

**Recommandation :** avant de financer, demander à Kiva pourquoi le Nigeria et la RD Congo n'ont que 3 partenaires chacun ; étendre le réseau là où le frein est l'absence de partenaires ; suivre chaque trimestre la part de l'argent divisée par la part des pauvres.

**Livrables :**

- [note d'une page pour le bailleur (PDF)](livrables/Note_bailleur_Kiva_Afrique.pdf) ;
- [support de restitution PowerPoint](livrables/Kiva_Afrique_ou_va_le_microcredit.pptx), aussi en [version PDF](livrables/Kiva_Afrique_ou_va_le_microcredit.pdf).

**In brief (English).** Kiva loans in Sub-Saharan Africa (171,399 loans, January 2014 to July 2017) do not follow poverty. Kenya receives 26% of the money and holds 5% of the poor in the 28 countries served, while Nigeria and DR Congo hold 35% of the poor and receive 10%. Money per country goes with the number of field partners (rank correlation 0.78, 0.70 controlling for population), not with the poverty rate (0.14). Lenders fund 94% of posted loans everywhere, so volume is set upstream: by where Kiva has partners and how much each may post. Agriculture employs about half of workers but receives 27% of the money.

---

## 1. Contexte

Kiva met en relation des prêteurs en ligne avec des emprunteurs, par l'intermédiaire de partenaires de terrain (institutions de microfinance, coopératives, ONG). Kiva choisit ces partenaires et fixe pour chacun un plafond de prêts publiés. Un bailleur qui finance Kiva ou ses partenaires veut savoir si l'argent atteint les personnes qui en ont le plus besoin.

## 2. Question et décision

- **Question :** l'argent Kiva se répartit-il entre pays et entre secteurs comme se répartissent les pauvres et les emplois ?
- **Décision éclairée :** où mettre le prochain financement (pays, partenaires, secteurs) et quel chiffre suivre.

## 3. Données

| Source | Contenu | Période |
|---|---|---|
| `kiva_loans.csv` (Kaggle, *Data Science for Good: Kiva Crowdfunding*, CC0) | Un prêt par ligne : montant demandé, montant financé, secteur, pays, partenaire, genre des emprunteurs, dates | Prêts publiés du 1er janvier 2014 au 26 juillet 2017 |
| `loan_themes_by_region.csv` et `kiva_mpi_region_locations.csv` (même jeu) | Volumes des partenaires par région, indice de pauvreté multidimensionnelle (MPI) des régions | Variable |
| API de la Banque mondiale (`scripts/get_world_bank.py`) | Taux de pauvreté à 3,00 $ par jour (PPA 2021, indicateur SI.POV.DDAY), population, part des adultes avec un compte, part des emplois dans l'agriculture | Valeur la plus proche de 2015, entre 2011 et 2018 |

Périmètre : les 48 pays de la région « Afrique subsaharienne » de la Banque mondiale. Kiva y a 171 399 prêts dans 29 pays, pour 133,6 millions de dollars demandés, et 508 690 emprunteurs, dont 73 % de femmes. La Somalie n'a pas de taux de pauvreté : les comparaisons avec la pauvreté portent sur 28 pays. La Centrafrique, l'Érythrée et la Guinée équatoriale n'en ont pas non plus ; elles manquent donc au total des pauvres de la région.

## 4. Méthode

1. **Besoin :** nombre de pauvres = taux de pauvreté à 3,00 $ par jour multiplié par la population. On compare la part de chaque pays dans l'argent Kiva à sa part dans les pauvres des pays servis.
2. **Pourquoi :** corrélations de rang de Spearman, pays par pays, entre l'argent reçu et cinq candidats (partenaires, population, nombre de pauvres, taux de pauvreté, accès à un compte). On choisit le rang parce qu'un seul pays, le Kenya, pèse un quart de l'argent. Trois contrôles : la même corrélation à population égale (corrélation partielle), les partenaires présents en 2014 contre l'argent de 2016 et 2017, et le calcul en prêts ou en emprunteurs plutôt qu'en dollars.
3. **Côté prêteurs :** part des prêts entièrement financés par pays, hors prêts publiés dans les 30 derniers jours (encore en collecte à la date de l'extraction).
4. **Évolution :** part de l'argent des 3 pays aux plus de pauvres, de janvier à juillet de chaque année, parce que 2017 s'arrête en juillet et que l'argent publié est plus élevé au second semestre.
5. **Agriculture :** part de l'argent au secteur « Agriculture » contre part des emplois dans l'agriculture, puis type de remboursement selon le secteur.
6. **Dans les pays (indice faible) :** pour 24 pays avec au moins 4 régions mesurées, on compare le MPI moyen des régions où les partenaires prêtent (pondéré par leurs montants) au MPI moyen de toutes les régions du pays.

## 5. Contrôles et règles qui changent les chiffres

- Dans le fichier Kiva, le code pays de la Namibie (« NA ») est vide. Il est remis à la main : sans cela, 8 prêts disparaissent, et ces 8 prêts suffisent à rendre significatif le lien entre argent et nombre de pauvres (p = 0,03 avec, 0,08 sans).
- Les noms de région de la Banque mondiale contiennent des espaces en fin de mot ; ils sont retirés.
- Montant = montant demandé (`loan_amount`), pas le montant versé.
- Un emprunteur = un genre dans `borrower_genders` (un prêt de groupe compte plusieurs emprunteurs).
- 8 372 prêts kényans (1,6 million de dollars) n'ont pas de partenaire : ce sont les prêts directs de Kiva. Ils restent dans les totaux.

## 6. Résultats

| Résultat | Chiffre | Tableau |
|---|---|---|
| Part de l'argent au Kenya, contre sa part des pauvres | 25,9 % contre 4,7 % | `01_money_vs_poor_by_country.csv` |
| Nigeria et RD Congo : part des pauvres, part de l'argent | 35,3 % contre 10,1 % | `01` |
| Même comparaison en nombre de prêts, puis d'emprunteurs | 7,7 % et 11,1 % des prêts et des emprunteurs | `00_key_facts.csv` |
| Argent par personne pauvre, cumul de 2014 à juillet 2017 : Kenya, Nigeria | 1,95 $ et 0,03 $ | `01` |
| Pauvres d'Afrique subsaharienne dans un pays sans prêt Kiva | 16 % (Éthiopie 34 M, Niger 12 M, Angola 11 M) | `02_poor_countries_without_kiva.csv` |
| Corrélation de rang de l'argent avec : partenaires, population, nombre de pauvres, taux de pauvreté, accès à un compte | 0,78 ; 0,49 ; 0,41 ; 0,14 (ns) ; 0,09 (ns) | `03_what_follows_the_money.csv` |
| À population égale : partenaires, nombre de pauvres | 0,70 ; -0,08 | `00` |
| Partenaires présents en 2014 contre argent de 2016 et 2017 | 0,78 | `00` |
| Prêts entièrement financés (hors 30 derniers jours) : tous, Nigeria, Kenya | 94 %, 91 %, 94 % | `04_lenders_fund_what_is_posted.csv` |
| Part de l'argent des 3 pays aux plus de pauvres, janvier à juillet de 2014 à 2017 | 17,9 % ; 13,1 % ; 12,5 % ; 13,0 % | `05_share_by_year.csv` |
| Agriculture : part de l'argent, part des emplois (pondérée par la population, puis par l'argent) | 26,8 % contre 50,2 % et 56,7 % | `06_agriculture_money_vs_jobs.csv` |
| Argent agricole remboursé en une fois, contre autres secteurs | 46 % contre 3 % | `07_repayment_type_by_sector.csv` |
| Part de l'argent des 5 premiers partenaires (sur 154) | 33 % | `08_largest_partners.csv` |
| Pays où les partenaires prêtent dans des régions moins pauvres que la moyenne | 17 sur 24, indice faible (Wilcoxon p = 0,015 ; test du signe p = 0,064) | `09_inside_countries_weak_signal.csv` |

Tous les chiffres sont dans `tables/00_key_facts.csv` ou dans les tableaux cités.

## 7. Graphiques

![Ce qui va avec l'argent](figures/02_what_follows_the_money.png)

![Agriculture : argent contre emplois](figures/03_agriculture_money_vs_jobs.png)

## 8. Interprétation

Les prêteurs ne font pas le tri entre les pays : ils financent presque tout ce qui est publié. Le volume se décide donc en amont : là où Kiva a retenu des partenaires, et selon ce que chacun est autorisé à publier. Le lien avec les partenaires n'est pas un simple effet de taille : il tient à population égale (0,70), alors que le lien avec le nombre de pauvres disparaît (-0,08). Il n'est pas non plus un simple effet de volume : les partenaires présents en 2014 annoncent l'argent de 2016 et 2017 (0,78).

Ces données ne disent pas pourquoi le Nigeria et la RD Congo n'ont que 3 partenaires. Ce peut être un manque de candidats solides, ou la politique de Kiva (sélection, plafonds, risque pays et de change). C'est la première question à poser avant de financer de nouveaux partenaires.

Le même mécanisme se voit dans l'agriculture : là où un grand partenaire a un produit agricole (Kenya, Mali, Nigeria), l'agriculture reçoit au moins sa part ; ailleurs, très peu.

## 9. Limites

- **Pauvreté n'est pas besoin de crédit.** Les plus pauvres ne veulent pas tous s'endetter, et le crédit n'est pas toujours la bonne réponse. Au Kenya, l'accès élevé aux comptes (M-Pesa) montre aussi que le besoin ne se résume pas à la pauvreté.
- **Kiva n'est qu'une partie du microcrédit.** D'autres financeurs peuvent combler les écarts vus ici.
- **Association, pas cause.** 28 pays, un instantané. Les partenaires vont avec l'argent, mais l'argent peut aussi attirer des partenaires.
- **Années de pauvreté différentes** selon les pays (de 2011 à 2018, la plus proche de 2015).
- **Secteurs approchés.** Le secteur « Alimentation » (28 % de l'argent) contient du commerce de céréales et de produits agricoles : la comparaison avec l'emploi agricole est approchée.
- **L'indice régional est faible** : les montants par région sont ceux de tout le portefeuille des partenaires (90 % ne sont pas propres à Kiva), les régions ne sont pas pondérées par leur population, 77 % des lignes seulement trouvent un MPI, et l'appariement par lieu le plus proche fait des erreurs visibles (une commune de la province de Maputo rattachée à Maputo Ville). Cinq grands pays vont en sens inverse (Kenya, RD Congo, Mali, Sénégal, Nigeria). C'est une question à poser aux partenaires, pas un résultat.
- **Les données s'arrêtent en juillet 2017.** Kiva a changé depuis.
- **Écarts avec le premier rapport du dépôt** (`reports/findings_report.md`) : ce cas repart des données brutes et ne retrouve pas plusieurs chiffres de ce rapport (volume de 69,7 millions de dollars, 96,4 % de prêts financés, corrélation pauvreté et financement de -0,11). Le premier rapport utilisait d'autres filtres ; il sera revu. Les chiffres de ce cas sont ceux à citer.

## 10. Relecture critique

Avant publication, une relecture indépendante a recalculé les chiffres clés depuis les données brutes et contesté le raisonnement. Aucune erreur de calcul. Corrections apportées : intitulé du seuil de pauvreté (3,00 $ en PPA 2021, et non 2,15 $), formulation non causale, taux de financement hors prêts encore en collecte, évolution comparée sur les mêmes mois, emploi agricole pondéré par la population, nombre réel de partenaires (154), test du signe ajouté pour l'indice régional.

## 11. Relancer

Depuis la racine du dépôt :

```
pip install -r case_01_where_the_money_goes/requirements.txt
python scripts/get_world_bank.py
kaggle datasets download kiva/data-science-for-good-kiva-crowdfunding -f kiva_loans.csv -p data/raw
kaggle datasets download kiva/data-science-for-good-kiva-crowdfunding -f kiva_mpi_region_locations.csv -p data/raw
kaggle datasets download kiva/data-science-for-good-kiva-crowdfunding -f loan_themes_by_region.csv -p data/raw
python case_01_where_the_money_goes/analysis.py
python case_01_where_the_money_goes/build_deliverables.py
```

Les fichiers Kaggle arrivent zippés : les dézipper dans `data/raw`. Un compte Kaggle et sa clé API sont nécessaires. Les livrables demandent en plus Node.js (`npm install` dans `scripts/support/`), PowerPoint pour la version PDF du support, et Microsoft Edge pour la note.

## 12. Outils

Python (pandas, SciPy, Matplotlib) pour l'analyse : `analysis.py` produit tous les tableaux et graphiques. `build_deliverables.py` construit le support PowerPoint (pptxgenjs) et la note PDF à partir des tableaux, sans chiffre saisi à la main.
