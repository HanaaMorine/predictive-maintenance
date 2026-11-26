# Tableau de bord Power BI — propositions de visuels

## Import
Le fichier n'est pas versionné : le générer avec `python -m src.export_powerbi`
(après `src.preprocessing`, `src.train` et `src.explain`).

`Obtenir les données > Texte/CSV` → `reports/powerbi/powerbi_data.csv`
(UTF-8, séparateur `;`, décimale `,`). Vérifier que `date` est typée *Date* et
`probabilite_panne` *Nombre décimal*.

Une ligne = une machine × un jour du **jeu de test** (235 machines jamais vues à l'entraînement).

| Colonne | Signification |
|---|---|
| `device`, `famille`, `date` | machine, famille (4 premiers caractères), jour |
| `panne_jour` | 1 si la panne a eu lieu ce jour-là |
| `panne_7j_reelle` | 1 si une panne a eu lieu dans les 7 jours (cible réelle) |
| `jours_avant_panne` | nombre de jours avant la prochaine panne (vide si aucune) |
| `probabilite_panne`, `seuil`, `alerte` | sortie du modèle et décision (alerte = proba ≥ seuil) |
| `categorie` | Vrai positif / Faux positif / Faux négatif / Vrai négatif |
| `facteur_principal`, `contribution_facteur_principal` | variable dont la contribution SHAP pousse le plus vers la panne (pertinent surtout pour les lignes en alerte) |
| `metric4`, `metric6`, `metric7_max7`… | 8 variables les plus importantes (SHAP global) |

## Mesures DAX suggérées
```DAX
Nb alertes        = SUM(powerbi_data[alerte])
Pannes            = SUM(powerbi_data[panne_jour])
Vrais positifs    = CALCULATE(COUNTROWS(powerbi_data), powerbi_data[categorie] = "Vrai positif (panne anticipée)")
Faux positifs     = CALCULATE(COUNTROWS(powerbi_data), powerbi_data[categorie] = "Faux positif (fausse alerte)")
Faux négatifs     = CALCULATE(COUNTROWS(powerbi_data), powerbi_data[categorie] = "Faux négatif (panne manquée)")
Rappel            = DIVIDE([Vrais positifs], [Vrais positifs] + [Faux négatifs])
Précision         = DIVIDE([Vrais positifs], [Vrais positifs] + [Faux positifs])
Risque moyen      = AVERAGE(powerbi_data[probabilite_panne])
```

## Page 1 — Vue d'ensemble (direction / maintenance)
1. **Cartes KPI** : nombre de machines, pannes, alertes, rappel, précision.
2. **Courbe** : nombre d'alertes et de pannes par semaine (axe `date`).
3. **Histogramme empilé** par `famille` : alertes vs pannes → familles les plus à risque.
4. **Matrice** (visuel *Matrice*) : `categorie` × `famille` — reproduit la matrice de confusion.

## Page 2 — Machines à surveiller (opérationnel)
1. **Tableau** trié par `probabilite_panne` décroissante, filtré sur la dernière date
   disponible par machine, avec mise en forme conditionnelle (rouge si `alerte = 1`).
2. **Segments** : `famille`, plage de dates, `alerte`.
3. **Graphique en barres** : `facteur_principal` (nombre de lignes en alerte par facteur) →
   quels capteurs déclenchent le plus d'alertes.

## Page 3 — Fiche machine (exploration)
1. **Segment** `device` (sélection unique).
2. **Courbe** : `probabilite_panne` dans le temps + **ligne constante** au niveau du `seuil` ;
   marqueur sur les jours où `panne_jour = 1`.
3. **Courbes** des capteurs clés (`metric4`, `metric7_max7`, `metric2`) pour la même machine.
4. **Carte** : `facteur_principal` du dernier jour.

## Page 4 — Qualité du modèle
1. **Nuage de points / histogramme** de `probabilite_panne` coloré par `panne_7j_reelle`.
2. **Paramètre What-if** « seuil » (0,05 → 0,95) et mesures recalculées
   (`alerte_whatif = IF([probabilite_panne] >= [Seuil Valeur], 1, 0)`) pour montrer
   l'arbitrage rappel / fausses alertes en direct.
