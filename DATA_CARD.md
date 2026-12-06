# Fiche de données

| Source | Contenu | Volume | Licence |
|---|---|---|---|
| Hub'Eau (hydrométrie) | Débit moyen journalier 2010-2026 ; H et Q à 5 min sur 30 jours | 6148 jours ; 8 590 lignes (collecte du 29/11/2026) | à vérifier |
| HydroSHEDS | Bassin versant (niveau 8) et réseau | 5816 km2, 417 tronçons | à vérifier |
| Open-Meteo (archive) | Pluie, neige, température (réanalyse) | 30 points de grille, 6148 jours | à vérifier |
| Sentinel-1 / 2 (catalogue STAC) | Métadonnées de scènes 2014-2026 | 10104 scènes, 3442 jours | à vérifier |

## Jeu de données final (`data/processed/dataset_jour.csv`)

6139 lignes ; train <= 2020 (4015), validation 2021-2022 (727), test >= 2023 (1397).
Cibles : débit à +1, +2 et +3 jours. Images : âge de la dernière image utilisable
(strictement antérieure) et masque (âge <= 15 jours).

## Biais et limites connus

- Débit moyen journalier : les pics instantanés sont sous-estimés.
- Hauteur H disponible sur 30 jours seulement : non utilisable pour l'entraînement.
- HydroRIVERS donne 88,7 m3/s contre 180,7 mesuré : utilisé uniquement pour la géométrie.
- Météo : réanalyse, pas des pluviomètres ; moyenne simple de 30 points, sans pondération par l'altitude.
- Sentinel-2 : 21,8 % de jours utilisables ; nuages de la scène entière, pas du bassin.
- Sentinel-1 : catalogue seulement, sans filtre d'orbite ni correction du relief.
-  Environ 7 crues majeures (seuil 650 m3/s) ; 5 ont une image radar récente (mai 2015, janvier 2018 et trois épisodes de nov.-déc. 2023) ; 2010 et 2013 n'ont aucune image.
- Absence d'image avant octobre 2014 (S1) et novembre 2016 (S2) : marquée par un masque à 0.

## Prétraitements

Conversion l/s -> m3/s ; alignement journalier ; âge de l'image ; cibles décalées ;
découpage chronologique avec exclusion des cibles qui débordent sur l'ensemble suivant.