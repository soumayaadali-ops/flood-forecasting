| Modèle | Modalités | RMSE moyen (m³/s) | RMSE sur les crues (m³/s) | NSE à +3 j | Paramètres | Temps/époque (s) |
|---|---|---|---|---|---|---|
| Persistance | débit (passé) | 56.01 | 191.00 | 0.394 | 0 | 0.0 |
| GRU débit seul | débit | 51.84 ± 0.33 | 192.76 ± 0.28 | 0.506 ± 0.006 | 5923 | 0.7 |
| GRU météo seule | météo | 45.43 ± 0.40 | 147.20 ± 1.28 | 0.569 ± 0.008 | 5827 | 0.7 |
| Fusion simple (concaténation) | débit + météo | 45.34 ± 0.58 | 161.33 ± 7.14 | 0.595 ± 0.016 | 12739 | 1.6 |
| Fusion retenue (FiLM + porte) | débit + météo | 43.77 ± 0.28 | 152.64 ± 2.51 | 0.614 ± 0.002 | 15049 | 1.6 |

Seuil de crue (95e centile du train) : 353.1 m³/s ; échantillons de test : 1368 ; échantillons de crue par horizon : [51, 51, 51].