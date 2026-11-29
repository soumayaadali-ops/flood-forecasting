import glob

import numpy as np
import pandas as pd

jours = pd.read_csv("data/metadata/catalogue_sentinel_jours.csv", parse_dates=["jour"])
q = pd.read_csv(sorted(glob.glob("data/raw/hubeau/*QmnJ*.csv"))[-1])
q["date"] = pd.to_datetime(q["date_obs_elab"])
q = (q.set_index("date")["resultat_obs_elab"] / 1000).sort_index()

# 1) Pourquoi des jours sont perdus
print("=== Perte de jours ===")
for c in ["S2", "S1"]:
    g = jours[jours.capteur == c]
    print(c, "| jours :", len(g),
          "| couverture >= 0.8 :", int((g.couverture_bassin >= 0.8).sum()),
          "| utilisables :", int(g.utilisable.sum()))

# 2) Âge τ de la dernière image utilisable (strictement avant le jour)
print("\n=== Age tau (jours depuis la dernière image utilisable) ===")
ref = pd.date_range("2016-11-01", "2026-10-31")
for c in ["S2", "S1"]:
    u = np.sort(jours[(jours.capteur == c) & jours.utilisable]["jour"].values)
    idx = np.searchsorted(u, ref.values, side="left") - 1
    ok = idx >= 0
    tau = (ref[ok] - pd.to_datetime(u[idx[ok]])).days
    print(c, "| tau<=3 j : %.0f%%" % (100 * (tau <= 3).mean()),
          "| tau<=7 j : %.0f%%" % (100 * (tau <= 7).mean()),
          "| tau<=15 j : %.0f%%" % (100 * (tau <= 15).mean()),
          "| médiane :", float(np.median(tau)), "| p90 :", float(np.percentile(tau, 90)))

# 3) Images disponibles 3 jours avant chaque pic de crue
print("\n=== Crues majeures : dernière image utilisable à J-3 du pic ===")
top = q[q > 650]
ep = (top.index.to_series().diff().dt.days.fillna(99) > 5).cumsum()
for _, g in top.groupby(ep):
    pic = g.idxmax()
    date_prev = pic - pd.Timedelta(days=3)
    ligne = f"{pic.date()} Q={g.max():.0f} m3/s"
    for c in ["S2", "S1"]:
        u = jours[(jours.capteur == c) & jours.utilisable]["jour"]
        av = u[u < date_prev]
        ligne += f" | {c}: " + (f"il y a {(date_prev - av.max()).days} j" if len(av) else "aucune")
    print(ligne)