import glob

import pandas as pd

# --- Débit journalier (historique long) ---
f = sorted(glob.glob("data/raw/hubeau/*QmnJ*.csv"))[-1]
df = pd.read_csv(f)
df["date"] = pd.to_datetime(df["date_obs_elab"])
df["q_m3s"] = df["resultat_obs_elab"] / 1000   # l/s -> m3/s

print("=== Débit journalier ===")
print(df["date"].min(), "->", df["date"].max())
print("Jours attendus :", (df["date"].max() - df["date"].min()).days + 1,
      "| reçus :", len(df))
print(df["q_m3s"].describe())
print("\nTop 10 des plus forts débits journaliers :")
print(df.nlargest(10, "q_m3s")[["date", "q_m3s"]].to_string(index=False))

# --- Temps réel (trous) ---
tr = pd.read_csv(sorted(glob.glob("data/raw/hubeau/*_Q_*.csv"))[-1])
tr["t"] = pd.to_datetime(tr["date_obs"])
ecarts = tr["t"].diff().dropna()
print("\n=== Temps réel (5 min) ===")
print("Pas le plus fréquent :", ecarts.mode()[0])
print("Trous > 15 min :", (ecarts > pd.Timedelta(minutes=15)).sum())
print("Plus long trou :", ecarts.max())