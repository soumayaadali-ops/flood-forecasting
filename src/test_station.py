import requests

BASE = "https://hubeau.eaufrance.fr/api/v2/hydrometrie"
code = "W141001001"

for grandeur in ["H", "Q"]:
    r = requests.get(f"{BASE}/observations_tr",
                     params={"code_entite": code,
                             "grandeur_hydro": grandeur,
                             "size": 5,
                             "sort": "desc"},
                     timeout=60)
    print(grandeur, "->", r.status_code, "| total:", r.json().get("count"))
    for ligne in r.json().get("data", []):
        print("  ", ligne["date_obs"], ligne["resultat_obs"])