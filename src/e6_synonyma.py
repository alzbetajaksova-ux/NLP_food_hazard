"""E6: zjednotenie synonymických tried produktu nad E4 (úprava navrhnutá z analýzy chýb).

Analýza 200 chýb E12kens (kapitola 5, results/etapa2/chyby/kategorie.csv) ukázala, že najväčšia skupina
chýb pri produkte je G, najmä duplicitné a synonymické triedy („sauce“ / „sauces“, „mozzarella“ /
„mozzarella cheese“). E6 preto berie takéto triedy ako jednu: pri výbere z 10 kandidátov E4 sčíta
pravdepodobnosti tried v jednej skupine, vyberie skupinu s najväčšou pravdepodobnosťou a predikuje
tú triedu zo skupiny, ktorá je v train najčastejšia. Ostatné štítky sa preberajú z E4.

Pravdepodobnosti kandidátov sú tie isté ako v E4 (E12kens + Qwen2.5-3B, spojenie s váhou 0,3, prompt v1),
načítané z uložených odpovedí LLM (results/etapa2/llm_cache/); GPU netreba. Skript najprv overí, že
bez zlučovania tried vyjdú presne predikcie E4.

Skupiny tried (triedy produktu z train s rovnakým kľúčom):
  úroveň 1  malé písmená, bez interpunkcie, slová v jednotnom čísle (sauces → sauce)
  úroveň 2  navyše bez všeobecných slov (products, product, thereof, based, preparation(s))
  úroveň 3  navyše bez poradia slov a mixture → mix
Úroveň sa vyberá len na valid (--vyber); test a nové dáta sa vyhodnotia raz cez src/vyhodnot.py.

Beh: python src/e6_synonyma.py --vyber                 tabuľka úrovní na valid
     python src/e6_synonyma.py --uroven 2 --split test  uloží predikcie E6_syn2 pre daný split
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e4_llm import Cache, pravdepodobnosti_klasifikatora, prompt_fn  # noqa: E402
from spolocne import (VYSLEDKY, nacitaj, nacitaj_kandidatov, nacitaj_predikcie,  # noqa: E402
                      skore, uloz_predikcie)

MODEL, KANDIDATI, K, MAX_ZNAKOV, VAHA, EPS = "Qwen/Qwen2.5-3B-Instruct", "E12kens", 10, 1500, 0.3, 1e-4
E4 = "E4_Qwen253BInstruct_E12kens_f030_prod"
VSEOBECNE = {"product", "thereof", "based", "preparation"}


def jednotne(slovo):
    if len(slovo) > 4 and slovo.endswith("ies"):
        return slovo[:-3] + "y"
    if len(slovo) > 4 and re.search(r"(sh|ch|x|ss)es$", slovo):
        return slovo[:-2]
    if len(slovo) > 3 and slovo.endswith("s") and not slovo.endswith("ss"):
        return slovo[:-1]
    return slovo


def kluc(trieda, uroven):
    slova = [jednotne(s) for s in re.sub(r"[^a-z0-9 ]", " ", trieda.lower()).split()]
    if uroven >= 2:
        slova = [s for s in slova if s not in VSEOBECNE and s != "and"] or slova
    if uroven >= 3:
        slova = sorted("mix" if s == "mixture" else s for s in slova)
    return " ".join(slova)


def skupiny(train, uroven):
    """trieda → zástupca skupiny (najčastejšia trieda s rovnakým kľúčom v train)."""
    pocty = train["product"].value_counts()
    tab = pd.DataFrame({"trieda": pocty.index, "pocet": pocty.values})
    tab["kluc"] = [kluc(t, uroven) for t in tab["trieda"]]
    zastupca = tab.sort_values(["pocet", "trieda"], ascending=[False, True]).groupby("kluc")["trieda"].first()
    tab["zastupca"] = tab["kluc"].map(zastupca)
    return tab


def rozdelenia(split):
    """Pre každú správu kandidáti produktu a ich pravdepodobnosti po spojení s LLM (ako v E4)."""
    data = nacitaj(split)
    kand = nacitaj_kandidatov(KANDIDATI, split)
    kand = kand[kand["stitok"] == "product"].sort_values(["id", "poradie"])
    cache, vytvor = Cache(MODEL), prompt_fn("v1")
    vystup = []
    for i, g in kand.groupby("id"):
        kandidati, s = g["trieda"].tolist()[:K], g["skore"].to_numpy()[:K]
        zaznam = cache.data[Cache.kluc(MODEL, vytvor(data["title"][i], data["text"][i], "product", kandidati, MAX_ZNAKOV))]
        log_skore = np.log(np.clip(pravdepodobnosti_klasifikatora(s), 1e-6, None)) + VAHA * np.log(np.asarray(zaznam["p"]) + EPS)
        q = np.exp(log_skore - log_skore.max())
        vystup.append((kandidati, q / q.sum()))
    return vystup


def predikuj(roz, mapa):
    pred = []
    for kandidati, q in roz:
        if mapa is None:
            pred.append(kandidati[int(np.argmax(q))])
            continue
        hmotnost = {}
        for c, p in zip(kandidati, q):
            z = mapa.get(c, c)
            hmotnost[z] = hmotnost.get(z, 0.0) + p
        pred.append(max(hmotnost, key=hmotnost.get))
    return pred


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vyber", action="store_true", help="porovnať úrovne na valid")
    ap.add_argument("--uroven", type=int, choices=[1, 2, 3])
    ap.add_argument("--split", choices=["valid", "test", "nove"], default="valid")
    a = ap.parse_args()
    train = nacitaj("train")
    splity = ["valid"] if a.vyber else [a.split]

    for split in splity:
        roz = rozdelenia(split)
        e4 = nacitaj_predikcie(E4, split).sort_values("id").reset_index(drop=True)
        assert predikuj(roz, None) == e4["product"].tolist(), "rekonštrukcia sa nezhoduje s E4"
        print(f"{split}: rekonštrukcia E4 z uložených odpovedí sedí ({len(roz)} správ)")

        if a.vyber:
            data = nacitaj("valid")
            riadky = [{"systém": "E4", **skore(data, e4)}]
            for u in [1, 2, 3]:
                tab = skupiny(train, u)
                p = e4.copy()
                p["product"] = predikuj(roz, dict(zip(tab["trieda"], tab["zastupca"])))
                zluc = tab.groupby("zastupca").size()
                riadky.append({"systém": f"E6_syn{u}", **skore(data, p), "skupín s viac triedami": int((zluc > 1).sum()),
                               "zlúčených tried": int((tab["trieda"] != tab["zastupca"]).sum()),
                               "zmenených predikcií": int((p["product"] != e4["product"]).sum())})
            print(pd.DataFrame(riadky).round(4).to_string(index=False))
            return

        tab = skupiny(train, a.uroven)
        priecinok = os.path.join(VYSLEDKY, "e6")
        os.makedirs(priecinok, exist_ok=True)
        tab[tab.groupby("zastupca")["trieda"].transform("size") > 1].sort_values(["zastupca", "pocet"], ascending=[True, False]) \
            .to_csv(os.path.join(priecinok, f"skupiny_syn{a.uroven}.csv"), index=False)
        p = e4.copy()
        p["product"] = predikuj(roz, dict(zip(tab["trieda"], tab["zastupca"])))
        print(f"zmenených predikcií oproti E4: {(p['product'] != e4['product']).sum()} z {len(p)}")
        uloz_predikcie(p, f"E6_syn{a.uroven}", split)


if __name__ == "__main__":
    main()
