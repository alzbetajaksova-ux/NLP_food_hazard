"""Výsledné štítky po rozhodnutí nezhôd (osoba 1).

1. Kategórie chýb: results/etapa2/chyby/anotacia_A.csv a anotacia_B.csv + rozhodnute.csv
   → results/etapa2/chyby/kategorie.csv (výsledná kategória každej z 200 položiek) a ich rozdelenie.
2. Nové dáta: data/nove/anotacia_A.csv a anotacia_B.csv + rozhodnute.csv → data/nove/zlaty_standard.csv.
   Kde sa anotátorky zhodli, platí ich štítok; inak rozhodnutie z rozhodnute.csv. Správy s rozhodnutím
   VYRADIŤ sa do zlatého štandardu nedostanú. Stĺpec nova_trieda = 1, ak hazard alebo produkt nie je v train.

Beh: python src/zlaty_standard.py
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spolocne import DATA, LABELY, VYSLEDKY, nacitaj  # noqa: E402

CHYBY = os.path.join(VYSLEDKY, "chyby")
NOVE = os.path.join(DATA, "nove")


def citaj(cesta, kluc):
    return pd.read_csv(cesta, dtype=str, keep_default_na=False).set_index(kluc)


def vysledne(A, B, rozhodnute, kluc, stlpce):
    """Zhodné štítky prevezme, nezhody (aj prázdne) doplní z rozhodnutí; chýbajúce rozhodnutie = chyba."""
    roz = {(r[kluc], r["stĺpec"]): r["rozhodnutie"] for _, r in rozhodnute.iterrows()}
    out = pd.DataFrame(index=A.index)
    for st in stlpce:
        hodnoty = []
        for k in A.index:
            a, b = A.loc[k, st].strip(), B.loc[k, st].strip()
            if a == b and a != "":
                hodnoty.append(a)
            else:
                assert (k, st) in roz, f"chýba rozhodnutie pre {k} / {st} (A: {a!r}, B: {b!r})"
                hodnoty.append(roz[(k, st)])
        out[st] = hodnoty
    return out


def main():
    # 1. kategórie chýb
    A, B = citaj(os.path.join(CHYBY, "anotacia_A.csv"), "polozka"), citaj(os.path.join(CHYBY, "anotacia_B.csv"), "polozka")
    roz = pd.read_csv(os.path.join(CHYBY, "rozhodnute.csv"), dtype=str, keep_default_na=False)
    kat = vysledne(A, B, roz, "polozka", ["kategoria"])
    stlpce = ["id_spravy", "stitok", "titulok", "pravda", "predikcia", "pocet_pravdy_v_train"]
    kat = A[stlpce].join(kat).reset_index()
    kat["rozhodnute"] = kat["polozka"].isin(roz["polozka"]).astype(int)
    kat.to_csv(os.path.join(CHYBY, "kategorie.csv"), index=False)
    rozdelenie = pd.crosstab(kat["kategoria"], kat["stitok"], margins=True, margins_name="spolu")
    print("Výsledné kategórie chýb (položky):")
    print(rozdelenie.to_string())

    # 2. zlatý štandard nových dát
    A, B = citaj(os.path.join(NOVE, "anotacia_A.csv"), "id"), citaj(os.path.join(NOVE, "anotacia_B.csv"), "id")
    roz = pd.read_csv(os.path.join(NOVE, "rozhodnute.csv"), dtype=str, keep_default_na=False)
    stitky = vysledne(A, B, roz, "id", LABELY)
    vstupy = nacitaj("nove").set_index("id")
    assert list(vstupy.index) == list(A.index) == list(B.index), "anotácie musia mať správy v poradí vstupov"
    zlaty = vstupy.join(stitky)
    vyradene = (zlaty[LABELY] == "VYRADIŤ").any(axis=1)
    zlaty = zlaty[~vyradene]
    train = nacitaj("train")
    zlaty["nova_trieda"] = (~zlaty["hazard"].isin(train["hazard"]) | ~zlaty["product"].isin(train["product"])).astype(int)
    hk = train.groupby("hazard")["hazard-category"].agg(lambda s: s.value_counts().index[0])
    nesedi = [k for k, r in zlaty.iterrows() if r["hazard"] in hk and hk[r["hazard"]] != r["hazard-category"]]
    assert not nesedi, f"hazard-category nesedí s train pri {nesedi}"
    zlaty.reset_index().to_csv(os.path.join(NOVE, "zlaty_standard.csv"), index=False)
    print(f"\nZlatý štandard: {len(zlaty)} správ (vyradené: {', '.join(vyradene[vyradene].index) or 'žiadne'}), "
          f"rozhodnutých štítkov {len(roz)}, správ s novou triedou {zlaty['nova_trieda'].sum()}")


if __name__ == "__main__":
    main()
