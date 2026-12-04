# NLP projekt – Food Hazard Detection (SemEval 2025 Task 9)

Tím: Alexandra Domonkošová, Kristína Gvozdiaková, Alžbeta Jakšová

**Výsledný systém (2. etapa):** pre každý štítok model, ktorý je preň najlepší na validačných dátach (SVM so znakovými n-gramami titulku alebo doladený RoBERTa, ensemble 3 semienok), a pri produkte výber z 10 kandidátov pomocou LLM Qwen2.5-3B-Instruct (`E4_Qwen253BInstruct_E12kens_f030_prod`).

| Systém | Test ST1 | Test ST2 | Nové dáta 2023–2025, ST2 |
| --- | --- | --- | --- |
| Baseline TF-IDF + SVM (1. etapa) | 0,723 | 0,410 | 0,383 |
| Výsledný systém E4 | 0,752 | **0,512** | **0,550** |
| Rozdiel [95 % CI] | +0,029 [−0,002; +0,069] | **+0,102 [+0,083; +0,136]** | **+0,168 [+0,122; +0,215]** |

Zlepšenie jemných štítkov (ST2) je preukázané na teste aj na vlastných nových dátach; pri kategóriách (ST1) preukázané nie je. Správa: `dokumentacia_2etapa.docx`, podrobnosti v časti [2. etapa](#2-etapa). Výsledky bez GPU nezávisle reprodukovala osoba mimo tímu (`docs/etapa2/protokol_reprodukovatelnosti.md`).

## 1. etapa: baseline

Baseline TF-IDF + logistická regresia a lineárny SVM pre obe podúlohy:
- **ST1:** `hazard-category` (10 tried) a `product-category` (22 tried)
- **ST2:** `hazard` (128 tried) a `product` (1 022 tried v train)

Výsledky na testovacej množine (vstup titulok + text, váhy tried `balanced`):

| Model | ST1 | ST2 |
| --- | --- | --- |
| TF-IDF + SVM | 0,723 | 0,410 |
| TF-IDF + LR | 0,717 | 0,406 |
| Majoritná trieda | 0,035 | 0,001 |

Podrobná tabuľka vrátane modelov len na titulku je v `results/summary.csv`.

## Štruktúra

```
NLP_food_hazard/
├── README.md
├── requirements.txt                  závislosti 1. etapy (a CPU časti 2. etapy)
├── requirements_e4.txt               navyše pre časti s GPU: transformer a LLM v E4 (torch, transformers, bitsandbytes)
├── dokumentacia_1etapa.docx          správa k 1. etape
├── dokumentacia_2etapa.docx          správa k 2. etape
├── priloha_pouzitie_LLM_zadanie.docx príloha o použití LLM a AI agentov (1. aj 2. etapa)
├── data/
│   ├── incidents_train.csv, incidents_valid.csv, incidents_test.csv
│   ├── nove/                         2. etapa: vlastný dataset novších správ (zber, anotácie, zlatý štandard)
│   └── statistics_train.ipynb        starší pomocný prehľad trénovacích dát (spúšťa sa z data/)
├── notebooks/
│   ├── baseline_food_hazard.ipynb    trénovanie, výber nastavení na validácii, test, uloženie výsledkov a predikcií
│   ├── eda_chybova_analyza.ipynb     analýza dát, chybová analýza, bootstrap intervaly spoľahlivosti
│   ├── etapa2_transformer_colab.ipynb  2. etapa: doladenie transformera na Google Colab s GPU (E1, E2, E1b)
│   ├── etapa2_e5_nove_colab.ipynb    2. etapa: predikcie zmrazených systémov na nových dátach (E5, Colab)
│   └── etapa2_*_datalab.ipynb        2. etapa: LLM na školskej GPU (E4: overenie, valid, prompty, 7B, test)
├── src/                              2. etapa: skripty (pozri nižšie)
├── docs/etapa2/                      2. etapa: zápisník experimentov, návody, taxonómia, pravidlá, šablóny
└── results/                          1. etapa: všetko vytvoria notebooky; 2. etapa: results/etapa2/
    ├── summary.csv                   skóre na teste (baseline)
    ├── predikcie_test.csv            predikcie SVM a LR na teste (baseline, číta ich EDA notebook)
    ├── bootstrap.csv                 95 % intervaly a rozdiel SVM − LR (EDA)
    ├── chyby_na_komentar.csv         20 chýb s ručným komentárom v stĺpci „dôvod“ (EDA)
    └── figures/                      6 obrázkov do správy (EDA)

```

## Spustenie

Treba **Python 3.11 alebo novší** (overené na 3.13); verzie v `requirements.txt` sa na Python 3.10 nenainštalujú. GPU netreba.

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
cd notebooks
jupyter nbconvert --to notebook --execute --inplace baseline_food_hazard.ipynb
jupyter nbconvert --to notebook --execute --inplace eda_chybova_analyza.ipynb
```

**Poradie je dôležité:** EDA notebook netrénuje modely, načíta predikcie z `results/predikcie_test.csv`, ktoré uloží baseline notebook.

V Jupyteri / datalabe: otvoriť notebook v priečinku `notebooks/` a spustiť **Run → Run All Cells**, najprv baseline, potom EDA. Dáta sa načítajú z `data/`; ak tam nie sú, notebooky si ich stiahnu z repozitára úlohy.

Čas behu závisí od procesora: baseline približne 5–10 minút (najdlhšie trvá logistická regresia pre 1 022 produktov), EDA približne 1 minútu. Stĺpec `čas [s]` v `summary.csv` je meranie z posledného behu a na inom stroji bude iný; skóre sa nemenia.

## Reprodukovateľnosť

- Rozdelenie train / valid / test je oficiálne od organizátorov, nič sa nedelí náhodne.
- Všetky náhodné kroky majú `SEED = 42` (vrátane `random_state` pri SVM aj LR a výberu chýb a bootstrapu).
- Slovník a IDF sa počítajú iba z trénovacích dát; finálne modely sa trénujú iba na train (valid sa nepridáva).
- Nastavenia (vstup, váženie tried) sa vyberajú iba na validačnej množine podľa ST1, test sa vyhodnotí raz.
- Oficiálne skóre = (macro-F1 hazard + macro-F1 produkt na hláseniach so správnym hazardom) / 2. Funkcia `oficialne_skore` zodpovedá funkcii `compute_score` z oficiálneho kódu organizátorov (`code/` v [repozitári úlohy](https://github.com/food-hazard-detection-semeval-2025/food-hazard-detection-semeval-2025.github.io/tree/main/code)).

## Dáta a licencia

Dáta sú z [repozitára úlohy](https://github.com/food-hazard-detection-semeval-2025/food-hazard-detection-semeval-2025.github.io/tree/main/data). Podľa stránky úlohy je úplný dataset zverejnený pod licenciou **Creative Commons BY-NC-SA 4.0** na [Zenode](https://zenodo.org/doi/10.5281/zenodo.10820657): pri použití treba uviesť autorov, nesmie sa použiť komerčne a odvodené diela sa musia šíriť pod rovnakou licenciou. Kód organizátorov v ich repozitári má licenciu GPL-3.0.

Citácia úlohy a datasetu: Randl, K. et al. (2025). *SemEval-2025 Task 9: The Food Hazard Detection Challenge.* arXiv:2503.19800.

## 2. etapa

Vlastné riešenie: **pre každý štítok použiť model, ktorý je preň najlepší (doladený RoBERTa alebo lineárny model s dôrazom na titulok), behy rovnakého modelu spojiť do ensemble a pri produkte nechať LLM (Qwen2.5-3B-Instruct) vybrať odpoveď z 10 kandidátov klasifikátora.** Všetky experimenty a rozhodnutia sú v `docs/etapa2/zapisnik_experimentov.md`.

### Výsledky

Nastavenia sa vyberali len na valid; test (20. 11. 2026) a nové dáta (29. 11. 2026) sa vyhodnotili raz pre zmrazené systémy. V zátvorke je rozdiel oproti `E0_svm` s 95 % intervalom z párového bootstrapu (1 000 výberov).

| Systém | Čo to je | Valid ST1 / ST2 | Test ST1 | Test ST2 | Nové dáta ST2 |
| --- | --- | --- | --- | --- | --- |
| `E0_svm` | baseline SVM z 1. etapy | 0,736 / 0,416 | 0,723 | 0,410 | 0,383 |
| `E0_svmvyber` | SVM so znakovými n-gramami titulku, výber po štítkoch | 0,777 / 0,447 | 0,725 | 0,433 | 0,416 |
| `E2kens` | + hazard-category z RoBERTa (ensemble 3 semienok) | 0,802 / 0,447 | 0,752 | 0,433 | 0,416 |
| `E12kens` | + hazard a product z RoBERTa s dlhším tréningom | 0,802 / 0,495 | 0,752 | 0,500 | 0,512 |
| **`E4_Qwen253BInstruct_E12kens_f030_prod`** | + výber LLM z top-10 kandidátov produktu | 0,802 / 0,517 | **0,752** (+0,029 [−0,002; +0,069]) | **0,512** (+0,102 [+0,083; +0,136]) | **0,550** (+0,168 [+0,122; +0,215]) |
| `E6_syn1` | E4 so zjednotením synonymických tried produktu (úprava z analýzy chýb) | 0,802 / 0,518 | 0,752 | 0,512 | 0,551 |

- **ST2 sa zlepšilo** na teste aj na nových dátach; **ST1 nie** (na teste interval cez nulu, na nových dátach má `E0_svm` ST1 0,688 a ostatné systémy 0,669 až 0,670).
- Ablácie (E1, E2, E1b, ensemble, pravidlá E3, LLM samotný, prompty, model 7B) sú v zápisníku; tabuľky v `results/etapa2/vyhodnotenie_test.csv`, `vyhodnotenie_nove.csv`, `llm/vyhodnotenie_*.csv` a `e6/`.
- **Analýza 200 chýb** `E12kens` (dve anotátorky, Cohenova kappa 0,482): 67 % chýb tvorí iná granularita alebo prekrývanie tried datasetu (`results/etapa2/chyby/kategorie.csv`).
- **Nové dáta** (osoba 3): 296 správ z UK, USA a Kanady z rokov 2023 až 2025, dve anotátorky (kappa 0,71 až 0,98 podľa štítku), zlatý štandard 295 správ (`data/nove/zlaty_standard.csv`).

### Štruktúra

```
src/
├── spolocne.py           načítanie dát (aj nových: split "nove"), tokenizér, oficiálne skóre, ukladanie a kontrola formátov
├── vyhodnot.py           skóre, bootstrap, párové porovnanie, recall@k; test a nové dáta len s --povolit-test
├── e0_svm_export.py      E0_svm (baseline) a s --titulok E0_svmtit (znakové n-gramy titulku)
├── vyber_po_stitkoch.py  pre každý štítok lepší systém podľa valid (E0_svmvyber)
├── e12_transformer.py    doladenie RoBERTa pre zvolené štítky (E1, E2, E1b; GPU)
├── ensemble.py           ensemble behov s rôznymi semienkami (súčet pravdepodobností)
├── kombinacia.py         pevná kombinácia dvoch systémov po štítkoch (E2kens, E12kens)
├── zostav_systemy.py     zostaví všetky CPU systémy z uložených výstupov v správnom poradí
├── e3_hierarchia.py      ablácia: hierarchia hazard → kategória a produkt z titulku
├── e4_llm.py             E4: LLM vyberie z top-10 kandidátov, spojenie s klasifikátorom (GPU alebo cache)
├── e4_vaha_cv.py         výber váhy spojenia krížovou validáciou na valid
├── e4_analyza.py         analýza, kde LLM pomáha a kde škodí
├── e6_synonyma.py        E6: zjednotenie synonymických tried produktu nad E4
├── chyby_vzorka.py       vzorka chýb na valid pre dve anotátorky
├── zhoda.py              Cohenova kappa, matica zhody a zoznam nezhôd
├── zlaty_standard.py     výsledné kategórie chýb a zlatý štandard nových dát z anotácií a rozhodnutí
└── zber_novych_dat.py    zber novších správ z FSA (UK), FDA (US) a Government of Canada
docs/etapa2/
├── zapisnik_experimentov.md          experimenty, výsledky a rozhodnutia
├── navod_gpu.md                      Google Colab a Kaggle pre transformer
├── e4_test_beh.md                    postup jediného behu E4 na teste
├── taxonomia_chyb.md                 kategórie chýb a postup anotácie (zapísané pred anotáciou)
├── anotacne_pravidla_novych_dat.md   pravidlá anotácie nových dát a zoznam zmien
├── datasheet_nove_data.md            datasheet nových dát (zdroje, zber, anotácia, zhoda, licencia)
└── protokol_reprodukovatelnosti.md   protokol nezávislej reprodukovateľnosti
data/nove/
├── nove_spravy_raw.csv               zozbierané správy (vstup pre systémy)
├── na_anotaciu.csv                   prázdny súbor na anotáciu (rovnaké správy bez štítkov)
├── anotacia_A.csv, anotacia_B.csv    dve nezávislé anotácie
├── zhoda.csv, rozhodnute.csv         kappa po štítkoch a rozhodnutia nezhôd so zdôvodnením
└── zlaty_standard.csv                výsledné štítky (295 správ, 1 vyradená)
results/etapa2/
├── predikcie/<systém>_<split>.csv    predikcie (valid, test, nove)
├── kandidati/<systém>_<split>.csv    top-10 tried so skóre
├── logy/<systém>[_nove].json         nastavenia, časy a verzie behov (pri _nove aj zhoda s uloženými behmi)
├── llm_cache/<model>.jsonl           všetky odpovede LLM s pravdepodobnosťami
├── llm/                              vyhodnotenia, detaily a analýza E4
├── e6/                               skupiny tried a vyhodnotenie E6
├── chyby/                            vzorka 200 chýb, anotácie, zhoda, rozhodnutia, výsledné kategórie
└── vyhodnotenie_test.csv, vyhodnotenie_nove.csv
```

V gite sú výstupy transformera (behy `E1_`, `E2_`, `E1b_robertabase_s42/43/44`, pre nové dáta `_nove`), odpovede LLM a výsledné systémy. Medzikroky (`E0_svmtit`, ensemble, ablácie E3) vytvorí `src/zostav_systemy.py` a sú v `.gitignore`.

### Formáty

- **Predikcie:** jeden riadok na správu, stĺpce `id, hazard-category, product-category, hazard, product`; `id` je poradie správy v splite (0 až n − 1), aj pri nových dátach.
- **Kandidáti:** pre každú správu a štítok 10 riadkov, stĺpce `id, stitok, poradie, trieda, skore`; `poradie` 1 je najlepšia trieda, `skore` je pri SVM `decision_function`, pri transformeri pravdepodobnosť (väčšie = lepšie).
- Na ukladanie slúžia `uloz_predikcie` a `uloz_kandidatov` zo `src/spolocne.py`, ktoré formát skontrolujú.

### Spustenie bez GPU

Všetky výsledky sa dajú prepočítať z uložených výstupov transformera a odpovedí LLM. Postup je v poradí, v akom sa má spustiť: najprv sa znova vytvoria predikcie všetkých systémov (kroky 1 až 3), až potom sa vyhodnotia (krok 4), takže skóre sa počítajú z práve vytvorených predikcií, nie zo súborov v gite.

Prostredie stačí z 1. etapy (`requirements.txt`). Na Windows, kde `python` hlási „Python sa nenašiel“, vytvorte venv cez `py -3.13 -m venv venv`.

**1. CPU systémy (E0_svm, E0_svmvyber, E2kens, E12kens)**

```bash
pip install -r requirements.txt
python src/zostav_systemy.py                    # valid a test, asi 2 minúty
python src/zostav_systemy.py --nove             # nové dáta (prepočíta aj valid a test), asi 2 minúty
```

**2. E4 (LLM) z cache na valid, teste a nových dátach**

```bash
python src/e4_llm.py --backend hf --model Qwen/Qwen2.5-3B-Instruct --split valid --kandidati E12kens --k 10 \
    --max-znakov 1500 --prompt v1 --fuzia 0.3 --stitky-llm product
python src/e4_llm.py --backend hf --model Qwen/Qwen2.5-3B-Instruct --split test --kandidati E12kens --k 10 \
    --max-znakov 1500 --prompt v1 --fuzia 0.3 --stitky-llm product --povolit-test
python src/e4_llm.py --backend hf --model Qwen/Qwen2.5-3B-Instruct --split nove --kandidati E12kens --k 10 \
    --max-znakov 1500 --prompt v1 --fuzia 0.3 --stitky-llm product --povolit-test
```

Všetky odpovede LLM sú uložené v `results/etapa2/llm_cache/`, takže GPU, `transformers` ani model netreba: pri úplnej cache sa model nenačíta a výstup ukáže `volania: 0` a `nezhoda: 0`. Beh prepíše predikcie a detail E4 rovnakým obsahom (`git status` neukáže zmenu). Log zapíše do `results/etapa2/logy/<systém>_<split>_cache.json`, takže pôvodný log z GPU (prostredie, pamäť, čas behu) ostane nezmenený. Návrh príkazu `vyhodnot.py`, ktorý `e4_llm.py` vypíše na konci, netreba spúšťať; vyhodnotenie je v kroku 4.

Na nových dátach zlatý štandard neobsahuje jednu vyradenú správu (295 z 296); skript predikuje všetkých 296 správ a skóre počíta len na 295 v zlatom štandarde. (Do 4. 12. 2026 tu skript končil chybou `KeyError: 295`; opravené po teste reprodukovateľnosti, pozri protokol.)

**3. E6 (zlučovanie synoným produktov)**

```bash
python src/e6_synonyma.py --vyber               # porovnanie úrovní 1 až 3 na valid (nič neukladá)
python src/e6_synonyma.py --uroven 1 --split valid
python src/e6_synonyma.py --uroven 1 --split test
python src/e6_synonyma.py --uroven 1 --split nove
```

Zvolená je úroveň 1, výsledný systém sa preto volá `E6_syn1`. Až príkazy s `--uroven 1` uložia predikcie `E6_syn1`.

**4. Zlatý štandard nových dát a vyhodnotenie**

```bash
python src/zhoda.py                             # kappa pre kategórie chýb
python src/zlaty_standard.py                    # výsledné kategórie chýb a zlatý štandard nových dát
python src/vyhodnot.py --split valid E0_svm E0_svmvyber E2kens E12kens E4_Qwen253BInstruct_E12kens_f030_prod \
    E6_syn1 --porovnaj E0_svm --bootstrap 1000
python src/vyhodnot.py --split test --povolit-test E0_svm E0_svmvyber E2kens E12kens \
    E4_Qwen253BInstruct_E12kens_f030_prod E6_syn1 --porovnaj E0_svm --bootstrap 1000
python src/vyhodnot.py --split nove --povolit-test E0_svm E0_svmvyber E2kens E12kens \
    E4_Qwen253BInstruct_E12kens_f030_prod E6_syn1 --porovnaj E0_svm --bootstrap 1000
```

Príkazy `vyhodnot.py` s `--bootstrap 1000` bežia dlhšie, lebo pre každý systém počítajú 1 000 bootstrap výberov: valid asi 2,5 až 3,5 minúty, test 3 až 4 minúty, nové dáta 2 minúty (namerané na notebookoch s Windows 11 a Pythonom 3.13). Celý postup trvá asi 15 minút. Bez `--bootstrap` vypíšu skóre za pár sekúnd; skóre sú rovnaké, chýbajú len intervaly. Hodnoty na 4 desatinné miesta, s ktorými sa výsledok porovnáva, sú v `docs/etapa2/protokol_reprodukovatelnosti.md`.

### Spustenie s GPU

- **Transformer:** `notebooks/etapa2_transformer_colab.ipynb` na Google Colab (T4), návod v `docs/etapa2/navod_gpu.md`; lokálne `pip install -r requirements_e4.txt` a `python src/e12_transformer.py --help`.
- **E4 (LLM):** notebooky `notebooks/etapa2_e4*_datalab.ipynb` na školskom datalabe (Quadro RTX 4000), `pip install -r requirements_e4.txt`; model `Qwen/Qwen2.5-3B-Instruct`, revízia `aa8e72537993ba99e69dfaafa59ed015b17504d1`.
- **E5 (nové dáta):** `notebooks/etapa2_e5_nove_colab.ipynb` na Colabe zopakuje behy transformera so `--splity nove` (modely sa neukladali; log uvádza zhodu s uloženými behmi), zostaví E12kens a spustí E4.

### Pravidlá

- Nastavenia, varianty, pravidlá kombinácie a váha spojenia s LLM sa vyberajú len na `valid`.
- Test aj nové dáta sa vyhodnocujú jediný raz pre zmrazené systémy (`--povolit-test`); bez prepínača ich skript odmietne.
- Transformer: semienka 42, 43, 44; vo výsledných systémoch ensemble semienok. Ostatné náhodné kroky `SEED = 42`.

### Licencie nových dát a modelov

- Nové správy pochádzajú z FSA (UK, Open Government Licence v3), FDA (US, public domain) a Government of Canada (Open Government Licence – Canada); podmienky sme overili pred zberom (23. 11. 2026). Zozbierané sú skriptom `src/zber_novych_dat.py` (seed 42, správy z 1. 1. 2023 až 31. 12. 2025). Anotovaný dataset (`data/nove/`) zverejňujeme pod licenciou CC BY-NC-SA 4.0 ako dataset úlohy, s uvedením zdrojov; podrobnosti v `docs/etapa2/datasheet_nove_data.md`.
- Qwen2.5-3B-Instruct je pod licenciou Qwen Research License (len nekomerčné a výskumné použitie); váhy modelu v repozitári nie sú, uložené sú len jeho odpovede.
