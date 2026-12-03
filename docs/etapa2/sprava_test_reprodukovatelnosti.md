# Test reprodukovateľnosti

- Tester: Adam Paľo
- Dátum: 3. 12. 2026
- Commit: `13f9071` (vetva `etapa2-priprava`), čerstvý klon z `https://github.com/alzbetajaksova-ux/NLP_food_hazard` do `D:\test_repro_20261203\NLP_food_hazard`
- Prostredie: Windows 11 Home (10.0.26300), Python 3.13.0 (cez `py -3.13`; príkaz `python` v PATH je len zástupca z Microsoft Store), Intel Core i5-1035G1 @ 1,00 GHz (4 jadrá / 8 vlákien), 7,8 GB RAM, bez GPU; Git Bash
- Celkový čas: asi 30 minút (21:08 až 21:38) vrátane čítania dokumentácie a inštalácie; samotné príkazy z časti „Spustenie bez GPU“ asi 14 minút, nepovinné notebooky 1. etapy asi 9 minút

## Výsledok v skratke

Všetky hlavné výsledky bez GPU sa dali zopakovať **presne**: každé skóre z protokolu (4 desatinné miesta) aj intervaly z bootstrapu vyšli rovnako. Všetkých 36 sledovaných súborov, ktoré skripty 2. etapy prepísali (predikcie, kandidáti, detaily E4, zlatý štandard, kategórie chýb), git hlási bez zmeny, takže sú bit po bite rovnaké. Rovnako vyšiel aj baseline z 1. etapy (test ST1 0,7225, ST2 0,4097). Blokujúca prekážka v CPU časti nebola. Najviac neistoty spôsobilo, že README neuvádza, ako znova vytvoriť E4 a E6 pre všetky splity: E4 z cache na nových dátach padá (`KeyError: 295`) a príkaz pre E6 na teste a nových dátach som našiel až cez `--help`.

## Kroky

| # | Príkaz | Čas | Výsledok (OK / chyba / obídené) | Poznámka |
| --- | --- | --- | --- | --- |
| 1 | `git clone …` + `git checkout 13f9071` | 17 s | OK | detached HEAD |
| 2 | `python -m venv venv` | – | chyba | „Python sa nenašiel“ (zástupca z Microsoft Store, exit 49) |
| 2b | `py -3.13 -m venv venv` + `source venv/Scripts/activate` | pár s | obídené | bežný postup na Windows; README ho neuvádza |
| 3 | `pip install -r requirements.txt` | 106 s | OK | iba upozornenie na novší pip |
| 4 | `python src/zostav_systemy.py` | 113 s | OK | README: „asi 2 minúty“; kontrola E0_svm = `summary.csv` vypísaná |
| 5 | `python src/zostav_systemy.py --nove` | 110 s | OK | znova prepočíta aj valid a test, takže krok 4 je pri tomto poradí navyše |
| 6 | `python src/vyhodnot.py --split valid … --bootstrap 1000` | 214 s | OK | README: asi 2,5 min |
| 7 | `python src/vyhodnot.py --split test --povolit-test … --bootstrap 1000` | 247 s | OK | README: 3 min |
| 8 | `python src/vyhodnot.py --split nove --povolit-test … --bootstrap 1000` | 130 s | OK | README: 2 min |
| 9 | `python src/zhoda.py` | 2,5 s | OK | kappa 0,482 |
| 10 | `python src/zlaty_standard.py` | 2,7 s | OK | 295 správ, 1 vyradená |
| 11 | `python src/e6_synonyma.py --vyber` | 3,2 s | OK | tabuľka úrovní iba na valid |
| 12 | `python src/e4_llm.py --backend hf … --split test … --povolit-test` (príkaz z README) | 4 s | OK | spustené s `HF_HUB_OFFLINE=1` ako poistka proti sťahovaniu modelu; `volania: 0`, `z_cache: 997`, `nezhoda: 0`, zmenených produktov 193 |
| 13 | to isté so `--split valid` (bez `--povolit-test`) | 3 s | OK | moja extrapolácia z „napr. pre test“; protokol žiada E4 aj na valid; `nezhoda: 0`, 126 zmien |
| 14 | to isté so `--split nove --povolit-test` | 3 s | **chyba** | `KeyError: 295` v `src/e4_llm.py`, riadok 403 (`spravna = zlate[lab][i]`); predikcie sa neprepísali. README tento beh nežiada, nové dáta majú 296 správ a zlatý štandard 295 |
| 15 | `python src/e6_synonyma.py --help` | 1 s | OK | jediný spôsob, ako zistiť, ako vytvoriť E6 pre test a nove |
| 16 | `python src/e6_synonyma.py --uroven 1 --split valid/test/nove` | 3 × ~3 s | OK | „rekonštrukcia E4 z uložených odpovedí sedí“ pre všetky 3 splity (nove: 296 správ) |
| 17 | `python src/vyhodnot.py --split test E4_… --porovnaj E12kens` (príkaz, ktorý navrhne výstup E4) | 1 s | odmietnuté (správne) | návrh v hláške chýba `--povolit-test`; skript to jasne vypíše |
| 18 | `cd notebooks; jupyter nbconvert --execute --inplace baseline_food_hazard.ipynb` | 471 s | OK | README: 5 až 10 min |
| 19 | `jupyter nbconvert --execute --inplace eda_chybova_analyza.ipynb` | 61 s | OK | README: asi 1 min |

## Porovnanie výsledkov

Tolerancia podľa protokolu: presná zhoda pri skóre zaokrúhlených na 4 desatinné miesta. Hodnota „README“ je z tabuľky 2. etapy (3 desatinné miesta), v zátvorke je hodnota z protokolu (4 desatinné miesta), ak ju protokol uvádza.

| Systém | Split | Metrika | Uvedené v README (protokol) | Reprodukované | V tolerancii (áno / nie) |
| --- | --- | --- | --- | --- | --- |
| E0_svm | valid | ST1 / ST2 | 0,736 / 0,416 (0,7361 / 0,4157) | 0,7361 / 0,4157 | áno |
| E0_svmvyber | valid | ST1 / ST2 | 0,777 / 0,447 (0,7772 / 0,4465) | 0,7772 / 0,4465 | áno |
| E2kens | valid | ST1 / ST2 | 0,802 / 0,447 (0,8021 / 0,4465) | 0,8021 / 0,4465 | áno |
| E12kens | valid | ST1 / ST2 | 0,802 / 0,495 (0,8021 / 0,4949) | 0,8021 / 0,4949 | áno |
| E4 | valid | ST1 / ST2 | 0,802 / 0,517 (0,8021 / 0,5171) | 0,8021 / 0,5171 | áno |
| E6_syn1 | valid | ST1 / ST2 | 0,802 / 0,518 (0,8021 / 0,5176) | 0,8021 / 0,5176 | áno |
| E0_svm | test | ST1 / ST2 | 0,723 / 0,410 (0,7225 / 0,4097) | 0,7225 / 0,4097 | áno |
| E0_svmvyber | test | ST1 / ST2 | 0,725 / 0,433 (0,7253 / 0,4333) | 0,7253 / 0,4333 | áno |
| E2kens | test | ST1 / ST2 | 0,752 / 0,433 (0,7515 / 0,4333) | 0,7515 / 0,4333 | áno |
| E12kens | test | ST1 / ST2 | 0,752 / 0,500 (0,7515 / 0,4998) | 0,7515 / 0,4998 | áno |
| E4 | test | ST1 / ST2 | 0,752 / 0,512 (0,7515 / 0,5121) | 0,7515 / 0,5121 | áno |
| E6_syn1 | test | ST1 / ST2 | 0,752 / 0,512 (0,7515 / 0,5119) | 0,7515 / 0,5119 | áno |
| E0_svm | nove | ST1 / ST2 | 0,688 / 0,383 (0,6880 / 0,3827) | 0,6880 / 0,3827 | áno |
| E0_svmvyber | nove | ST1 / ST2 | „0,669 až 0,670“ / 0,416 (protokol neuvádza) | 0,6703 / 0,4159 | áno (len na 3 des. miesta) |
| E2kens | nove | ST1 / ST2 | „0,669 až 0,670“ / 0,416 (protokol neuvádza) | 0,6686 / 0,4159 | áno (len na 3 des. miesta) |
| E12kens | nove | ST1 / ST2 | „0,669 až 0,670“ / 0,512 (0,6686 / 0,5121) | 0,6686 / 0,5121 | áno |
| E4 | nove | ST1 / ST2 | „0,669 až 0,670“ / 0,550 (0,6686 / 0,5504) | 0,6686 / 0,5504 | áno, ale z predikcií uložených v gite (beh E4 na nove z cache padol, krok 14) |
| E6_syn1 | nove | ST1 / ST2 | „0,669 až 0,670“ / 0,551 (0,6686 / 0,5505) | 0,6686 / 0,5505 | áno |
| E4 − E0_svm | test | ST2, bootstrap 1000 | +0,102 [+0,083; +0,136] | +0,102 [+0,083; +0,136] | áno |
| E4 − E0_svm | nove | ST2, bootstrap 1000 | +0,168 [+0,122; +0,215] | +0,168 [+0,122; +0,215] | áno |
| E4 − E0_svm | test | ST1, bootstrap 1000 | +0,029 [−0,002; +0,069] | +0,029 [−0,002; +0,069] | áno |
| E4 z cache | test | zmenené produkty / `nezhoda` | 193 z 997 / 0 | 193 z 997 / 0 (hazard aj product) | áno |
| E4 z cache | valid | `nezhoda` | 0 | 0 (hazard aj product) | áno |
| Kappa kategórií chýb | – | Cohenova kappa | 0,482 | 0,482 | áno |
| Zlatý štandard | – | počet správ | 295 | 295 | áno |
| Baseline SVM (1. etapa, notebook) | test | ST1 / ST2 | 0,723 / 0,410 | 0,7225 / 0,4097 | áno |
| Baseline LR (1. etapa, notebook) | test | ST1 / ST2 | 0,717 / 0,406 | 0,7170 / 0,4063 | áno |
| Majoritná trieda (1. etapa) | test | ST1 / ST2 | 0,035 / 0,001 | 0,0352 / 0,0014 | áno |

Výsledok `git status` po behu:

- **Po krokoch 1 až 17 (2. etapa): bez zmien.** Skripty prepísali 36 sledovaných súborov (overené časom zmeny), okrem iného predikcie a kandidátov `E0_svm`, `E0_svmvyber`, `E2kens`, `E12kens` pre valid, test aj nove, predikcie a detaily E4 pre valid a test, `E6_syn1` pre všetky tri splity, `data/nove/zlaty_standard.csv`, `results/etapa2/chyby/kategorie.csv` a `zhoda.csv`. Git nehlási zmenu, takže sú bit po bite rovnaké. Nové súbory (`E0_svmtit_*`, `E1bens_*`, `E2ens_*`, `…_cache.json`, `chyby/nezhody.csv`) sú v `.gitignore`. Neprepísal sa `E4_…_nove.csv` (krok 14 padol pred zápisom).
- **Po notebookoch 1. etapy (kroky 18 a 19):** zmenené `notebooks/baseline_food_hazard.ipynb` a `eda_chybova_analyza.ipynb` (výstupy buniek), `results/summary.csv` (len stĺpec `čas [s]`, čo README vopred hovorí) a 6 obrázkov v `results/figures/*.png` (iná veľkosť súboru; README nehovorí, či sa to má čakať). `results/predikcie_test.csv`, `bootstrap.csv` a `chyby_na_komentar.csv` sa prepísali a sú bit po bite rovnaké.

## Zistenia o dokumentácii

### Blokujúce

- Pre CPU časť žiadne. Pre GPU časť pozri nižšie (E4 na datalabe je pre človeka mimo tímu prakticky nezopakovateľné).

### Mätúce

1. **E4 z cache: pre ktoré splity?** README, časť „Spustenie bez GPU“, uvádza `e4_llm.py` len „napr. pre test“, a to až za príkazmi `vyhodnot.py`. Protokol (riadok E4) žiada valid aj test a poradie „najprv `e4_llm.py`, potom `vyhodnot.py`“. Spustil som test aj valid (OK) a skúsil aj nove, kde beh padol s `KeyError: 295` (traceback ukazuje na `src/e4_llm.py:403`; kód som ďalej nečítal). *Návrh:* vypísať v README presné príkazy E4 pre valid a test a napísať, že nove sa z `e4_llm.py` nespúšťa (alebo chybu opraviť).
2. **Poradie krokov: `vyhodnot.py` hodnotí E4 a E6 zo súborov v gite, nie zo zopakovaných.** README spúšťa `vyhodnot.py` s E4 a E6 skôr, než sa E4 a E6 znova vytvoria, takže tieto skóre zatiaľ nič nereprodukujú. Zhodu potvrdí až `git status` po neskorších krokoch. *Návrh:* E4 (`e4_llm.py`) a E6 (`e6_synonyma.py --uroven 1 --split …`) dať pred `vyhodnot.py`.
3. **E6 pre test a nové dáta nemá v README príkaz.** `e6_synonyma.py --vyber` vypíše len tabuľku na valid a nič pre test ani nove neuloží. Protokol tvrdí, že E6 na teste a nových dátach sa reprodukuje cez `--vyber` + `vyhodnot.py`, čo predikcie nevytvorí. Príkaz `--uroven 1 --split test|nove` som našiel až v `python src/e6_synonyma.py --help`, a to aj s príkladom pre úroveň 2, hoci zvolená je úroveň 1 (`E6_syn1`). *Návrh:* do README pridať `python src/e6_synonyma.py --uroven 1 --split {valid,test,nove}` a vysvetliť, že `syn1` = úroveň 1.
4. **S čím porovnávať.** Tabuľka v README má 3 desatinné miesta, tolerancia v protokole sa vzťahuje na 4. Pre nové dáta README uvádza pri ST1 len „0,669 až 0,670“ a protokol nemá hodnoty pre `E0_svmvyber` ani `E2kens` na nove. Pri ST1 na nove sa preto dá overiť len hrubo. *Návrh:* do protokolu dať úplnú tabuľku na 4 desatinné miesta (všetky systémy × valid/test/nove × ST1/ST2), prípadne odkázať na `results/etapa2/vyhodnotenie_*.csv`.
5. **`python` na Windows.** README: `python -m venv venv`. Na čistom Windows je `python` často zástupca z Microsoft Store („Python sa nenašiel“). Použil som `py -3.13 -m venv venv`. *Návrh:* doplniť „Windows: `py -3.13 -m venv venv`“.
6. **E4 a sťahovanie modelu.** Príkaz má `--backend hf --model Qwen/Qwen2.5-3B-Instruct`, takže tester nevie, či sa nezačne sťahovať 3B model, ani či treba `transformers`. README hovorí len „bez GPU“. Pre istotu som nastavil `HF_HUB_OFFLINE=1`. Uistenie, že sa model načíta len pri chýbajúcej odpovedi, je až v `docs/etapa2/e4_test_beh.md`. *Návrh:* do README dopísať: „`transformers` ani model netreba, pri úplnej cache sa model nenačíta (výstup ukáže `volania: 0`)“.
7. **Zmenené obrázky po EDA.** Po notebookoch git hlási zmenu 6 PNG v `results/figures/`; README spomína iba stĺpec času v `summary.csv`. Tester nevie, či ide o problém. *Návrh:* napísať, že obrázky sa môžu líšiť v bajtoch (iné vykresľovanie), ale nie obsahom.

### Drobnosti

1. `zostav_systemy.py --nove` znova prepočíta aj valid a test (rovnaké výstupy ako prvý príkaz), takže stačí spustiť iba ten. README to neuvádza; ušetrilo by to asi 2 minúty.
2. Časy: `vyhodnot.py` na valid trval 214 s (README 2,5 min), na teste 247 s (README 3 min). Celý postup bez GPU asi 14 minút, čo sedí s „asi 15 minút“.
3. Časť „Spustenie bez GPU“ začína `pip install -r requirements.txt` bez zmienky o venv. Nie je hneď jasné, či ide o to isté prostredie ako v 1. etape.
4. Výstup `e4_llm.py` navrhuje ďalší príkaz `vyhodnot.py --split test …` bez `--povolit-test`. Skript ho potom odmietne (hláška je však jasná).
5. Nevysvetlené alebo len naznačené názvy: `E12kens` / `E2kens` („k“ = kombinácia, „ens“ = ensemble sa dá len tipnúť), `f030_prod`, `nezhoda` v protokole (význam som pochopil až z výstupu `e4_llm.py`), `datalab`, „osoba 1/2/3“ v protokole a v `e4_test_beh.md` bez mien.
6. Systém `E4_Qwen253BInstruct_E12kens_f030_prod` sa v protokole volá skrátene „E4“, ale v adresári `predikcie/` je viac systémov začínajúcich na `E4_…`.
7. Prvá tabuľka README (1. etapa) je nad nadpisom „2. etapa“ a nie je pri nej napísané, že ide o výsledky 1. etapy. Tester môže zaváhať, ktorá tabuľka je „hlavný výsledok“.
8. Tabuľka výsledkov 2. etapy uvádza pri `E6_syn1` valid ST2 0,518, nameraných 0,5176 (zaokrúhlenie je v poriadku, len pre úplnosť).

## Kde som musel čítať kód

Nikde. Jediný kontakt s kódom bol traceback z kroku 14, ktorý ukazuje na `src/e4_llm.py`, riadok 403. Súbor som neotvoril, lebo bez neho sa dalo pokračovať. Namiesto kódu som použil `--help` skriptov `e6_synonyma.py` a `e4_llm.py` (krok 15). Bez `--help` by som E6 na teste a nových dátach nevedel zopakovať.

## GPU časť (len posúdenie dokumentácie)

- **Transformer (E1, E2, E1b, Colab):** `docs/etapa2/navod_gpu.md` je dobrý a konkrétny (otvorenie z GitHubu, výber T4, poradie buniek, čas behu, čo robiť pri odpojení alebo nedostatku pamäte). Výhrady:
  - Colab sa podľa návodu otvára z **vetvy** `etapa2-priprava`, nie z konkrétneho commitu, takže neskôr by tester mohol spustiť iný kód, ako sa testuje.
  - V prvom spustení návod preskočí bunku 3 (kroky: bunky 1, 2, potom 3b), no pri obnovení po odpojení ju uvádza („1, 2, 3, 3b“). Nie je jasné, či sa má spustiť aj na začiatku.
  - Tolerancia z protokolu „priemer ± 2 smerodajné odchýlky z 3 semienok“: v `zapisnik_experimentov.md` sú priemer ± odchýlka pre E1 a E2. Pre E1b sú len hodnoty jednotlivých semienok, odchýlku si treba vypočítať. Protokol nehovorí, ktoré metriky sa porovnávajú (ST1/ST2 alebo po štítkoch) a na ktorom splite (pravdepodobne valid).
  - Zápisník sám uvádza, že GPU behy nie sú deterministické (F1 sa líši až o 0,046). To je v súlade so širšou toleranciou, len to protokol nespomína.
- **E4 (LLM, datalab):** podľa dokumentácie by to človek mimo tímu nezopakoval. README uvádza model a revíziu, ale:
  - vyžaduje školský datalab (Quadro RTX 4000), ku ktorému nemá prístup, a alternatíva (Colab) nie je popísaná;
  - chýba postup, ako stiahnuť model v danej revízii a čo zadať do `--model-cesta`;
  - `docs/etapa2/e4_test_beh.md` je interné odovzdanie medzi „osobou 1“ a „osobou 2“ („ostatné súbory tam už sú z predchádzajúcich behov“);
  - z piatich notebookov `etapa2_*_datalab.ipynb` README nehovorí, v akom poradí ich spustiť. Glob `etapa2_e4*_datalab.ipynb` v časti GPU nepokrýva `etapa2_00_overenie_datalab.ipynb`.
  Na druhej strane, cache odpovedí robí E4 bez GPU plne overiteľným (krok 12), čo je hlavná vec.
- **E5 (nové dáta, Colab):** README stručne vysvetľuje, že modely sa neukladali a beh sa porovná so zhodou uložených behov. Postup v notebooku som nespúšťal ani nečítal.

## Čo som nespustil a prečo

- Tréning transformera (E1, E2, E1b, E5) a beh LLM na GPU: podľa pokynov sa netrénuje a nič sa nespúšťa na GPU. Model Qwen sa nesťahoval: všetky behy E4 boli 100 % z cache (`volania: 0`), čo zaisťovalo aj `HF_HUB_OFFLINE=1`.
- `pip install -r requirements_e4.txt`: týka sa len GPU časti.
- E4 na nových dátach z cache: spustený, ale padol (krok 14). Skóre E4 na nove som preto overil len z predikcií uložených v gite (zhoda presná), nie z nového behu `e4_llm.py`. E6 na nove (krok 16) však vypísal „rekonštrukcia E4 z uložených odpovedí sedí (296 správ)“, čo nepriamo potvrdzuje predikcie E4 na nove.
- `src/zber_novych_dat.py`, `e3_hierarchia.py`, `e4_vaha_cv.py`, `e4_analyza.py`, `chyby_vzorka.py`: README ich v časti „Spustenie bez GPU“ neuvádza.
- Notebooky 1. etapy som spustil cez `nbconvert` (nie cez Jupyter „Run All“), ich zmenené výstupy som v klone nechal (nič sa necommitovalo).
