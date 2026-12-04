# Protokol nezávislej reprodukovateľnosti

Zadanie (bonus): osoba mimo tímu spustí projekt v čistom prostredí iba podľa odovzdanej dokumentácie a reprodukuje hlavné výsledky v stanovenej tolerancii. Tolerancie sú stanovené **vopred**, pred spustením. Organizuje osoba 2.

Reprodukujúca osoba postupuje len podľa `README.md` (sekcie „Spustenie“ a „2. etapa → Spustenie bez GPU“) v commite uvedenom v zázname nižšie. Ak niečo v README chýba alebo nie je jasné, zapíše to do záznamu a nepýta sa tímu.

## Tolerancie (vopred)

Pri presnej zhode sa porovnávajú skóre zaokrúhlené na 4 desatinné miesta, tak ako ich vypíše `src/vyhodnot.py`.

| Výsledok | Ako sa reprodukuje | Naše hodnoty (ST1 / ST2) | Tolerancia |
| --- | --- | --- | --- |
| E0_svm, E0_svmvyber, E2kens, E12kens na valid a teste | `python src/zostav_systemy.py` (z uložených behov transformera), potom `python src/vyhodnot.py --split valid …` a `--split test --povolit-test …` | valid: 0,7361 / 0,4157; 0,7772 / 0,4465; 0,8021 / 0,4465; 0,8021 / 0,4949; test: 0,7225 / 0,4097; 0,7253 / 0,4333; 0,7515 / 0,4333; 0,7515 / 0,4998 | presná zhoda |
| E4 (`E4_Qwen253BInstruct_E12kens_f030_prod`) na valid a teste | `python src/e4_llm.py … --split test …` z uložených odpovedí v `results/etapa2/llm_cache/` (bez GPU), potom `vyhodnot.py` | valid 0,8021 / 0,5171; test 0,7515 / 0,5121; LLM zmenil produkt v 193 z 997 správ | presná zhoda; `nezhoda` 0 pre oba štítky |
| E5: všetky systémy na nových dátach | `python src/zostav_systemy.py --nove`, potom `python src/vyhodnot.py --split nove --povolit-test …` | E0_svm 0,6880 / 0,3827; E12kens 0,6686 / 0,5121; E4 0,6686 / 0,5504 | presná zhoda |
| E6_syn1 na valid, teste a nových dátach | `python src/e6_synonyma.py --vyber` a `vyhodnot.py` s `E6_syn1` | valid 0,8021 / 0,5176; test 0,7515 / 0,5119; nové 0,6686 / 0,5505 | presná zhoda |
| Rozdiel E4 − E0_svm (párový bootstrap, 1 000 výberov, seed 42) | `vyhodnot.py … --porovnaj E0_svm --bootstrap 1000` | test ST2 +0,102 [+0,083; +0,136]; nové ST2 +0,168 [+0,122; +0,215] | presná zhoda (rovnaký seed) |
| Kappa a zlatý štandard | `python src/zhoda.py`, `python src/zlaty_standard.py` | kappa kategórií chýb 0,482; zlatý štandard 295 správ | presná zhoda |
| E1, E2, E1b (transformer) | nový tréning so semienkom 42 na GPU (notebook `notebooks/etapa2_transformer_colab.ipynb`) | podľa `docs/etapa2/zapisnik_experimentov.md` | v rámci priemer ± 2 smerodajné odchýlky z našich 3 semienok |

Prvých šesť riadkov nepotrebuje GPU. Posledný riadok je voliteľný, lebo potrebuje GPU (Google Colab, T4).

## Záznam

Úplná správa reprodukujúcej osoby (všetky kroky, časy a zistenia) je v [`sprava_test_reprodukovatelnosti.md`](sprava_test_reprodukovatelnosti.md). Záznam nižšie je jej zhrnutie.

- **Kto:** Adam Paľo, mimo tímu
- **Kedy:** 3. 12. 2026
- **Prostredie:** Windows 11 Home (10.0.26300), Python 3.13.0 (`py -3.13`), Intel Core i5-1035G1 (4 jadrá / 8 vlákien), 7,8 GB RAM, bez GPU, Colab nie; Git Bash; čerstvý klon z GitHubu
- **Z čoho postupoval:** README v commite `13f9071` (vetva `etapa2-priprava`) a tento protokol. Kód nečítal; navyše použil iba `--help` skriptov `e6_synonyma.py` a `e4_llm.py`, lebo README neuvádzalo príkaz pre E6 na teste a nových dátach.
- **Kroky a čas:** spolu asi 30 minút vrátane čítania a inštalácie (`pip install -r requirements.txt` 106 s). Príkazy z časti „Spustenie bez GPU“ asi 14 minút: `zostav_systemy.py` (113 s), `zostav_systemy.py --nove` (110 s), `vyhodnot.py` na valid / test / nove s `--bootstrap 1000` (214 s / 247 s / 130 s), `zhoda.py`, `zlaty_standard.py`, `e6_synonyma.py --vyber` (po 3 s), `e4_llm.py` z cache na test a valid (po 3 až 4 s, s `HF_HUB_OFFLINE=1`, `volania: 0`), `e6_synonyma.py --uroven 1 --split valid|test|nove` (3 × 3 s). Nepovinne aj notebooky 1. etapy cez `nbconvert` (baseline 471 s, EDA 61 s). GPU časť (E1, E2, E1b, E5, E4 na GPU) nespúšťal, iba posúdil dokumentáciu.
- **Problémy a ako ich vyriešil:**
  - `python -m venv venv` na Windows zlyhal (zástupca z Microsoft Store); obišiel cez `py -3.13 -m venv venv`.
  - README uvádza `e4_llm.py` len „napr. pre test“; spustil ho aj na valid (OK). Na nove beh z cache padol s `KeyError: 295` (`src/e4_llm.py:403`, nové dáta majú 296 správ, zlatý štandard 295), predikcie sa neprepísali. Skóre E4 na nove preto overil len z predikcií v gite.
  - README spúšťa `vyhodnot.py` pred opätovným vytvorením E4 a E6, takže ich skóre sa najprv počítajú zo súborov v gite; zhodu potvrdil až `git status` po neskorších krokoch.
  - `e6_synonyma.py --vyber` (príkaz z protokolu) predikcie pre test a nove nevytvorí; príkaz `--uroven 1 --split …` našiel až cez `--help`.
  - README má v tabuľke 3 desatinné miesta a pri ST1 na nove len „0,669 až 0,670“; protokol neuvádza `E0_svmvyber` ani `E2kens` na nove, takže tie overil len na 3 desatinné miesta.
  - Návrh príkazu vo výstupe `e4_llm.py` chýba `--povolit-test` (skript ho odmietne s jasnou hláškou).
  - Po notebookoch 1. etapy git hlási zmenu 6 PNG v `results/figures/`, o čom README nič nehovorí.

| Výsledok | Náš | Reprodukovaný | V tolerancii |
| --- | --- | --- | --- |
| E0_svm, valid, ST1 / ST2 | 0,7361 / 0,4157 | 0,7361 / 0,4157 | áno |
| E0_svmvyber, valid, ST1 / ST2 | 0,7772 / 0,4465 | 0,7772 / 0,4465 | áno |
| E2kens, valid, ST1 / ST2 | 0,8021 / 0,4465 | 0,8021 / 0,4465 | áno |
| E12kens, valid, ST1 / ST2 | 0,8021 / 0,4949 | 0,8021 / 0,4949 | áno |
| E0_svm, test, ST1 / ST2 | 0,7225 / 0,4097 | 0,7225 / 0,4097 | áno |
| E0_svmvyber, test, ST1 / ST2 | 0,7253 / 0,4333 | 0,7253 / 0,4333 | áno |
| E2kens, test, ST1 / ST2 | 0,7515 / 0,4333 | 0,7515 / 0,4333 | áno |
| E12kens, test, ST1 / ST2 | 0,7515 / 0,4998 | 0,7515 / 0,4998 | áno |
| E4, valid, ST1 / ST2 | 0,8021 / 0,5171 | 0,8021 / 0,5171 | áno |
| E4, test, ST1 / ST2 | 0,7515 / 0,5121 | 0,7515 / 0,5121 | áno |
| E4 z cache, test: zmenené produkty / `nezhoda` | 193 z 997 / 0 | 193 z 997 / 0 (hazard aj product) | áno |
| E4 z cache, valid: `nezhoda` | 0 | 0 (hazard aj product) | áno |
| E0_svm, nove, ST1 / ST2 | 0,6880 / 0,3827 | 0,6880 / 0,3827 | áno |
| E12kens, nove, ST1 / ST2 | 0,6686 / 0,5121 | 0,6686 / 0,5121 | áno |
| E4, nove, ST1 / ST2 | 0,6686 / 0,5504 | 0,6686 / 0,5504 | áno, ale z predikcií v gite (beh `e4_llm.py` na nove padol) |
| E6_syn1, valid, ST1 / ST2 | 0,8021 / 0,5176 | 0,8021 / 0,5176 | áno |
| E6_syn1, test, ST1 / ST2 | 0,7515 / 0,5119 | 0,7515 / 0,5119 | áno |
| E6_syn1, nove, ST1 / ST2 | 0,6686 / 0,5505 | 0,6686 / 0,5505 | áno |
| E4 − E0_svm, test, ST2 (bootstrap 1 000) | +0,102 [+0,083; +0,136] | +0,102 [+0,083; +0,136] | áno |
| E4 − E0_svm, nove, ST2 (bootstrap 1 000) | +0,168 [+0,122; +0,215] | +0,168 [+0,122; +0,215] | áno |
| Kappa kategórií chýb | 0,482 | 0,482 | áno |
| Zlatý štandard, počet správ | 295 | 295 | áno |
| E1, E2, E1b (transformer, GPU) | podľa zápisníka | nespúšťané | – |

Mimo vopred stanovených tolerancií overil aj `E0_svmvyber` a `E2kens` na nove (0,6703 / 0,4159 a 0,6686 / 0,4159, zhoda s README na 3 desatinné miesta), rozdiel E4 − E0_svm na teste pre ST1 (+0,029 [−0,002; +0,069], zhoda) a baseline 1. etapy z notebooku (SVM 0,7225 / 0,4097, LR 0,7170 / 0,4063, majoritná trieda 0,0352 / 0,0014, zhoda).

Po krokoch 2. etapy `git status` nehlásil žiadnu zmenu, hoci skripty prepísali 36 sledovaných súborov (predikcie, kandidáti, detaily E4, zlatý štandard, kategórie chýb), takže sú bit po bite rovnaké. Po notebookoch 1. etapy sa zmenili len výstupy buniek, stĺpec času v `results/summary.csv` a 6 obrázkov PNG.

**Výsledok:** všetky výsledky bez GPU sú reprodukované presne, v CPU časti nebola blokujúca prekážka. E4 na GPU (datalab) by podľa reprodukujúcej osoby človek mimo tímu z dokumentácie prakticky nezopakoval; cache odpovedí ho však robí overiteľným bez GPU.

**Úpravy dokumentácie po teste:** na základe zistení sme prepísali časť „Spustenie bez GPU“ v `README.md` (commit `b782599`). Kód sa nemenil a vopred stanovené tolerancie vyššie ostali bez zmeny.

- Postup je rozdelený na 4 kroky v poradí spúšťania: CPU systémy, E4 z cache, E6 a až potom zlatý štandard a `vyhodnot.py`. Skóre E4 a E6 sa tak počítajú z práve vytvorených predikcií, nie zo súborov v gite. `zhoda.py` a `zlaty_standard.py` sú pred `vyhodnot.py`, lebo hodnotenie nových dát číta zlatý štandard.
- E4 z cache má úplné príkazy pre valid aj test (predtým len „napr. pre test“). README uvádza, že netreba GPU, `transformers` ani model a že výstup má ukázať `volania: 0` a `nezhoda: 0`. Návrh príkazu `vyhodnot.py` vo výstupe `e4_llm.py` netreba spúšťať.
- Na nových dátach sa `e4_llm.py` nespúšťa. README vysvetľuje dôvod: do detailu E4 zapisuje správnu odpoveď zo zlatého štandardu podľa poradia správy a zlatý štandard má 295 z 296 správ, takže skript skončí `KeyError: 295`. Predikcie E4 na nových dátach overí `e6_synonyma.py --split nove`, ktorý ich zrekonštruuje z uložených odpovedí LLM.
- E6 má príkazy `python src/e6_synonyma.py --uroven 1 --split valid|test|nove` a vysvetlenie, že `E6_syn1` = úroveň 1 a `--vyber` nič neukladá. Riadok E6 v tabuľke tolerancií (`--vyber` + `vyhodnot.py`) teda predikcie pre test a nové dáta nevytvorí; správny postup je v README.
- Doplnené: prostredie z 1. etapy stačí, na Windows `py -3.13 -m venv venv`, `zostav_systemy.py --nove` prepočíta aj valid a test, časy `vyhodnot.py` podľa merania testera a odkaz na tento protokol pre hodnoty na 4 desatinné miesta.

**Oprava kódu po teste (4. 12. 2026):** `src/e4_llm.py` na nových dátach už nekončí chybou `KeyError: 295`. Správnu odpoveď zo zlatého štandardu hľadá podľa poradia správy a skóre počíta len na 295 správach v zlatom štandarde. Predikcie E4 sa nezmenili (ST1 / ST2 na nových dátach 0,6686 / 0,5504, na teste 0,7515 / 0,5121, `volania: 0`); detail E4 na nových dátach má teraz vyplnené správne odpovede. README uvádza príkaz aj pre nové dáta.

Neriešené ostali zistenia, ktoré sa netýkajú postupu bez GPU: postup pre E4 na GPU mimo školského datalabu, otváranie Colabu z vetvy namiesto commitu, nejasnosti v `docs/etapa2/navod_gpu.md` (bunka 3), vysvetlenie názvov systémov a poznámka o zmenených obrázkoch PNG po notebookoch 1. etapy.

## Predbežná kontrola tímom

3. 12. 2026 sme pred testom spustili postup z README v čistom klone (Windows 11, Python 3.13.0, len `requirements.txt`, bez GPU). Všetky skóre v tabuľke vyššie sa zhodovali. Opravili sme dva problémy, na ktoré by narazila aj reprodukujúca osoba:

- na Windows pri presmerovanom výstupe padali `vyhodnot.py` a `e4_llm.py` na znakoch „−“ a „→“ (`UnicodeEncodeError`), oprava v `src/spolocne.py`;
- beh E4 z cache prepisoval pôvodný log z GPU, teraz zapisuje `…_cache.json`.
