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

- **Kto:** [meno, vzťah k tímu: mimo tímu]
- **Kedy:** [dátum]
- **Prostredie:** [OS, verzia Pythonu, CPU/GPU, Colab áno/nie]
- **Z čoho postupoval:** README v commite [hash], nič iné.
- **Kroky a čas:** [čo spustil, koľko to trvalo]
- **Problémy a ako ich vyriešil:** [čo v dokumentácii chýbalo alebo bolo nejasné]

| Výsledok | Náš | Reprodukovaný | V tolerancii |
| --- | --- | --- | --- |
| [systém, split, metrika] | | | |

**Úpravy dokumentácie po teste:** [čo sme na základe zistení opravili v README, commit].

## Predbežná kontrola tímom

3. 12. 2026 sme pred testom spustili postup z README v čistom klone (Windows 11, Python 3.13.0, len `requirements.txt`, bez GPU). Všetky skóre v tabuľke vyššie sa zhodovali. Opravili sme dva problémy, na ktoré by narazila aj reprodukujúca osoba:

- na Windows pri presmerovanom výstupe padali `vyhodnot.py` a `e4_llm.py` na znakoch „−“ a „→“ (`UnicodeEncodeError`), oprava v `src/spolocne.py`;
- beh E4 z cache prepisoval pôvodný log z GPU, teraz zapisuje `…_cache.json`.
