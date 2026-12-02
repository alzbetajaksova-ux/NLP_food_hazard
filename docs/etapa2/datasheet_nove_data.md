# Datasheet: Food recalls 2023–2025 (nové dáta pre SemEval-2025 Task 9)

Podľa *Datasheets for Datasets* (Gebru et al., 2021), skrátené.

## 1. Motivácia
- **Na čo dataset vznikol:** overiť, ako systém pre SemEval-2025 Task 9 funguje na novších správach o stiahnutí potravín (dataset úlohy končí rokom 2022), a mať oddelené dáta na overenie zlepšenia z analýzy chýb (E5, E6).
- **Kto ho vytvoril:** Alexandra Domonkošová, Kristína Gvozdiaková, Alžbeta Jakšová, projekt z predmetu Spracovanie prirodzeného jazyka, FEI TUKE, 2026.
- **Financovanie:** žiadne.

## 2. Zloženie
- **Čo je jedna položka:** jedna verejná správa o stiahnutí potraviny (titulok, text, dátum, krajina, zdroj) so štyrmi štítkami.
- **Počet položiek:** 295 (zozbieraných 296; 1 vyradená pri rozhodovaní nezhôd, lebo produkt sa nedá určiť: sklad s liekmi, kozmetikou aj potravinami).
- **Obdobie a krajiny:** 7. 1. 2023 až 31. 12. 2025; UK 100, USA 99, Kanada 96.
- **Dĺžka textu (medián slov):** UK 183, USA 298, Kanada 137.
- **Štítky:** `hazard-category`, `product-category`, `hazard`, `product` podľa `docs/etapa2/anotacne_pravidla_novych_dat.md`.
- **Nové triedy:** 20 správ má triedu, ktorá nie je v train úlohy; všetky pri produkte, žiadna pri hazarde.
- **Rozdelenie hazard-category:** allergens 137, biological 88, foreign bodies 43, chemical 13, fraud 6, other hazard 4, packaging defect 2, food additives and flavourings 1, organoleptic aspects 1.
- **Najčastejšie product-category:** cereals and bakery products 51, prepared dishes and snacks 48, fruits and vegetables 40, meat, egg and dairy products 36, soups, broths, sauces and condiments 19 (spolu 19 kategórií).
- **Chýbajúce alebo neisté údaje:** 14 správ sú aktualizácie toho istého hlásenia (napr. UK-FSA-AA-51-2024 5×), ostávajú v dátach. Texty z Kanady sú orezané na časť od „Affected products“.
- **Osobné alebo citlivé údaje:** správy obsahujú názvy firiem a značiek a kontakty na zákaznícke linky firiem, nie údaje o súkromných osobách.

## 3. Zber
- **Zdroje:** UK FSA Food Alerts API (https://data.food.gov.uk/food-alerts/), US FDA Recalls, Market Withdrawals & Safety Alerts (https://www.fda.gov/safety/recalls-market-withdrawals-safety-alerts), Kanada Recalls and safety alerts open data (https://recalls-rappels.canada.ca). Prístup 23. 11. 2026.
- **Podmienky použitia zdrojov:** FSA: Open Government Licence v3.0; FDA: obsah stránok je public domain, uvedenie zdroja sa odporúča; Kanada: Open Government Licence – Canada. Všetky dovoľujú použitie aj ďalšie zverejnenie s uvedením zdroja.
- **Spôsob zberu:** skriptom `src/zber_novych_dat.py` (len štandardná knižnica Pythonu).
- **Výber správ:** náhodný výber (seed 42) z hlásení v období: UK 100 zo 430 (bez FAFA), US 100 z 551 potravinových oznámení (vyvážene podľa rokov 34 / 33 / 33), Kanada 100 z 878 záznamov CFIA aktualizovaných od roku 2023 (dátum podľa pôvodného zverejnenia na stránke hlásenia); po vyradení 1 titulku z train a 3 duplicitných titulkov ostalo 96.
- **Kto zbieral a kedy:** osoba 3, 23. 11. 2026.

## 4. Spracovanie a anotácia
- **Čistenie:** odstránenie HTML, vyradenie upozornení FAFA, duplicitných titulkov (3) a titulkov z train (1), FDA oznámení kratších ako 30 slov.
- **Anotačné pravidlá:** `docs/etapa2/anotacne_pravidla_novych_dat.md` (verzia z commitu 59f841f).
- **Anotátori:** osoba 2 a osoba 3, každá samostatne; nezhody rozhodla osoba 1 (autorka pravidiel).
- **Zhoda anotátorov (296 správ, `src/zhoda.py`):** hazard-category 98,6 % (kappa 0,980), product-category 90,0 % (0,888), hazard 95,6 % (0,953), product 71,5 % (0,713).
- **Analýza nezhôd:** 139 rozhodnutí v `data/nove/rozhodnute.csv`: product 88, product-category 34, hazard 13, hazard-category 4. Najčastejšie išlo o rôznu úroveň podrobnosti produktu a o to, či dať novú triedu, alebo najbližšiu triedu z train.
- **Použitie LLM:** anotácia B (osoba 3) bola predvyplnená pomocou AI (Claude) z kandidátov TF-IDF + LinearSVC anotátorka B skontrolovala všetky štítky návrhu a v odovzdanej verzii nezmenila žiadny štítok; anotácia A (osoba 2) bez AI. Návrhy rozhodnutí nezhôd pripravil Claude, rozhodla osoba 1. Zhoda A a B teda meria zhodu človeka s AI predvyplnenou anotáciou, nie dvoch nezávislých ľudí.
- **Surové dáta:** uložené v `data/nove/nove_spravy_raw.csv`.

## 5. Použitie
- **Na čo sa použil:** E5 (výkon zmrazených systémov na nových dátach) a E6 (overenie úpravy z analýzy chýb).
- **Na čo sa nehodí:** na trénovanie modelov (295 správ); na zovšeobecnenie mimo UK, USA a Kanady.
- **Známe skreslenia:** len anglické správy z troch krajín; pomer krajín je daný výberom (100 na zdroj), nie skutočným počtom hlásení; US výber je vyvážený podľa rokov; prevaha alergénov (46 %).

## 6. Distribúcia a licencia
- **Kde je zverejnený:** repozitár projektu, `data/nove/`.
- **Licencia:** CC BY-NC-SA 4.0 (ako dataset úlohy), s uvedením zdrojov FSA, FDA a Government of Canada.
- **Obmedzenia:** nekomerčné použitie.

## 7. Údržba
- **Kto ho spravuje:** autorky projektu, GitHub repozitár.
- **Bude sa aktualizovať:** nie.
- **Ako hlásiť chyby:** GitHub issues v repozitári.
