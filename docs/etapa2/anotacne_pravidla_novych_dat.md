# Anotačné pravidlá pre nové dáta (2. etapa, bonus: vlastný dataset)

Cieľ: malý vlastný testovací súbor **novších** správ o stiahnutí potravín (dataset úlohy končí rokom 2022), anotovaný rovnakou schémou ako SemEval-2025 Task 9. Slúži na overenie, ako systém funguje na nových dátach (E5), a ako oddelené dáta pre potvrdenie zlepšenia z analýzy chýb.

Pravidlá sú zapísané **pred** začatím anotácie. Zmena počas anotácie sa zapíše do zoznamu zmien na konci súboru aj s dátumom.

## Zber (osoba 3)

- **Zdroje:** UK Food Standards Agency (Food Alerts API, data.food.gov.uk; Open Government Licence v3.0), US FDA (oznámenia firiem na www.fda.gov/safety/recalls-market-withdrawals-safety-alerts, kategória Food & Beverages; public domain), Kanada (Recalls and safety alerts, open data recalls-rappels.canada.ca, organizácia CFIA; Open Government Licence – Canada). Podmienky použitia overené pred zberom, 23. 11. 2026; všetky dovoľujú ďalšie zverejnenie s uvedením zdroja.
- **Obdobie:** správy zverejnené od 1. 1. 2023 do 31. 12. 2025.
- **Rozsah:** 296 správ (UK 100, USA 100, Kanada 96), náhodný výber so seed 42 skriptom `src/zber_novych_dat.py`; pri USA vyvážene podľa rokov (34 / 33 / 33).
- **Polia:** `id`, `zdroj_url`, `datum`, `krajina`, `title`, `text` (rovnaký význam ako v datasete úlohy).
- **Čistenie:** odstrániť duplicity, prázdne texty a správy, ktoré nie sú o potravinách; zapísať, koľko správ a prečo bolo vyradených. Vykonané: odstránené HTML a nadbytočné medzery; vynechané upozornenia FSA typu FAFA (určené úradom, nie spotrebiteľom) a oznámenia FDA kratšie ako 30 slov; pri Kanade vyradená 1 správa s titulkom zhodným so správou v train a 3 správy s duplicitným titulkom (preto 96). Text pri Kanade je zo stránky hlásenia (od „Affected products“ po „Additional information“).

## Štítky

Rovnaké štyri ako v úlohe: `hazard-category`, `product-category`, `hazard`, `product`.

1. **hazard:** konkrétna príčina stiahnutia (napr. „salmonella“, „milk and products thereof“, „plastic fragment“). Použi názov zo zoznamu hazardov v `data/incidents_train.csv`, ak niektorý sedí. Ak nesedí žiadny, napíš nový názov malými písmenami v angličtine a označ stĺpec `nova_trieda` = 1.
2. **hazard-category:** podľa toho, do ktorej kategórie patrí zvolený hazard v train (každý hazard tam patrí do jedinej kategórie). Pri novom hazarde vyber z 10 existujúcich kategórií.
3. **product:** konkrétny stiahnutý produkt čo najbližšie k triedam v train. Ak sedí trieda z train, použi ju presne (aj s veľkosťou písmen). Inak nový názov malými písmenami, jednotné číslo, bez značky a balenia, a `nova_trieda` = 1.
4. **product-category:** jedna z 22 existujúcich kategórií.

## Rozhodovacie pravidlá

- Hodnotí sa **dôvod stiahnutia**, nie všetko, čo text spomína (napr. „swollen cans“ ako prejav kontaminácie → hazard je baktéria, nie chyba obalu).
- **Nedeklarovaný alergén** (alergén v produkte, ktorý nie je na etikete): hazard = alergén, kategória allergens.
- **Nesprávne označenie bez konkrétneho alergénu** (zlý jazyk etikety, chýbajúce údaje, nepravdivé tvrdenie): kategória fraud. [doplniť príklady z train pre konzistentnosť, lebo dataset tu nie je jednotný]
- Viac produktov v jednej správe: anotuj ten, ktorý je v titulku prvý.
- Ak sa nedá rozhodnúť, vyplň `poznamka` a nechaj štítok prázdny; rozhodne osoba 1.

## Postup

- Osoba 2 a osoba 3 anotujú **každá samostatne** všetky správy (najmenej 100 spoločných, ak nebude čas na všetky) vo vlastnom súbore.
- Osoba 1 (autor pravidiel) neanotuje. Spočíta zhodu (`python src/zhoda.py` s rovnakou logikou, po štítkoch), rozhodne nezhody a zapíše dôvody.
- LLM sa na predvyplnenie štítkov nepoužíva.
- Výsledný súbor sa zverejní s licenciou kompatibilnou so zdrojmi, datasheetom (zdroje, obdobie, postup, zhoda anotátorov, známe obmedzenia) a skriptom na spracovanie. Licencia: CC BY-NC-SA 4.0 (ako dataset úlohy) s uvedením zdrojov FSA, FDA a Government of Canada; datasheet je v `docs/etapa2/datasheet_nove_data.md`.

## Zoznam zmien

- 29. 11. 2026 (osoba 1, pri rozhodovaní nezhôd, spresnenie bez zmeny schémy): nedeklarovaný alergén, ktorý je v správe menovaný, má kategóriu allergens aj vtedy, keď je problémom forma označenia („not emphasised“, „not in English“); v train je „not emphasised“ 11× allergens, „not in English“ 4× allergens a 2× fraud. Kategória fraud ostáva pre nesprávne označenie bez menovaného alergénu. Hazard je dôvod stiahnutia, nie prejav (vyduté plechovky pri zvýšenom cíne → heavy metals). Pri produkte sa volí najkonkrétnejšia trieda z train, kategória produktu podľa train. Správa US-gold-star-distribution (sklad s liekmi, kozmetikou aj potravinami, produkt sa nedá určiť) je z E5 vyradená. 14 aktualizácií toho istého hlásenia (napr. UK-FSA-AA-51-2024, 5×) zatiaľ ostáva v dátach.
- 23. 11. 2026 (osoba 3, so súhlasom osoby 1, zmena postupu): pri anotácii B sa štítky predvyplnili pomocou AI (Claude). Kandidátov tried navrhol TF-IDF + LinearSVC natrénovaný na train, Claude z nich vybral štítky a pri nesediacej triede navrhol novú (`nova_trieda` = 1); nejasný produkt ostal prázdny s poznámkou. Anotátorka B skontrolovala všetky štítky návrhu a v odovzdanej verzii nezmenila žiadny štítok. Anotácia A (osoba 2) vznikla bez AI (podľa zápisníka experimentov), preto zhoda A a B meria zhodu človeka s anotáciou predvyplnenou AI. Pravidlo „LLM sa na predvyplnenie štítkov nepoužíva“ preto platí len pre anotáciu A.
