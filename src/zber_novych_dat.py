"""Zber novších hlásení o stiahnutí potravín (2023+) pre vlastný dataset (osoba 3).

Zdroje:
  UK  - Food Standards Agency, Food Alerts API (OGL v3)
  US  - FDA, tlačové správy firiem na www.fda.gov (public domain)
  CA  - Government of Canada Recalls and safety alerts, open data (OGL-Canada)

Výstup: CSV so stĺpcami podľa anotačných pravidiel: id, zdroj_url, datum, krajina, title, text

Spustenie (len štandardná knižnica Pythonu 3.8+):
  python src/zber_novych_dat.py --od 2023-01-01 --na-zdroj 100 --vystup data/nove/nove_spravy_raw.csv

Voliteľne vyradí správy, ktorých titulok je aj v pôvodnom train (--train data/incidents_train.csv).
"""
import argparse
import csv
import html
import json
import random
import re
import sys
import time
import urllib.parse
import urllib.request

UA = {"User-Agent": "nlp-course-dataset-collector/1.0"}


def get_json(url, pokusy=3):
    for i in range(pokusy):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:
            print(f"  chyba ({i + 1}/{pokusy}) {url}: {e}", file=sys.stderr)
            time.sleep(2 * (i + 1))
    return None


def cisty(t):
    if t is None:
        return ""
    if isinstance(t, list):
        t = " ".join(cisty(x) for x in t)
    t = html.unescape(str(t))
    t = re.sub(r"<[^>]+>", " ", t)
    return re.sub(r"\s+", " ", t).strip()


# ---------------------------------------------------------------- UK FSA
def zber_fsa(od, n, do="2025-12-31"):
    print("FSA: zoznam upozornení ...")
    zoznam = get_json(f"https://data.food.gov.uk/food-alerts/id?since={od}T00:00:00Z&_limit=2000")
    polozky = (zoznam or {}).get("items", [])
    print(f"  nájdených {len(polozky)}")
    # len 2023–2025, bez FAFA (upozornenia pre úrady, nie pre spotrebiteľov)
    polozky = [i for i in polozky if str(i.get("created", ""))[:10] <= do
               and "-FAFA-" not in str(i.get("notation", ""))]
    print(f"  v rozsahu {od} – {do}: {len(polozky)}")
    random.shuffle(polozky)
    out = []
    for it in polozky:
        if len(out) >= n:
            break
        notation = it.get("notation")
        if not notation:
            continue
        d = get_json(f"https://data.food.gov.uk/food-alerts/id/{notation}")
        d = (d or {}).get("items", d) or {}
        if isinstance(d, list):
            d = d[0] if d else {}
        casti = [d.get("description")]
        for p in d.get("problem", []) or []:
            casti.append(p.get("riskStatement"))
        for p in d.get("productDetails", []) or []:
            casti.append(p.get("productName"))
            casti.append(p.get("productCategory"))
        casti.append(d.get("actionTaken"))
        casti.append(d.get("consumerAdvice"))
        text = cisty([c for c in casti if c])
        title = cisty(d.get("title") or it.get("title"))
        if not title or not text:
            continue
        url = d.get("alertURL")
        if isinstance(url, dict):
            url = url.get("@id")
        out.append({
            "id": f"UK-{notation}",
            "zdroj_url": url or f"https://www.food.gov.uk/news-alerts/alert/{notation.lower()}",
            "datum": str(d.get("created") or it.get("created") or "")[:10],
            "krajina": "uk",
            "title": title,
            "text": text,
        })
        time.sleep(0.3)
    return out


# ---------------------------------------------------------------- US FDA
# Plné tlačové správy firiem ("Company Announcement") z www.fda.gov; openFDA má len krátky dôvod stiahnutia.
FDA_ZOZNAM = ("https://www.fda.gov/datatables/views/ajax?view_name=recall_solr_index"
              "&view_display_id=recall_datatable_block_1&search_api_fulltext="
              "&field_regulated_product_field=All&start={start}&length=500&draw=1")
MESIACE = {m: i + 1 for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july",
                                            "august", "september", "october", "november", "december"])}


def stranka_fda(url):
    """Vráti (dátum zverejnenia FDA, titulok, text oznámenia) alebo None."""
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 " + UA["User-Agent"]})
        with urllib.request.urlopen(req, timeout=60) as r:
            t = r.read().decode("utf-8", "replace")
    except Exception as e:
        print(f"  chyba {url}: {e}", file=sys.stderr)
        return None
    time.sleep(0.5)
    m = re.search(r"<h1[^>]*>(.*?)</h1>", t, re.S)
    title = cisty(m.group(1)) if m else ""
    m = re.search(r"<article.*?</article>", t, re.S)
    t = m.group(0) if m else t
    t = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", t, flags=re.S)
    t = cisty(re.sub(r"<[^>]+>", " ", t))
    datum = ""
    m = re.search(r"FDA Publish Date:\s*([A-Za-z]+) (\d{1,2}), (\d{4})", t)
    if m and m.group(1).lower() in MESIACE:
        datum = f"{m.group(3)}-{MESIACE[m.group(1).lower()]:02d}-{int(m.group(2)):02d}"
    m = re.search(r"Product Description:.*?Company Announcement\s+(.*?)\s*(?:Company Contact Information|Product Photos|Content current as of|$)", t, re.S)
    text = m.group(1).strip() if m else ""
    return datum, title, text


def zber_fda(od, n, do="2025-12-31"):
    print("FDA: zoznam oznámení na www.fda.gov ...")
    riadky = []
    start = 0
    while True:
        req = urllib.request.Request(FDA_ZOZNAM.format(start=start),
                                     headers={"User-Agent": "Mozilla/5.0", "X-Requested-With": "XMLHttpRequest"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                d = json.loads(r.read().decode("utf-8"))
        except Exception as e:
            print(f"  chyba zoznamu: {e}", file=sys.stderr)
            break
        riadky += d.get("data", [])
        start += 500
        if start >= d.get("recordsTotal", 0):
            break
    kandidati = []
    for r in riadky:
        m = re.search(r'datetime="(\d{4}-\d{2}-\d{2})', r[0])
        cesta = re.search(r'href="([^"]+)"', r[1])
        if not m or not cesta or "Food &amp; Beverages" not in r[3]:
            continue
        if od <= m.group(1) <= do:
            kandidati.append((m.group(1), "https://www.fda.gov" + cesta.group(1)))
    print(f"  potravinových oznámení v rozsahu: {len(kandidati)}")
    # vyvážene podľa rokov (2023 má na stránke menej oznámení)
    roky = sorted({k[0][:4] for k in kandidati})
    po_rokoch = {y: [k for k in kandidati if k[0][:4] == y] for y in roky}
    for v in po_rokoch.values():
        random.shuffle(v)
    out = []
    kvota = {y: n // len(roky) + (1 if i < n % len(roky) else 0) for i, y in enumerate(roky)}
    for rnd in range(2):  # 2. kolo dopĺňa, ak niektorý rok nemá dosť platných
        for y in roky:
            while po_rokoch[y] and (sum(o["datum"][:4] == y for o in out) < kvota[y] or rnd == 1) and len(out) < n:
                datum0, url = po_rokoch[y].pop()
                s = stranka_fda(url)
                if not s or not s[1] or len(s[2].split()) < 30:
                    continue
                datum, title, text = s
                out.append({
                    "id": "US-" + url.rstrip("/").rsplit("/", 1)[-1][:60],
                    "zdroj_url": url,
                    "datum": datum or datum0,
                    "krajina": "us",
                    "title": title,
                    "text": text,
                })
    return out


# ---------------------------------------------------------------- Kanada
def zber_kanada(od, n, do="2025-12-31"):
    print("Kanada: open data ...")
    d = get_json("https://recalls-rappels.canada.ca/sites/default/files/opendata-donneesouvertes/HCRSAMOpenData.json")
    if d is None:
        print("  nepodarilo sa stiahnuť; skontroluj adresu na open.canada.ca (Recalls and safety alerts)")
        return []
    if isinstance(d, dict):
        d = next((v for v in d.values() if isinstance(v, list)), [])

    def pole(r, *mena):
        for m in mena:
            for k in r:
                if k.lower().replace(" ", "_") == m:
                    return r[k]
        return ""

    # potravinové stiahnutia vydáva CFIA (kategória "Food" je pri nových záznamoch len pri všeobecných radách)
    potraviny = [r for r in d if str(pole(r, "organization")).upper() == "CFIA"
                 and od <= str(pole(r, "last_updated"))[:10] <= "2026-12-31"]
    print(f"  nájdených {len(potraviny)} potravinových záznamov")
    random.shuffle(potraviny)
    out = []
    for r in potraviny:
        if len(out) >= n:
            break
        title = cisty(pole(r, "title"))
        url = pole(r, "url")
        stranka = stranka_kanada(url) if url else None
        if stranka:
            datum, text = stranka
        else:
            datum = str(pole(r, "last_updated"))[:10]
            text = cisty([pole(r, "product"), pole(r, "issue"), pole(r, "what_you_should_do")])
        if not datum or datum < od or datum > do:
            continue
        if not title:
            continue
        out.append({
            "id": f"CA-{pole(r, 'nid', 'recall_id', 'id')}",
            "zdroj_url": pole(r, "url") or "",
            "datum": datum,
            "krajina": "ca",
            "title": title,
            "text": text or title,
        })
    return out


def stranka_kanada(url):
    """Stiahne stránku hlásenia a vráti (pôvodný dátum zverejnenia, plný text) alebo None."""
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=60) as r:
            t = r.read().decode("utf-8", "replace")
    except Exception as e:
        print(f"  chyba {url}: {e}", file=sys.stderr)
        return None
    time.sleep(0.3)
    m = re.search(r"Original published date:\s*(?:<[^>]+>\s*)*(\d{4}-\d{2}-\d{2})", t)
    datum = m.group(1) if m else ""
    m = re.search(r"<main.*?</main>", t, re.S)
    t = m.group(0) if m else t
    t = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", t, flags=re.S)
    # od "Summary"/"Affected products" po "Additional information" (bez navigácie a kontaktov)
    t = cisty(re.sub(r"<[^>]+>", " ", t))
    m = re.search(r"(Affected products.*?)(?:Additional information|Media and public enquiries|$)", t, re.S)
    text = m.group(1).strip() if m else t
    return datum, text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--od", default="2023-01-01")
    ap.add_argument("--do", default="2025-12-31")
    ap.add_argument("--na-zdroj", type=int, default=100)
    ap.add_argument("--vystup", default="nove_spravy_raw.csv")
    ap.add_argument("--train", default=None, help="cesta k incidents_train.csv na vyradenie duplicít")
    ap.add_argument("--zdroje", default="uk,us,ca", help="ktoré zdroje stiahnuť, napr. us")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    random.seed(a.seed)

    vsetko = []
    funkcie = {"uk": zber_fsa, "us": zber_fda, "ca": zber_kanada}
    for f in (funkcie[z.strip()] for z in a.zdroje.split(",")):
        try:
            casti = f(a.od, a.na_zdroj, a.do)
        except Exception as e:
            print(f"  {f.__name__} zlyhal: {e}", file=sys.stderr)
            casti = []
        print(f"  -> {len(casti)} správ")
        vsetko.extend(casti)

    if a.train:
        with open(a.train, encoding="utf-8") as fh:
            stare = {cisty(r["title"]).lower() for r in csv.DictReader(fh)}
        pred = len(vsetko)
        vsetko = [r for r in vsetko if r["title"].lower() not in stare]
        print(f"vyradených {pred - len(vsetko)} titulkov, ktoré sú v train")

    videne, unik = set(), []
    for r in vsetko:
        k = r["title"].lower()
        if k not in videne:
            videne.add(k)
            unik.append(r)

    with open(a.vystup, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "zdroj_url", "datum", "krajina", "title", "text"])
        w.writeheader()
        w.writerows(unik)
    print(f"Hotovo: {len(unik)} správ -> {a.vystup}")


if __name__ == "__main__":
    main()
