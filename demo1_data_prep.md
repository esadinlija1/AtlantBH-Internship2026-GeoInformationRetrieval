# Demo 1 – Data Preparation (≈ 6 min)

Source key: `extract.py` = `src/geoir/data/extract.py`; `eda` = `notebooks/eda.ipynb`; `prep` = `notebooks/embedding_data_preparation.ipynb`. Cell numbers are 0-based positions in the notebook (markdown cells count).
**[computed]** means the number is not in a saved output. I computed it read-only from files in `data/`, and the code is in the appendix.

---

## 1. Data acquisition (technical) – 1 slide

### Slide 1 – From OpenStreetMap to a POI table

- Geofabrik Bosnia-Herzegovina extract, OSM PBF, 162 MB, md5-verified [extract.py: `PBF_URL`, `ensure_data`, `md5_of`]
- Loaded with pyrosm `OSM.get_pois()`, which returns nodes, ways and relations [extract.py: `__main__`]
- Default filter `amenity` / `shop` / `tourism` → 43,865 POIs × 87 columns [`data/interim/pois.parquet`; eda cell 8]
- 27,017 nodes, 16,726 ways, 122 relations; columns: id, lat/lon, geometry, tags [computed: default `get_pois()`; eda cell 9]
- Search dataset uses extended filter: 13 keys + 15 extra tags → 44,238 × 124 [prep cells 1–2]

**Speaker notes:** The raw source is the daily Geofabrik OSM extract for BiH, downloaded once and checksum-verified, so every run starts from the same bytes. pyrosm turns the binary PBF into a GeoDataFrame: frequent tags become columns, the rest stay in a JSON `tags` column, and areas keep their polygon geometry. EDA showed that the default filter brings in noise (6,120 parking lots, 1,808 benches) and misses natural and historic sites, so the search dataset uses a hand-curated filter.

---

## 2. Data insights (business stakeholders) – 2 slides

### Slide 2a – What is on the map

- Nature and faith lead: 6,276 mountain peaks, 3,740 places of worship → tourism and hiking queries are well covered [computed: `pois_v2.parquet`, category counts]
- 5,230 cafés, restaurants and bars → the everyday "where to eat" questions have data [computed: `pois_v2.parquet`]
- 26,707 places in the Federation, 16,049 in RS, 792 in Brčko → nationwide coverage [computed: `pois_v2.parquet`, entity]

**Chart (none exists, eda.ipynb has no plots):** a horizontal bar chart of the top 12 place types, plus a map of all POIs coloured by entity. Data: `pois_v2.parquet`, columns `primary_category`, `entity`, `lat`, `lon`.

**Speaker notes:** Before tuning search, we looked at what people can actually find. The map is rich in mountains, religious sites and hospitality, which suits a tourism use case well. Coverage spans the whole country, but most data is in the Federation, simply because more volunteers map there.

### Slide 2b – How complete is the information

- 7 in 10 places have a name (30,831 of 44,238) → unnamed ones found by type and location only [eda cell 14]
- Only 1 in 10 lists opening hours (4,181; 9.5%) → "open now" rarely answerable [eda cell 14]
- Street address on 18% (7,902), phone on 8% (3,472) → location must come from map position [eda cell 14]
- Quality varies by region: opening hours 29.8% in Brčko, 7.8% in the Federation [computed: `pois_v2.parquet`, by entity]
- Two alphabets: 794 names Cyrillic-only, 7,355 descriptions mix scripts → search must handle both [computed: `pois_v2.parquet`]

**Chart (none exists):** a "completeness" bar chart showing % of places with name, opening hours, street address, phone and website (from eda cell 14: 69.7 / 9.5 / 17.9 / 7.8 / 6.9). As a second panel, show opening-hours % per entity.

**Speaker notes:** OpenStreetMap is volunteer data, so it is wide but shallow: almost everything has a location, but few places have hours or contact details. This shapes the product. Questions about type and place are reliable, while questions about time or contact details often will not have an answer. Because Serbian place names appear in Cyrillic, the system has to treat "Јањач" and "Janjač" as the same place.

---

## 3. Preparation pipeline (technical) – 2 slides

### Slide 3a – Deduplication: 44,238 → 44,149 rows

- Same geometry (normalised WKB) and identical content → keep one: 44,238 → 44,229 [prep cell 6]
- Same geometry, compatible after Cyrillic→Latin and casefold → merge: → 44,228 (Јањач/Janjač) [prep cell 8]
- Point inside polygon, same name and category → merge into point: → 44,177 [prep cell 10]
- Wikidata ≤1 km, point ≤25 m from polygon, shared contact ≤50 m → 44,149 [prep cells 12, 14, 16]
- Near-duplicates within 10 m: 56 pairs reported, none dropped [prep cell 18]

**Speaker notes:** The EDA compared lat/lon and found only 22 rows sharing a coordinate, but 30% of rows are polygons without lat/lon, so the pipeline compares geometry instead. The common OSM duplicate is the same place mapped once as a pin and once as a building outline. That is why steps 3–6 require the same name and category, not just proximity. Every merge fills the missing attributes of the kept row and records the absorbed ids in `merged_ids`, 89 ids in total [computed].

### Slide 3b – From attributes to `nlp_text` and embeddings

- Attribute dict per row: JSON tags + filled columns, minus OSM metadata [prep cell 22]
- 13,175 polygons/lines → `representative_point()`; 0 rows without lat/lon [prep cell 24]
- Admin enrichment from PBF boundaries; 97.3% of rows get a city [prep cells 26–28]
- `nlp_text`: name, aliases, category, key tags, yes-tags, address; 124 → 25 columns [prep cell 32]
- Full address appended (43,548 rows), then e5-base embeddings: 44,149 × 768 [prep cells 43, 45]

**Speaker notes:** No tokenisation or stemming happens here, because the multilingual model needs natural text, so the pipeline only chooses which fields to keep and in what order. Admin names are converted to Latin script, and city comes from the OSM tag for 6,444 rows and a spatial join for 36,513, leaving 1,192 without one [prep cell 28]. Each text gets the `passage:` prefix that e5 requires, and vectors are L2-normalised so cosine similarity becomes a dot product.

### One real record before → after (id 9528389217)

**Before**: raw pyrosm row, 22 of 124 columns filled [computed: extended-filter read; the cleaned version is shown in prep cell 41]
```
name: CoCo Fresh Tea & Juice   amenity: cafe   cuisine: bubble_tea   brand: CoCo
addr:street: Bulevar vojvode Stepe Stepanovića   addr:housenumber: 177
addr:postcode: 78000   addr:city: Banja Luka   opening_hours: Mo-Su 07:00-23:00
phone: +387 66 750 345   outdoor_seating: yes   internet_access: wlan
tags: {"branch":"Loco bar","brand:wikidata":"Q65084369","contact:instagram":"coco_loco_bl",
       "short_name":"CoCo","takeaway":"yes"}
geometry: POINT (17.2062745 44.7661232)   version: 8   osm_type: node
```
**After**: row in `pois_v2.parquet` [prep cell 41; `nlp_text` as on disk now, after cell 43]
```
primary_name: CoCo Fresh Tea & Juice    aliases: [CoCo]    primary_category: cafe (amenity)
address: Bulevar vojvode Stepe Stepanovića 177, Banja Luka, 78000
city: Banja Luka (osm)   entity: Republika Srpska   opening_hours: Mo-Su 07:00-23:00
contact: {"phones": ["+387 66 750 345"], "instagram": "coco_loco_bl"}
filters: {"takeaway": "yes", "outdoor_seating": "yes"}
nlp_text: CoCo Fresh Tea & Juice, CoCo, cafe, bubble tea, takeaway, outdoor seating,
          Bulevar vojvode Stepe Stepanovića 177, Banja Luka, 78000, Republika Srpska
```
In the last step, `"passage: " + nlp_text` is turned into a 768-dimension unit vector. Note that `internet_access: wlan` and `branch` are lost along the way (see the issues section).

### Pipeline diagram

```
bih.osm.pbf (Geofabrik, 162 MB, md5 OK)
   │  pyrosm get_pois(extended filter, 15 extra tags)
   ▼
44,238 rows × 124 cols ── 30,990 points / 13,248 polygons+lines
   │  1.1 exact dup (geom+content) ............ −9  → 44,229
   │  1.2 compatible dup (Cyr→Lat) ............ −1  → 44,228
   │  1.3 point-in-polygon, name+cat .......... −51 → 44,177
   │  1.4 shared wikidata ≤1 km ............... −8  → 44,169
   │  1.5 point ≤25 m from polygon ............ −10 → 44,159
   │  1.6 shared phone/web ≤50 m .............. −10 → 44,149
   │  1.7 near-dups ≤10 m ..... 56 pairs, review only
   ▼
44,149 rows
   │  2.1 attrs dict   2.2 representative point   2.3 admin sjoin (5 levels) + Latin names
   │  2.4 structured fields   2.5 nlp_text
   ▼
gdf_v2: 44,149 × 25  (nlp_text median 7 words)
   │  3.2 append full address (43,548 rows changed; median 12 words)  → pois_v2.parquet
   │  3.3 multilingual-e5-base, "passage: " prefix, L2-norm
   ▼
pois_v2_embeddings.npy: 44,149 × 768
```

---

## Issues to check before the demo

### A. Mismatches between the three files

1. **extract.py is broken as committed.** It calls `get_pois(custom_filter=[])`, and I verified that pyrosm returns `None` for that, so `len(gdf)` raises an error. It also writes `pois2.parquet`, which doesn't exist. The `pois.parquet` on disk came from the earlier `get_pois()` version (commit `82ac254` changed both lines). I re-ran the default read and the ids match exactly.
2. **Three different datasets.** extract.py / eda cells 0–9 use the default filter (43,865 × 87). eda cells 12–30 and prep use the extended filter (44,238 × 124). Slide 2 findings that come from eda cell 0 (e.g. names 54.1%) do not match the dataset that gets searched (69.7%), so I used the cell 14 numbers.
3. **Different filters change the content a lot.** The default set has 6,120 `parking` and 1,808 `bench` rows [computed]. The extended set drops these and adds 7,842 `natural` and 3,627 `leisure` rows. Nobody has compared the two sets row by row.
4. **Duplicate counts differ.** EDA: 22 rows at 11 coordinates (cell 20). Prep: 24 rows in 12 geometry groups (cell 4), and 89 rows removed in total. Say why on slide 3a.
5. **The extracted-and-loaded code is duplicated.** The filter dict and the parse/attrs helpers are copied into eda cells 0 and 12, prep cell 1 and `data_cleaning_demo`. Only `geoir.utils` is shared, and eda cell 0 has its own `attrs()` with different empty-value rules.
6. **`match_check` column.** It appears in eda cells 22, 28 and 29 (126 columns) and in prep's `META`, but no cell creates it, and the column lists in eda cell 13 and prep cell 2 (124) don't have it.

### B. Stale or out-of-order outputs

1. **eda.ipynb comes from at least two kernel sessions.** Cells 0–9 have exec 1–14 (default dataset), cell 12 has exec 2, cell 30 has exec 5, and cells 13–29 have exec 21–59 (extended dataset). Cell 2 needs `gdf["attrs"]`, which the extended gdf lacks, so **Run All would fail**. Cell 15 has exec `None` but still shows a stale output.
2. **prep cell 37 has exec `None`** but shows "Saved …" plus an empty error output. Cells 39–45 restart at exec 1, which means a new kernel.
3. **prep cell 41 shows the old `nlp_text`** (without "Republika Srpska"). It was loaded in cell 39, before cell 43 overwrote the parquet. The file on disk differs from what is displayed.
4. **prep cell 43 overwrites `pois_v2.parquet` in place.** Re-running Section 2 → 3 gives text without canton/entity unless 3.2 runs again. The fix is to move the full address into `nlp_text_of`.
5. **`poi_embeddings.npy` is mismatched with `pois_clean.parquet`.** I re-encoded 5 rows: the file matches the pre-3.2 **V2** text (cosine 0.94–1.00), not the V1 `pois_clean` text (0.87–0.95). `embedding_retrieval_prototype` sections 1–7 load `pois_clean.parquet` + `poi_embeddings.npy`, so they pair V1 rows with V2 vectors. The row order is the same, so the length assert passes silently.
6. Prep cell 16 markdown says "one phone number is shared by 123 rows", but no saved output shows this.

### C. Questions your mentor may ask

- **Which row survives a merge?** The highest `version`, then the newest `timestamp`. Version counts edits, not quality.
- **Loose merges in 1.6:** "Heart of the nature by Armin" / "Armin", "Kulin Dvor - ljetna bašta" / "Kulin Dvor" (44 m), "Don Sergio Pasticceria" / "Don Sergio" (cell 16). 1.4 also merges two spring nodes 576 m apart (cell 12).
- **Unresolved review queues:** 56 near-duplicate pairs (incl. real ones: Bijeli vrh at 0.4 m, UniCredit at 1.4 m), 7 ambiguous plus 57 same-name/different-category pairs in `pip_review` (cells 10, 18).
- **Missing values are kept, not imputed.** 13,402 unnamed POIs remain [computed], e.g. 1,713 places of worship and 1,398 peaks. Their text is only "bar, Šarinci, Grad Prnjavor". 1,192 rows have no city and 601 have no entity [computed].
- **City labels are inconsistent.** The OSM tag gives "Banja Luka" (1,713 rows), the spatial join gives "Grad Banja Luka" (2,197). There are 505 distinct `city` values [computed], so city filters and facets split the same city.
- **Low admin match rates:** municipality 50.6%, city unit 58.0%, canton 60.5% (cantons only exist in FBiH). Overlapping polygons keep the first one arbitrarily (cell 26).
- **Mixed languages:** categories are English OSM codes ("place of worship"), while names are BHS. V2 has no BHS category labels (V1 had "cafe / kafić"), so a query like "kafić" relies fully on the model. All `name:*` keys become aliases, including e.g. `name:uk` (ARIA has one).
- **Cyrillic/Latin:** admin names are transliterated, but POI names and aliases keep the original script, and 7,355 texts contain Cyrillic [computed]. The dedup Cyr→Lat map covers Serbian letters only. V2 doesn't apply Unicode NFC (the lexical `tidy()` does).
- **Lost information:** only `yes`/`no` values become filters, so `internet_access=wlan` is dropped (see the CoCo record). `branch` is ignored too. 330 different yes-keys become words like "payment cash" (cell 32).

### D. Demo 1 requirements status

None of these are in the three demo files: prep Section 2 is explicitly "no linguistic preprocessing" (cell 21). They are all in `notebooks/lexical_retrieval_baseline.ipynb`, which runs on **`pois_clean.parquet` (V1 text)**, not `pois_v2`.

| Requirement | Status | Where |
|---|---|---|
| Text normalisation | **Partial** | lexical cell 10 `tidy` (NFC, mixed-script fix, quotes) + `translit` + lowercase. V2 `nlp_text` only transliterates admin names (prep cell 27). Lexical cell 9 says "we deliberately do not transliterate", but cell 16 does `translit`, so fix the text or the code. |
| Tokeniser | Done | lexical cell 10, regex `[^\W_]+`, `wi-fi`→`wifi` |
| Custom stopwords keeping spatial/temporal prepositions | Done | lexical cell 13: 122 stopwords, 34 protected (`u, na, kod, blizu, near, before…`) |
| Lemmatisation | Done | lexical cell 16, simplemma `("hbs","en")` + `LEMMA_FIX` |
| Bag-of-Words | Done | lexical cell 22, `CountVectorizer`, 26,972 terms |
| TF-IDF | Done | lexical cell 22, `TfidfVectorizer` |
| n-grams | Done (BoW/TF-IDF) | `ngram_range=(1, 2)`: 9,795 unigrams + 17,177 bigrams. BM25 uses unigrams only. |

If the demo shows the NLP pipeline, add a slide for it (it isn't in the 6 data-prep minutes), or state clearly that the lexical baselines use V1 text.

---

## Appendix – how the [computed] numbers were produced (read-only)

```python
import re, pandas as pd, geopandas as gpd
from pyrosm import OSM
v = gpd.read_parquet("data/processed/pois_v2.parquet")
v["primary_category"].value_counts().head(12)                       # peaks 6,276, place_of_worship 3,740
food = {"restaurant","cafe","fast_food","bar","pub","nightclub","food_court","ice_cream","biergarten"}
v["primary_category"].isin(food).sum()                              # 5,230
v["entity"].value_counts(dropna=False)                              # 26,707 / 16,049 / 792 / NaN 601
v.groupby("entity")["opening_hours"].apply(lambda s: s.notna().mean())  # Brčko 0.298, FBiH 0.078
CYR = re.compile(r"[Ѐ-ӿ]")
v["primary_name"].dropna().str.contains(CYR).sum(), v["nlp_text"].str.contains(CYR).sum()  # 794, 7,355
v["primary_name"].isna().sum(), v["city"].notna().mean(), v["city"].nunique()               # 13,402, 0.973, 505
v["merged_ids"].map(len).sum()                                      # 89
p = pd.read_parquet("data/interim/pois.parquet"); p["amenity"].value_counts().head()       # parking 6,120, bench 1,808
d = OSM("data/raw/bih.osm.pbf").get_pois(); d["osm_type"].value_counts()                   # 27,017 / 16,726 / 122
OSM("data/raw/bih.osm.pbf").get_pois(custom_filter=[])              # -> None
```
