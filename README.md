# GeoIR

Information retrieval over geospatial data: OpenStreetMap (OSM) points of interest (POIs) for Bosnia and Herzegovina.
The project prepares the data for embedding-based search. Currently implemented: POI extraction from the Geofabrik PBF file and exploratory analysis of POI attributes.

## Prerequisites

Install [`uv`](https://docs.astral.sh/uv/):

Linux/macOS:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Close and reopen the terminal, then verify:

```bash
uv --version
```

If you still get "command not found":

- Linux/macOS: add `$HOME/.local/bin` to `PATH`, e.g. `source $HOME/.local/bin/env`.
- Windows: check that `%USERPROFILE%\.local\bin` is in `PATH`.

uv downloads Python 3.11 by itself if it is missing. The system Python is irrelevant for this project.

## Environment setup

From the project root:

```bash
uv python pin 3.11
uv sync
```

`uv sync` installs the dependencies listed in `pyproject.toml` at the versions locked in `uv.lock`, including the `dev` group (`jupyterlab`, `ipykernel`).

Python 3.11 is used because `pyrosm` may fail to install on newer versions (3.12+). `uv.lock` is meant to be committed for reproducibility.

### How the environment was created (for reference only; not needed after cloning)

```bash
uv init --package --python 3.11
uv add pyrosm pandas numpy pyarrow
uv add sentence-transformers
uv add --dev jupyterlab ipykernel
```

`--package` matches the existing layout (`src/geoir/`, `[build-system]` and `[project.scripts]` in `pyproject.toml`).

### Jupyter kernel

Register the project environment as a Jupyter kernel:

```bash
uv run python -m ipykernel install --user --name geo-ir --display-name "geo-ir"
```

### Installation check

`geopandas` and `shapely` are not listed directly in `pyproject.toml`. They are installed as dependencies of `pyrosm`.

```bash
uv run python -c "import pyrosm, geopandas, shapely; print(pyrosm.__version__, geopandas.__version__, shapely.__version__)"
```

### Launch Jupyter

```bash
uv run jupyter lab
```

If a notebook in VS Code uses the wrong kernel (e.g. Julia), select the `geo-ir` kernel or the interpreter in `.venv`.

## Data

Source: Geofabrik, <https://download.geofabrik.de/europe/bosnia-herzegovina-latest.osm.pbf>

The extraction script (`src/geoir/data/extract.py`) handles the download itself:

1. It creates `data/raw` and `data/interim` if they do not exist.
2. If `data/raw/bih.osm.pbf` does not exist, it downloads the PBF and its `.md5` file (to `data/raw/bih.osm.pbf.md5`). Each file is first downloaded to a `.part` file and renamed only when the download finishes.
3. If `data/raw/bih.osm.pbf.md5` exists, it computes the md5 of the PBF and compares it with the expected value. If they do not match, it stops with an error (the message is in Bosnian).

The PBF is downloaded only when it is missing. If the PBF exists but the `.md5` file does not, the md5 check is skipped.

### Manual download (alternative)

Linux/macOS:

```bash
mkdir -p data/raw data/interim
wget -O data/raw/bih.osm.pbf https://download.geofabrik.de/europe/bosnia-herzegovina-latest.osm.pbf
wget -O data/raw/bih.osm.pbf.md5 https://download.geofabrik.de/europe/bosnia-herzegovina-latest.osm.pbf.md5
md5sum data/raw/bih.osm.pbf
cat data/raw/bih.osm.pbf.md5
```

Windows (PowerShell):

```powershell
New-Item -ItemType Directory -Force data\raw, data\interim
Invoke-WebRequest https://download.geofabrik.de/europe/bosnia-herzegovina-latest.osm.pbf -OutFile data\raw\bih.osm.pbf
Invoke-WebRequest https://download.geofabrik.de/europe/bosnia-herzegovina-latest.osm.pbf.md5 -OutFile data\raw\bih.osm.pbf.md5
(Get-FileHash data\raw\bih.osm.pbf -Algorithm MD5).Hash.ToLower()
Get-Content data\raw\bih.osm.pbf.md5
```

The two hashes must be identical. In Windows PowerShell 5, `&&` does not work. Run the commands one per line or separate them with `;`.

### Notes

- `latest` is a moving snapshot. The POI count and the md5 change when Geofabrik refreshes the file. If the md5 check fails after a refresh, delete the files in `data/raw` and rerun the script.
- An incomplete download of the PBF can still be read and gives a different POI count without any error. This is why the script downloads to a `.part` file and verifies the md5.
- `data/` and `.venv/` are in `.gitignore` and are not committed.

## Project structure

```
GeoIR/
├── .gitignore
├── .python-version
├── README.md
├── pyproject.toml
├── uv.lock
├── data/                      # not committed
│   ├── raw/                   # bih.osm.pbf, bih.osm.pbf.md5
│   └── interim/
│       └── pois.parquet
├── notebooks/
│   └── eda.ipynb
└── src/
    └── geoir/
        ├── __init__.py
        └── data/
            └── extract.py
```

- `.gitignore`: ignores Python build artifacts, `.venv/` and `/data/`.
- `.python-version`: pins Python 3.11 for uv.
- `pyproject.toml`: project metadata, runtime dependencies (`numpy`, `pandas`, `pyarrow`, `pyrosm`, `sentence-transformers`), the `dev` group (`ipykernel`, `jupyterlab`) and the `uv_build` build backend.
- `uv.lock`: exact locked versions of all dependencies.
- `data/raw/`: the downloaded PBF and its md5 file.
- `data/interim/`: intermediate outputs. Currently only `pois.parquet`.
- `src/geoir/__init__.py`: defines `main()`, which only prints `Hello from geoir!`. It is exposed as the `geoir` command via `[project.scripts]`. This is the uv template placeholder. TODO: purpose not defined yet.
- `src/geoir/data/extract.py`: downloads and verifies the PBF, then extracts the POIs.
- `notebooks/eda.ipynb`: exploratory analysis of POI attributes.

### `src/geoir/data/extract.py`

- **Input:** `data/raw/bih.osm.pbf`, downloaded automatically if missing.
- **Output:** `data/interim/pois_extended.parquet`, a GeoDataFrame from `pyrosm.OSM(...).get_pois()` with the project's category filter (`CUSTOM_FILTER`) and extra attributes (`EXTRA_ATTRIBUTES`). It also prints the POI count, the counts per `osm_type` and the bounding box.
- **Output:** `data/interim/boundaries.parquet`, the administrative boundaries (`get_boundaries(boundary_type="administrative")`, all admin levels), used by `prepare.py` for the location columns.
- `data/interim/pois.parquet` (default pyrosm filter, used by `eda.ipynb`) is no longer written by this script.
- **Run** from the project root, because the paths are relative to the current directory:

  Windows (PowerShell):

  ```powershell
  uv run python src\geoir\data\extract.py
  ```

  Linux/macOS:

  ```bash
  uv run python src/geoir/data/extract.py
  ```

### `src/geoir/data/dedup.py`

- **Input:** `data/interim/pois_extended.parquet` from `extract.py`.
- **Output:** `data/interim/pois_dedup.parquet`, the same columns without duplicates, plus `merged_ids` (ids merged into each row). With `--reports <folder>` it also writes one CSV per step (merges and pairs for review).
- **What it does:** steps 1.1-1.7 of `embedding_data_preparation.ipynb`: same geometry with identical or compatible content, point inside or near a polygon with the same name and category, shared `wikidata` id, shared phone/website, and a report of near-duplicates (nothing dropped).
- **Run** from the project root:

  ```bash
  uv run python -m geoir.data.dedup
  ```

### `src/geoir/data/prepare.py`

- **Input:** `data/interim/pois_dedup.parquet` from `dedup.py` and `data/interim/boundaries.parquet` from `extract.py`.
- **Output:** one dataset version `<ver>` in `data/processed/` (`--version v4`; by default the next unused `vN`). An existing version is not overwritten without `--overwrite`.
  - `pois_<ver>.parquet`: the search table;
  - `pois_<ver>_embeddings.npy`: one `intfloat/multilingual-e5-base` vector of `nlp_text` per row, same row order, without the e5 `passage: ` prefix (`--no-embeddings` skips it);
  - `pois_<ver>_bm25.pkl`: BM25 index over `nlp_text` (tokens, idf, document lengths, average length, POI ids), tokenized with `geoir.query.normalize.tokenize_for_bm25`, the same tokenizer as queries (`--no-bm25` skips it);
  - `pois_<ver>.manifest.json`: version, time, model, `use_prefix: false`, row count, filter keys, and sha256 of the inputs and outputs. It is written last, so a version with a manifest is complete.
- **What it does:** section 2 of `embedding_data_preparation.ipynb`, with these changes from `pois_v2`:
  - location only in columns: `entity`, `canton` and `city` (OSM `addr:city` when present, otherwise the admin unit that contains the POI; `city_source` says which). City names are cleaned to the gazetteer's canonical names: no `Grad`/`Općina`/`Opština` prefix, no `(RS)`/`(FBiH)`, one spelling per place, and the municipalities of Grad Sarajevo / Grad Istočno Sarajevo become the city, so the retriever's city filter matches every POI of a recognized city. No address or admin names in `nlp_text`;
  - `filters` is a JSON object with every attribute tag whose value is yes/no or an OSM refinement of it (`internet_access=wlan`, `smoking=outside`, `wheelchair=limited`, `takeaway=only`, `access=customers`, ...), plus `cuisine`, `religion`, `denomination`, `sport`, `clothes`, `memorial`, `historic:period` and `museum` as lists of lowercase values (`"cuisine": ["pizza", "italian"]`);
  - `nlp_text` (name, aliases, categories, key tags, positive features) is normalized with `geoir.query.normalize.normalize_query`, the same normalization as queries;
  - each OSM category also gets its Bosnian/Croatian/Serbian words from the fixed dictionary `src/geoir/resources/category_labels_bs.json` (`amenity=cafe` → kafić, kafana, …; `amenity=place_of_worship & religion=muslim` → džamija). Edit that file to add or change translations; a new version records its sha256 in the manifest;
  - aliases (`name:*`, `alt_name`, …) are kept only in Latin script: Cyrillic, Arabic, Chinese, … translations are dropped.
- **BM25 tokens** (`tokenize_for_bm25`, documents and queries alike): normalized, folded, then lemmatized by `geoir.query.lemmatize`. Words of the category dictionary and all their case forms map to their base form (kafića → kafić); other words use simplemma's Serbo-Croatian dictionary (restoranu → restoran); English OSM words (place, cafe, fuel) are left alone. It works on folded text, so a query with or without diacritics gives the same tokens.
- **Run** from the project root (the embeddings take a while on CPU):

  ```bash
  uv run python -m geoir.data.prepare
  ```

### `src/geoir/retrieval/` (`encoder.py`, `retrieval.py`)

- **Input:** a dataset version from `prepare.py` (`GeoRetriever.from_version("v4")`, or the latest one by default), or a loaded DataFrame and array. The query encoder follows the manifest: no `query: ` prefix for new versions, the prefix for v2/v3, which have no manifest.
- **What it does:** `GeoRetriever.search(query, mode="bm25" | "semantic" | "hybrid", top_k=10, alpha=0.7)` parses the query (`geoir.query`), keeps the POIs of the recognized city (all POIs if none has it), counts how many of the parsed filters each POI satisfies, and scores the residual text with e5 cosine ("query: " prefix), BM25 over the folded `nlp_text` (k1=1.5, b=0.75), or `alpha * cosine + (1 - alpha) * BM25` scaled to [0, 1]. Results are ranked by matched filters first, then by score. The model is loaded on the first semantic search only.
- **Use** from Python or a notebook:

  ```python
  from geoir.retrieval import GeoRetriever
  retriever = GeoRetriever.from_version()
  retriever.search("kafić sa baštom u Mostaru", mode="hybrid").hits
  ```

### `src/geoir/eval/` (`metrics.py`, `evaluate.py`)

- **Input:** a query file in `data/eval/` (a JSON list with `query` and `relevant_ids` or `expected_ids`; optional `category`/`type` and `tags`).
- **Output:** printed tables; with `--out-json`, the full report (summary, slices, per-query rows).
- **What it does:** Hit, P, Recall, MRR and NDCG at each k, plus latency. A result counts as relevant if its id or any of its `merged_ids` is labelled relevant. Slices: with/without city, with/without filters, per category and tag.
- **Run:**

  ```bash
  uv run python -m geoir.eval.evaluate --queries data/eval/dev_queries.json --mode all            # latest version
  uv run python -m geoir.eval.evaluate --queries data/eval/dev_queries.json --version v4 --mode bm25
  ```

### `src/geoir/db/` (`schema.py`, `ingest.py`, `repository.py`)

- **Input:** a dataset version from `prepare.py` (`pois_<version>.parquet`, optional `_embeddings.npy` and `.manifest.json`) and a PostgreSQL 17 + PostGIS + pgvector database (`docker-compose.yml`).
- **What it does:** loads the version into `public.pois_<version>` with a binary `COPY` (JSON columns as `JSONB`, `aliases`/`merged_ids` as arrays, geometry as `GEOMETRY(Geometry, 4326)`, embedding as `VECTOR(D)`), builds the B-tree, GIN, GiST and HNSW indexes, records it in `public.dataset_versions` and, when activated, points the `public.pois_active` view at it. All of this happens in one transaction. `PostgresPoiRepository.search_candidates(city, query_embedding, limit)` returns candidate rows with cosine `similarity`, in the column layout `GeoRetriever` uses.
- **Run:**

  ```bash
  cp .env.example .env                       # optional; the defaults match docker-compose.yml
  docker compose up -d --build geoir-db      # wait until `docker compose ps` shows "healthy"
  uv run python -m geoir.db.ingest --version v3 --activate --replace
  uv run pytest tests/db/test_smoke.py -s    # connection, ingest, active version
  ```

### `notebooks/eda.ipynb`

- **Input:** `../data/interim/pois.parquet`. The path is relative to `notebooks/`, so the notebook must run with `notebooks/` as its working directory (the default in Jupyter and VS Code).
- **Output:** printed tables only. No files are written.
- **What it does:**
  1. Merges each POI's `tags` (JSON) and non-empty columns into one attribute dict. Technical columns (`id`, `version`, `timestamp`, `geometry`, `lon`, `lat`, etc.) are skipped. It then builds a table of every attribute key with its count, coverage (%) and number of unique values.
  2. Shows the 25 most common `amenity` values.
  3. Shows how many key–value pairs are kept, and how many rows have no attributes left, when only the top-k most frequent keys are kept.
  4. Greedily picks descriptive keys that together cover the most POIs. Identifier and contact keys (`phone`, `website`, `email`, etc.) are excluded.
- **Run:** open it in Jupyter Lab (`uv run jupyter lab`) or VS Code with the `geo-ir` kernel, or run it headless:

  ```bash
  uv run jupyter nbconvert --to notebook --execute --inplace notebooks/eda.ipynb
  ```

## Pipeline / execution order

1. `uv sync`
2. `uv run python src/geoir/data/extract.py`: download the PBF, verify the md5 and write `data/interim/pois_extended.parquet` and `data/interim/boundaries.parquet`.
3. `uv run python -m geoir.data.dedup`: remove duplicates and write `data/interim/pois_dedup.parquet`.
4. `uv run python -m geoir.data.prepare`: build the next dataset version (`pois_vN.*`) in `data/processed`.
5. `uv run python -m geoir.eval.evaluate --mode all`: evaluate bm25, semantic and hybrid retrieval.
6. `notebooks/eda.ipynb`: attribute analysis.

Tests: `uv run pytest` (query parser in `tests/query`, data pipeline in `tests/data`, retrieval in `tests/retrieval`, evaluation in `tests/eval`).

## Planned steps (not implemented)

None of the following exists in the code yet:

- Attribute normalization / selection of the final key set.
- Text generation from POI attributes.
- Storage and search in PostgreSQL with pgvector/PostGIS.

## Git

The repository has no commits yet.

To be committed: `.gitignore`, `.python-version`, `pyproject.toml`, `uv.lock`, `README.md`, `src/`, `notebooks/`.

Not committed (in `.gitignore`): `.venv/`, `data/`, `__pycache__/`, build artifacts.

Notebook outputs are currently saved in the `.ipynb` file. `nbstripout` is not set up. TODO: decide whether to add it (`uv add --dev nbstripout`, then `uv run nbstripout --install`) so outputs are stripped on commit. `.ipynb_checkpoints/` is not in `.gitignore` yet. TODO: add it.

## Known issues

- **`uv` not found after install:** reopen the terminal, or add `$HOME/.local/bin` (Linux/macOS) or `%USERPROFILE%\.local\bin` (Windows) to `PATH`.
- **Wrong notebook kernel** (e.g. Julia in VS Code): select the `geo-ir` kernel or the `.venv` interpreter.
- **`&&` in PowerShell 5:** not supported. Run the commands on separate lines or use `;`.
- **POI count differs between runs:** either Geofabrik refreshed `latest`, or the PBF is incomplete. Delete `data/raw/*` and rerun the extraction script, which re-downloads the file and verifies the md5.
