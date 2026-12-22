"""Download and verify the BiH OSM extract, then extract the POIs and administrative boundaries.

    python src/geoir/data/extract.py
    # data/raw/bih.osm.pbf -> data/interim/pois_extended.parquet, boundaries.parquet, places.parquet

The POIs are read with the project's category filter (CUSTOM_FILTER) and extra attributes; they are the input
of `geoir.data.dedup`. The administrative boundaries are the input of the location step in `geoir.data.prepare`.
"""
import hashlib
import urllib.request
from pathlib import Path

from pyrosm import OSM

DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"

PBF_URL = "https://download.geofabrik.de/europe/bosnia-herzegovina-latest.osm.pbf"
PBF_PATH = RAW_DIR / "bih.osm.pbf"
MD5_PATH = RAW_DIR / "bih.osm.pbf.md5"
OUT_PATH = INTERIM_DIR / "pois_extended.parquet"
BOUNDARIES_PATH = INTERIM_DIR / "boundaries.parquet"
PLACES_PATH = INTERIM_DIR / "places.parquet"
# named parts of a town (mostly points in OSM); prepare.py assigns them to POIs as `neighbourhood`
PLACE_VALUES = ["suburb", "neighbourhood", "quarter"]

# categories of the search dataset (the default pyrosm filter brings in parking lots and benches and misses
# natural and historic sites; see eda.ipynb)
CUSTOM_FILTER = {
    "amenity": [
        "restaurant", "cafe", "fast_food", "bar", "pub", "nightclub",
        "food_court", "ice_cream", "biergarten",
        "bank", "atm", "bureau_de_change", "post_office", "fuel",
        "car_wash", "car_rental", "charging_station",
        "pharmacy", "hospital", "clinic", "doctors", "dentist", "veterinary",
        "school", "university", "college", "kindergarten", "library",
        "place_of_worship", "townhall", "community_centre", "courthouse",
        "cinema", "theatre", "arts_centre", "casino", "events_venue",
        "marketplace",
        "bus_station", "taxi", "police", "fire_station", "social_facility",
    ],
    "shop": True,
    "tourism": [
        "hotel", "hostel", "motel", "guest_house", "apartment", "camp_site",
        "caravan_site", "chalet", "wilderness_hut", "alpine_hut",
        "museum", "gallery", "attraction", "viewpoint", "theme_park", "zoo",
        "aquarium", "picnic_site",
    ],
    "leisure": [
        "park", "garden", "playground", "dog_park", "nature_reserve",
        "sports_centre", "fitness_centre", "swimming_pool", "stadium",
        "bowling_alley", "water_park", "golf_course", "ice_rink", "marina",
    ],
    "historic": ["castle", "fort", "monument", "memorial", "archaeological_site"],
    "healthcare": ["laboratory", "physiotherapist", "hospice", "alternative"],
    "office": ["company", "government", "estate_agent", "lawyer", "insurance",
               "telecommunication", "accountant", "architect", "ngo",
               "employment_agency", "tax_advisor"],
    "craft": ["tailor", "shoemaker", "carpenter", "electrician", "photographer"],
    "natural": ["peak", "spring", "cave_entrance"],
    "waterway": ["waterfall"],
    "public_transport": ["station"],
    "railway": ["station", "halt"],
    "aeroway": ["aerodrome", "terminal"],
}
# tags that become their own columns instead of staying in the `tags` JSON
EXTRA_ATTRIBUTES = ["ruins", "religion", "denomination", "cuisine", "brand", "operator",
                    "opening_hours", "name:en", "alt_name", "addr:street",
                    "addr:housenumber", "addr:city", "wheelchair", "website", "phone"]


def md5_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")   # nepotpun download nikad ne završi pod pravim imenom
    print(f"Skidam {url}")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)


def ensure_data() -> None:
    # 1. struktura foldera
    for d in (RAW_DIR, INTERIM_DIR):
        if not d.exists():
            print(f"Kreiram {d}")
            d.mkdir(parents=True, exist_ok=True)

    # 2. PBF fajl
    if not PBF_PATH.exists():
        download(PBF_URL, PBF_PATH)
        download(PBF_URL + ".md5", MD5_PATH)

    # 3. provjera integriteta
    if MD5_PATH.exists():
        expected = MD5_PATH.read_text().split()[0].lower()
        actual = md5_of(PBF_PATH)
        if actual != expected:
            raise RuntimeError(
                f"md5 se ne poklapa (očekivano {expected}, dobijeno {actual}). "
                f"Obriši {PBF_PATH} i pokreni ponovo."
            )
        print("md5 OK")


def extract_pois(osm: OSM):
    """POIs from the PBF with the project's category filter and extra attributes."""
    return osm.get_pois(custom_filter=CUSTOM_FILTER, extra_attributes=EXTRA_ATTRIBUTES)


def extract_boundaries(osm: OSM):
    """Administrative boundaries (all admin levels) from the PBF."""
    return osm.get_boundaries(boundary_type="administrative")


def extract_places(osm: OSM):
    """Neighbourhoods, quarters and suburbs (place=PLACE_VALUES) from the PBF: points, and a few polygons."""
    places = osm.get_data_by_custom_criteria(custom_filter={"place": PLACE_VALUES}, osm_keys_to_keep="place",
                                             filter_type="keep", extra_attributes=["name"], keep_nodes=True,
                                             keep_ways=True, keep_relations=True)
    return places[["id", "osm_type", "place", "name", "tags", "geometry"]]


if __name__ == "__main__":
    ensure_data()
    osm = OSM(str(PBF_PATH))

    gdf = extract_pois(osm)
    print(len(gdf))
    print(gdf["osm_type"].value_counts())
    print(gdf.total_bounds)
    gdf.to_parquet(OUT_PATH)
    print(f"Saved {OUT_PATH}")

    bounds = extract_boundaries(osm)
    print(f"Boundaries: {len(bounds)}, by admin_level: {bounds['admin_level'].value_counts().to_dict()}")
    bounds.to_parquet(BOUNDARIES_PATH)
    print(f"Saved {BOUNDARIES_PATH}")

    places = extract_places(osm)
    print(f"Places: {len(places)}, by kind: {places['place'].value_counts().to_dict()}")
    places.to_parquet(PLACES_PATH)
    print(f"Saved {PLACES_PATH}")
