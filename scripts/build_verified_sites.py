"""Build verified physical wind-farm, utility-solar and NZ city/town site datasets.

Wind-farm coordinates are extracted from OpenStreetMap (traced from LINZ aerial
imagery) plant relations and anchored to each wind farm's medoid turbine so every
coordinate sits directly on verified turbine infrastructure. Utility-scale solar
locations are extracted from OSM/LINZ solar-farm polygons, LINZ road/gazetteer
records, and operator/consent disclosures (replacing prescribed regional
distributed-solar centroids). Major New Zealand cities and towns are taken from
the official LINZ New Zealand Gazetteer (Stats NZ Major, Large, Medium and key
regional Small urban areas) to represent spatially varied urban/distributed solar
conditions.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyogrio.raw as raw
import shapely
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from renewable_figures.catalog import Catalog

_CAT = Catalog()
OUT = _CAT.roots["local"]
NZRA = _CAT.roots["nzra"]
EA_ASSETS = _CAT.path("operating_assets")
OSM_PBF = Path("/tmp/new-zealand-latest.osm.pbf")
LINZ_GAZ = Path("/tmp/linz_gazetteer.csv")
EA_LIVE_FLEET = Path("/tmp/ea_fleet_live.csv")
EA_LIVE_NSP = Path("/tmp/ea_nsp_live.csv")


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = np.deg2rad(lat1), np.deg2rad(lat2)
    dp = np.deg2rad(lat2 - lat1)
    dl = np.deg2rad(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return float(2 * 6371.0 * np.arcsin(np.sqrt(a)))


def nearest_nzra_cell(lat_g: np.ndarray, lon_g: np.ndarray, lat: float, lon: float) -> int:
    scale = np.cos(np.deg2rad(lat))
    return int(np.argmin((lat_g - lat) ** 2 + (scale * (lon_g - lon)) ** 2))


def parse_tags(s) -> dict[str, str]:
    return dict(re.findall(r'"([^"]+)"=>"([^"]*)"', s)) if isinstance(s, str) else {}


def nztm2000_to_wgs84(easting: np.ndarray, northing: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact analytical NZTM2000 (GRS80, EPSG:2193) to WGS84 (lat, lon) in degrees."""
    a = 6378137.0
    f = 1.0 / 298.257222101
    e2 = 2.0 * f - f * f
    e4 = e2 * e2
    e6 = e4 * e2
    ep2 = e2 / (1.0 - e2)
    k0 = 0.9996
    lon0 = np.deg2rad(173.0)
    fe, fn = 1600000.0, 10000000.0

    m = (northing - fn) / k0
    mu = m / (a * (1.0 - e2 / 4.0 - 3.0 * e4 / 64.0 - 5.0 * e6 / 256.0))
    e1 = (1.0 - np.sqrt(1.0 - e2)) / (1.0 + np.sqrt(1.0 - e2))
    phi1 = (
        mu
        + (3.0 * e1 / 2.0 - 27.0 * e1**3 / 32.0) * np.sin(2.0 * mu)
        + (21.0 * e1**2 / 16.0 - 55.0 * e1**4 / 32.0) * np.sin(4.0 * mu)
        + (151.0 * e1**3 / 96.0) * np.sin(6.0 * mu)
        + (1097.0 * e1**4 / 512.0) * np.sin(8.0 * mu)
    )
    sinp, cosp, tanp = np.sin(phi1), np.cos(phi1), np.tan(phi1)
    n1 = a / np.sqrt(1.0 - e2 * sinp**2)
    r1 = a * (1.0 - e2) / (1.0 - e2 * sinp**2) ** 1.5
    t1 = tanp**2
    c1 = ep2 * cosp**2
    d = (easting - fe) / (n1 * k0)

    lat = phi1 - (n1 * tanp / r1) * (
        d**2 / 2.0
        - (5.0 + 3.0 * t1 + 10.0 * c1 - 4.0 * c1**2 - 9.0 * ep2) * d**4 / 24.0
        + (61.0 + 90.0 * t1 + 298.0 * c1 + 45.0 * t1**2 - 252.0 * ep2 - 3.0 * c1**2) * d**6 / 720.0
    )
    lon = lon0 + (
        d
        - (1.0 + 2.0 * t1 + c1) * d**3 / 6.0
        + (5.0 - 2.0 * c1 + 28.0 * t1 - 3.0 * c1**2 + 8.0 * ep2 + 24.0 * t1**2) * d**5 / 120.0
    ) / cosp
    return np.rad2deg(lat), np.rad2deg(lon)


def load_ea_poc_lookup() -> dict[str, tuple[float, float]]:
    """Return POC code -> (lat, lon) from Electricity Authority NSP table."""
    nsp = pd.read_csv(EA_LIVE_NSP)
    cur = nsp[
        (nsp["Current flag"] == 1)
        & nsp["NZTM easting"].notna()
        & nsp["NZTM northing"].notna()
    ]
    grp = cur.groupby("POC code")[["NZTM easting", "NZTM northing"]].median().reset_index()
    lat, lon = nztm2000_to_wgs84(grp["NZTM easting"].to_numpy(), grp["NZTM northing"].to_numpy())
    return {
        str(row["POC code"]): (float(la), float(lo))
        for row, la, lo in zip(grp.to_dict("records"), lat, lon)
    }


def extract_verified_wind_farms(poc_lookup: dict[str, tuple[float, float]]) -> pd.DataFrame:
    """Extract all 19 verified operating mainland NZ wind farms from OSM/LINZ turbine relations."""
    meta, _, wkb, fields = raw.read(
        str(OSM_PBF),
        layer="other_relations",
        where="""other_tags ILIKE '%"plant:source"=>"wind"%'""",
    )
    names = list(meta["fields"])
    geoms = shapely.from_wkb(wkb)

    # Authoritative mapping from OSM plant name -> clean paper name, EA ID(s), POC code(s), capacity MW, operator
    ea_meta = {
        "Kaiwaikawe Wind Farm": ("Kaiwaikawe", "EA-ONS-KAI", "MPE1101", 77.0, "Mercury NZ"),
        "Te Uku Wind Farm": ("Te Uku", "EA-ONS-091", "TWH0331", 64.4, "Meridian Energy"),
        "Harapaki Wind Farm": ("Harapaki", "EA-ONS-019", "HRP2201", 176.0, "Meridian Energy"),
        "Waipipi Wind Farm": ("Waipipi", "EA-ONS-098", "WVY1101", 133.0, "Mercury NZ / Genesis"),
        "Te Āpiti Wind Farm": ("Te Āpiti", "EA-ONS-092", "WDV1101", 90.8, "Meridian Energy"),
        "Tararua Wind Farm": ("Tararua (I–III)", "EA-ONS-078/079/080", "TWC2201", 161.0, "Mercury NZ"),
        "Te Rere Hau Wind Farm": ("Te Rere Hau", "EA-ONS-090", "TWC2201", 48.5, "NZ Windfarms"),
        "Turitea Wind Farm": ("Turitea", "EA-ONS-096", "LTN2201", 222.0, "Mercury NZ"),
        "Mill Creek Wind Farm": ("Mill Creek", "EA-ONS-047", "WIL0331", 60.0, "Meridian Energy"),
        "West Wind Wind Farm": ("West Wind", "EA-ONS-103/104", "WWD1102", 142.6, "Meridian Energy"),
        "Hau Nui Wind Farm": ("Hau Nui", "NZWEA-W01", "", 8.7, "Genesis Energy"),
        "Weld Cone Wind Farm": ("Weld Cone", "NZWEA-W02", "", 0.8, "Energy Marlborough"),
        "Lulworth Wind Farm": ("Lulworth", "NZWEA-W03", "", 1.0, "Energy Marlborough"),
        "Horseshoe Bend Wind Farm": ("Horseshoe Bend", "NZWEA-W04", "", 2.3, "Pioneer Energy"),
        "White Hill Wind Farm": ("White Hill", "EA-ONS-108", "NMA0331", 58.0, "Meridian Energy"),
        "Mahinerangi Wind Farm": ("Mahinerangi", "EA-ONS-041", "HWB0331", 36.0, "Mercury NZ"),
        "Mount Stewart Wind Farm": ("Mount Stewart", "NZWEA-W05", "", 7.7, "Pioneer Energy"),
        "Kaiwera Downs Wind Farm": ("Kaiwera Downs", "EA-ONS-030/031", "GOR0331", 198.0, "Mercury NZ"),
        "Flat Hill Wind Farm": ("Flat Hill", "NZWEA-W06", "", 6.8, "Pioneer Energy"),
    }

    rows = []
    for i in range(len(geoms)):
        rec = {names[k]: fields[k][i] for k in range(len(names))}
        t = parse_tags(rec.get("other_tags"))
        nm = str(rec.get("name") or t.get("name", "") or "")
        if nm not in ea_meta:
            continue
        pts = [p for p in (geoms[i].geoms if hasattr(geoms[i], "geoms") else [geoms[i]]) if p.geom_type == "Point"]
        lats = np.array([p.y for p in pts], dtype=float)
        lons = np.array([p.x for p in pts], dtype=float)
        clat, clon = float(lats.mean()), float(lons.mean())
        # Anchor to medoid turbine so every point sits directly on verified turbine infrastructure
        d2 = (lats - clat) ** 2 + (np.cos(np.deg2rad(clat)) * (lons - clon)) ** 2
        idx = int(np.argmin(d2))
        lat, lon = float(lats[idx]), float(lons[idx])

        clean_name, asset_id, poc, cap_mw, operator = ea_meta[nm]
        ea_lat = ea_lon = ea_dist = np.nan
        ea_match = "Embedded (<10 MW, no EA POC)"
        if poc and poc in poc_lookup:
            ea_lat, ea_lon = poc_lookup[poc]
            ea_dist = haversine_km(lat, lon, ea_lat, ea_lon)
            if ea_dist <= 3.0:
                ea_match = f"Consistent with EA POC {poc} ({ea_dist:.1f} km)"
            else:
                ea_match = f"Shifted {ea_dist:.1f} km from EA POC {poc}"
        elif poc:
            ea_match = f"EA POC {poc} unlocated in NSP table"
        elif poc:
            ea_match = f"EA POC {poc} unlocated in NSP table"

        rows.append({
            "asset_id": asset_id,
            "site_name": clean_name,
            "resource": "wind",
            "site_class": "utility_wind" if asset_id.startswith("EA-") else "commercial_wind",
            "capacity_mw": cap_mw,
            "capacity_note": f"{cap_mw:g} MW ({len(pts)} turbines mapped)",
            "operator": operator,
            "latitude": round(lat, 5),
            "longitude": round(lon, 5),
            "centroid_latitude": round(clat, 5),
            "centroid_longitude": round(clon, 5),
            "n_turbines_osm": len(pts),
            "ea_poc_code": poc,
            "ea_poc_latitude": round(ea_lat, 5) if np.isfinite(ea_lat) else np.nan,
            "ea_poc_longitude": round(ea_lon, 5) if np.isfinite(ea_lon) else np.nan,
            "ea_poc_offset_km": round(ea_dist, 1) if np.isfinite(ea_dist) else np.nan,
            "ea_poc_note": ea_match,
            "verification_source": "LINZ aerial / OSM turbine array (medoid turbine)",
        })
    return pd.DataFrame(rows).sort_values("latitude", ascending=False).reset_index(drop=True)


def build_verified_utility_solar(poc_lookup: dict[str, tuple[float, float]]) -> pd.DataFrame:
    """Compile all 22 verified operating utility-scale/commercial solar farms in NZ."""
    # Exact verified physical coordinates from OSM/LINZ polygons, LINZ road/gazetteer, and operator/consent records
    specs = [
        ("EA-PHO-061", "Pukenui", 20.8, "20.8 MWp / 17.2 MWac", "Far North Solar Farms", -34.81833, 173.11056, "KOE1101", "LINZ locality / operator & Wikipedia verified"),
        ("EA-PHO-038", "Kohirā (Kaitāia)", 24.0, "33.3 MWp / 24.0 MWac", "Lodestone Energy", -35.08167, 173.21944, "KOE1101", "Operator & Wikipedia verified"),
        ("EA-PHO-097", "Twin Rivers", 24.0, "31.0 MWp / 24.0 MWac", "Rānui Generation", -35.13860, 173.35150, "KOE1101", "LINZ aerial / OSM plant polygon (21.6 ha)"),
        ("EA-PHO-PNK", "Puna Komaru", 18.0, "20.0 MWp / 18.0 MWac", "Northpower", -35.76500, 174.20600, "MPE1101", "Operator & Maungatapere LINZ locality verified"),
        ("EA-PHO-RKK", "Ruakākā Energy Park", 130.0, "163 MWp / 130 MWac", "Meridian Energy", -35.84850, 174.47670, "BRB0331", "Meridian Energy Park (Marsden Point) verified"),
        ("EA-PHO-055", "Papareireiā (Maungaturoto)", 17.6, "21.0 MWp / 17.6 MWac", "Maungaturoto Solar Farm LP", -36.09028, 174.34722, "MTO0331", "Operator & GEM/Wikipedia verified"),
        ("EA-PHO-088", "Te Puna Mauri ō Omaru (Ruawai)", 16.8, "20.0 MWp / 16.8 MWac", "Northpower", -36.11540, 174.02670, "MTO0331", "Operator & GEM/Wikipedia verified"),
        ("NZ-SOL-RSD", "Rosedale Floating Solar", 1.0, "1.04 MWp (~1,486 MWh/yr)", "Watercare / Vector", -36.74590, 174.71630, "", "LINZ aerial / OSM plant polygon (1.0 ha)"),
        ("EA-PHO-062", "Pāmu Rā ki Whitianga", 23.8, "33.0 MWp / 23.8 MWac", "Lodestone Energy", -36.85110, 175.66440, "KPU0661", "LINZ aerial / OSM plant polygon (76.6 ha)"),
        ("NZ-SOL-ARD", "Ardmore Solar Farm", 10.0, "14.0 MWp / 10.0 MWac", "Kenny Energy / Kiwi Solar", -37.03606, 175.00140, "", "OpenInfraMap & Wikipedia verified"),
        ("NZ-SOL-RNG", "Rangimārie (Kopuku)", 10.0, "12.3 MWp / 10.0 MWac", "NewPower Energy", -37.25623, 175.19057, "", "LINZ Gazetteer Kopuku locality / EA notice"),
        ("EA-PHO-074", "Taiohi (Rangiriri)", 22.4, "33.0 MWp / 22.4 MWac", "NewPower Energy", -37.44080, 175.13230, "HLY0331", "LINZ aerial / OSM plant polygon (31.6 ha)"),
        ("EA-PHO-082", "Tauhei", 147.0, "202 MWp / 147–150 MWac", "Harmony Energy / First Renewables", -37.58770, 175.71450, "WHU1101", "LINZ aerial / OSM plant polygon (234.3 ha)"),
        ("EA-PHO-MTG", "Matangi (Cambridge)", 30.0, "30.0 MWp", "NewPower Energy", -37.81220, 175.43610, "HAM0331", "OSM road (Bellevue Rd, Matangi) / operator"),
        ("EA-PHO-053", "Omeheu (Edgecumbe)", 28.7, "28.7 MWac", "Aquila Clean Energy", -37.98017, 176.85486, "EDG0331", "OSM road (Western Drain/Putiki Rd) verified"),
        ("EA-PHO-064", "Rangitāiki (Edgecumbe)", 24.0, "32.4 MWp / 24.0 MWac", "Lodestone Energy", -37.99660, 176.80880, "EDG0331", "LINZ aerial / OSM plant polygon (55.1 ha)"),
        ("EA-PHO-083", "Te Herenga o Te Rā (Waiotahe)", 33.0, "42.0 MWp / 33.0 MWac", "Lodestone Energy", -38.02760, 177.18250, "WAI0331", "LINZ aerial / OSM plant polygon (60.1 ha)"),
        ("NZ-SOL-KPN", "Kapuni Solar Plant", 2.1, "2.1 MWp / 2.0 MWac", "Sunergise", -39.48220, 174.17170, "", "LINZ aerial / OSM plant polygon (3.1 ha)"),
        ("EA-PHO-013", "Dannevirke", 19.0, "19.0 MWac (Stage 1)", "BrightFern / NZCE", -40.19750, 176.01430, "DVK0111", "OSM road (Top Grass Rd) / Tararua DC consent"),
        ("EA-PHO-KWH", "Kōwhai Park (Christchurch)", 150.0, "168 MWp / 150 MWac", "Contact Energy / Lightsource bp", -43.49350, 172.51310, "ISL0661", "LINZ aerial / OSM plant polygon (226.1 ha)"),
        ("EA-PHO-040", "Lauriston", 47.0, "63.0 MWp / 47.0 MWac", "Genesis Energy / FRV", -43.73099, 171.78943, "ASB0661", "Operator & Wikipedia verified"),
        ("EA-PHO-009", "Clandeboye", 24.0, "27.7 MWp / 24.0 MWac", "Lodestone Energy", -44.19070, 171.40880, "TMK0331", "LINZ aerial / OSM plant polygon (44.0 ha)"),
    ]
    rows = []
    for asset_id, name, cap_mw, cap_note, op, lat, lon, poc, src in specs:
        ea_lat = ea_lon = ea_dist = np.nan
        ea_match = "Embedded (<10 MW / commercial, no EA POC)"
        if poc and poc in poc_lookup:
            ea_lat, ea_lon = poc_lookup[poc]
            ea_dist = haversine_km(lat, lon, ea_lat, ea_lon)
            if ea_dist <= 3.0:
                ea_match = f"Consistent with EA POC {poc} ({ea_dist:.1f} km)"
            else:
                ea_match = f"Shifted {ea_dist:.1f} km from EA POC {poc}"
        elif poc:
            ea_match = f"EA POC {poc} unlocated in NSP table"
        rows.append({
            "asset_id": asset_id,
            "site_name": name,
            "resource": "solar",
            "site_class": "utility_solar",
            "capacity_mw": cap_mw,
            "capacity_note": cap_note,
            "operator": op,
            "latitude": round(lat, 5),
            "longitude": round(lon, 5),
            "centroid_latitude": round(lat, 5),
            "centroid_longitude": round(lon, 5),
            "n_turbines_osm": 0,
            "ea_poc_code": poc,
            "ea_poc_latitude": round(ea_lat, 5) if np.isfinite(ea_lat) else np.nan,
            "ea_poc_longitude": round(ea_lon, 5) if np.isfinite(ea_lon) else np.nan,
            "ea_poc_offset_km": round(ea_dist, 1) if np.isfinite(ea_dist) else np.nan,
            "ea_poc_note": ea_match,
            "verification_source": src,
        })
    return pd.DataFrame(rows).sort_values("latitude", ascending=False).reset_index(drop=True)


def build_verified_hydro_stations(poc_lookup: dict[str, tuple[float, float]]) -> pd.DataFrame:
    """Compile 31 non-redundant physical hydroelectric schemes/stations in NZ.

    Exact duplicates in Electricity Authority records (Arapuni, Roxburgh) are merged,
    Pātea (missing NSP coordinates in the EA snapshot) is restored, and closely spaced
    same-river cascade powerhouses (<10 km apart) are grouped into single scheme entries
    (Waipāpa–Whakamaru, Ātiamuri–Ōhakuri, Waikaremoana, Ōhau A–C, Aviemore–Waitaki and
    Waipori 1A–4). Coordinates sit on physical powerhouses from LINZ-derived OSM mapping
    and official LINZ records rather than distant substation POCs.
    """
    specs = [
        ("EA-HYD-028", "Kaimai (Ruahihi–Lloyd Mandeno)", 42.0, "Mercury NZ", -37.82080, 176.04110, "TGA0331", "LINZ/OSM powerhouse (Lower Mangapapa centre)"),
        ("EA-HYD-033", "Karāpiro", 112.5, "Mercury NZ", -37.92440, 175.53940, "KPO1101", "LINZ/OSM powerhouse"),
        ("EA-HYD-002/003", "Arapuni", 191.0, "Mercury NZ", -38.07140, 175.64390, "ARI1101", "LINZ/OSM powerhouse (merged 2 EA POCs)"),
        ("EA-HYD-045", "Matahina", 80.0, "Manawa Energy", -38.11400, 176.81410, "MAT1101", "LINZ/OSM powerhouse"),
        ("EA-HYD-001", "Aniwhenua", 25.0, "Pioneer Energy", -38.30842, 176.79103, "MAT1101", "Physical powerhouse (Rangitāiki River)"),
        ("EA-HYD-044/100/105", "Maraetai (Waipāpa–Whakamaru)", 538.0, "Mercury NZ", -38.35180, 175.74370, "MTI2201", "LINZ/OSM cascade centre (Waipāpa, Maraetai, Whakamaru)"),
        ("EA-HYD-109/111", "Ātiamuri–Ōhakuri", 186.0, "Mercury NZ", -38.40025, 176.05565, "ATI2201", "LINZ/OSM cascade midpoint (Ātiamuri, Ōhakuri)"),
        ("EA-HYD-004", "Aratiatia", 78.0, "Mercury NZ", -38.61580, 176.14220, "ARA2201", "LINZ/OSM powerhouse"),
        ("EA-HYD-106", "Wheao & Flaxy", 24.0, "Manawa Energy", -38.63340, 176.57800, "ROT1101", "LINZ/OSM powerhouse (Wheao)"),
        ("EA-HYD-029/059/095", "Waikaremoana (Kaitawa–Piripaua)", 140.0, "Genesis Energy", -38.80680, 177.15080, "TUI1101", "LINZ/OSM cascade centre (Kaitawa, Tuai, Piripaua)"),
        ("EA-HYD-094", "Tokaanu", 242.0, "Genesis Energy", -38.98150, 175.76950, "TKU2201", "LINZ/OSM powerhouse"),
        ("EA-HYD-063", "Rangipo", 120.0, "Genesis Energy", -39.15320, 175.83730, "RPO2201", "LINZ/OSM powerhouse"),
        ("EA-HYD-056/057/058", "Pātea", 34.5, "Manawa Energy", -39.54640, 174.56730, "HWA1101", "LINZ/OSM powerhouse (restored; missing EA coords)"),
        ("EA-HYD-043", "Mangahao", 42.0, "Todd Generation", -40.57670, 175.45020, "MHO0331", "LINZ/OSM powerhouse"),
        ("EA-HYD-011", "Cobb", 32.0, "Manawa Energy", -41.08630, 172.73220, "STK0661", "LINZ/OSM powerhouse"),
        ("EA-HYD-007", "Branch River (Argyle)", 12.0, "Manawa Energy", -41.67070, 173.20330, "ARG1101", "LINZ/OSM powerhouse (Argyle/Wairau)"),
        ("EA-HYD-039", "Kūmara", 10.0, "Manawa Energy", -42.63600, 171.19530, "KUM0661", "LINZ/OSM powerhouse"),
        ("EA-HYD-012", "Coleridge", 40.0, "Manawa Energy", -43.36410, 171.52720, "COL0661", "LINZ/OSM powerhouse"),
        ("EA-HYD-020", "Highbank", 28.0, "Manawa Energy", -43.57320, 171.73550, "ASB0661", "LINZ/OSM powerhouse"),
        ("EA-HYD-075", "Takapō A", 25.0, "Genesis Energy", -44.01380, 170.46050, "TKA0111", "LINZ/OSM powerhouse"),
        ("EA-HYD-076", "Takapō B", 160.0, "Genesis Energy", -44.12270, 170.21200, "TKB2201", "LINZ/OSM powerhouse"),
        ("EA-HYD-112/113/114", "Ōhau A–C", 688.0, "Meridian Energy", -44.29950, 170.11270, "OHB2201", "LINZ/OSM cascade centre (Ōhau A, B, C)"),
        ("EA-HYD-006", "Benmore", 540.0, "Meridian Energy", -44.56580, 170.19680, "BEN2202", "LINZ/OSM powerhouse"),
        ("EA-HYD-005/102", "Aviemore–Waitaki", 315.0, "Meridian Energy", -44.67355, 170.39060, "AVI2201", "LINZ/OSM cascade midpoint (Aviemore, Waitaki)"),
        ("EA-HYD-065", "Roaring Meg", 12.0, "Pioneer Energy", -45.00150, 169.07000, "CML0331", "LINZ/OSM powerhouse (Lower Roaring Meg)"),
        ("EA-HYD-010", "Clyde", 432.0, "Contact Energy", -45.18010, 169.30630, "CYD2201", "LINZ/OSM powerhouse"),
        ("EA-HYD-054", "Paerau Gorge", 12.5, "Manawa Energy", -45.34870, 169.94460, "NSY0331", "LINZ/OSM powerhouse"),
        ("EA-HYD-068/069", "Roxburgh", 328.0, "Contact Energy", -45.47630, 169.32260, "ROX2201", "LINZ/OSM powerhouse (merged 2 EA POCs)"),
        ("EA-HYD-042", "Manapōuri", 802.0, "Meridian Energy", -45.52110, 167.27790, "MAN2201", "LINZ/OSM underground powerhouse (West Arm)"),
        ("EA-HYD-093", "Teviot", 22.0, "Pioneer Energy", -45.53800, 169.32280, "CYD0331", "LINZ/OSM powerhouse (Teviot Bridge)"),
        ("EA-HYD-014/099", "Waipori (1A–4)", 100.0, "Manawa Energy", -45.90550, 169.98550, "BWK1101", "LINZ/OSM cascade centre (Deep Stream/1A, 2A–4)"),
    ]
    rows = []
    for asset_id, name, cap_mw, op, lat, lon, poc, src in specs:
        ea_lat = ea_lon = ea_dist = np.nan
        ea_match = "No EA POC coordinate"
        if poc and poc in poc_lookup:
            ea_lat, ea_lon = poc_lookup[poc]
            ea_dist = haversine_km(lat, lon, ea_lat, ea_lon)
            if ea_dist <= 3.0:
                ea_match = f"Consistent with EA POC {poc} ({ea_dist:.1f} km)"
            else:
                ea_match = f"Shifted {ea_dist:.1f} km from EA POC {poc}"
        rows.append({
            "asset_id": asset_id,
            "site_name": name,
            "resource": "hydro",
            "site_class": "hydro_station",
            "capacity_mw": cap_mw,
            "capacity_note": f"{cap_mw:g} MW",
            "operator": op,
            "latitude": round(lat, 5),
            "longitude": round(lon, 5),
            "ea_poc_code": poc,
            "ea_poc_latitude": round(ea_lat, 5) if np.isfinite(ea_lat) else np.nan,
            "ea_poc_longitude": round(ea_lon, 5) if np.isfinite(ea_lon) else np.nan,
            "ea_poc_offset_km": round(ea_dist, 1) if np.isfinite(ea_dist) else np.nan,
            "ea_poc_note": ea_match,
            "verification_source": src,
        })
    return pd.DataFrame(rows).sort_values("latitude", ascending=False).reset_index(drop=True)


def build_nz_cities_towns() -> pd.DataFrame:
    """Build the 32 Stats NZ urban areas with population > 20,000 (June 2026), matched to LINZ Gazetteer."""
    g = pd.read_csv(LINZ_GAZ, low_memory=False)
    g = g[~g["status"].astype(str).str.contains("Replaced|Discontinued", na=False)]
    g = g[g["crd_latitude"].between(-47.5, -34.0) & g["crd_longitude"].between(166.0, 179.0)]

    # Official Stats NZ Subnational Population Estimates (June 2026) — all urban areas > 20,000
    # (display_name, linz_lookup_name, population_2026, urban_tier)
    urban_areas = [
        ("Auckland", "Auckland", 1568800, "Major"),
        ("Christchurch", "Christchurch", 410900, "Major"),
        ("Wellington", "Wellington", 207300, "Major"),
        ("Hamilton", "Hamilton", 193000, "Major"),
        ("Tauranga", "Tauranga", 162100, "Major"),
        ("Lower Hutt", "Lower Hutt", 113600, "Major"),
        ("Dunedin", "Dunedin", 102400, "Major"),
        ("Palmerston North", "Palmerston North", 80900, "Large"),
        ("Hibiscus Coast", "Whangaparāoa", 69400, "Large"),
        ("Napier", "Napier", 66300, "Large"),
        ("Porirua", "Porirua", 60000, "Large"),
        ("New Plymouth", "New Plymouth", 59900, "Large"),
        ("Rotorua", "Rotorua", 58800, "Large"),
        ("Whangārei", "Whangārei", 56000, "Large"),
        ("Invercargill", "Invercargill", 50900, "Large"),
        ("Nelson", "Nelson", 50600, "Large"),
        ("Hastings", "Hastings", 49900, "Large"),
        ("Upper Hutt", "Upper Hutt", 44600, "Large"),
        ("Whanganui", "Whanganui", 42800, "Large"),
        ("Gisborne", "Gisborne", 37700, "Large"),
        ("Rolleston", "Rolleston", 36300, "Large"),
        ("Paraparaumu", "Paraparaumu", 30100, "Large"),
        ("Blenheim", "Blenheim", 29600, "Medium"),
        ("Pukekohe", "Pukekohe", 29400, "Medium"),
        ("Timaru", "Timaru", 29000, "Medium"),
        ("Queenstown", "Queenstown", 29000, "Medium"),
        ("Taupō", "Taupō", 27200, "Medium"),
        ("Cambridge", "Cambridge", 23100, "Medium"),
        ("Masterton", "Masterton", 22600, "Medium"),
        ("Ashburton", "Ashburton", 21600, "Medium"),
        ("Levin", "Levin", 20400, "Medium"),
        ("Richmond", "Richmond", 20100, "Medium"),
    ]
    order = {"City": 0, "Town": 1, "Suburb": 2, "Locality": 3}
    rows = []
    for idx, (display_name, linz_name, pop, tier) in enumerate(urban_areas, start=1):
        sub = g[(g["name"] == linz_name) & (g["feat_type"].isin(["City", "Town", "Suburb", "Locality"]))]
        sub = sub.assign(_ord=sub["feat_type"].map(order).fillna(9)).sort_values("_ord")
        r = sub.iloc[0]
        rows.append({
            "asset_id": f"LINZ-URB-{idx:03d}",
            "site_name": display_name,
            "linz_place_name": str(r["name"]),
            "resource": "city",
            "site_class": "urban_centre",
            "urban_tier": tier,
            "population_2026": int(pop),
            "linz_feat_type": str(r["feat_type"]),
            "linz_name_id": int(r["name_id"]),
            "latitude": round(float(r["crd_latitude"]), 5),
            "longitude": round(float(r["crd_longitude"]), 5),
        })
    return pd.DataFrame(rows).sort_values("latitude", ascending=False).reset_index(drop=True)


def compute_longest_spells(flag_2d: np.ndarray, valid_2d: np.ndarray, years: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute mean annual longest spell and full-record longest spell per site (axis 1)."""
    n_sites = flag_2d.shape[1]
    # Full-record longest spell
    run = np.zeros(n_sites, dtype=int)
    rec = np.zeros(n_sites, dtype=int)
    for t in range(flag_2d.shape[0]):
        active = flag_2d[t] & valid_2d[t]
        run = np.where(active, run + 1, 0)
        rec = np.maximum(rec, run)
    # Mean annual longest spell
    annual = []
    for yr in np.unique(years):
        m = years == yr
        run_y = np.zeros(n_sites, dtype=int)
        max_y = np.zeros(n_sites, dtype=int)
        for t in np.flatnonzero(m):
            active = flag_2d[t] & valid_2d[t]
            run_y = np.where(active, run_y + 1, 0)
            max_y = np.maximum(max_y, run_y)
        annual.append(np.where(valid_2d[m].any(axis=0), max_y, np.nan))
    mean_ann = np.nanmean(np.asarray(annual, dtype=float), axis=0)
    return mean_ann, rec.astype(float)


def main() -> None:
    poc_lookup = load_ea_poc_lookup()
    wind_df = extract_verified_wind_farms(poc_lookup)
    solar_df = build_verified_utility_solar(poc_lookup)
    hydro_df = build_verified_hydro_stations(poc_lookup)
    cities_df = build_nz_cities_towns()

    regs = xr.open_dataset(NZRA / "nzra_reporting_regions.nc")
    lat_g = regs.latitude.values
    lon_g = regs.longitude.values
    reg_codes = regs.region.values[regs.reporting_region.values]

    def attach_cells(df: pd.DataFrame) -> pd.DataFrame:
        cells = [nearest_nzra_cell(lat_g, lon_g, r.latitude, r.longitude) for r in df.itertuples()]
        df = df.copy()
        df["source_cell"] = cells
        df["nzra_latitude"] = np.round(lat_g[cells], 5)
        df["nzra_longitude"] = np.round(lon_g[cells], 5)
        df["region_id"] = reg_codes[cells]
        return df

    wind_df = attach_cells(wind_df)
    solar_df = attach_cells(solar_df)
    hydro_df = attach_cells(hydro_df)
    cities_df = attach_cells(cities_df)

    infra = pd.concat([wind_df, solar_df], ignore_index=True)
    infra.to_csv(OUT / "verified_wind_solar_sites.csv", index=False)
    hydro_df.to_csv(OUT / "verified_hydro_sites.csv", index=False)
    cities_df.to_csv(OUT / "nz_cities_towns.csv", index=False)
    print(f"Saved {len(wind_df)} wind farms, {len(solar_df)} utility solar farms, {len(hydro_df)} hydro schemes, {len(cities_df)} urban areas (>20k).")

    # Extract 1990-2018 daily series from nzra_daily_core.zarr for all sites (wind, solar, hydro, cities)
    all_sites = pd.concat([
        infra[["asset_id", "site_name", "resource", "site_class", "latitude", "longitude", "source_cell", "region_id"]],
        hydro_df[["asset_id", "site_name", "resource", "site_class", "latitude", "longitude", "source_cell", "region_id"]],
        cities_df[["asset_id", "site_name", "resource", "site_class", "latitude", "longitude", "source_cell", "region_id"]],
    ], ignore_index=True)

    core = xr.open_zarr(NZRA / "nzra_daily_core.zarr", consolidated=True, chunks={"time": 365, "cell": 4096})
    sub_core = core[["wind_speed_10m", "wind_speed_100m", "surface_downward_shortwave", "temperature", "rainfall"]].sel(
        time=slice("1990-01-01", "2018-12-31")
    )
    idx = xr.DataArray(all_sites["source_cell"].to_numpy(dtype=int), dims="site")
    ds_sites = sub_core.isel(cell=idx).load()
    ds_sites = ds_sites.assign_coords(
        site=np.arange(len(all_sites), dtype=np.int16),
        asset_id=("site", all_sites["asset_id"].astype(str).to_numpy()),
        site_name=("site", all_sites["site_name"].astype(str).to_numpy()),
        resource=("site", all_sites["resource"].astype(str).to_numpy()),
        site_class=("site", all_sites["site_class"].astype(str).to_numpy()),
        region_id=("site", all_sites["region_id"].astype(str).to_numpy()),
        source_cell=("site", all_sites["source_cell"].to_numpy(dtype=np.int32)),
        site_latitude=("site", all_sites["latitude"].to_numpy(dtype=np.float32)),
        site_longitude=("site", all_sites["longitude"].to_numpy(dtype=np.float32)),
    )
    ds_sites.attrs["description"] = (
        "1990-2018 NZRA daily series at 19 operating wind farms, 22 utility-scale/commercial "
        "solar farms, 31 hydroelectric schemes, and 32 NZ urban areas with population > 20,000 "
        "(Stats NZ June 2026 / LINZ Gazetteer)."
    )
    ds_sites.to_netcdf(OUT / "verified_site_daily.nc")

    # Compute complete July-June hydro-year annual rainfall totals for all 31 hydro schemes
    t_idx = pd.to_datetime(ds_sites.time.values)
    hy_end = np.where(t_idx.month >= 7, t_idx.year + 1, t_idx.year)
    hydro_mask = (ds_sites.resource.values == "hydro")
    rain_hydro = ds_sites["rainfall"].values[:, hydro_mask].astype(float)
    hy_rows = []
    for y in sorted(np.unique(hy_end)):
        expected_days = 366 if (y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)) else 365
        m = (hy_end == y)
        if m.sum() != expected_days:
            continue
        valid_counts = np.isfinite(rain_hydro[m]).sum(axis=0)
        if not np.all(valid_counts == expected_days):
            continue
        totals = rain_hydro[m].sum(axis=0)
        for k, r in enumerate(hydro_df.itertuples()):
            hy_rows.append({
                "asset_id": r.asset_id,
                "name": r.site_name,
                "technology": "Hydro",
                "capacity_mw": float(r.capacity_mw),
                "latitude": float(r.latitude),
                "longitude": float(r.longitude),
                "nzra_latitude": float(r.nzra_latitude),
                "nzra_longitude": float(r.nzra_longitude),
                "region_id": r.region_id,
                "hydro_year_ending": int(y),
                "rainfall_mm": float(totals[k]),
                "source_cell": int(r.source_cell),
                "year_definition": "July--June; complete days only",
            })
    hy_df = pd.DataFrame(hy_rows)
    hy_df.to_parquet(OUT / "verified_hydro_rainfall.parquet", index=False)
    print(f"Saved hydro rainfall for {hy_df['name'].nunique()} schemes across {hy_df['hydro_year_ending'].nunique()} complete July-June years.")

    # Compute annual climatology quantiles (p10, p50, p90, mean) for all sites
    q_rows = []
    for var in ("wind_speed_100m", "surface_downward_shortwave"):
        arr = ds_sites[var].values.astype(float)
        p10, p50, p90 = np.nanpercentile(arr, [10, 50, 90], axis=0)
        mn = np.nanmean(arr, axis=0)
        for s_idx, r in all_sites.iterrows():
            for stat, val in [("p10", p10[s_idx]), ("p50", p50[s_idx]), ("p90", p90[s_idx]), ("mean", mn[s_idx])]:
                q_rows.append({
                    "asset_id": r.asset_id, "site_name": r.site_name, "resource": r.resource,
                    "site_class": r.site_class, "region_id": r.region_id, "season": "ANN",
                    "variable": var, "statistic": stat, "value": float(val),
                })
    pd.DataFrame(q_rows).to_parquet(OUT / "verified_site_climatology.parquet", index=False)

    # Compute drought probability & spell statistics using exact national P25 thresholds
    daily = xr.open_dataset(NZRA / "nzra_physical_first_region_daily.nc")
    tw = float(daily.threshold.sel(threshold_family="annual_p25", threshold_season="ANN", threshold_resource="wind"))
    ts = float(daily.threshold.sel(threshold_family="annual_p25", threshold_season="ANN", threshold_resource="solar"))

    w_arr = ds_sites["wind_speed_100m"].values.astype(float)
    s_arr = ds_sites["surface_downward_shortwave"].values.astype(float)
    w_val = np.isfinite(w_arr)
    s_val = np.isfinite(s_arr)
    c_val = w_val & s_val
    w_flg = w_arr < tw
    s_flg = s_arr < ts
    c_flg = w_flg & s_flg

    years = ds_sites.time.dt.year.values
    months = ds_sites.time.dt.month.values
    seasons_map = {"ANN": tuple(range(1, 13)), "DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11)}

    d_rows = []
    for d_res, flg, val in [("wind", w_flg, w_val), ("solar", s_flg, s_val), ("compound", c_flg, c_val)]:
        mean_ann_long, rec_long = compute_longest_spells(flg, val, years)
        for scope, m_list in seasons_map.items():
            sm = np.isin(months, m_list)
            prob = (flg[sm] & val[sm]).sum(axis=0) / val[sm].sum(axis=0)
            for s_idx, r in all_sites.iterrows():
                d_rows.append({
                    "asset_id": r.asset_id,
                    "site_name": r.site_name,
                    "site_resource": r.resource,
                    "site_class": r.site_class,
                    "region_id": r.region_id,
                    "source_cell": int(r.source_cell),
                    "drought_type": d_res,
                    "scope": "annual" if scope == "ANN" else scope,
                    "drought_probability": float(prob[s_idx]),
                    "mean_annual_longest_spell_days": float(mean_ann_long[s_idx]) if scope == "ANN" else np.nan,
                    "record_longest_spell_days": float(rec_long[s_idx]) if scope == "ANN" else np.nan,
                })
    drought_df = pd.DataFrame(d_rows)
    drought_df.to_parquet(OUT / "verified_site_drought.parquet", index=False)

    # Cross-check against gridded duration dataset to verify exact match
    dur = xr.open_dataset(NZRA / "nzra_physical_drought_duration_metrics.nc")
    ann_w = drought_df[(drought_df.drought_type == "wind") & (drought_df.scope == "annual")]
    np.testing.assert_allclose(
        ann_w.drought_probability.to_numpy(),
        dur.wind_drought_probability.values[ann_w.source_cell.to_numpy()],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        ann_w.mean_annual_longest_spell_days.to_numpy(),
        dur.wind_mean_annual_longest_spell_days.values[ann_w.source_cell.to_numpy()],
        atol=1e-6,
    )
    print("Verified exact match against gridded duration archive!")
    print("\n--- WIND FARM DROUGHT SUMMARY (19 sites) ---")
    w_sum = drought_df[(drought_df.site_resource == "wind") & (drought_df.drought_type == "wind") & (drought_df.scope == "annual")].sort_values("drought_probability")
    print(w_sum[["site_name", "region_id", "drought_probability", "mean_annual_longest_spell_days"]].to_string(index=False))
    print("\n--- UTILITY SOLAR DROUGHT SUMMARY (22 sites) ---")
    s_sum = drought_df[(drought_df.site_resource == "solar") & (drought_df.drought_type == "solar") & (drought_df.scope == "annual")].sort_values("drought_probability")
    print(s_sum[["site_name", "region_id", "drought_probability", "mean_annual_longest_spell_days"]].to_string(index=False))


if __name__ == "__main__":
    main()
