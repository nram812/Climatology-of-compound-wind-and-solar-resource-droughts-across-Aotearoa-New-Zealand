"""Generate paper/supplemental/locations.tex (Tables S1--S4) from site datasets."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "paper/supplemental/locations.tex"


def tex_escape(s: str) -> str:
    return (
        str(s)
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("_", r"\_")
        .replace("–", "--")
        .replace("—", "--")
    )


def table_chunks(rows: list[str], header: str, title: str, intro: str, colspec: str, per_page: int = 34) -> list[str]:
    blocks = []
    for start in range(0, len(rows), per_page):
        chunk = rows[start : start + per_page]
        heading = title if start == 0 else f"{title} (continued)"
        block = [f"\\clearpage\\section*{{{heading}}}"]
        if start == 0 and intro:
            block.append(intro)
        block.append(f"\\begin{{center}}\\scriptsize\\setlength{{\\tabcolsep}}{{4pt}}\\begin{{tabular}}{{{colspec}}}\\hline")
        block.append(header + r" \\ \hline")
        block.extend(chunk)
        block.append(r"\hline\end{tabular}\end{center}")
        blocks.append("\n".join(block))
    return blocks


def main() -> None:
    eval_pts = pd.read_csv(DATA / "vcsn_evaluation_points.csv")
    wind_solar = pd.read_csv(DATA / "verified_wind_solar_sites.csv")
    hydro = pd.read_csv(DATA / "verified_hydro_sites.csv")
    cities = pd.read_csv(DATA / "nz_cities_towns.csv")

    # Table S1: NZRA-VCSN comparison locations
    s1_rows = []
    group_map = {"sites": "wind farm", "high_elevation": "high elevation", "urban": "urban"}
    for r in eval_pts.itertuples():
        star = "*" if r.point_type == "high_elevation" else ""
        s1_rows.append(
            f"{tex_escape(r.point_name)}{star} & {group_map[r.point_type]} & "
            f"{r.target_latitude:.3f} & {r.target_longitude:.3f} & "
            f"{r.nzra_latitude:.3f}, {r.nzra_longitude:.3f} & {int(round(r.vcsn_elevation_m))} \\\\"
        )
    s1_intro = (
        "Coordinates are signed decimal degrees (WGS84). For wind-farm locations, target coordinates give the "
        "turbine-array medoid extracted from LINZ aerial-imagery-derived mapping; for high-elevation and urban "
        "diagnostic points, target coordinates give the fixed diagnostic target. NZRA cell centre gives the sampled "
        "1.5-km land cell, and elevation is the VCSN grid elevation in metres. *High-elevation points are compared "
        "in Figures~S5--S6. Station coverage is sparse at high elevations, and NZRA and VCSN can represent different "
        "elevations at the same location."
    )
    parts = table_chunks(
        s1_rows,
        "Location & Group & Target lat & Target lon & NZRA cell centre & VCSN elev. (m)",
        "Table S1. NZRA--VCSN comparison locations",
        s1_intro,
        "llllll",
        per_page=30,
    )

    # Table S2: Wind-farm (19) and utility-scale solar (22) locations (no EA POC column; explained concisely in prose)
    s2_intro = (
        "Coordinates are signed decimal degrees (latitude, longitude). Operating wind and utility-scale solar assets "
        "were compiled from Electricity Authority generation datasets "
        "(\\href{https://www.emi.ea.govt.nz/Wholesale/Datasets/Generation/GenerationFleet/Existing}{Existing Generation Fleet}), "
        "supplemented with commercial wind farms and embedded utility/commercial solar plants ($\\ge$1~MW, including "
        "Rosedale Floating Solar). Because Electricity Authority network supply point records report grid-connection "
        "substation (POC) coordinates rather than physical footprints for several plants, wind-farm and solar-farm "
        "coordinates were extracted from LINZ-derived mapping and checked against aerial and satellite imagery "
        "(Google Earth) and operator disclosures. While on-site POCs agree closely with plant footprints (for example "
        "Harapaki, West Wind and Te Herenga o Te R\\={a}, all within 3~km), other assets connect to distant substations "
        "(for example Te Uku lies 22.5~km from Te Kowhai POC, Mahinerangi 47.1~km from Halfway Bush POC, White Hill "
        "62.8~km from North Makarewa POC, and Pukenui 90.5~km from Kaikohe POC). NZRA coordinates give the centre of "
        "the sampled 1.5-km land cell."
    )
    s2_rows = []
    for r in wind_solar.itertuples():
        res_lbl = "Wind" if r.resource == "wind" else "Utility solar"
        s2_rows.append(
            f"{tex_escape(r.site_name)} & {res_lbl} & {tex_escape(r.region_id)} & {r.capacity_mw:g} & "
            f"{r.latitude:.4f}, {r.longitude:.4f} & {r.nzra_latitude:.3f}, {r.nzra_longitude:.3f} \\\\"
        )
    parts.extend(
        table_chunks(
            s2_rows,
            "Site & Resource & Region & MW & Site location & NZRA cell centre",
            "Table S2. Wind-farm and utility-scale solar extraction locations",
            s2_intro,
            "lllrll",
            per_page=28,
        )
    )

    # Table S3: Hydroelectric stations/schemes (31 audited non-redundant physical schemes)
    h_intro = (
        "Hydroelectric schemes used as rainfall context in Figure~3a and Supplementary Figures~S1, S9 and~S10 "
        "($n=31$). Starting from the Electricity Authority generation fleet, duplicate substation entries (Arapuni "
        "and Roxburgh) were merged, P\\={a}tea (missing coordinates in the network supply point table) was restored, "
        "and closely spaced same-river cascade stations within 10~km were grouped into single representative scheme "
        "locations (Waip\\={a}pa--Whakamaru, \\={A}tiamuri--\\={O}hakuri, Waikaremoana, \\={O}hau~A--C, "
        "Aviemore--Waitaki and Waipori~1A--4). As with wind and solar sites, distant substation POCs (for example "
        "Wheao \\& Flaxy 62.0~km from Rotorua, Cobb 49.7~km from Stoke, Highbank 41.3~km from Ashburton and Teviot "
        "39.8~km from Clyde) were replaced with physical powerhouse coordinates from LINZ-derived mapping. Point "
        "rainfall is shown solely as hydro-climatological context rather than catchment-wide inflow."
    )
    h_rows = []
    for r in hydro.sort_values("latitude", ascending=False).itertuples():
        h_rows.append(
            f"{tex_escape(r.site_name)} & {tex_escape(r.region_id)} & {r.capacity_mw:g} & "
            f"{r.latitude:.4f}, {r.longitude:.4f} & {r.nzra_latitude:.3f}, {r.nzra_longitude:.3f} \\\\"
        )
    parts.extend(
        table_chunks(
            h_rows,
            "Hydroelectric scheme & Region & MW & Powerhouse location & NZRA cell centre",
            "Table S3. Hydroelectric context extraction locations",
            h_intro,
            "llrll",
            per_page=36,
        )
    )

    # Table S4: 32 Stats NZ urban areas > 20,000 population (LINZ NZ Gazetteer)
    c_intro = (
        "New Zealand urban areas with estimated resident population greater than 20,000 ($n=32$; Stats~NZ subnational "
        "population estimates, June 2026) used to represent spatially varied urban and distributed-solar conditions in "
        "Figure~5 and Supplementary Figures~S1, S10, S12 and~S15. Coordinates and official place identifiers are taken "
        "from the Land Information New Zealand (LINZ) New Zealand Gazetteer (\\url{https://gazetteer.linz.govt.nz}); "
        "Hibiscus Coast is represented by its main urban centre, Whangapar\\={a}oa (LINZ ID~48115)."
    )
    c_rows = []
    for r in cities.sort_values("latitude", ascending=False).itertuples():
        c_rows.append(
            f"{tex_escape(r.site_name)} & {int(r.population_2026):,} & {tex_escape(r.region_id)} & "
            f"{int(r.linz_name_id)} & {r.latitude:.4f}, {r.longitude:.4f} & "
            f"{r.nzra_latitude:.3f}, {r.nzra_longitude:.3f} \\\\"
        )
    parts.extend(
        table_chunks(
            c_rows,
            "Urban area & Pop. (2026) & Region & LINZ ID & LINZ location & NZRA cell centre",
            "Table S4. New Zealand urban areas with population above 20,000",
            c_intro,
            "lrlrll",
            per_page=36,
        )
    )

    OUT.write_text("\n".join(parts) + "\n\\clearpage\n", encoding="utf-8")
    print(f"Wrote {OUT} ({len(s1_rows)} S1, {len(s2_rows)} S2 wind+solar, {len(h_rows)} S3 hydro, {len(c_rows)} S4 urban >20k).")


if __name__ == "__main__":
    main()
