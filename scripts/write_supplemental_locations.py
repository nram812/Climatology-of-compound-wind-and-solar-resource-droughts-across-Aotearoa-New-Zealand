"""Generate paper/supplemental/locations.tex (Tables S1--S4) from site datasets."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "paper/supplemental/locations.tex"
REPO_URL = (
    "https://github.com/nram812/"
    "Climatology-of-compound-wind-and-solar-resource-droughts-across-Aotearoa-New-Zealand"
)


def tex_escape(s: str) -> str:
    return (
        str(s)
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("_", r"\_")
        .replace("–", "--")
        .replace("—", "--")
    )


def tex_href(url: str, label: str) -> str:
    url = str(url or "").strip()
    if not url or url == "nan":
        return label
    safe_url = url.replace("%", r"\%").replace("#", r"\#")
    return rf"\href{{{safe_url}}}{{{label}}}"


def table_chunks(
    rows: list[str],
    header: str,
    title: str,
    intro: str,
    colspec: str,
    per_page: int = 34,
    footer_notes: str = "",
) -> list[str]:
    blocks = []
    starts = list(range(0, len(rows), per_page))
    for idx_b, start in enumerate(starts):
        chunk = rows[start : start + per_page]
        heading = title if start == 0 else f"{title} (continued)"
        block = [f"\\clearpage\\section*{{{heading}}}"]
        if start == 0 and intro:
            block.append(intro)
        block.append(
            f"\\begin{{center}}\\scriptsize\\setlength{{\\tabcolsep}}{{4pt}}\\begin{{tabular}}{{{colspec}}}\\hline"
        )
        block.append(header + r" \\ \hline")
        block.extend(chunk)
        block.append(r"\hline\end{tabular}\end{center}")
        if idx_b == len(starts) - 1 and footer_notes:
            block.append(footer_notes)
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
        "turbine-array medoid extracted from Land Information New Zealand (LINZ)-derived mapping; for high-elevation "
        "and urban diagnostic points, target coordinates give the fixed diagnostic target. NZRA cell centre gives the "
        "sampled 1.5-km land cell, and elevation is the VCSN grid elevation in metres. *High-elevation points are "
        "compared in Figures~S5--S6. Station coverage is sparse at high elevations, and NZRA and VCSN can represent "
        "different elevations at the same location."
    )
    parts = table_chunks(
        s1_rows,
        "Location & Group & Target lat & Target lon & NZRA cell centre & VCSN elev. (m)",
        "Table S1. NZRA--VCSN comparison locations",
        s1_intro,
        "llllll",
        per_page=30,
    )

    # Table S2: Operating wind farms (19) and utility-scale solar farms (22)
    s2_intro = (
        "Coordinates are signed decimal degrees (latitude, longitude), and site names link directly to operator or "
        "project information pages. Operating wind and utility-scale solar assets were compiled from Electricity "
        "Authority generation datasets "
        "(\\href{https://www.emi.ea.govt.nz/Wholesale/Datasets/Generation/GenerationFleet/Existing}{Existing Generation Fleet}), "
        "supplemented with commercial wind farms and embedded utility-scale solar plants ($\\ge$1~MW, including "
        "Rosedale Floating Solar). Because Electricity Authority network supply point records report grid-connection "
        "substation (POC) coordinates rather than physical plant footprints for several assets, site coordinates were "
        "extracted from Land Information New Zealand (LINZ)-derived mapping and public project records. While "
        "on-site POCs agree closely with plant footprints (for example Harapaki, West Wind and Te Herenga o Te R\\={a}, "
        "all within 3~km), other assets connect to distant substations (for example Te Uku lies 22.5~km from Te Kowhai "
        "POC, Mahinerangi 47.1~km from Halfway Bush POC, White Hill 62.8~km from North Makarewa POC, and Pukenui "
        "90.5~km from Kaikohe POC). Capacities report maximum installed AC capacity (MW, consistent with Electricity "
        "Authority records); for utility-scale solar farms, DC panel peak capacity (MWp) is shown in "
        "parentheses where publicly reported. Complete site tables and source URLs are available in "
        "\\texttt{data/nz\\_renewable\\_sites.csv} in the accompanying "
        f"\\href{{{REPO_URL}}}{{GitHub repository}}. "
        "NZRA coordinates give the centre of the sampled 1.5-km land cell."
    )

    # Footnote markers keyed by site_name (bracketed markers avoid uncached 6pt superscript fonts)
    fn_marks = {
        "Waipipi": " [a]",
        "Te Rere Hau": " [b]",
        "Mahinerangi": " [c]",
        "Flat Hill": " [d]",
        "Pāmu Rā ki Whitianga": " [e]",
        "Rangimārie (Kopuku)": " [f]",
        "Tauhei": " [g]",
        "Rangitāiki (Edgecumbe)": " [h]",
        "Dannevirke": " [i]",
    }

    s2_rows = []
    for r in wind_solar.itertuples():
        res_lbl = "Wind" if r.resource == "wind" else "Utility solar"
        mark = fn_marks.get(r.site_name, "")
        linked_name = tex_href(getattr(r, "source_url", ""), tex_escape(r.site_name)) + mark
        if r.resource == "wind":
            cap_str = f"{r.capacity_mw:g}"
        else:
            mwp = getattr(r, "capacity_mwp", float("nan"))
            if pd.notna(mwp):
                cap_str = f"{r.capacity_mw:g} ({mwp:g})"
            else:
                cap_str = f"{r.capacity_mw:g}"
        s2_rows.append(
            f"{linked_name} & {res_lbl} & {tex_escape(r.region_id)} & {cap_str} & "
            f"{r.latitude:.4f}, {r.longitude:.4f} & {r.nzra_latitude:.3f}, {r.nzra_longitude:.3f} \\\\"
        )

    s2_notes = (
        "\\noindent\\scriptsize "
        "[a]~Waipipi: 133~MW nameplate (31 × 4.3~MW turbines, Electricity Authority register); "
        "Mercury's webpage lists 113~MW maximum capacity. "
        "[b]~Te Rere Hau: 48.5~MW existing; repowering consented up to 172~MW. "
        "[c]~Mahinerangi: 36~MW Stage~1; Stage~2 expansion (Puke Kapo Hau, 192~MW, 40 turbines) under construction. "
        "[d]~Flat Hill: capacity reference from \\href{https://www.thewindpower.net/windfarm_en_751_flat-hill.php}{The Wind Power}. "
        "[e]~P\\={a}mu R\\={a} ki Whitianga: 23.8~MWac / 33~MWp "
        "(\\href{https://newenergy.nz/project/lodestone-pamu-ra-ki-whitianga/}{New Energy} reports about 49~GWh annual generation). "
        "[f]~Rangim\\={a}rie (Kopuku): coordinates (385 Coalfields Rd) obtained from the "
        "\\href{https://www.epa.govt.nz/assets/Uploads/Documents/Fast-track-consenting/NBEA-process/NBEA-AnniesWay/Reports-and-advice/RFI2-1a/004-ECM_3608987_v1_Appendix-H-Landscape-Effects-Assessment.pdf}{EPA landscape assessment report}. "
        "[g]~Tauhei: 147~MWac in Electricity Authority register (150~MWac / 202~MWp developer rating); "
        "planned extension under \\href{https://www.fasttrack.govt.nz/projects/tauhei-solar-farm-extension}{Fast-track consenting}. "
        "[h]~Rangit\\={a}iki (Edgecumbe): Genesis Energy's separate 136~MW "
        "\\href{https://www.genesisenergy.co.nz/about/generation/tihori-solar-farm}{Tihori (Edgecumbe) solar farm} "
        "is new infrastructure under construction and is not included in this analysis. "
        "[i]~Dannevirke: 19~MWac / 23~MWp Stage~1; a larger expansion is planned nearby. "
        "Additional project references: "
        "\\href{https://energyawards.co.nz/awards/860116/energy-project-year/lodestone-energy}{Kohir\\={a}}, "
        "\\href{https://sitrep.nz/stations/papareireia}{Papareirei\\={a}}, "
        "\\href{https://www.wel.co.nz/about-us/news/newpower-energises-taiohi-solar-farm-delivering-new-resilience-for-the-waikato-region/}{Taiohi}, "
        "and \\href{https://business.scoop.co.nz/2026/08/06/lodestone-powers-up-its-fifth-solar-farm-and-first-in-the-south-island/}{Clandeboye}.\\normalsize"
    )

    parts.extend(
        table_chunks(
            s2_rows,
            "Site & Resource & Region & MW (MWp) & Site location & NZRA cell centre",
            "Table S2. Wind-farm and utility-scale solar extraction locations",
            s2_intro,
            "lllrll",
            per_page=24,
            footer_notes=s2_notes,
        )
    )

    # Table S3: Hydroelectric stations/schemes (31 non-redundant physical schemes)
    h_intro = (
        "Hydroelectric schemes used as rainfall context in Figure~3a and Supplementary Figures~S1, S9 and~S10 "
        "($n=31$); scheme names link to operator asset pages. Starting from the Electricity Authority generation "
        "fleet, duplicate substation entries (Arapuni and Roxburgh) were merged, P\\={a}tea (missing coordinates in "
        "the network supply point table) was restored, and closely spaced same-river cascade stations within 10~km "
        "were grouped into single representative scheme locations (Waip\\={a}pa--Whakamaru, "
        "\\={A}tiamuri--\\={O}hakuri, Waikaremoana, \\={O}hau~A--C, Aviemore--Waitaki and Waipori~1A--4). As with "
        "wind and solar sites, distant substation POCs (for example Wheao \\& Flaxy 62.0~km from Rotorua, Cobb "
        "49.7~km from Stoke, Highbank 41.3~km from Ashburton and Teviot 39.8~km from Clyde) were replaced with "
        "physical powerhouse coordinates from LINZ-derived mapping. Point rainfall is shown solely as "
        "hydro-climatological context rather than catchment-wide inflow."
    )
    h_rows = []
    for r in hydro.sort_values("latitude", ascending=False).itertuples():
        linked_h = tex_href(getattr(r, "source_url", ""), tex_escape(r.site_name))
        h_rows.append(
            f"{linked_h} & {tex_escape(r.region_id)} & {r.capacity_mw:g} & "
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
        "from the Land Information New Zealand (LINZ) New Zealand Gazetteer (\\url{https://gazetteer.linz.govt.nz}) "
        "and archived in \\texttt{data/nz\\_cities\\_towns.csv} in the accompanying "
        f"\\href{{{REPO_URL}}}{{GitHub repository}}; "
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
    print(
        f"Wrote {OUT} ({len(s1_rows)} S1, {len(s2_rows)} S2 wind+solar, "
        f"{len(h_rows)} S3 hydro, {len(c_rows)} S4 urban >20k)."
    )


if __name__ == "__main__":
    main()
