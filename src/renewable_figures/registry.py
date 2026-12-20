"""Public figure identifiers follow the supplied paper and accompanying supplement."""

from functools import partial

from . import (
    drought_episodes,
    historical,
    island_weather,
    operating,
    evaluation,
    locations,
    regional_seasons,
    regions,
    resources,
    supplement,
)

from . import paper_sites

FIGURES = {
    "f07_site_spells": paper_sites.spell_geography,
    "f07_spell_boxes": paper_sites.spell_boxes,
    "f07_seasonal_frequency_boxes": paper_sites.seasonal_frequency_boxes,
    "s15_annual_and_record_spells": paper_sites.annual_and_record_spells,
    "s30_operating_boxes": paper_sites.operating_boxes,
    "s27_site_locator": paper_sites.locator,
    "s28_seasonal_solar": paper_sites.solar_cycle,
    "s29_record_spells": paper_sites.record_spells,
    "f03_resources": resources.overview,
    "v03_july_june": partial(regional_seasons.resources_with_cycles, july=True),
    "v08_events_temperature_rainfall": partial(regions.widespread, temperature=True, rainfall=True),
    "v13_composites_temperature_rainfall": partial(
        regions.widespread, composite=True, temperature=True, rainfall=True
    ),
    "f08_widespread_events_island_circulation": partial(island_weather.figure, rainfall_pct=False),
    "v08_island_circulation": island_weather.figure,
    "v13_island_circulation": partial(island_weather.figure, composite=True),
    "v13_island_circulation_summer": partial(island_weather.figure, composite=True, season="DJF"),
    "v13_island_circulation_autumn": partial(island_weather.figure, composite=True, season="MAM"),
    "v13_island_circulation_winter": partial(island_weather.figure, composite=True, season="JJA"),
    "v13_island_circulation_spring": partial(island_weather.figure, composite=True, season="SON"),
    "v08_events_temperature": partial(regions.widespread, temperature=True),
    "v13_composites_temperature": partial(regions.widespread, composite=True, temperature=True),
    "f03_resources_with_cycles": regional_seasons.resources_with_cycles,
    "f01_events": resources.event_examples,
    "f02_solar_days": resources.solar_examples,
    "f04_regional_resources": regions.regional_resources,
    "f04_regional_resources_seasonal": regional_seasons.seasonal_resource_comparison,
    "f06_intermittency": resources.intermittency,
    "f07_regional_conditions": regions.drought_geography,
    "f08_widespread_events": regions.widespread,
    "f09_drought_extent": regions.extent_probability,
    "f09_drought_events_per_year": drought_episodes.events_per_year,
    "f09_drought_event_longest": drought_episodes.longest_episodes,
    "f09_drought_event_spread": drought_episodes.duration_spread,
    "f13_dependence": regions.dependence,
    "s01_vcsn_climatology": evaluation.climatology,
    "s02_wind_sites_2011": partial(evaluation.daily_comparison, group="sites", year=2011),
    "s03_wind_sites_2013": partial(evaluation.daily_comparison, group="sites", year=2013),
    "s04_high_elevation_2011": partial(
        evaluation.daily_comparison, group="high_elevation", year=2011
    ),
    "s05_high_elevation_2013": partial(
        evaluation.daily_comparison, group="high_elevation", year=2013
    ),
    "s06_urban_2011": partial(evaluation.daily_comparison, group="urban", year=2011),
    "s07_urban_2013": partial(evaluation.daily_comparison, group="urban", year=2013),
    "s08_site_distributions": supplement.site_ranges,
    "s09_seasonal_resources": supplement.seasonal_resources,
    "s09_seasonal_wind": supplement.seasonal_wind,
    "f04_05_operating_conditions": operating.operating_states,
    "s10_extent_persistence": supplement.extent_and_deficit,
    "s11_synoptic": supplement.synoptic,
    "s12_event_environment": supplement.engineering_events,
    "s20_southland_output": supplement.southland_output,
    "s13_event_composites": partial(regions.widespread, composite=True),
    "s16_seasonal_dependence": supplement.seasonal_dependence,
    "s17_drought_pair_maps": locations.pair_geography,
    "s18_drought_persistence_maps": supplement.drought_maps,
    "s19_site_exposure": supplement.site_exposure,
    "s20_named_site_states": locations.site_states,
    "s22_seasonal_drought_extent": partial(regions.extent_probability, family="seasonal_p25"),
    "s26_regional_seasonal_cycle": regional_seasons.monthly_resource_cycles,
    "c01_historical_trends": historical.trend_figure,
    "c04_national_series": historical.national_trends,
}
