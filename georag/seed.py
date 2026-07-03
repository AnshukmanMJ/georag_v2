SEED_DOCUMENTS = [
    # ── Glacial retreat ───────────────────────────────────────────────────────
    ("doc_glacial_001", "Satellite observations from 2015-2024 show accelerating glacial retreat in the Hindu Kush-Himalaya region. Ice loss rates have doubled since 2000, with glacier area shrinking by 22%. Downstream river flows show seasonal flux increases of 40% in spring melt periods."),
    ("doc_glacial_002", "InSAR analysis of the Karakoram glacier system reveals surge-type behavior in six major glaciers. Ice velocity measurements exceed 15 meters per day during surge phases. Proglacial lake formation detected at four terminus zones, increasing outburst flood risk significantly."),
    ("doc_glacial_003", "Mass balance measurements across 40 reference glaciers in the European Alps indicate cumulative ice thickness loss of 31 meters since 1980. Equilibrium line altitude has risen 180 meters. Ablation season extended by 28 days, accelerating melt even in high-elevation accumulation zones."),

    # ── Glacial Lake Outburst Floods (GLOF / jökulhlaup) ─────────────────────
    ("doc_glof_001", "Glacial lake outburst flood (GLOF) risk assessment in the Himalayan arc identifies 47 potentially dangerous proglacial lakes exceeding 0.5 km². Ice dam failure and moraine dam overtopping are the primary trigger mechanisms. Modelled peak discharge values range from 1,200 to 18,000 cubic meters per second."),
    ("doc_glof_002", "Jökulhlaup events in Iceland's Vatnajökull ice cap demonstrate subglacial geothermal triggering of outburst floods. Event volumes recorded between 0.8 and 3.2 cubic kilometers. Flood wave propagation models indicate peak discharge propagation at 45 km/h through braided outwash plains."),

    # ── Flooding ─────────────────────────────────────────────────────────────
    ("doc_flood_001", "Hydrological modeling of the Indus Basin indicates a 35% increase in peak discharge events during 2020-2024. Glacial lake outburst floods (GLOFs) have been recorded in 14 tributary valleys. Settlement risk assessment identifies 280,000 residents in high-exposure zones downstream."),
    ("doc_flood_002", "Synthetic aperture radar imagery captured a major flood inundation event in the lower Brahmaputra basin covering 4,200 square kilometers. Water extent analysis using Sentinel-1 data shows peak inundation persisting for 18 days. Agricultural damage estimated at 320,000 hectares of cropland submerged."),
    ("doc_flood_003", "Flash flood early warning systems in the Mekong Delta integrate SWOT satellite water surface elevation data with rainfall nowcasting. Lead time for community alerts averages 6.2 hours. Evacuation compliance rate rose to 84% after SMS-based dissemination protocols were implemented in 2022."),

    # ── Terrain deformation ───────────────────────────────────────────────────
    ("doc_terrain_001", "Differential GPS surveys across the western Anatolian fault system show 12mm annual horizontal displacement. LiDAR point cloud analysis reveals 3.2 meters of vertical offset accumulated since 1999. Ground subsidence rates in urban areas adjacent to the fault reach 8mm per year."),
    ("doc_terrain_002", "Post-earthquake deformation mapping using Sentinel-1 ascending and descending passes identifies a 180km surface rupture zone. Maximum coseismic displacement of 4.7 meters observed in central segment. Secondary landslide inventory catalogues 847 mass movement events triggered in adjacent slopes."),

    # ── Landslides ────────────────────────────────────────────────────────────
    ("doc_landslide_001", "Rainfall-triggered landslide susceptibility mapping in the Western Ghats uses a Random Forest model trained on 1,200 historical mass movement events. Critical antecedent rainfall threshold set at 180mm over 72 hours. Slope stability index derived from SRTM DEM identifies 34,000 km² of high-hazard terrain."),
    ("doc_landslide_002", "Persistent scatterer InSAR time series over the Three Gorges reservoir area detects pre-failure slope creep up to 22mm per month at 14 unstable slopes. Early warning thresholds trigger automated alerts at 8mm per week displacement velocity. Reservoir level fluctuation correlates with slope acceleration events at 0.78 significance."),

    # ── Vegetation & deforestation ────────────────────────────────────────────
    ("doc_vegetation_001", "NDVI time series analysis across the Sahel transition zone shows vegetation degradation across 1.2 million hectares from 2018-2024. Rainfall anomaly correlation coefficient of 0.87 with vegetation productivity loss. Soil organic carbon depletion measured at 2.1 tonnes per hectare per year in degraded zones."),
    ("doc_vegetation_002", "Amazon Basin deforestation monitoring using Landsat-8 and Sentinel-2 fusion detects 9,800 square kilometers of primary forest loss in 2023. Fragmentation index increased by 34% in core habitat zones. Edge effect analysis shows biodiversity impact extending 2.4km beyond cleared boundaries."),
    ("doc_vegetation_003", "Wildfire scar mapping using Sentinel-2 burn severity indices identifies 2.1 million hectares of high-severity burns across the boreal forest of Canada in the 2023 fire season. Post-fire NDVI recovery modelling projects 12-year canopy reestablishment timeline. Carbon flux estimates indicate 320 Mt CO₂ released."),

    # ── Urban heat islands ────────────────────────────────────────────────────
    ("doc_urban_001", "Multispectral thermal infrared imagery reveals urban heat island intensity peaking at 8.4°C above surrounding rural areas in summer months. Impervious surface coverage exceeds 78% in central districts. Green infrastructure deficit assessment identifies 14 priority zones requiring tree canopy intervention."),
    ("doc_urban_002", "Night-time light radiance analysis using VIIRS data tracks urban expansion across 23 secondary cities in Southeast Asia. Built-up area growth averages 6.2% annually between 2015-2024. Coastal encroachment mapping identifies 340 hectares of mangrove loss directly attributable to urban development."),
    ("doc_urban_003", "Urban flood risk assessment in Jakarta integrates land subsidence data (InSAR), impervious surface fraction (Sentinel-2), and 100-year flood return period modelling. Northern coastal districts show combined subsidence and sea-level rise exposure of 4.8mm per year. 2.1 million residents classified as high flood risk."),

    # ── Ocean & sea surface ───────────────────────────────────────────────────
    ("doc_ocean_001", "Sea surface temperature anomaly maps derived from MODIS show persistent warm pool formation in the Bay of Bengal exceeding +2.1°C above climatological baseline. Coral bleaching thermal stress alerts triggered across 68% of monitored reef systems. Cyclone intensification rates correlate with anomalous SST zones at 0.91 confidence."),
    ("doc_ocean_002", "Tropical cyclone rapid intensification events in the Arabian Sea have increased by 300% since 1990. Ocean heat content in the upper 300m provides the primary energy source. Pre-storm warm core eddy identification using altimetry data improves 36-hour intensity forecasts by 22%."),

    # ── Drought ───────────────────────────────────────────────────────────────
    ("doc_drought_001", "Soil moisture deficit index derived from SMAP satellite data identifies severe drought conditions across the Horn of Africa covering 890,000 square kilometers. Consecutive failed rainy seasons documented for third year. Pasture productivity decline of 65% threatens food security for an estimated 4.2 million pastoralists."),
    ("doc_drought_002", "Agricultural drought stress detection using Landsat-derived evapotranspiration models shows crop water deficit of 340mm across the Murray-Darling Basin. Irrigated cropland showing severe stress covers 420,000 hectares. Groundwater recharge deficit measured at 2.3 km³ below long-term average."),

    # ── Groundwater depletion ─────────────────────────────────────────────────
    ("doc_groundwater_001", "GRACE-FO satellite gravity anomaly time series quantifies groundwater storage depletion in the Central Valley aquifer at 3.2 km³ per year. Subsidence bowl identified in the San Joaquin Valley exceeding 70cm cumulative compaction since 2015. Aquifer recovery estimated at 80+ years under current extraction rates."),
    ("doc_groundwater_002", "InSAR surface deformation mapping over the North China Plain confirms aquifer compaction rates of 85mm per year in Hebei Province. Deep aquifer over-extraction accounts for 68% of observed subsidence signal. Agricultural groundwater withdrawal estimated at 22 km³ annually, far exceeding natural recharge."),

    # ── Sea level & coastal erosion ───────────────────────────────────────────
    ("doc_coastal_001", "Satellite altimetry from Jason-3 and Sentinel-6 shows global mean sea level rise of 3.7mm per year over the 2016-2024 period. Hotspot acceleration detected along the US East Coast and Bay of Bengal delta regions at 6-8mm per year. Tide gauge network cross-validation confirms satellite records within 0.4mm uncertainty."),
    ("doc_coastal_002", "Shoreline change analysis using 30 years of Landsat imagery quantifies erosion rates of 2.8 meters per year along the Niger River Delta coast. Mangrove buffer loss of 48,000 hectares since 1990 has removed natural wave attenuation. Storm surge modelling indicates 40% increase in flood extent under 1-meter sea level rise scenario."),

    # ── Permafrost ────────────────────────────────────────────────────────────
    ("doc_permafrost_001", "Active layer thickness measurements across the Siberian permafrost zone show 35cm deepening since 2000. Thermokarst lake expansion detected across 180,000 km² of continuous permafrost. Methane flux measurements at thaw lake margins average 42g CH₄ per m² per year, amplifying Arctic warming feedback."),
    ("doc_permafrost_002", "InSAR surface displacement over Yamal Peninsula tundra reveals heave and settlement cycles tied to permafrost freeze-thaw dynamics. Amplitude of annual ground surface displacement reaches 8.4cm in ice-rich yedoma deposits. Infrastructure damage risk index elevated for 34% of existing pipeline corridors."),

    # ── Polar ice sheets ──────────────────────────────────────────────────────
    ("doc_polar_001", "CryoSat-2 and ICESat-2 radar altimetry reveals Greenland ice sheet mass loss averaging 280 Gt per year from 2016-2024. Marine-terminating outlet glaciers account for 42% of total discharge. Surface melt runoff contribution has tripled since 1990, driven by increased summer temperature anomalies."),

    # ── Volcanic monitoring ───────────────────────────────────────────────────
    ("doc_volcanic_001", "Sentinel-1 SAR coherence analysis over Campi Flegrei caldera detects 18cm of ground uplift between January and September 2024. InSAR time series reveals asymmetric deformation pattern consistent with shallow magma intrusion at 3.2km depth. SO₂ flux measurements from Sentinel-5P TROPOMI confirm volcanic degassing intensification."),

    # ── Air quality / aerosols ────────────────────────────────────────────────
    ("doc_airquality_001", "Aerosol optical depth retrievals from MODIS Terra and Aqua track transboundary smoke transport from Southeast Asian peat fires affecting Singapore and Malaysia. PM2.5 surface concentration estimates derived from satellite AOD correlate with ground monitors at r=0.89. Health impact modelling identifies 6,800 excess respiratory cases per event day."),

    # ── Desertification ───────────────────────────────────────────────────────
    ("doc_desertification_001", "Albedo trend analysis using MODIS MCD43 product identifies land surface brightening of 0.012 per decade across degraded dryland margins in North Africa and Central Asia. Dust aerosol optical depth anomalies co-located with bare soil expansion zones. Wind erosion modelling estimates 2.8 Gt of topsoil mobilised annually from degraded dryland surfaces."),
]


def seed_index(indexer, force=False):
    existing = indexer.count()
    if existing > 0 and not force:
        print(f"Index already contains {existing} documents — skipping seed.")
        return existing

    print(f"Seeding index with {len(SEED_DOCUMENTS)} geospatial documents...")
    indexer.batch_index_texts(SEED_DOCUMENTS)
    print("Seed complete.")
    return len(SEED_DOCUMENTS)
