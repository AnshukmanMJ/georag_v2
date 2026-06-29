SEED_DOCUMENTS = [
    ("doc_glacial_001", "Satellite observations from 2015-2024 show accelerating glacial retreat in the Hindu Kush-Himalaya region. Ice loss rates have doubled since 2000, with glacier area shrinking by 22%. Downstream river flows show seasonal flux increases of 40% in spring melt periods."),
    ("doc_glacial_002", "InSAR analysis of the Karakoram glacier system reveals surge-type behavior in six major glaciers. Ice velocity measurements exceed 15 meters per day during surge phases. Proglacial lake formation detected at four terminus zones, increasing outburst flood risk significantly."),
    ("doc_flood_001", "Hydrological modeling of the Indus Basin indicates a 35% increase in peak discharge events during 2020-2024. Glacial lake outburst floods (GLOFs) have been recorded in 14 tributary valleys. Settlement risk assessment identifies 280,000 residents in high-exposure zones downstream."),
    ("doc_flood_002", "Synthetic aperture radar imagery captured a major flood inundation event in the lower Brahmaputra basin covering 4,200 square kilometers. Water extent analysis using Sentinel-1 data shows peak inundation persisting for 18 days. Agricultural damage estimated at 320,000 hectares of cropland submerged."),
    ("doc_terrain_001", "Differential GPS surveys across the western Anatolian fault system show 12mm annual horizontal displacement. LiDAR point cloud analysis reveals 3.2 meters of vertical offset accumulated since 1999. Ground subsidence rates in urban areas adjacent to the fault reach 8mm per year."),
    ("doc_terrain_002", "Post-earthquake deformation mapping using Sentinel-1 ascending and descending passes identifies a 180km surface rupture zone. Maximum coseismic displacement of 4.7 meters observed in central segment. Secondary landslide inventory catalogues 847 mass movement events triggered in adjacent slopes."),
    ("doc_vegetation_001", "NDVI time series analysis across the Sahel transition zone shows vegetation degradation across 1.2 million hectares from 2018-2024. Rainfall anomaly correlation coefficient of 0.87 with vegetation productivity loss. Soil organic carbon depletion measured at 2.1 tonnes per hectare per year in degraded zones."),
    ("doc_vegetation_002", "Amazon Basin deforestation monitoring using Landsat-8 and Sentinel-2 fusion detects 9,800 square kilometers of primary forest loss in 2023. Fragmentation index increased by 34% in core habitat zones. Edge effect analysis shows biodiversity impact extending 2.4km beyond cleared boundaries."),
    ("doc_urban_001", "Multispectral thermal infrared imagery reveals urban heat island intensity peaking at 8.4°C above surrounding rural areas in summer months. Impervious surface coverage exceeds 78% in central districts. Green infrastructure deficit assessment identifies 14 priority zones requiring tree canopy intervention."),
    ("doc_urban_002", "Night-time light radiance analysis using VIIRS data tracks urban expansion across 23 secondary cities in Southeast Asia. Built-up area growth averages 6.2% annually between 2015-2024. Coastal encroachment mapping identifies 340 hectares of mangrove loss directly attributable to urban development."),
    ("doc_ocean_001", "Sea surface temperature anomaly maps derived from MODIS show persistent warm pool formation in the Bay of Bengal exceeding +2.1°C above climatological baseline. Coral bleaching thermal stress alerts triggered across 68% of monitored reef systems. Cyclone intensification rates correlate with anomalous SST zones at 0.91 confidence."),
    ("doc_drought_001", "Soil moisture deficit index derived from SMAP satellite data identifies severe drought conditions across the Horn of Africa covering 890,000 square kilometers. Consecutive failed rainy seasons documented for third year. Pasture productivity decline of 65% threatens food security for an estimated 4.2 million pastoralists."),
]


def seed_index(indexer, force=False):
    existing = indexer.collection.count()
    if existing > 0 and not force:
        print(f"Index already contains {existing} documents — skipping seed.")
        return existing

    print(f"Seeding index with {len(SEED_DOCUMENTS)} geospatial documents...")
    indexer.batch_index_texts(SEED_DOCUMENTS)
    print("Seed complete.")
    return len(SEED_DOCUMENTS)
