-- =============================================================================
-- Urban Cadastral AI — 5 Ready-to-Run PostGIS Analytical Spatial SQL Queries
-- =============================================================================

-- 1. Parcels with > 10% Area Change (Comparing Auto-Adjusted Legacy vs Final AI/Verified Parcels)
SELECT
    pf.run_id,
    pf.parcel_code,
    pf.block_code,
    pa.parcel_code AS legacy_parcel_code,
    ROUND(ST_Area(pa.geom)::numeric, 2) AS adjusted_legacy_area_sqm,
    ROUND(ST_Area(pf.geom)::numeric, 2) AS final_area_sqm,
    ROUND(
        (((ST_Area(pf.geom) - ST_Area(pa.geom)) / NULLIF(ST_Area(pa.geom), 0)) * 100.0)::numeric,
        2
    ) AS area_change_pct,
    pf.boundary_state
FROM parcels_final pf
JOIN parcels_adjusted pa
    ON pf.run_id = pa.run_id
   AND ST_Intersects(pf.geom, pa.geom)
   AND (ST_Area(ST_Intersection(pf.geom, pa.geom)) / NULLIF(LEAST(ST_Area(pf.geom), ST_Area(pa.geom)), 0)) > 0.35
WHERE ABS((ST_Area(pf.geom) - ST_Area(pa.geom)) / NULLIF(ST_Area(pa.geom), 0)) > 0.10
ORDER BY ABS(ST_Area(pf.geom) - ST_Area(pa.geom)) DESC;

-- 2. Encroachment Area Aggregated by Spatial Block / Ward
SELECT
    pe.run_id,
    COALESCE(pe.block_code, 'UNASSIGNED_BLOCK') AS block_code,
    COUNT(me.id) AS encroachment_incidents,
    ROUND(SUM(COALESCE(me.encroachment_area_sqm, 0.0))::numeric, 2) AS total_encroachment_sqm,
    ROUND(MAX(COALESCE(me.encroachment_area_sqm, 0.0))::numeric, 2) AS max_single_encroachment_sqm
FROM mismatches_errors me
LEFT JOIN parcels_extracted pe
    ON me.run_id = pe.run_id
   AND (me.ai_parcel_code = pe.parcel_code OR me.legacy_parcel_code = pe.parcel_code)
WHERE me.mismatch_type = 'Encroachment'
GROUP BY pe.run_id, COALESCE(pe.block_code, 'UNASSIGNED_BLOCK')
ORDER BY total_encroachment_sqm DESC;

-- 3. Top 20 Highest-Displacement Parcels (Legacy Original vs Auto-Adjusted / AI Centroid Shift)
SELECT
    po.run_id,
    po.parcel_code AS legacy_parcel_code,
    pa.parcel_code AS adjusted_parcel_code,
    ROUND(ST_Distance(ST_Centroid(po.geom), ST_Centroid(pa.geom))::numeric, 4) AS centroid_displacement_m,
    ROUND(ST_HausdorffDistance(po.geom, pa.geom)::numeric, 4) AS hausdorff_distance_m,
    ST_AsText(ST_MakeLine(ST_Centroid(po.geom), ST_Centroid(pa.geom))) AS displacement_vector_wkt
FROM parcels_old po
JOIN parcels_adjusted pa
    ON po.run_id = pa.run_id
   AND po.parcel_code = pa.parcel_code
ORDER BY centroid_displacement_m DESC
LIMIT 20;

-- 4. Topological Overlaps, Self-Intersections & Sliver Polygon Audit
SELECT
    a.run_id,
    a.parcel_code AS parcel_a,
    b.parcel_code AS parcel_b,
    CASE
        WHEN NOT ST_IsValid(a.geom) THEN 'INVALID_SELF_INTERSECTION'
        WHEN ST_Area(a.geom) < 15.0 THEN 'SLIVER_POLYGON'
        ELSE 'PARCEL_OVERLAP'
    END AS topology_issue_type,
    ROUND(COALESCE(ST_Area(ST_Intersection(a.geom, b.geom)), 0.0)::numeric, 3) AS overlap_area_sqm
FROM parcels_final a
LEFT JOIN parcels_final b
    ON a.run_id = b.run_id
   AND a.id < b.id
   AND ST_Intersects(a.geom, b.geom)
   AND ST_Area(ST_Intersection(a.geom, b.geom)) > 0.25
WHERE (NOT ST_IsValid(a.geom))
   OR (ST_Area(a.geom) < 15.0)
   OR (b.id IS NOT NULL)
ORDER BY overlap_area_sqm DESC;

-- 5. Low-Confidence & Inferred-Occluded Boundaries Requiring Field Survey
SELECT
    b.run_id,
    b.boundary_code,
    b.parcel_code,
    b.block_code,
    b.boundary_state,
    ROUND(b.confidence_score::numeric, 3) AS confidence_score,
    b.occlusion_reason,
    ROUND(b.length_m::numeric, 2) AS segment_length_m,
    ST_AsGeoJSON(b.geom) AS segment_geojson
FROM boundaries b
WHERE b.boundary_state = 'inferred_occluded'
   OR b.is_occluded = TRUE
   OR b.confidence_score < 0.55
ORDER BY b.confidence_score ASC, b.length_m DESC;
