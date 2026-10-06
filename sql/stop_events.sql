-- One row per trip, stop and day: when the vehicle was due and how late it was.
--
-- Inputs (written by ingest.py):
--   data/interim/events/*.parquet          last record of each stop per trip and day
--   data/interim/static/<date>/*.parquet   weekly timetables
--
-- A trip's ids are stable across timetable releases, so each id takes its
-- attributes from the newest release that contains it.

CREATE OR REPLACE TABLE routes AS
SELECT route_id, route_short_name AS line, route_type, coalesce(route_desc, '') AS route_desc, agency_name
FROM (
    SELECT *, row_number() OVER (PARTITION BY route_id ORDER BY filename DESC) AS rn
    FROM read_parquet('data/interim/static/*/routes.parquet', filename = true, union_by_name = true)
)
WHERE rn = 1;

CREATE OR REPLACE TABLE trips AS
SELECT trip_id, route_id, CAST(direction_id AS INTEGER) AS direction_id, trip_headsign
FROM (
    SELECT *, row_number() OVER (PARTITION BY trip_id ORDER BY filename DESC) AS rn
    FROM read_parquet('data/interim/static/*/trips.parquet', filename = true, union_by_name = true)
)
WHERE rn = 1;

CREATE OR REPLACE TABLE stops AS
SELECT stop_id, stop_name, stop_lat, stop_lon, parent_station
FROM (
    SELECT *, row_number() OVER (PARTITION BY stop_id ORDER BY filename DESC) AS rn
    FROM read_parquet('data/interim/static/*/stops.parquet', filename = true, union_by_name = true)
)
WHERE rn = 1;

-- Length of each trip in the timetable, to know which stop is the last
CREATE OR REPLACE TABLE trip_length AS
SELECT trip_id, n_stops, planned_minutes
FROM (
    SELECT
        trip_id,
        max(stop_sequence) AS n_stops,
        -- GTFS times can pass 24:00 for trips after midnight
        (max(CAST(split_part(arrival_time, ':', 1) AS INTEGER) * 60 + CAST(split_part(arrival_time, ':', 2) AS INTEGER))
         - min(CAST(split_part(departure_time, ':', 1) AS INTEGER) * 60 + CAST(split_part(departure_time, ':', 2) AS INTEGER)))
            AS planned_minutes,
        max(filename) AS filename,
        row_number() OVER (PARTITION BY trip_id ORDER BY max(filename) DESC) AS rn
    FROM read_parquet('data/interim/static/*/stop_times.parquet', filename = true)
    GROUP BY trip_id, filename
)
WHERE rn = 1;

CREATE OR REPLACE TABLE stop_events AS
WITH ev AS (
    SELECT *
    FROM read_parquet('data/interim/events/*.parquet')
    -- A handful of records are hours off, usually a vehicle logged on the wrong trip
    WHERE abs(arrival_delay_s) < 3 * 3600
      AND abs(departure_delay_s) < 3 * 3600
)
SELECT
    CAST(strptime(ev.start_date, '%Y%m%d') AS DATE) AS service_date,
    ev.trip_id,
    t.route_id,
    r.line,
    CASE r.route_type
        WHEN '401' THEN 'Metro'
        WHEN '100' THEN 'Commuter rail'
        WHEN '900' THEN 'Tram and light rail'
        WHEN '1000' THEN 'Ferry'
        WHEN '700' THEN 'Bus'
        ELSE 'Other'
    END AS mode,
    r.route_desc,
    t.direction_id,
    t.trip_headsign,
    ev.stop_sequence,
    ev.stop_id,
    s.stop_name,
    s.stop_lat,
    s.stop_lon,
    s.parent_station,
    tl.n_stops,
    tl.planned_minutes,
    ev.stop_sequence = tl.n_stops AS is_last_stop,
    -- Scheduled departure = observed departure minus the delay, in Swedish local time
    timezone('Europe/Stockholm', to_timestamp(ev.departure_time - ev.departure_delay_s)) AS scheduled_time,
    ev.arrival_delay_s,
    ev.departure_delay_s,
    -- What a passenger feels: when the vehicle leaves their stop, or arrives at the last one
    CASE WHEN ev.stop_sequence = tl.n_stops THEN ev.arrival_delay_s ELSE ev.departure_delay_s END AS delay_s,
    ev.vehicle_id,
    -- how many of the 20 hours from 04:00 KoDa had for that day
    ev.hours_available
FROM ev
JOIN trips t USING (trip_id)
JOIN routes r USING (route_id)
LEFT JOIN stops s USING (stop_id)
LEFT JOIN trip_length tl USING (trip_id)
-- Demand-responsive and rail-replacement buses run to no fixed timetable
WHERE r.route_desc NOT IN ('Närtrafiken', 'Ersättningsbuss');

CREATE OR REPLACE TABLE cancellations AS
SELECT
    CAST(strptime(c.start_date, '%Y%m%d') AS DATE) AS service_date,
    c.trip_id,
    coalesce(t.route_id, c.route_id) AS route_id
FROM read_parquet('data/interim/cancelled/*.parquet') c
LEFT JOIN trips t USING (trip_id);
