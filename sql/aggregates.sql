-- Small summary tables for the README, notebook and dashboard.
-- Needs the stop_events and cancellations tables from stop_events.sql.
--
-- On time means leaving between 1 minute early and 3 minutes late, close to the
-- window SL itself reports. Late is more than 3 minutes, very late more than 10.

CREATE OR REPLACE MACRO on_time(d) AS (d BETWEEN -60 AND 180);

-- Rush hours are 07:00-09:00 and 16:00-18:00 on weekdays
CREATE OR REPLACE MACRO period(ts) AS (
    CASE
        WHEN isodow(ts) >= 6 THEN 'Weekend'
        WHEN hour(ts) IN (7, 8, 16, 17) THEN 'Weekday rush'
        ELSE 'Weekday off-peak'
    END
);

CREATE OR REPLACE TABLE daily AS
WITH obs AS (
    SELECT
        service_date,
        mode,
        count(*) AS stop_events,
        count(DISTINCT trip_id) AS trips,
        max(hours_available) AS hours_available,
        avg(on_time(delay_s)::INT) AS on_time,
        avg((delay_s > 180)::INT) AS late,
        avg((delay_s > 600)::INT) AS very_late,
        avg(delay_s) AS mean_delay_s,
        quantile_cont(delay_s, 0.9) AS p90_delay_s,
        -- Delay at the end of the trip, which is what a commuter riding to the end feels
        avg(CASE WHEN is_last_stop THEN delay_s END) AS mean_final_delay_s
    FROM stop_events
    GROUP BY ALL
),
canc AS (
    SELECT
        c.service_date,
        CASE r.route_type
            WHEN '401' THEN 'Metro' WHEN '100' THEN 'Commuter rail' WHEN '900' THEN 'Tram and light rail'
            WHEN '1000' THEN 'Ferry' WHEN '700' THEN 'Bus' ELSE 'Other'
        END AS mode,
        count(DISTINCT c.trip_id) AS cancelled_trips
    FROM cancellations c
    JOIN routes r USING (route_id)
    WHERE r.route_desc NOT IN ('Närtrafiken', 'Ersättningsbuss')
    GROUP BY ALL
)
SELECT obs.*, coalesce(canc.cancelled_trips, 0) AS cancelled_trips,
       coalesce(canc.cancelled_trips, 0) / (obs.trips + coalesce(canc.cancelled_trips, 0)) AS cancelled_share
FROM obs
LEFT JOIN canc USING (service_date, mode)
ORDER BY service_date, mode;

CREATE OR REPLACE TABLE by_hour AS
SELECT
    mode,
    CASE WHEN isodow(scheduled_time) <= 5 THEN 'Weekday' WHEN isodow(scheduled_time) = 6 THEN 'Saturday' ELSE 'Sunday' END AS day_type,
    hour(scheduled_time) AS hour,
    count(*) AS stop_events,
    avg(on_time(delay_s)::INT) AS on_time,
    avg((delay_s > 180)::INT) AS late,
    avg(delay_s) AS mean_delay_s,
    quantile_cont(delay_s, 0.9) AS p90_delay_s
FROM stop_events
GROUP BY ALL
ORDER BY ALL;

CREATE OR REPLACE TABLE by_weekday_hour AS
SELECT
    mode,
    isodow(scheduled_time) AS weekday,
    hour(scheduled_time) AS hour,
    count(*) AS stop_events,
    avg(on_time(delay_s)::INT) AS on_time,
    avg(delay_s) AS mean_delay_s
FROM stop_events
GROUP BY ALL
ORDER BY ALL;

CREATE OR REPLACE TABLE lines AS
WITH obs AS (
    SELECT
        mode, line, route_desc,
        count(*) AS stop_events,
        count(DISTINCT (trip_id, service_date)) AS trips,
        avg(on_time(delay_s)::INT) AS on_time,
        avg((delay_s > 180)::INT) AS late,
        avg(delay_s) AS mean_delay_s,
        quantile_cont(delay_s, 0.5) AS median_delay_s,
        quantile_cont(delay_s, 0.9) AS p90_delay_s,
        avg(CASE WHEN is_last_stop THEN delay_s END) AS mean_final_delay_s,
        avg(planned_minutes) AS planned_minutes
    FROM stop_events
    GROUP BY ALL
),
canc AS (
    SELECT r.line, r.route_type, count(*) AS cancelled_trips
    FROM cancellations c JOIN routes r USING (route_id)
    GROUP BY ALL
)
SELECT obs.*, coalesce(canc.cancelled_trips, 0) AS cancelled_trips
FROM obs
LEFT JOIN canc ON canc.line = obs.line
    AND canc.route_type = CASE obs.mode WHEN 'Metro' THEN '401' WHEN 'Commuter rail' THEN '100'
        WHEN 'Tram and light rail' THEN '900' WHEN 'Ferry' THEN '1000' ELSE '700' END
ORDER BY mode, line;

-- Delay by how far along the trip the stop is, in tenths of the route
CREATE OR REPLACE TABLE by_progress AS
SELECT
    mode,
    least(floor(10.0 * (stop_sequence - 1) / greatest(n_stops - 1, 1)), 9)::INT AS progress_decile,
    count(*) AS stop_events,
    avg(delay_s) AS mean_delay_s,
    avg(on_time(delay_s)::INT) AS on_time
FROM stop_events
WHERE n_stops >= 5
GROUP BY ALL
ORDER BY ALL;

CREATE OR REPLACE TABLE stops_summary AS
SELECT
    stop_id,
    any_value(stop_name) AS stop_name,
    any_value(stop_lat) AS lat,
    any_value(stop_lon) AS lon,
    mode,
    count(*) AS stop_events,
    count(DISTINCT line) AS lines,
    avg(on_time(delay_s)::INT) AS on_time,
    avg(delay_s) AS mean_delay_s,
    quantile_cont(delay_s, 0.9) AS p90_delay_s
FROM stop_events
WHERE stop_lat IS NOT NULL
GROUP BY stop_id, mode
HAVING count(*) >= 500;

-- Where time is lost: the change in delay between leaving one stop and
-- arriving at the next on the same trip. Positive means the vehicle fell
-- further behind on that stretch of road or track; time spent standing at stops
-- is left out.
CREATE OR REPLACE TABLE segments AS
WITH pairs AS (
    SELECT
        mode, line, service_date, trip_id,
        lag(stop_id) OVER w AS from_stop,
        stop_id AS to_stop,
        lag(stop_sequence) OVER w AS from_seq,
        stop_sequence AS to_seq,
        arrival_delay_s - lag(departure_delay_s) OVER w AS running_gain_s,
        date_diff('second', lag(scheduled_time) OVER w, scheduled_time) AS scheduled_s,
        period(scheduled_time) AS period,
        is_last_stop
    FROM stop_events
    WINDOW w AS (PARTITION BY service_date, trip_id ORDER BY stop_sequence)
)
SELECT
    p.mode,
    p.from_stop,
    p.to_stop,
    any_value(sf.stop_name) AS from_name,
    any_value(st.stop_name) AS to_name,
    any_value(sf.stop_lat) AS from_lat,
    any_value(sf.stop_lon) AS from_lon,
    any_value(st.stop_lat) AS to_lat,
    any_value(st.stop_lon) AS to_lon,
    string_agg(DISTINCT p.line, ', ' ORDER BY p.line) AS lines,
    count(*) AS traversals,
    avg(p.scheduled_s) AS scheduled_s,
    -- straight-line distance in metres
    2 * 6371000 * asin(sqrt(
        pow(sin(radians(any_value(st.stop_lat) - any_value(sf.stop_lat)) / 2), 2)
        + cos(radians(any_value(sf.stop_lat))) * cos(radians(any_value(st.stop_lat)))
          * pow(sin(radians(any_value(st.stop_lon) - any_value(sf.stop_lon)) / 2), 2)
    )) AS distance_m,
    avg(p.running_gain_s) AS mean_gain_s,
    avg(CASE WHEN p.period = 'Weekday rush' THEN p.running_gain_s END) AS rush_gain_s,
    avg(CASE WHEN p.period = 'Weekday off-peak' THEN p.running_gain_s END) AS offpeak_gain_s,
    avg(CASE WHEN p.period = 'Weekend' THEN p.running_gain_s END) AS weekend_gain_s,
    quantile_cont(p.running_gain_s, 0.9) AS p90_gain_s
FROM pairs p
JOIN stops sf ON sf.stop_id = p.from_stop
JOIN stops st ON st.stop_id = p.to_stop
-- Only directly consecutive stops, so a gap in the data does not count as one long stretch.
-- The last stop is left out: the feed often logs the arrival there late, when
-- the vehicle signs off the trip.
WHERE p.to_seq = p.from_seq + 1 AND NOT p.is_last_stop
GROUP BY p.mode, p.from_stop, p.to_stop
HAVING count(*) >= 300;

CREATE OR REPLACE TABLE mode_summary AS
SELECT
    mode,
    count(*) AS stop_events,
    count(DISTINCT (trip_id, service_date)) AS trips,
    avg((delay_s < -60)::INT) AS early,
    avg(on_time(delay_s)::INT) AS on_time,
    avg((delay_s > 180 AND delay_s <= 600)::INT) AS late,
    avg((delay_s > 600)::INT) AS very_late,
    avg(delay_s) AS mean_delay_s,
    quantile_cont(delay_s, 0.5) AS median_delay_s,
    quantile_cont(delay_s, 0.9) AS p90_delay_s
FROM stop_events
GROUP BY mode
ORDER BY stop_events DESC;

-- Punctuality at the first stop alone, where most operators measure it
CREATE OR REPLACE TABLE first_stop_summary AS
SELECT
    mode,
    count(*) AS departures,
    avg(on_time(delay_s)::INT) AS on_time,
    avg((delay_s > 180)::INT) AS late
FROM stop_events
WHERE stop_sequence = 1
GROUP BY mode;
