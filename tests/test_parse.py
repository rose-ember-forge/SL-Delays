from google.transit import gtfs_realtime_pb2 as pb

from sldelays.parse import parse_snapshot

T0 = 1_790_000_000


def feed(ts: int, trips: list[tuple[str, list[tuple[int, int, int]]]], cancelled: tuple[str, ...] = ()) -> bytes:
    """A FeedMessage; each trip is (trip_id, [(stop_sequence, departure_time, delay), ...])."""
    m = pb.FeedMessage()
    m.header.gtfs_realtime_version = "2.0"
    m.header.timestamp = ts
    for trip_id, stops in trips:
        e = m.entity.add(id=trip_id)
        e.trip_update.trip.trip_id = trip_id
        e.trip_update.trip.start_date = "20260115"
        for seq, t, delay in stops:
            s = e.trip_update.stop_time_update.add(stop_sequence=seq, stop_id=f"stop{seq}")
            s.arrival.time, s.arrival.delay = t - 20, delay - 20
            s.departure.time, s.departure.delay = t, delay
    for trip_id in cancelled:
        e = m.entity.add(id=trip_id)
        e.trip_update.trip.trip_id = trip_id
        e.trip_update.trip.start_date = "20260115"
        e.trip_update.trip.schedule_relationship = pb.TripDescriptor.CANCELED
    return m.SerializeToString()


def test_only_stops_already_left_are_recorded():
    last, cancelled = {}, {}
    parse_snapshot(feed(T0, [("A", [(1, T0 - 120, 30), (2, T0 - 10, 45), (3, T0 + 60, 50)])]), last, cancelled)
    assert set(k[2] for k in last) == {1, 2}  # stop 3 is a prediction, not an observation
    assert last[("A", "20260115", 2)][2] == 45  # departure delay


def test_later_snapshot_overwrites_earlier_record():
    last, cancelled = {}, {}
    parse_snapshot(feed(T0, [("A", [(1, T0 - 5, 30)])]), last, cancelled)
    parse_snapshot(feed(T0 + 14, [("A", [(1, T0 - 2, 33)])]), last, cancelled)
    assert last[("A", "20260115", 1)][2] == 33
    assert last[("A", "20260115", 1)][4] == T0 + 14  # feed time of the record kept


def test_cancelled_trips_are_kept_apart():
    last, cancelled = {}, {}
    parse_snapshot(feed(T0, [], cancelled=("B",)), last, cancelled)
    assert not last
    assert ("B", "20260115") in cancelled
