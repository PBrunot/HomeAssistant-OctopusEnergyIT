"""Tests for the OctopusPowerFactorEstimateSensor."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
import types
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from custom_components.octopus_energy_it import statistics as stats_mod
from custom_components.octopus_energy_it.history import HistorySync
from custom_components.octopus_energy_it.sensor import (
    _PF_REVISION,
    OctopusPowerFactorEstimateSensor,
    _build_sensors_for_account,
    _interval_chunks,
    _reading_intervals_from_coordinator,
    _watts_factor,
    compute_retroactive_pf,
)
from custom_components.octopus_energy_it.statistics import StatisticsImporter

ACCOUNT_NUMBER = "A-TEST1234"
POD = "IT001E00000000001"
STAT_ID = "octopus_energy_it:a_test1234_power_factor"
T0 = datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_coordinator(account_data: dict | None = None) -> MagicMock:
    coordinator = MagicMock()
    coordinator.data = (
        {ACCOUNT_NUMBER: account_data} if account_data is not None else {}
    )
    coordinator.last_update_success = True
    coordinator.async_request_refresh = MagicMock()
    return coordinator


def _make_hass(unit: str | None = "W") -> MagicMock:
    """Return a hass whose house sensor reports *unit* (``False``: no state)."""
    hass = MagicMock()
    hass.data = {}
    # Scheduled coroutines are not run by these unit tests; close them so
    # Python does not warn about never-awaited coroutines.
    hass.async_create_task = MagicMock(side_effect=lambda coro, **_kw: coro.close())
    _set_house_unit(hass, unit)
    return hass


def _set_house_unit(hass: MagicMock, unit) -> None:
    if unit is False:
        hass.states.get = MagicMock(return_value=None)
        return
    attributes = {"unit_of_measurement": unit} if unit else {}
    hass.states.get = MagicMock(
        return_value=types.SimpleNamespace(state="0", attributes=attributes)
    )


def _account_data(hours: list[tuple[int, float]] | None = None) -> dict:
    """Return account data with cumulative readings at ``(hour offset, value)``."""
    hours = hours or [(0, 100.0), (2, 101.6)]
    readings = [
        {"readAt": (T0 + timedelta(hours=hour)).isoformat(), "value": value}
        for hour, value in hours
    ]
    return {
        "electricity_pod": POD,
        "electricity_last_reading": {
            "value": readings[-1]["value"] - readings[-2]["value"],
            "start": readings[-2]["readAt"],
            "end": readings[-1]["readAt"],
        },
        "electricity_readings": readings,
    }


def _make_sensor(
    account_data: dict | None = None,
    *,
    unit: str | None = "W",
    revision: int | None = None,
) -> tuple[OctopusPowerFactorEstimateSensor, MagicMock]:
    """Create a PF sensor with a mock coordinator and return (sensor, coordinator).

    *revision* is the stored statistics revision (``None``: never rebuilt).
    """
    if account_data is None:
        account_data = _account_data()
    coordinator = _make_coordinator(account_data)
    hass = _make_hass(unit)
    coordinator.statistics = StatisticsImporter(hass)
    sensor = OctopusPowerFactorEstimateSensor(
        ACCOUNT_NUMBER,
        coordinator,
        hass=hass,
        house_power_sensor_entity_id="sensor.house_power",
    )
    sensor._store = types.SimpleNamespace(
        async_load=AsyncMock(
            return_value=None if revision is None else {"revision": revision}
        ),
        async_save=AsyncMock(),
    )
    # The stub CoordinatorEntity / SensorEntity don't provide async_write_ha_state.
    sensor.async_write_ha_state = lambda: None
    return sensor, coordinator


def _make_state_obj(
    state_value: str, last_changed: datetime, unit: str | None = None
) -> MagicMock:
    """Return a mock State object as returned by the recorder."""
    obj = MagicMock()
    obj.state = state_value
    obj.last_changed = last_changed
    obj.attributes = {"unit_of_measurement": unit} if unit else {}
    return obj


def _constant_states(
    value: str, hours: float, unit: str | None = None, start: datetime = T0
) -> list[MagicMock]:
    """Return half-hourly samples of *value* covering *hours* from *start*."""
    return [
        _make_state_obj(value, start + timedelta(minutes=30 * i), unit)
        for i in range(int(hours * 2) + 1)
    ]


async def _run(sensor, states: list, now: datetime) -> types.SimpleNamespace:
    """Run one history computation against recorded *states*.

    Return the statistics rows added, the statistic IDs cleared (in call
    order with the imports) and the recorder windows that were queried.
    """
    result = types.SimpleNamespace(added=[], calls=[], windows=[])
    recorder = MagicMock()
    recorder.async_add_executor_job = AsyncMock(
        side_effect=lambda fn, *args, **kw: fn(*args, **kw)
    )
    recorder.async_clear_statistics = MagicMock(
        side_effect=lambda ids: result.calls.append(("clear", ids))
    )

    def _history(_hass, start, end, entity_id):
        result.windows.append((start, end))
        return {entity_id: [s for s in states if start <= s.last_changed <= end]}

    def _add(_hass, meta, rows):
        result.added.append((meta, rows))
        result.calls.append(("add", [meta["statistic_id"]]))

    with (
        patch(
            "custom_components.octopus_energy_it.sensor.get_instance",
            return_value=recorder,
        ),
        patch.object(stats_mod, "get_instance", return_value=recorder),
        patch(
            "custom_components.octopus_energy_it.sensor.state_changes_during_period",
            side_effect=_history,
        ),
        patch("custom_components.octopus_energy_it.sensor.utcnow", return_value=now),
        patch.object(stats_mod, "async_add_external_statistics", side_effect=_add),
    ):
        await sensor._async_do_retroactive_pf()
    return result


# ---------------------------------------------------------------------------
# Unit conversion
# ---------------------------------------------------------------------------


class TestUnits:
    """The house sensor may report watts, kilowatts or volt-amperes."""

    @pytest.mark.parametrize(
        ("unit", "factor"),
        [
            (None, 1.0),
            ("", 1.0),
            ("W", 1.0),
            ("VA", 1.0),
            ("kW", 1000.0),
            ("kVA", 1000.0),
            ("MW", 1_000_000.0),
            ("mW", 0.001),
            ("kWh", None),
            ("°C", None),
            (5, None),
        ],
    )
    def test_watts_factor(self, unit, factor):
        assert _watts_factor(unit) == factor

    @pytest.mark.asyncio
    async def test_kilowatt_sensor_is_converted(self):
        """1 kW for two hours is 2 kVAh, not 0.002 kVAh."""
        sensor, _ = _make_sensor(unit="kW")
        result = await _run(sensor, _constant_states("1.0", 2), T0 + timedelta(days=2))

        assert sensor.native_value == pytest.approx(0.8, abs=0.001)
        assert sensor.extra_state_attributes["house_sensor_unit"] == "kW"
        (_meta, rows) = result.added[0]
        assert all(row["mean"] == pytest.approx(0.8, abs=0.001) for row in rows)

    @pytest.mark.asyncio
    async def test_recorded_unit_wins_over_current_unit(self):
        """Samples recorded in kW stay kW after the sensor switched to W."""
        sensor, _ = _make_sensor(unit="W")
        states = _constant_states("1.0", 2, unit="kW")
        await _run(sensor, states, T0 + timedelta(days=2))

        assert sensor.native_value == pytest.approx(0.8, abs=0.001)

    @pytest.mark.asyncio
    async def test_unsupported_unit_gives_no_estimate(self, caplog):
        """A sensor that is not a power sensor is reported, not integrated."""
        sensor, _ = _make_sensor(unit="kWh")
        result = await _run(sensor, _constant_states("1000", 2), T0 + timedelta(days=2))

        assert sensor.native_value is None
        assert result.added == []
        assert "not a power unit" in caplog.text

    @pytest.mark.asyncio
    async def test_unconverted_kilowatts_are_not_a_perfect_power_factor(self):
        """A unitless kW sensor yields an impossible ratio, which is dropped."""
        sensor, _ = _make_sensor(unit=None)
        result = await _run(sensor, _constant_states("1.0", 2), T0 + timedelta(days=2))

        assert sensor.native_value is None
        assert result.added == []


# ---------------------------------------------------------------------------
# One-time rebuild of stored statistics
# ---------------------------------------------------------------------------


class TestRebuild:
    """Statistics written by an earlier revision are recomputed once."""

    @pytest.mark.asyncio
    async def test_converted_sensor_clears_earlier_rows_first(self):
        """Rows computed from unconverted samples are deleted, then rewritten."""
        sensor, _ = _make_sensor(unit="kW")
        result = await _run(sensor, _constant_states("1.0", 2), T0 + timedelta(days=2))

        assert result.calls == [("clear", [STAT_ID]), ("add", [STAT_ID])]
        sensor._store.async_save.assert_awaited_once_with({"revision": _PF_REVISION})

    @pytest.mark.asyncio
    async def test_watt_sensor_keeps_earlier_rows(self):
        """A sensor in watts was computed correctly: overwrite, do not clear."""
        sensor, _ = _make_sensor(unit="W")
        result = await _run(sensor, _constant_states("1000", 2), T0 + timedelta(days=2))

        assert result.calls == [("add", [STAT_ID])]
        sensor._store.async_save.assert_awaited_once_with({"revision": _PF_REVISION})

    @pytest.mark.asyncio
    async def test_rebuild_covers_stored_history_beyond_the_recent_window(self):
        """Readings kept by the history sync are recomputed, however old."""
        # Daily readings: three stored by the history sync, the last two also
        # in the coordinator's recent window. Constant 1 kW, PF 0.8.
        stored = [
            {
                "readAt": (T0 + timedelta(days=day)).isoformat(),
                "value": 100.0 + 19.2 * day,
                "registerId": "R1",
                "supplyPointId": POD,
            }
            for day in range(20)
        ]
        account_data = _account_data()
        account_data["electricity_readings"] = stored[-2:]
        sensor, coordinator = _make_sensor(account_data, unit="kW")
        history = HistorySync(MagicMock(), "entry", MagicMock(), MagicMock())
        history._series = {
            f"{ACCOUNT_NUMBER}:electricity": {"readings": stored[:-1]},
        }
        coordinator.history = history

        states = _constant_states("1.0", 19 * 24)
        result = await _run(sensor, states, T0 + timedelta(days=21))

        (_meta, rows) = result.added[0]
        assert len(rows) == 19 * 24
        assert rows[0]["start"] == T0
        assert all(row["mean"] == pytest.approx(0.8, abs=0.001) for row in rows)
        # Recorder history is read in bounded windows.
        assert len(result.windows) == 3
        assert all(end - start <= timedelta(days=7) for start, end in result.windows)
        assert sensor.native_value == pytest.approx(0.8, abs=0.001)
        assert sensor.extra_state_attributes["estimate_end"] == stored[-1]["readAt"]

    @pytest.mark.asyncio
    async def test_rebuild_runs_once(self):
        """After the rebuild only the recent days are recomputed, never cleared."""
        account_data = _account_data([(0, 100.0), (24, 119.2), (24 * 20, 484.0)])
        sensor, _ = _make_sensor(account_data, unit="kW", revision=_PF_REVISION)
        states = _constant_states("1.0", 24 * 20)
        result = await _run(sensor, states, T0 + timedelta(days=21))

        # Neither interval starts within the last seven days.
        assert result.calls == []
        assert result.windows == []
        sensor._store.async_save.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_recent_intervals_are_recomputed_after_the_rebuild(self):
        sensor, _ = _make_sensor(unit="kW", revision=_PF_REVISION)
        result = await _run(sensor, _constant_states("1.0", 2), T0 + timedelta(days=2))

        assert result.calls == [("add", [STAT_ID])]
        assert sensor.native_value == pytest.approx(0.8, abs=0.001)

    @pytest.mark.asyncio
    async def test_waits_for_the_house_sensor_state(self):
        """Without the sensor's unit nothing is computed or marked as rebuilt."""
        sensor, _ = _make_sensor(unit=False)
        result = await _run(sensor, _constant_states("1.0", 2), T0 + timedelta(days=2))

        assert result.calls == []
        sensor._store.async_save.assert_not_awaited()

        # The next coordinator update tries again, even without a new reading.
        sensor._last_reading_end = sensor.coordinator.data[ACCOUNT_NUMBER][
            "electricity_last_reading"
        ]["end"]
        sensor._handle_coordinator_update()
        assert sensor._hass.async_create_task.call_count == 1
        sensor._handle_coordinator_update()
        assert sensor._hass.async_create_task.call_count == 1

        _set_house_unit(sensor._hass, "kW")
        result = await _run(sensor, _constant_states("1.0", 2), T0 + timedelta(days=2))
        assert result.calls == [("clear", [STAT_ID]), ("add", [STAT_ID])]

    def test_clear_allows_identical_rows_to_be_imported_again(self):
        """Clearing forgets the fingerprint that suppresses unchanged imports."""
        importer = StatisticsImporter(MagicMock())
        intervals = [(T0, T0 + timedelta(hours=2), 0.8)]
        recorder = MagicMock()
        with (
            patch.object(stats_mod, "get_instance", return_value=recorder),
            patch.object(stats_mod, "async_add_external_statistics"),
        ):
            assert importer.import_power_factor(ACCOUNT_NUMBER, intervals) == 2
            assert importer.import_power_factor(ACCOUNT_NUMBER, intervals) == 0
            importer.clear_power_factor(ACCOUNT_NUMBER)
            assert importer.import_power_factor(ACCOUNT_NUMBER, intervals) == 2
        recorder.async_clear_statistics.assert_called_once_with([STAT_ID])

    def test_interval_chunks(self):
        day = timedelta(days=1)
        intervals = [(T0 + day * i, T0 + day * (i + 1), 1.0) for i in range(15)]
        chunks = _interval_chunks(intervals)
        assert [len(chunk) for chunk in chunks] == [7, 7, 1]
        # An interval longer than a window is read on its own.
        long = [(T0, T0 + day * 30, 1.0), (T0 + day * 30, T0 + day * 31, 1.0)]
        assert [len(chunk) for chunk in _interval_chunks(long)] == [1, 1]


# ---------------------------------------------------------------------------
# Sensor state
# ---------------------------------------------------------------------------


class TestEstimate:
    """The state is the power factor of the latest covered reading interval."""

    @pytest.mark.asyncio
    async def test_statistics_land_on_the_reading_hours(self):
        """PF statistics land on the hours of the reading, not on the poll time."""
        sensor, _ = _make_sensor()
        # Reading reached the API two days later.
        result = await _run(sensor, _constant_states("1000", 2), T0 + timedelta(days=2))

        assert len(result.added) == 1
        meta, rows = result.added[0]
        assert meta["statistic_id"] == STAT_ID
        assert meta["has_sum"] is False
        assert meta["mean_type"] == stats_mod.StatisticMeanType.ARITHMETIC
        assert meta["unit_of_measurement"] is None
        assert [row["start"] for row in rows] == [T0, T0 + timedelta(hours=1)]
        assert all(row["mean"] == pytest.approx(0.8, abs=0.001) for row in rows)

    @pytest.mark.asyncio
    async def test_state_is_the_latest_interval(self):
        """Each interval is matched with the apparent energy of its own hours."""
        # 1000 W then 2000 W, two hours each; 1.6 kWh then 2.0 kWh metered.
        account_data = _account_data([(0, 100.0), (2, 101.6), (4, 103.6)])
        sensor, _ = _make_sensor(account_data)
        wrote_state = []
        sensor.async_write_ha_state = lambda: wrote_state.append(True)
        states = [
            *_constant_states("1000", 2)[:-1],
            *_constant_states("2000", 2, start=T0 + timedelta(hours=2)),
        ]
        result = await _run(sensor, states, T0 + timedelta(days=2))

        (_meta, rows) = result.added[0]
        assert [row["mean"] for row in rows] == pytest.approx(
            [0.8, 0.8, 0.5, 0.5], abs=0.001
        )
        assert sensor.native_value == pytest.approx(0.5, abs=0.001)
        attrs = sensor.extra_state_attributes
        assert attrs["estimate_start"] == (T0 + timedelta(hours=2)).isoformat()
        assert attrs["estimate_end"] == (T0 + timedelta(hours=4)).isoformat()
        assert len(wrote_state) == 1

    @pytest.mark.asyncio
    async def test_graceful_when_no_history(self):
        """No crash when recorder returns empty history."""
        sensor, _ = _make_sensor()
        result = await _run(sensor, [], T0 + timedelta(days=2))

        assert sensor.native_value is None
        assert result.added == []

    def test_new_reading_schedules_statistics_refresh(self):
        """A new utility reading triggers the aligned history computation."""
        sensor, _ = _make_sensor()
        sensor._handle_coordinator_update()
        assert sensor._hass.async_create_task.call_count == 1
        # The same reading does not schedule it again.
        sensor._handle_coordinator_update()
        assert sensor._hass.async_create_task.call_count == 1

    def test_no_reading_schedules_nothing(self):
        sensor, _ = _make_sensor({"electricity_pod": POD})
        sensor._handle_coordinator_update()
        assert sensor._hass.async_create_task.call_count == 0


# ---------------------------------------------------------------------------
# Sensor creation tests
# ---------------------------------------------------------------------------


class TestSensorCreation:
    """Test that the PF sensor is created/not created correctly."""

    def test_created_with_config(self):
        """PF sensor is created when house_power_sensor_entity_id is provided."""
        account_data = {
            "electricity_pod": "IT001E00000000001",
            "electricity_last_reading": {"value": 10.0, "start": "s", "end": "e"},
        }
        coordinator = _make_coordinator(account_data)
        hass = _make_hass()

        sensors = _build_sensors_for_account(
            ACCOUNT_NUMBER,
            coordinator,
            account_data,
            hass=hass,
            house_power_sensor_entity_id="sensor.house_power",
        )

        pf_sensors = [
            s for s in sensors if isinstance(s, OctopusPowerFactorEstimateSensor)
        ]
        assert len(pf_sensors) == 1

    def test_not_created_without_config(self):
        """PF sensor is NOT created when no house_power_sensor_entity_id."""
        account_data = {
            "electricity_pod": "IT001E00000000001",
            "electricity_last_reading": {"value": 10.0, "start": "s", "end": "e"},
        }
        coordinator = _make_coordinator(account_data)

        sensors = _build_sensors_for_account(
            ACCOUNT_NUMBER,
            coordinator,
            account_data,
        )

        pf_sensors = [
            s for s in sensors if isinstance(s, OctopusPowerFactorEstimateSensor)
        ]
        assert len(pf_sensors) == 0

    def test_not_created_without_electricity_pod(self):
        """PF sensor is NOT created when there is no electricity supply."""
        account_data = {
            "gas_pdr": "IT001G00000000001",
        }
        coordinator = _make_coordinator(account_data)
        hass = _make_hass()

        sensors = _build_sensors_for_account(
            ACCOUNT_NUMBER,
            coordinator,
            account_data,
            hass=hass,
            house_power_sensor_entity_id="sensor.house_power",
        )

        pf_sensors = [
            s for s in sensors if isinstance(s, OctopusPowerFactorEstimateSensor)
        ]
        assert len(pf_sensors) == 0


# ---------------------------------------------------------------------------
# Attributes and availability tests
# ---------------------------------------------------------------------------


class TestAttributesAndAvailability:
    """Test extra_state_attributes and availability."""

    def test_attributes_contain_expected_keys(self):
        """Verify all expected attribute keys are present."""
        sensor, _ = _make_sensor()
        attrs = sensor.extra_state_attributes

        expected_keys = {
            "house_sensor",
            "house_sensor_unit",
            "estimate_start",
            "estimate_end",
            "utility_reading_kwh",
            "utility_reading_start",
            "utility_reading_end",
            "statistic_id",
        }
        assert set(attrs.keys()) == expected_keys
        assert attrs["statistic_id"] == STAT_ID

    def test_house_sensor_attribute(self):
        """The house_sensor attribute reflects the configured entity ID."""
        sensor, _ = _make_sensor()
        assert sensor.extra_state_attributes["house_sensor"] == "sensor.house_power"

    def test_unavailable_when_no_pf(self):
        """Sensor is unavailable before any PF has been computed."""
        sensor, _ = _make_sensor()
        assert sensor.available is False
        assert sensor.native_value is None

    def test_available_after_pf_computed(self):
        """Sensor becomes available once a PF has been computed."""
        sensor, _ = _make_sensor()
        sensor._power_factor = 0.9
        assert sensor.available is True

    def test_unavailable_when_coordinator_fails(self):
        """Sensor is unavailable when coordinator has no successful update."""
        sensor, coordinator = _make_sensor()
        sensor._power_factor = 0.9
        coordinator.last_update_success = False

        assert sensor.available is False

    def test_unique_id(self):
        """Verify the unique_id format."""
        sensor, _ = _make_sensor()
        assert (
            sensor._attr_unique_id == f"octopus_{ACCOUNT_NUMBER}_power_factor_estimate"
        )

    def test_translation_key(self):
        """Verify the translation key."""
        sensor, _ = _make_sensor()
        assert sensor._attr_translation_key == "power_factor_estimate"


# ---------------------------------------------------------------------------
# Retroactive PF — pure function tests
# ---------------------------------------------------------------------------


class TestRetroactivePF:
    """Tests for the pure retroactive PF functions."""

    def test_reading_intervals_normal(self):
        """Consecutive readings produce correct intervals."""
        readings = [
            {"readAt": "2024-01-01T00:00:00Z", "value": 100.0},
            {"readAt": "2024-01-02T00:00:00Z", "value": 110.0},
            {"readAt": "2024-01-03T00:00:00Z", "value": 125.0},
        ]
        intervals = _reading_intervals_from_coordinator(readings)
        assert len(intervals) == 2
        assert intervals[0][2] == pytest.approx(10.0)
        assert intervals[1][2] == pytest.approx(15.0)

    def test_reading_intervals_negative_delta_skipped(self):
        """A negative delta (register rollback) is skipped."""
        readings = [
            {"readAt": "2024-01-01T00:00:00Z", "value": 100.0},
            {"readAt": "2024-01-02T00:00:00Z", "value": 90.0},  # negative
            {"readAt": "2024-01-03T00:00:00Z", "value": 105.0},
        ]
        intervals = _reading_intervals_from_coordinator(readings)
        # First pair skipped (negative), second pair: 105-90 = 15
        assert len(intervals) == 1
        assert intervals[0][2] == pytest.approx(15.0)

    def test_reading_intervals_missing_fields(self):
        """Entries with missing readAt or value are skipped."""
        readings = [
            {"readAt": "2024-01-01T00:00:00Z", "value": 100.0},
            {"readAt": None, "value": 110.0},
            {"readAt": "2024-01-03T00:00:00Z", "value": 125.0},
        ]
        intervals = _reading_intervals_from_coordinator(readings)
        # The None entry breaks the chain, so no consecutive pairs
        assert len(intervals) == 0

    def test_reading_intervals_empty(self):
        """Empty input produces empty output."""
        assert _reading_intervals_from_coordinator([]) == []

    def test_compute_retroactive_pf_basic(self):
        """Basic PF calculation from power states and reading intervals."""
        t0 = datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC)

        # Constant 1000W sampled every 30 min for 2 hours -> 2000 Wh = 2 kVAh
        power_states = [(t0 + timedelta(minutes=i * 30), 1000.0) for i in range(5)]
        t_end = t0 + timedelta(hours=2)
        # Utility says 1.6 kWh real energy -> PF = 1.6 / 2.0 = 0.8
        intervals = [(t0, t_end, 1.6)]

        results = compute_retroactive_pf(power_states, intervals)
        assert len(results) == 1
        assert results[0][:2] == (t0, t_end)
        assert results[0][2] == pytest.approx(0.8, abs=0.001)

    def test_compute_retroactive_pf_holds_last_value(self):
        """A value held for 50 minutes is a step, not a ramp to the next one."""
        t0 = datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC)
        t1 = t0 + timedelta(hours=1)
        # 200 W for 50 min, then 3000 W for 10 min: 166.7 + 500 = 666.7 Wh.
        # (A trapezoid would count 1833 Wh.)
        power_states = [(t0, 200.0), (t0 + timedelta(minutes=50), 3000.0), (t1, 3000.0)]
        results = compute_retroactive_pf(power_states, [(t0, t1, 0.6)])
        assert results[0][2] == pytest.approx(0.9, abs=0.001)

    def test_compute_retroactive_pf_clips_samples_to_the_interval(self):
        """A value recorded before the interval counts from the interval start."""
        t0 = datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC)
        t1 = t0 + timedelta(hours=1)
        # 1000 W since 20 minutes before the interval until 10 minutes after.
        power_states = [
            (t0 - timedelta(minutes=20), 1000.0),
            (t0 + timedelta(minutes=30), 1000.0),
            (t1 + timedelta(minutes=10), 500.0),
        ]
        results = compute_retroactive_pf(power_states, [(t0, t1, 0.8)])
        assert results[0][2] == pytest.approx(0.8, abs=0.001)

    def test_compute_retroactive_pf_no_states(self):
        """No power states in window produces no results."""
        t0 = datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC)
        t1 = t0 + timedelta(hours=24)
        intervals = [(t0, t1, 10.0)]
        results = compute_retroactive_pf([], intervals)
        assert results == []

    def test_compute_retroactive_pf_zero_utility(self):
        """Zero utility kwh is skipped."""
        t0 = datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC)
        t1 = t0 + timedelta(hours=1)
        power_states = [(t0, 1000.0), (t1, 1000.0)]
        intervals = [(t0, t1, 0.0)]
        results = compute_retroactive_pf(power_states, intervals)
        assert results == []

    def test_compute_retroactive_pf_tolerance_stored_as_1(self):
        """A ratio just above 1 is measurement tolerance and is stored as 1."""
        t0 = datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC)
        t1 = t0 + timedelta(hours=1)
        # 1000 W for 1h -> 1 kVAh apparent, utility says 1.03 kWh.
        power_states = [(t0, 1000.0), (t1, 1000.0)]
        results = compute_retroactive_pf(power_states, [(t0, t1, 1.03)])
        assert len(results) == 1
        assert results[0][2] == pytest.approx(1.0)

    def test_compute_retroactive_pf_implausible_ratio_skipped(self):
        """Real energy far above apparent energy is not a perfect power factor."""
        t0 = datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC)
        t1 = t0 + timedelta(hours=1)
        # 500 W for 1h -> 0.5 kVAh apparent, but utility says 1 kWh.
        power_states = [(t0, 500.0), (t1, 500.0)]
        assert compute_retroactive_pf(power_states, [(t0, t1, 1.0)]) == []

    def test_compute_retroactive_pf_gap_rejection(self):
        """Gaps > 1 hour in power states are rejected (no accumulation)."""
        t0 = datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC)
        t1 = t0 + timedelta(hours=3)  # 3-hour gap
        t2 = t0 + timedelta(hours=24)
        power_states = [(t0, 1000.0), (t1, 1000.0)]
        intervals = [(t0, t2, 10.0)]
        results = compute_retroactive_pf(power_states, intervals)
        # Gap is 3h > 1h, so no accumulation happens -> no PF
        assert results == []

    def test_compute_retroactive_pf_insufficient_coverage(self):
        """An interval mostly without samples is skipped, not overestimated."""
        t0 = datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC)
        # Samples cover 12 of 24 hours: apparent energy would be undercounted.
        power_states = [(t0 + timedelta(minutes=i * 30), 1000.0) for i in range(25)]
        intervals = [(t0, t0 + timedelta(hours=24), 10.0)]
        assert compute_retroactive_pf(power_states, intervals) == []

    def test_compute_retroactive_pf_sufficient_coverage(self):
        """Coverage at the threshold still produces a PF."""
        t0 = datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC)
        # 9 of 10 hours sampled at 1000 W: 9 kVAh apparent, 7.2 kWh real.
        power_states = [(t0 + timedelta(minutes=i * 30), 1000.0) for i in range(19)]
        intervals = [(t0, t0 + timedelta(hours=10), 7.2)]
        results = compute_retroactive_pf(power_states, intervals)
        assert len(results) == 1
        assert results[0][2] == pytest.approx(0.8, abs=0.001)


# ---------------------------------------------------------------------------
# Retroactive PF — async integration tests
# ---------------------------------------------------------------------------
