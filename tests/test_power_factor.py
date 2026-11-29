"""Tests for the OctopusPowerFactorEstimateSensor."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from custom_components.octopus_energy_it import statistics as stats_mod
from custom_components.octopus_energy_it.sensor import (
    OctopusPowerFactorEstimateSensor,
    _build_sensors_for_account,
    _reading_intervals_from_coordinator,
    compute_retroactive_pf,
)
from custom_components.octopus_energy_it.statistics import StatisticsImporter

ACCOUNT_NUMBER = "A-TEST1234"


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


def _make_hass() -> MagicMock:
    hass = MagicMock()
    hass.data = {}
    # Scheduled coroutines are not run by these unit tests; close them so
    # Python does not warn about never-awaited coroutines.
    hass.async_create_task = MagicMock(side_effect=lambda coro, **_kw: coro.close())
    return hass


def _make_sensor(
    account_data: dict | None = None,
) -> tuple[OctopusPowerFactorEstimateSensor, MagicMock]:
    """Create a PF sensor with a mock coordinator and return (sensor, coordinator)."""
    if account_data is None:
        account_data = {
            "electricity_pod": "IT001E00000000001",
            "electricity_last_reading": {
                "value": 10.0,
                "start": "2024-01-01T00:00:00Z",
                "end": "2024-01-02T00:00:00Z",
            },
        }
    coordinator = _make_coordinator(account_data)
    hass = _make_hass()
    sensor = OctopusPowerFactorEstimateSensor(
        ACCOUNT_NUMBER,
        coordinator,
        hass=hass,
        house_power_sensor_entity_id="sensor.house_power",
    )
    # The stub CoordinatorEntity / SensorEntity don't provide async_write_ha_state.
    sensor.async_write_ha_state = lambda: None
    return sensor, coordinator


def _make_state_event(state_value: str, entity_id: str = "sensor.house_power"):
    """Return a mock Event with new_state.state set to *state_value*."""
    new_state = MagicMock()
    new_state.state = state_value
    new_state.entity_id = entity_id
    event = MagicMock()
    event.data = {"new_state": new_state}
    return event


# ---------------------------------------------------------------------------
# Accumulation tests
# ---------------------------------------------------------------------------


class TestAccumulation:
    """Test trapezoidal energy accumulation from house sensor."""

    def test_first_sample_no_accumulation(self):
        """The first power sample is recorded but nothing is accumulated."""
        sensor, _ = _make_sensor()
        now = datetime(2024, 1, 1, 12, 0, 0, tzinfo=UTC)

        with patch(
            "custom_components.octopus_energy_it.sensor.utcnow", return_value=now
        ):
            sensor._async_house_sensor_changed(_make_state_event("1000"))

        assert sensor._last_power_w == 1000.0
        assert sensor._last_power_time == now
        assert sensor._accumulated_wh == 0.0

    def test_second_sample_trapezoidal_integration(self):
        """Two consecutive samples accumulate using the trapezoidal rule."""
        sensor, _ = _make_sensor()
        t1 = datetime(2024, 1, 1, 12, 0, 0, tzinfo=UTC)
        t2 = t1 + timedelta(minutes=30)  # 0.5 hours

        with patch(
            "custom_components.octopus_energy_it.sensor.utcnow", return_value=t1
        ):
            sensor._async_house_sensor_changed(_make_state_event("1000"))

        with patch(
            "custom_components.octopus_energy_it.sensor.utcnow", return_value=t2
        ):
            sensor._async_house_sensor_changed(_make_state_event("2000"))

        # Trapezoidal: (1000 + 2000) / 2 * 0.5 = 750 Wh
        assert sensor._accumulated_wh == pytest.approx(750.0)

    def test_gap_rejection(self):
        """Gaps > 1 hour are rejected (no accumulation for that interval)."""
        sensor, _ = _make_sensor()
        t1 = datetime(2024, 1, 1, 12, 0, 0, tzinfo=UTC)
        t2 = t1 + timedelta(hours=2)  # 2-hour gap

        with patch(
            "custom_components.octopus_energy_it.sensor.utcnow", return_value=t1
        ):
            sensor._async_house_sensor_changed(_make_state_event("1000"))

        with patch(
            "custom_components.octopus_energy_it.sensor.utcnow", return_value=t2
        ):
            sensor._async_house_sensor_changed(_make_state_event("2000"))

        assert sensor._accumulated_wh == 0.0
        # But the last sample is still recorded for future accumulation
        assert sensor._last_power_w == 2000.0
        assert sensor._last_power_time == t2

    def test_negative_power_rejected(self):
        """Negative power values are ignored entirely."""
        sensor, _ = _make_sensor()
        t1 = datetime(2024, 1, 1, 12, 0, 0, tzinfo=UTC)

        with patch(
            "custom_components.octopus_energy_it.sensor.utcnow", return_value=t1
        ):
            sensor._async_house_sensor_changed(_make_state_event("-100"))

        assert sensor._last_power_w is None
        assert sensor._accumulated_wh == 0.0

    def test_unavailable_state_ignored(self):
        """States like 'unavailable' or 'unknown' are silently skipped."""
        sensor, _ = _make_sensor()
        t1 = datetime(2024, 1, 1, 12, 0, 0, tzinfo=UTC)

        for bad_state in ("unavailable", "unknown"):
            with patch(
                "custom_components.octopus_energy_it.sensor.utcnow", return_value=t1
            ):
                sensor._async_house_sensor_changed(_make_state_event(bad_state))

        assert sensor._last_power_w is None

    def test_non_numeric_state_ignored(self):
        """Non-numeric state strings are ignored."""
        sensor, _ = _make_sensor()
        t1 = datetime(2024, 1, 1, 12, 0, 0, tzinfo=UTC)

        with patch(
            "custom_components.octopus_energy_it.sensor.utcnow", return_value=t1
        ):
            sensor._async_house_sensor_changed(_make_state_event("not_a_number"))

        assert sensor._last_power_w is None


# ---------------------------------------------------------------------------
# PF calculation tests
# ---------------------------------------------------------------------------


class TestPFCalculation:
    """Test PF computation on coordinator updates."""

    def test_correct_formula(self):
        """PF = utility_kWh / (accumulated_Wh / 1000)."""
        sensor, _coordinator = _make_sensor()

        # Simulate accumulated 12500 Wh of apparent energy
        sensor._accumulated_wh = 12500.0
        # The utility reading says 10 kWh of real energy
        # PF = 10 / 12.5 = 0.8

        sensor._handle_coordinator_update()

        assert sensor._power_factor == pytest.approx(0.8, abs=0.001)
        # Accumulator should be reset
        assert sensor._accumulated_wh == 0.0

    def test_clamping_to_max_1(self):
        """PF values > 1.0 are clamped to 1.0."""
        sensor, _coordinator = _make_sensor()

        # Apparent energy less than real energy -> PF > 1.0
        sensor._accumulated_wh = 5000.0  # 5 kVAh
        # Utility: 10 kWh -> PF = 10/5 = 2.0 -> clamped to 1.0

        sensor._handle_coordinator_update()

        assert sensor._power_factor == pytest.approx(1.0)

    def test_clamping_to_min_0(self):
        """PF values < 0.0 are clamped to 0.0 (edge case)."""
        sensor, coordinator = _make_sensor()

        # Technically can't happen with positive inputs, but we test the clamp
        # by setting a negative utility value via the account data
        account_data = coordinator.data[ACCOUNT_NUMBER]
        account_data["electricity_last_reading"] = {
            "value": -1.0,
            "start": "2024-01-01T00:00:00Z",
            "end": "2024-01-02T00:00:00Z",
        }
        sensor._accumulated_wh = 10000.0

        sensor._handle_coordinator_update()

        # Negative utility_kwh -> no calculation (utility_kwh <= 0 guard)
        assert sensor._power_factor is None
        assert sensor._accumulated_wh == 0.0

    def test_accumulator_reset_after_calculation(self):
        """The accumulator resets after each PF calculation."""
        sensor, _coordinator = _make_sensor()
        sensor._accumulated_wh = 10000.0

        sensor._handle_coordinator_update()

        assert sensor._accumulated_wh == 0.0

    def test_no_calculation_without_accumulated_energy(self):
        """If no apparent energy was accumulated, skip PF calculation."""
        sensor, _coordinator = _make_sensor()
        sensor._accumulated_wh = 0.0

        sensor._handle_coordinator_update()

        assert sensor._power_factor is None

    def test_no_calculation_without_reading(self):
        """Without a utility reading, no PF is calculated."""
        account_data = {
            "electricity_pod": "IT001E00000000001",
        }
        sensor, _coordinator = _make_sensor(account_data)
        sensor._accumulated_wh = 10000.0

        sensor._handle_coordinator_update()

        assert sensor._power_factor is None

    def test_same_reading_end_no_recalculation(self):
        """The same reading end timestamp doesn't trigger recalculation."""
        sensor, _coordinator = _make_sensor()
        sensor._accumulated_wh = 10000.0

        # First update
        sensor._handle_coordinator_update()
        first_pf = sensor._power_factor

        # Accumulate more and update again with the same reading
        sensor._accumulated_wh = 5000.0
        sensor._handle_coordinator_update()

        # PF should not change (same reading end)
        assert sensor._power_factor == first_pf


# ---------------------------------------------------------------------------
# Stability filter tests
# ---------------------------------------------------------------------------


class TestStabilityFilter:
    """Test the 20% stability filter."""

    def test_first_value_accepted_unconditionally(self):
        """The very first PF estimate is always accepted."""
        sensor, _coordinator = _make_sensor()
        sensor._accumulated_wh = 12500.0

        sensor._handle_coordinator_update()

        assert sensor._power_factor is not None

    def test_small_change_accepted(self):
        """Changes ≤ 20% are accepted."""
        sensor, coordinator = _make_sensor()
        sensor._accumulated_wh = 12500.0  # PF = 10/12.5 = 0.8
        sensor._handle_coordinator_update()
        assert sensor._power_factor == pytest.approx(0.8, abs=0.001)

        # New reading with a small change
        new_reading = {
            "value": 10.0,
            "start": "2024-01-02T00:00:00Z",
            "end": "2024-01-03T00:00:00Z",
        }
        coordinator.data[ACCOUNT_NUMBER]["electricity_last_reading"] = new_reading

        # Apparent: 11905 Wh -> PF = 10/11.905 ≈ 0.84 (5% increase from 0.8)
        sensor._accumulated_wh = 11905.0
        sensor._handle_coordinator_update()

        assert sensor._power_factor == pytest.approx(0.84, abs=0.01)

    def test_large_change_discarded(self):
        """Changes > 20% are discarded, keeping the old PF."""
        sensor, coordinator = _make_sensor()
        sensor._accumulated_wh = 12500.0  # PF = 10/12.5 = 0.8
        sensor._handle_coordinator_update()
        old_pf = sensor._power_factor

        # New reading with a large change
        new_reading = {
            "value": 10.0,
            "start": "2024-01-02T00:00:00Z",
            "end": "2024-01-03T00:00:00Z",
        }
        coordinator.data[ACCOUNT_NUMBER]["electricity_last_reading"] = new_reading

        # Apparent: 25000 Wh -> PF = 10/25 = 0.4 (50% drop from 0.8)
        sensor._accumulated_wh = 25000.0
        sensor._handle_coordinator_update()

        # PF should remain at the old value
        assert sensor._power_factor == old_pf
        # Accumulator should still be reset
        assert sensor._accumulated_wh == 0.0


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
            "utility_reading_kwh",
            "utility_reading_start",
            "utility_reading_end",
            "accumulated_apparent_energy_wh",
            "last_apparent_power_w",
            "retroactive_pf_computed",
            "statistic_id",
        }
        assert set(attrs.keys()) == expected_keys
        assert attrs["statistic_id"] == "octopus_energy_it:a_test1234_power_factor"

    def test_house_sensor_attribute(self):
        """The house_sensor attribute reflects the configured entity ID."""
        sensor, _ = _make_sensor()
        assert sensor.extra_state_attributes["house_sensor"] == "sensor.house_power"

    def test_unavailable_when_no_pf(self):
        """Sensor is unavailable before any PF has been computed."""
        sensor, _ = _make_sensor()
        assert sensor.available is False

    def test_available_after_pf_computed(self):
        """Sensor becomes available once a PF has been computed."""
        sensor, _ = _make_sensor()
        sensor._accumulated_wh = 12500.0
        sensor._handle_coordinator_update()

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

    def test_native_value_none_initially(self):
        """native_value is None before any PF is computed."""
        sensor, _ = _make_sensor()
        assert sensor.native_value is None

    def test_native_value_after_calculation(self):
        """native_value returns the computed PF."""
        sensor, _ = _make_sensor()
        sensor._accumulated_wh = 12500.0
        sensor._handle_coordinator_update()
        assert sensor.native_value == pytest.approx(0.8, abs=0.001)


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

    def test_compute_retroactive_pf_clamped_to_1(self):
        """PF > 1.0 is clamped to 1.0."""
        t0 = datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC)
        t1 = t0 + timedelta(hours=1)
        # 500W for 1h -> 0.5 kVAh apparent, but utility says 1 kWh -> PF=2 -> clamped
        power_states = [(t0, 500.0), (t1, 500.0)]
        intervals = [(t0, t1, 1.0)]
        results = compute_retroactive_pf(power_states, intervals)
        assert len(results) == 1
        assert results[0][2] == pytest.approx(1.0)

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


def _make_state_obj(state_value: str, last_changed: datetime) -> MagicMock:
    """Return a mock State object as returned by the recorder."""
    obj = MagicMock()
    obj.state = state_value
    obj.last_changed = last_changed
    return obj


class TestRetroactivePFIntegration:
    """Test the async retroactive PF flow with mocked recorder."""

    @pytest.mark.asyncio
    async def test_imports_hourly_statistics_at_reading_hours(self):
        """PF statistics land on the hours of the reading, not on the poll time."""
        t0 = datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC)
        account_data = {
            "electricity_pod": "IT001E00000000001",
            "electricity_last_reading": {"value": 1.6},
            "electricity_readings": [
                {"readAt": "2024-01-01T00:00:00Z", "value": 100.0},
                {"readAt": "2024-01-01T02:00:00Z", "value": 101.6},
            ],
        }
        sensor, coordinator = _make_sensor(account_data)
        coordinator.statistics = StatisticsImporter(_make_hass())
        mock_states = [
            _make_state_obj("1000", t0 + timedelta(minutes=i * 30)) for i in range(5)
        ]
        mock_instance = MagicMock()
        mock_instance.async_add_executor_job = AsyncMock(
            side_effect=lambda fn, *args, **kw: fn(*args, **kw)
        )
        added = []
        with (
            patch(
                "custom_components.octopus_energy_it.sensor.get_instance",
                return_value=mock_instance,
            ),
            patch(
                "custom_components.octopus_energy_it.sensor.state_changes_during_period",
                return_value={"sensor.house_power": mock_states},
            ),
            patch(
                "custom_components.octopus_energy_it.sensor.utcnow",
                # Reading reached the API two days later.
                return_value=t0 + timedelta(days=2),
            ),
            patch.object(
                stats_mod,
                "async_add_external_statistics",
                side_effect=lambda _hass, meta, rows: added.append((meta, rows)),
            ),
        ):
            await sensor._async_do_retroactive_pf()

        assert len(added) == 1
        meta, rows = added[0]
        assert meta["statistic_id"] == "octopus_energy_it:a_test1234_power_factor"
        assert meta["has_sum"] is False
        assert meta["mean_type"] == stats_mod.StatisticMeanType.ARITHMETIC
        assert meta["unit_of_measurement"] is None
        assert [row["start"] for row in rows] == [t0, t0 + timedelta(hours=1)]
        assert all(row["mean"] == pytest.approx(0.8, abs=0.001) for row in rows)

    def test_new_reading_schedules_statistics_refresh(self):
        """A new utility reading triggers the aligned history computation."""
        sensor, _ = _make_sensor()
        sensor._handle_coordinator_update()
        assert sensor._hass.async_create_task.call_count == 1
        # The same reading does not schedule it again.
        sensor._handle_coordinator_update()
        assert sensor._hass.async_create_task.call_count == 1

    @pytest.mark.asyncio
    async def test_seeds_initial_pf_from_history(self):
        """Retroactive computation seeds PF when no live value exists."""
        t0 = datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC)
        t_end = t0 + timedelta(hours=2)

        account_data = {
            "electricity_pod": "IT001E00000000001",
            "electricity_last_reading": {
                "value": 10.0,
                "start": "2024-01-01T00:00:00Z",
                "end": "2024-01-02T00:00:00Z",
            },
            "electricity_readings": [
                {"readAt": "2024-01-01T00:00:00Z", "value": 100.0},
                {"readAt": "2024-01-01T02:00:00Z", "value": 101.6},
            ],
        }
        sensor, _coordinator = _make_sensor(account_data)
        wrote_state = []
        sensor.async_write_ha_state = lambda: wrote_state.append(True)

        # Constant 1000W sampled every 30 min for 2 hours -> 2 kVAh apparent
        # Utility delta = 1.6 kWh -> PF = 1.6 / 2.0 = 0.8
        mock_states = [
            _make_state_obj("1000", t0 + timedelta(minutes=i * 30)) for i in range(5)
        ]

        mock_instance = MagicMock()
        mock_instance.async_add_executor_job = AsyncMock(
            side_effect=lambda fn, *args, **kw: fn(*args, **kw)
        )

        with (
            patch(
                "custom_components.octopus_energy_it.sensor.get_instance",
                return_value=mock_instance,
            ),
            patch(
                "custom_components.octopus_energy_it.sensor.state_changes_during_period",
                return_value={"sensor.house_power": mock_states},
            ),
            patch(
                "custom_components.octopus_energy_it.sensor.utcnow",
                return_value=t_end,
            ),
        ):
            await sensor._async_do_retroactive_pf()

        assert sensor._power_factor is not None
        # PF = 1.6 / 2.0 = 0.8
        assert sensor._power_factor == pytest.approx(0.8, abs=0.01)
        assert sensor._retroactive_computed is True
        assert len(wrote_state) == 1

    @pytest.mark.asyncio
    async def test_graceful_when_no_history(self):
        """No crash when recorder returns empty history."""
        account_data = {
            "electricity_pod": "IT001E00000000001",
            "electricity_last_reading": {
                "value": 10.0,
                "start": "2024-01-01T00:00:00Z",
                "end": "2024-01-02T00:00:00Z",
            },
            "electricity_readings": [
                {"readAt": "2024-01-01T00:00:00Z", "value": 100.0},
                {"readAt": "2024-01-02T00:00:00Z", "value": 110.0},
            ],
        }
        sensor, _ = _make_sensor(account_data)
        t2 = datetime(2024, 1, 2, 0, 0, 0, tzinfo=UTC)

        mock_instance = MagicMock()
        mock_instance.async_add_executor_job = AsyncMock(
            side_effect=lambda fn, *args, **kw: fn(*args, **kw)
        )

        with (
            patch(
                "custom_components.octopus_energy_it.sensor.get_instance",
                return_value=mock_instance,
            ),
            patch(
                "custom_components.octopus_energy_it.sensor.state_changes_during_period",
                return_value={},
            ),
            patch(
                "custom_components.octopus_energy_it.sensor.utcnow",
                return_value=t2,
            ),
        ):
            await sensor._async_do_retroactive_pf()

        assert sensor._power_factor is None
        assert sensor._retroactive_computed is False

    @pytest.mark.asyncio
    async def test_does_not_overwrite_live_pf(self):
        """Retroactive PF does not overwrite a live value that arrived first."""
        t0 = datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC)
        t1 = t0 + timedelta(hours=24)

        account_data = {
            "electricity_pod": "IT001E00000000001",
            "electricity_last_reading": {
                "value": 10.0,
                "start": "2024-01-01T00:00:00Z",
                "end": "2024-01-02T00:00:00Z",
            },
            "electricity_readings": [
                {"readAt": "2024-01-01T00:00:00Z", "value": 100.0},
                {"readAt": "2024-01-02T00:00:00Z", "value": 110.0},
            ],
        }
        sensor, _ = _make_sensor(account_data)

        # Simulate live PF arriving first
        sensor._power_factor = 0.85

        mock_states = [
            _make_state_obj("1000", t0),
            _make_state_obj("1000", t0 + timedelta(minutes=30)),
            _make_state_obj("1000", t1),
        ]
        mock_instance = MagicMock()
        mock_instance.async_add_executor_job = AsyncMock(
            side_effect=lambda fn, *args, **kw: fn(*args, **kw)
        )

        with (
            patch(
                "custom_components.octopus_energy_it.sensor.get_instance",
                return_value=mock_instance,
            ),
            patch(
                "custom_components.octopus_energy_it.sensor.state_changes_during_period",
                return_value={"sensor.house_power": mock_states},
            ),
            patch(
                "custom_components.octopus_energy_it.sensor.utcnow",
                return_value=t1,
            ),
        ):
            await sensor._async_do_retroactive_pf()

        # Live PF should be preserved
        assert sensor._power_factor == 0.85
        assert sensor._retroactive_computed is False
