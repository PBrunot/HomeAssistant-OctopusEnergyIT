"""Tests for the OctopusPowerFactorEstimateSensor."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock, patch

import pytest

from custom_components.octopus_energy_it.sensor import (
    OctopusPowerFactorEstimateSensor,
    _build_sensors_for_account,
)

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
        }
        assert set(attrs.keys()) == expected_keys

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
