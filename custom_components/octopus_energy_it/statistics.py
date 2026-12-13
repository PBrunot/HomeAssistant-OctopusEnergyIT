"""Long-term statistics with the real reading dates.

Meter readings reach the API days after the energy was used, so an entity
state changes on the day of the poll, not of the consumption. To give the
Energy dashboard the right days, the cumulative readings are imported as
external statistics. Daily consumption is booked at local midnight of the
day it belongs to. Longer intervals are estimated across their local days,
in proportion to elapsed time; they are not actual daily measurements.

Downloaded periods replace previously imported periods, including estimates.
Older totals are preserved and subsequent sums are adjusted when necessary.
Home Assistant updates a statistic written again for the same start.

Every stored row that is not at local midnight is kept flat (zero change),
so rows left by any earlier non-daily layout cannot add hourly bars.

Charging sessions of EVs and chargers are imported the same way, as hourly
rows: smart and boost kWh, and an estimated Intelligent Octopus saving.

Imports are incremental and idempotent: only periods after the last stored
statistic are written, continuing from its ``sum``. Home Assistant updates,
rather than duplicates, a statistic written again for the same start.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
import itertools
import logging
import math
import re
from typing import Any

from homeassistant.components.recorder import get_instance
from homeassistant.components.recorder.models import (
    StatisticData,
    StatisticMeanType,
    StatisticMetaData,
)
from homeassistant.components.recorder.statistics import (
    async_add_external_statistics,
    get_last_statistics,
    statistics_during_period,
)
from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util

from .bills import previous_year_months
from .const import DOMAIN
from .tariff_comparison import is_indexed as _is_indexed

_LOGGER = logging.getLogger(__name__)

ELECTRICITY = "electricity_consumption"
ELECTRICITY_COST = "electricity_cost"
GAS = "gas_consumption"
POWER_FACTOR = "power_factor"
SMART_CHARGING = "smart_charging"
BOOST_CHARGING = "boost_charging"
SMART_CHARGING_SAVING = "smart_charging_saving"
ELECTRICITY_BANDS = {
    "F1": "electricity_consumption_f1",
    "F2": "electricity_consumption_f2",
    "F3": "electricity_consumption_f3",
}
BILLED = {
    "electricity": ("electricity_billed_consumption", "electricity_billed_cost"),
    "gas": ("gas_billed_consumption", "gas_billed_cost"),
}
# Units of the billed consumption: Octopus bills gas in standard cubic metres
# (Smc), which Home Assistant has no unit for; they are stored as m³.
PREVIOUS_YEAR = "_previous_year"
_BILLED_UNITS = {"electricity": ("kWh", "energy"), "gas": ("m³", "volume")}

_NAMES = {
    ELECTRICITY: "Octopus {account} electricity consumption",
    ELECTRICITY_COST: "Octopus {account} electricity cost",
    GAS: "Octopus {account} gas consumption",
    POWER_FACTOR: "Octopus {account} power factor",
    SMART_CHARGING: "Octopus {account} smart charging",
    BOOST_CHARGING: "Octopus {account} boost charging",
    SMART_CHARGING_SAVING: "Octopus {account} estimated smart charging saving",
    "electricity_consumption_f1": "Octopus {account} electricity consumption F1",
    "electricity_consumption_f2": "Octopus {account} electricity consumption F2",
    "electricity_consumption_f3": "Octopus {account} electricity consumption F3",
    "electricity_billed_consumption": "Octopus {account} billed electricity consumption",
    "electricity_billed_cost": "Octopus {account} billed electricity cost",
    "gas_billed_consumption": "Octopus {account} billed gas consumption",
    "gas_billed_cost": "Octopus {account} billed gas cost",
    "electricity_billed_consumption_previous_year": (
        "Octopus {account} billed electricity consumption, previous year"
    ),
    "electricity_billed_cost_previous_year": (
        "Octopus {account} billed electricity cost, previous year"
    ),
    "gas_billed_consumption_previous_year": (
        "Octopus {account} billed gas consumption, previous year"
    ),
    "gas_billed_cost_previous_year": "Octopus {account} billed gas cost, previous year",
}

# Session types of SmartFlexChargingSession.type
_SESSION_TYPES = {SMART_CHARGING: "SMART", BOOST_CHARGING: "BOOST"}
_HOUR = timedelta(hours=1)


@dataclass(frozen=True)
class Cursor:
    """Last stored statistic of a series: its start and cumulative sum."""

    start: datetime | None = None
    sum: float = 0.0


def _object_id(value: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", value.lower()).strip("_")


def statistic_id(account_number: str, kind: str) -> str:
    """Return the external statistic ID, e.g. ``octopus_energy_it:a_1234_gas_consumption``."""
    return f"{DOMAIN}:{_object_id(account_number)}_{kind}"


def device_series(account_number: str, device_id: str) -> str:
    """Return the series prefix of a device, used in place of an account number."""
    return f"{_object_id(account_number)}_{_object_id(device_id)}"


def _floor_hour(moment: datetime) -> datetime:
    return moment.replace(minute=0, second=0, microsecond=0)


def session_hours(
    sessions: Iterable[dict[str, Any]],
    session_type: str,
    after: datetime | None,
    *,
    now: datetime | None = None,
) -> dict[datetime, float]:
    """Spread the kWh of finished sessions over the UTC hours they lasted.

    Only sessions of *session_type* that ended (and are not already stored,
    i.e. whose last hour is after *after*) count. Each session's energy is
    split in proportion to its overlap with every hour. The share of a new
    session that falls on or before *after* (already written) moves to the
    first free hour, so no energy is lost.
    """
    now = now or dt_util.utcnow()
    hours: dict[datetime, float] = defaultdict(float)
    for session in sessions:
        if session.get("type") != session_type:
            continue
        start = dt_util.parse_datetime(session.get("start") or "")
        end = dt_util.parse_datetime(session.get("end") or "")
        energy = session.get("energy_kwh")
        if start is None or end is None or energy is None or end > now:
            continue
        start, end = dt_util.as_utc(start), dt_util.as_utc(end)
        last_hour = _floor_hour(max(start, end - timedelta(microseconds=1)))
        if after is not None and last_hour <= after:
            continue  # imported on an earlier run
        first_free = after + _HOUR if after is not None else None
        duration = (end - start).total_seconds()
        hour = _floor_hour(start)
        while hour <= last_hour:
            if duration > 0:
                overlap = min(end, hour + _HOUR) - max(start, hour)
                share = float(energy) * overlap.total_seconds() / duration
            else:
                share = float(energy)
            target = max(hour, first_free) if first_free is not None else hour
            hours[target] += share
            hour += _HOUR
    return dict(hours)


def hourly_rows(
    hours: dict[datetime, float], cursor: Cursor, *, multiplier: float = 1.0
) -> tuple[list[dict[str, Any]], Cursor]:
    """Turn per-hour amounts into cumulative statistic rows after *cursor*."""
    rows: list[dict[str, Any]] = []
    running = cursor.sum
    for hour in sorted(hours):
        if cursor.start is not None and hour <= cursor.start:
            continue
        running += hours[hour] * multiplier
        rows.append({"start": hour, "sum": round(running, 4)})
    last_start = rows[-1]["start"] if rows else cursor.start
    return rows, Cursor(last_start, running)


def period_rows(
    points: Iterable[tuple[datetime, float]],
    cursor: Cursor,
    *,
    multiplier: float = 1.0,
) -> tuple[list[dict[str, Any]], Cursor]:
    """Turn cumulative readings into statistic rows after *cursor*.

    *points* are ``(read_at, register_value)`` pairs. Each consecutive pair
    contributes its delta to the local days it overlaps, with ``sum``
    continuing from the cursor. Longer intervals have an estimated daily
    allocation, weighted by elapsed time (including 23/25-hour DST days).
    A register that goes backwards contributes zero. A zero baseline before
    the first day lets the Energy dashboard count that day's consumption.
    """
    # The provider can return revised readings at an identical timestamp.
    # Keep the last one; subtracting both can count the same interval twice.
    ordered = sorted(dict(points).items())
    daily: dict[datetime, float] = {}
    for (prev_at, prev_value), (read_at, value) in itertools.pairwise(ordered):
        duration = (read_at - prev_at).total_seconds()
        consumption = max(0.0, value - prev_value) * multiplier
        part_start = prev_at
        while part_start < read_at:
            day = dt_util.as_local(part_start).date()
            start = dt_util.as_utc(dt_util.start_of_local_day(day))
            next_day = dt_util.as_utc(
                dt_util.start_of_local_day(day + timedelta(days=1))
            )
            part_end = min(read_at, next_day)
            daily[start] = daily.get(start, 0.0) + (
                consumption * (part_end - part_start).total_seconds() / duration
            )
            part_start = part_end

    rows: list[dict[str, Any]] = []
    running = cursor.sum
    if daily and cursor.start is None:
        rows.append({"start": min(daily) - timedelta(hours=1), "sum": running})
    for start, consumption in sorted(daily.items()):
        if cursor.start is not None and start <= cursor.start:
            continue
        running += consumption
        # Only sum is needed: a daily allocation is not a register snapshot.
        rows.append({"start": start, "sum": round(running, 6)})
    last_start = rows[-1]["start"] if rows else cursor.start
    return rows, Cursor(last_start, running)


def monthly_rows(months: Iterable[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    """Return one statistic row per billed month, booked at its local first day.

    The whole series is rebuilt from zero: Octopus can re-bill a past month,
    which changes every later ``sum``.
    """
    rows: list[dict[str, Any]] = []
    running = 0.0
    for month in months:
        day = dt_util.parse_date(month.get("month") or "")
        value = month.get(key)
        if day is None or value is None:
            continue
        running += float(value)
        rows.append(
            {
                "start": dt_util.as_utc(dt_util.start_of_local_day(day)),
                "state": round(float(value), 4),
                "sum": round(running, 4),
            }
        )
    return rows


def _day_start(day: dict[str, Any]) -> datetime | None:
    parsed = dt_util.parse_datetime(day.get("start") or "")
    return dt_util.as_utc(parsed) if parsed else None


def daily_band_amounts(
    days: Iterable[dict[str, Any]], band: str
) -> dict[datetime, float]:
    """Return the kWh of one time band per day, keyed by the day's start."""
    amounts: dict[datetime, float] = {}
    for day in days:
        start = _day_start(day)
        value = (day.get("bands") or {}).get(band)
        if start is not None and value is not None:
            amounts[start] = max(0.0, float(value))
    return amounts


def band_prices(
    products: Iterable[dict[str, Any]], moment: datetime
) -> dict[str, float] | None:
    """Return the €/kWh price of each band under the product valid at *moment*.

    None when no product covers that moment, when the product is indexed
    (its price is the spread over the wholesale price, not the price) or
    when it has no price. A single-rate product has the same price in every
    band.
    """
    current = None
    current_from = None
    for product in products:
        valid_from = dt_util.parse_datetime(product.get("validFrom") or "")
        if valid_from is None or dt_util.as_utc(valid_from) > moment:
            continue
        valid_to = dt_util.parse_datetime(product.get("validTo") or "")
        if valid_to is not None and dt_util.as_utc(valid_to) <= moment:
            continue
        if current_from is None or dt_util.as_utc(valid_from) > current_from:
            current, current_from = product, dt_util.as_utc(valid_from)
    if current is None or _is_indexed(current):
        return None
    pricing = current.get("pricing") or {}
    base = pricing.get("base")
    if base is None:
        return None
    return {
        "F1": float(base),
        "F2": float(pricing["f2"] if pricing.get("f2") is not None else base),
        "F3": float(pricing["f3"] if pricing.get("f3") is not None else base),
    }


def daily_costs(
    days: Iterable[dict[str, Any]], products: list[dict[str, Any]]
) -> dict[datetime, float]:
    """Return the energy cost of each day: kWh of every band x its price.

    Days without a usable price (indexed product, no product) are left out.
    """
    costs: dict[datetime, float] = {}
    for day in days:
        start = _day_start(day)
        bands = day.get("bands") or {}
        if start is None or not bands:
            continue
        prices = band_prices(products, start)
        if prices is None:
            continue
        costs[start] = sum(
            max(0.0, float(kwh)) * prices[band]
            for band, kwh in bands.items()
            if band in prices and kwh is not None
        )
    return costs


def readings_to_points(
    readings: Iterable[dict[str, Any]], *, date_key: str
) -> list[tuple[datetime, float]]:
    """Return ``(read_at, value)`` pairs from processed reading dicts."""
    points = []
    for reading in readings:
        raw_date, value = reading.get(date_key), reading.get("value")
        if not isinstance(raw_date, str) or value is None:
            continue
        try:
            numeric_value = float(value)
            if "T" in raw_date:
                read_at = dt_util.parse_datetime(raw_date)
            else:  # date only (gas readings): local midnight of that day
                parsed_date = dt_util.parse_date(raw_date)
                read_at = (
                    dt_util.start_of_local_day(parsed_date) if parsed_date else None
                )
        except (TypeError, ValueError, OverflowError):
            continue
        if read_at is None or not math.isfinite(numeric_value) or numeric_value < 0:
            continue
        points.append((dt_util.as_utc(read_at), numeric_value))
    return points


def reconcile_rows(
    downloaded: list[dict[str, Any]], stored: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Replace downloaded days and propagate corrections to later sums.

    The downloaded baseline is relative to zero. Anchor it to the last
    recorder sum before the first downloaded day, then recalculate every
    downloaded day. A changed total also shifts later stored sums, retaining
    those days' consumption even if this response ends before they do.
    Finally every stored day is collapsed onto its midnight row: all rows of
    a local day take that day's closing sum, so only midnight shows a change.
    """
    if len(downloaded) < 2:
        return []
    first_day = downloaded[1]["start"]
    last_day = downloaded[-1]["start"]
    # Rows inside the last downloaded day belong to the replaced range, so
    # its closing sum is not counted again when later rows are shifted.
    range_end = dt_util.as_utc(
        dt_util.start_of_local_day(
            dt_util.as_local(last_day).date() + timedelta(days=1)
        )
    )
    previous = sorted(stored, key=lambda row: row["start"])
    preceding = [row for row in previous if row["start"] < first_day]
    offset = preceding[-1]["sum"] if preceding else 0.0
    replacement = [
        {"start": row["start"], "sum": round(row["sum"] + offset, 6)}
        for row in downloaded[1:]
    ]
    if not preceding:
        replacement.insert(0, downloaded[0])
    # An older import may have left a baseline within the newly covered
    # range. Flatten such intermediate rows rather than leaving a dip.
    new_starts = [row["start"] for row in replacement]
    new_values = [row["sum"] for row in replacement]
    replacement.extend(
        {
            "start": row["start"],
            "sum": new_values[bisect_right(new_starts, row["start"]) - 1],
        }
        for row in previous
        if first_day <= row["start"] < range_end and row["start"] not in new_starts
    )
    earlier = [row for row in previous if row["start"] < range_end]
    old_total = earlier[-1]["sum"] if earlier else 0.0
    adjustment = downloaded[-1]["sum"] + offset - old_total
    replacement.extend(
        {"start": row["start"], "sum": round(row["sum"] + adjustment, 6)}
        for row in previous
        if row["start"] >= range_end
    )
    existing = {row["start"]: row["sum"] for row in previous}
    final = collapse_to_midnight(
        [*({"start": k, "sum": v} for k, v in existing.items()), *replacement]
    )
    return [
        row
        for row in final
        if row["start"] not in existing
        or not math.isclose(
            row["sum"], existing[row["start"]], abs_tol=0.0000005, rel_tol=0
        )
    ]


def collapse_to_midnight(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Give every row of a local day that day's closing sum.

    Later entries for the same start win. A day's change then appears only
    on its first row (local midnight in the daily layout) and every other
    hour of that day shows zero; daily totals are unchanged.
    """
    by_start = {row["start"]: row["sum"] for row in rows}
    ordered = sorted(by_start.items())
    closing: dict[Any, float] = {}
    for start, total in ordered:
        closing[dt_util.as_local(start).date()] = total
    return [
        {"start": start, "sum": closing[dt_util.as_local(start).date()]}
        for start, _ in ordered
    ]


def power_factor_rows(
    intervals: Iterable[tuple[datetime, datetime, float]],
) -> list[dict[str, Any]]:
    """Return one hourly mean row per hour covered by a PF reading interval.

    *intervals* are ``(start, end, pf)`` tuples. A PF is the ratio of the
    utility's real energy to the measured apparent energy over the whole
    interval, so every hour of the interval receives the same value. An hour
    belongs to the interval containing its midpoint, so adjacent intervals
    that do not end on an hour boundary never write the same hour twice.
    Later intervals win for identical hours.
    """
    hours: dict[datetime, float] = {}
    for start, end, pf in intervals:
        start, end = dt_util.as_utc(start), dt_util.as_utc(end)
        if not math.isfinite(pf) or not 0 < pf <= 1 or end <= start:
            continue
        hour = start.replace(minute=0, second=0, microsecond=0)
        while hour < end:
            if start <= hour + _HOUR / 2 < end:
                hours[hour] = pf
            hour += _HOUR
    return [
        {"start": hour, "mean": pf, "min": pf, "max": pf}
        for hour, pf in sorted(hours.items())
    ]


class StatisticsImporter:
    """Import and reconcile the downloaded periods of one config entry."""

    def __init__(self, hass: HomeAssistant) -> None:
        """Remember unchanged downloads to avoid recorder work on every poll."""
        self._hass = hass
        self._downloads: dict[str, tuple[Any, ...]] = {}
        self._cursors: dict[str, Cursor] = {}
        # statistic ID -> rows last written by async_import_bills
        self._billed: dict[str, list[dict[str, Any]]] = {}

    async def _cursor(self, stat_id: str) -> Cursor:
        """Return where an append-only series ends, read from the recorder once."""
        if (cursor := self._cursors.get(stat_id)) is not None:
            return cursor
        last = await get_instance(self._hass).async_add_executor_job(
            get_last_statistics, self._hass, 1, stat_id, True, {"sum"}
        )
        rows = (last or {}).get(stat_id) or []
        cursor = Cursor()
        if rows:
            row = rows[0]
            cursor = Cursor(dt_util.utc_from_timestamp(row["start"]), row["sum"] or 0.0)
        self._cursors[stat_id] = cursor
        return cursor

    async def async_import(
        self,
        account_number: str,
        kind: str,
        points: list[tuple[datetime, float]],
        *,
        unit: str,
        unit_class: str | None,
        multiplier: float = 1.0,
    ) -> int:
        """Overwrite changed downloaded days; return how many rows were written."""
        stat_id = statistic_id(account_number, kind)
        fingerprint = (
            tuple(sorted(dict(points).items())),
            unit,
            unit_class,
            multiplier,
        )
        if self._downloads.get(stat_id) == fingerprint:
            return 0
        downloaded, _ = period_rows(points, Cursor(), multiplier=multiplier)
        if not downloaded:
            return 0
        # A sliding response starting/ending within a day cannot replace
        # that whole day's total. Reconcile only fully covered local days.
        first_read = min(point[0] for point in points)
        first_local_day = dt_util.as_local(first_read).date()
        first_day = dt_util.as_utc(dt_util.start_of_local_day(first_local_day))
        if first_read > first_day:
            first_day = dt_util.as_utc(
                dt_util.start_of_local_day(first_local_day + timedelta(days=1))
            )
        end_day = dt_util.as_utc(
            dt_util.start_of_local_day(dt_util.as_local(max(t for t, _ in points)))
        )
        complete = [
            row for row in downloaded[1:] if first_day <= row["start"] < end_day
        ]
        if not complete:
            return 0
        base = next(
            row["sum"] for row in reversed(downloaded) if row["start"] < first_day
        )
        downloaded = [{"start": first_day - timedelta(hours=1), "sum": 0.0}] + [
            {"start": row["start"], "sum": round(row["sum"] - base, 6)}
            for row in complete
        ]
        stored = await get_instance(self._hass).async_add_executor_job(
            statistics_during_period,
            self._hass,
            datetime(1970, 1, 1, tzinfo=UTC),
            None,
            {stat_id},
            "hour",
            {unit_class: unit} if unit_class else None,
            {"sum"},
        )
        rows = reconcile_rows(
            downloaded,
            [
                {"start": dt_util.utc_from_timestamp(row["start"]), "sum": row["sum"]}
                for row in (stored or {}).get(stat_id, [])
                if row.get("sum") is not None
            ],
        )
        written = self._write(
            stat_id,
            _NAMES[kind].format(account=account_number),
            rows,
            unit=unit,
            unit_class=unit_class,
        )
        self._downloads[stat_id] = fingerprint
        return written

    def _write(
        self,
        stat_id: str,
        name: str,
        rows: list[dict[str, Any]],
        *,
        unit: str,
        unit_class: str | None,
    ) -> int:
        if not rows:
            return 0
        metadata = StatisticMetaData(
            mean_type=StatisticMeanType.NONE,
            has_sum=True,
            name=name,
            source=DOMAIN,
            statistic_id=stat_id,
            unit_class=unit_class,
            unit_of_measurement=unit,
        )
        async_add_external_statistics(
            self._hass, metadata, [StatisticData(**row) for row in rows]
        )
        _LOGGER.debug("Imported %d rows into %s", len(rows), stat_id)
        return len(rows)

    def import_power_factor(
        self,
        account_number: str,
        intervals: Iterable[tuple[datetime, datetime, float]],
    ) -> int:
        """Write hourly PF means at the hours each reading interval covers.

        Home Assistant overwrites rows written again for the same hour, so a
        recomputed interval replaces its earlier value. Return the row count.
        """
        stat_id = statistic_id(account_number, POWER_FACTOR)
        rows = power_factor_rows(intervals)
        fingerprint = tuple((row["start"], row["mean"]) for row in rows)
        if not rows or self._downloads.get(stat_id) == fingerprint:
            return 0
        metadata = StatisticMetaData(
            mean_type=StatisticMeanType.ARITHMETIC,
            has_sum=False,
            name=_NAMES[POWER_FACTOR].format(account=account_number),
            source=DOMAIN,
            statistic_id=stat_id,
            unit_class=None,
            unit_of_measurement=None,
        )
        async_add_external_statistics(
            self._hass, metadata, [StatisticData(**row) for row in rows]
        )
        self._downloads[stat_id] = fingerprint
        _LOGGER.debug("Imported %d power factor rows into %s", len(rows), stat_id)
        return len(rows)

    def clear_power_factor(self, account_number: str) -> None:
        """Queue the deletion of every stored PF row of *account_number*.

        Recorder runs its tasks in order, so rows imported after this call
        are kept. Used when stored values were computed from wrong input.
        """
        stat_id = statistic_id(account_number, POWER_FACTOR)
        get_instance(self._hass).async_clear_statistics([stat_id])
        self._downloads.pop(stat_id, None)

    async def async_import_charging(
        self,
        account_number: str,
        device: dict[str, Any],
        *,
        price: float | None,
        discount: float,
    ) -> None:
        """Import smart and boost kWh of a device and the estimated saving.

        The saving is smart kWh x energy price x *discount* (a fraction): an
        estimate, since Octopus bills the lower of the device and meter kWh.
        It needs a single-rate *price*; no saving is imported without one.
        """
        sessions = device.get("chargingSessions") or []
        if not sessions:
            return
        series = device_series(account_number, device["id"])
        label = device.get("name") or account_number
        for kind, session_type in _SESSION_TYPES.items():
            stat_id = statistic_id(series, kind)
            cursor = await self._cursor(stat_id)
            rows, cursor = hourly_rows(
                session_hours(sessions, session_type, cursor.start), cursor
            )
            if self._write(
                stat_id,
                _NAMES[kind].format(account=label),
                rows,
                unit="kWh",
                unit_class="energy",
            ):
                self._cursors[stat_id] = cursor

        if price is None or discount <= 0:
            return
        stat_id = statistic_id(series, SMART_CHARGING_SAVING)
        cursor = await self._cursor(stat_id)
        rows, cursor = hourly_rows(
            session_hours(sessions, "SMART", cursor.start),
            cursor,
            multiplier=price * discount,
        )
        if self._write(
            stat_id,
            _NAMES[SMART_CHARGING_SAVING].format(account=label),
            rows,
            unit=self._hass.config.currency,
            unit_class=None,
        ):
            self._cursors[stat_id] = cursor

    async def async_import_account(
        self,
        account_number: str,
        account: dict[str, Any],
        *,
        smart_charging_discount: float = 0.0,
    ) -> int:
        """Reconcile the reading statistics of an account, then the polled ones.

        The register readings in *account* replace the stored days they cover
        (see ``async_import``); HistorySync calls this with a complete
        download. Whatever else *account* holds is imported as in
        ``async_import_account_polled``. Return the reading rows written.

        *smart_charging_discount* is the Intelligent Octopus discount as a
        fraction (0.3 for 30 %).
        """
        written = 0
        electricity = readings_to_points(
            account.get("electricity_readings") or [], date_key="readAt"
        )
        if electricity:
            written += await self.async_import(
                account_number,
                ELECTRICITY,
                electricity,
                unit="kWh",
                unit_class="energy",
            )
        # The cost statistic has one writer: the daily consumption per band
        # when Octopus provides it, else the readings at the current price.
        if electricity and not account.get("electricity_daily"):
            price = _flat_electricity_price(account)
            if price is not None:
                written += await self.async_import(
                    account_number,
                    ELECTRICITY_COST,
                    electricity,
                    unit=self._hass.config.currency,
                    unit_class=None,
                    multiplier=price,
                )

        gas = readings_to_points(
            account.get("gas_readings") or [], date_key="readingDate"
        )
        if gas:
            written += await self.async_import(
                account_number, GAS, gas, unit="m³", unit_class="volume"
            )

        await self.async_import_account_polled(
            account_number, account, smart_charging_discount=smart_charging_discount
        )
        return written

    async def async_import_account_polled(
        self,
        account_number: str,
        account: dict[str, Any],
        *,
        smart_charging_discount: float = 0.0,
    ) -> None:
        """Import the statistics that need no reading history download.

        Daily consumption per band and its cost, billed months and the
        charging sessions of every device. They are append-only or rewritten
        whole, so the coordinator imports them at every update.
        """
        daily = account.get("electricity_daily") or []
        if daily:
            await self.async_import_daily(
                account_number, daily, account.get("products") or []
            )

        self.async_import_bills(account_number, account.get("bills") or {})

        price = _flat_electricity_price(account)
        for device in account.get("devices") or []:
            if isinstance(device, dict) and device.get("id"):
                await self.async_import_charging(
                    account_number,
                    device,
                    price=price,
                    discount=smart_charging_discount,
                )

    async def async_import_daily(
        self,
        account_number: str,
        days: list[dict[str, Any]],
        products: list[dict[str, Any]],
    ) -> None:
        """Import the daily kWh of each time band and the daily energy cost.

        The cost prices each band with the product valid on that day, so it
        works for single-rate and time-of-use tariffs alike.
        """
        for band, kind in ELECTRICITY_BANDS.items():
            stat_id = statistic_id(account_number, kind)
            rows, cursor = hourly_rows(
                daily_band_amounts(days, band), await self._cursor(stat_id)
            )
            if self._write(
                stat_id,
                _NAMES[kind].format(account=account_number),
                rows,
                unit="kWh",
                unit_class="energy",
            ):
                self._cursors[stat_id] = cursor
        stat_id = statistic_id(account_number, ELECTRICITY_COST)
        rows, cursor = hourly_rows(
            daily_costs(days, products), await self._cursor(stat_id)
        )
        if self._write(
            stat_id,
            _NAMES[ELECTRICITY_COST].format(account=account_number),
            rows,
            unit=self._hass.config.currency,
            unit_class=None,
        ):
            self._cursors[stat_id] = cursor

    def async_import_bills(self, account_number: str, supplies: dict[str, Any]) -> None:
        """Import the billed consumption and cost of each month, per supply.

        A series is rewritten whole, and only when its rows changed (bills
        are read again every few hours and rarely change).
        """
        for commodity, supply in supplies.items():
            if commodity not in BILLED:
                continue
            months = supply.get("monthly") or []
            # The same months a year later, to plot next to the current ones.
            shifted = previous_year_months(months, dt_util.now().date())
            consumption_kind, cost_kind = BILLED[commodity]
            unit, unit_class = _BILLED_UNITS[commodity]
            for kind, key, kind_unit, kind_class, series in (
                (consumption_kind, "consumption", unit, unit_class, months),
                (cost_kind, "cost", self._hass.config.currency, None, months),
                (
                    f"{consumption_kind}{PREVIOUS_YEAR}",
                    "consumption",
                    unit,
                    unit_class,
                    shifted,
                ),
                (
                    f"{cost_kind}{PREVIOUS_YEAR}",
                    "cost",
                    self._hass.config.currency,
                    None,
                    shifted,
                ),
            ):
                stat_id = statistic_id(account_number, kind)
                rows = monthly_rows(series, key)
                if not rows or self._billed.get(stat_id) == rows:
                    continue
                self._write(
                    stat_id,
                    _NAMES[kind].format(account=account_number),
                    rows,
                    unit=kind_unit,
                    unit_class=kind_class,
                )
                self._billed[stat_id] = rows


def _flat_electricity_price(account: dict[str, Any]) -> float | None:
    """Return the €/kWh price of a single-rate tariff, else None.

    Register readings cannot be split by time band, so no cost is derived
    from them for time-of-use (F1/F2/F3) tariffs; nor for indexed tariffs,
    whose price is only the spread over the wholesale price.
    """
    product = account.get("current_electricity_product") or {}
    if product.get("isTimeOfUse") or _is_indexed(product):
        return None
    price = account.get("electricity_consumption_charge")
    try:
        return float(price) if price is not None else None
    except (TypeError, ValueError):
        return None
