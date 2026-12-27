"""GTFS feed loading and query helpers backed by gtfs-kit."""

from __future__ import annotations

import datetime
import hashlib
import logging
import math
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median_low

import gtfs_kit as gk
import pandas as pd
import requests

from .config import ClassificationConfig, parse_service_date

logger = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = Path(".gtfs_cache")
# Python weekday() numbering: Monday=0 .. Friday=4; Saturday=5, Sunday=6.
_FIRST_WEEKEND_WEEKDAY = 5
_DAYS_PER_WEEK = 7
_GTFS_DATE_FMT = "%Y%m%d"
# How far ahead to compare weekday trip counts when choosing a default date: long enough that a
# two-week holiday period stays a minority of the weekdays considered.
_TYPICAL_WINDOW_DAYS = 42
# Unit conversions and timing tolerances for daytime/frequency checks.
_SECONDS_PER_HOUR = 3600.0
_SECONDS_PER_MINUTE = 60.0
_EXPECTED_TIME_PARTS = 3
_TIME_EPS_S = 1e-6
_INFREQUENT_LEVEL = "infrequent"
# Internal columns attached to feed.routes before merging so original pre-merge agency
# identifiers survive gtfs_kit.combine_feeds() ID prefixing without alteration.
_ORIG_AGENCY_ID_COL = "_jarrett_agency_id"
_ORIG_AGENCY_NAME_COL = "_jarrett_agency_name"
# Internal column marking trips loaded from a day other than service_date so TransitGraph
# never links them by vehicle block to any other trip.
OFF_DAY_TRIP_COL = "_jarrett_off_day"
# Temporary internal column marking trips from feeds without calendar tables across combine_feeds.
_ALWAYS_ACTIVE_TRIP_COL = "_jarrett_always_active"


class ServiceDateError(ValueError):
    """Raised when a GTFS feed has no active trips on the requested service_date."""


@dataclass(frozen=True)
class WeekScheduleInfo:
    """Metadata describing the Monday–Sunday week loaded into a combined GTFS feed."""

    service_date: datetime.date
    week_days: tuple[datetime.date, ...]
    missing_days_by_feed: Mapping[str, tuple[datetime.date, ...]] = field(
        default_factory=dict
    )


@dataclass(frozen=True)
class HiddenRoutesSummary:
    """Routes omitted (or restored from another day) during Mon–Sun visibility filtering."""

    other_weekday: tuple[str, ...] = ()
    late_night_only: tuple[str, ...] = ()
    weekend_only: tuple[str, ...] = ()
    restored_days: Mapping[str, datetime.date] = field(default_factory=dict)

    @property
    def has_hidden(self) -> bool:
        """Return True if any route was hidden by any visibility rule."""
        return bool(self.other_weekday or self.late_night_only or self.weekend_only)


@dataclass(frozen=True)
class WeekFilterResult:
    """Filtered schedule plus classification hints from Mon–Sun visibility rules."""

    schedule: gk.Feed
    hidden_routes: HiddenRoutesSummary
    default_route_levels: Mapping[str, str] = field(default_factory=dict)
    discovery_exclude_routes: frozenset[str] = field(default_factory=frozenset)
    propagated_manual_levels: Mapping[str, str] = field(default_factory=dict)
    # Metadata for every route in the week's feeds, including the hidden ones.
    all_route_metadata: Mapping[str, Mapping[str, object]] = field(default_factory=dict)


def week_dates_for(service_date: datetime.date) -> tuple[datetime.date, ...]:
    """Return the 7 Monday–Sunday dates of the week containing *service_date*."""
    monday = service_date - datetime.timedelta(days=service_date.weekday())
    return tuple(
        monday + datetime.timedelta(days=offset) for offset in range(_DAYS_PER_WEEK)
    )


def require_weekday_service_date(service_date: str | datetime.date) -> datetime.date:
    """Parse *service_date* and raise :class:`ServiceDateError` on Saturday or Sunday."""
    target = parse_service_date(service_date)
    if target.weekday() >= _FIRST_WEEKEND_WEEKDAY:
        day_name = target.strftime("%A")
        raise ServiceDateError(
            f"service_date {target.isoformat()} is a {day_name}; Service Level "
            "classification requires a Monday–Friday service_date. Set "
            "classification.enabled = false to draw a weekend map."
        )
    return target


def next_weekday(today: datetime.date | None = None) -> datetime.date:
    """Return the next Monday–Friday calendar date strictly after *today*."""
    candidate = (today if today is not None else datetime.date.today()) + datetime.timedelta(
        days=1
    )
    while candidate.weekday() >= _FIRST_WEEKEND_WEEKDAY:
        candidate += datetime.timedelta(days=1)
    return candidate


def _trip_service_ids(feed: gk.Feed) -> set[str]:
    if feed.trips is None or feed.trips.empty or "service_id" not in feed.trips.columns:
        return set()
    return set(feed.trips["service_id"].dropna())


def _feed_has_active_trips(
    feed: gk.Feed, date_obj: datetime.date, trip_sids: set[str]
) -> bool:
    if not trip_sids:
        return False
    active = feed.get_active_services(date_obj.strftime(_GTFS_DATE_FMT))
    return bool(trip_sids.intersection(active))


def _typical_weekday(
    feeds: Sequence[gk.Feed], start: datetime.date
) -> datetime.date | None:
    """Return the first weekday from *start* with at least the median weekday trip count.

    Skips statutory holidays and reduced holiday-period schedules without a holiday calendar.
    Only weekdays on which every feed with calendar tables has active trips are considered;
    returns None when there are none within ``_TYPICAL_WINDOW_DAYS``.
    """
    cal_feeds = [feed for feed in feeds if feed.get_dates()]
    trip_counts = [feed.trips["service_id"].value_counts() for feed in cal_feeds]
    totals: dict[datetime.date, int] = {}
    for offset in range(_TYPICAL_WINDOW_DAYS):
        day = start + datetime.timedelta(days=offset)
        if day.weekday() >= _FIRST_WEEKEND_WEEKDAY:
            continue
        date_str = day.strftime(_GTFS_DATE_FMT)
        per_feed = [
            int(counts.reindex(feed.get_active_services(date_str), fill_value=0).sum())
            for feed, counts in zip(cal_feeds, trip_counts)
        ]
        if per_feed and all(per_feed):
            totals[day] = sum(per_feed)
    if not totals:
        return None
    # median_low is always one of the observed counts, so at least one weekday qualifies.
    typical = median_low(totals.values())
    return next(day for day, total in totals.items() if total >= typical)


def _sorted_candidate_dates(
    dates: Iterable[datetime.date], target: datetime.date
) -> list[datetime.date]:
    return sorted(
        dates,
        key=lambda d: (
            0 if d.weekday() < _FIRST_WEEKEND_WEEKDAY else 1,
            abs((d - target).days),
            d,
        ),
    )


def restrict_feed_to_service_date(
    feed: gk.Feed,
    service_date: str | datetime.date,
    *,
    fallback_to_nearest_weekday: bool = False,
    source_label: str = "<feed>",
    _warning_stacklevel: int = 2,
) -> gk.Feed:
    """Restrict *feed* to trips and routes active on *service_date*.

    Feeds without calendar tables (``get_dates()`` empty) are returned unchanged.
    When no trips are active on *service_date*, raises :class:`ServiceDateError` showing
    the feed's valid date range unless *fallback_to_nearest_weekday* is True, in which
    case it warns and falls back to the nearest active weekday (or nearest active date
    if the feed contains no active weekdays).
    """
    target = parse_service_date(service_date)
    feed_dates = feed.get_dates(as_date_obj=True)
    if not feed_dates:
        return feed

    trip_sids = _trip_service_ids(feed)
    if _feed_has_active_trips(feed, target, trip_sids):
        return feed.restrict_to_dates([target.strftime(_GTFS_DATE_FMT)])

    start_iso = feed_dates[0].isoformat()
    end_iso = feed_dates[-1].isoformat()
    if not fallback_to_nearest_weekday:
        raise ServiceDateError(
            f"GTFS feed {source_label!r} has no active trips on service_date "
            f"{target.isoformat()} (feed covers {start_iso} to {end_iso})."
        )

    for cand in _sorted_candidate_dates(feed_dates, target):
        if _feed_has_active_trips(feed, cand, trip_sids):
            kind = "weekday" if cand.weekday() < _FIRST_WEEKEND_WEEKDAY else "date"
            warnings.warn(
                f"GTFS feed {source_label!r} has no active trips on default service_date "
                f"{target.isoformat()} (feed covers {start_iso} to {end_iso}); falling back "
                f"to nearest active {kind} {cand.isoformat()}.",
                UserWarning,
                stacklevel=_warning_stacklevel,
            )
            return feed.restrict_to_dates([cand.strftime(_GTFS_DATE_FMT)])

    raise ServiceDateError(
        f"GTFS feed {source_label!r} has no active trips on any date in {start_iso} to {end_iso}."
    )


def download_feed(
    url: str,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    refresh: bool = False,
    timeout: int = 60,
) -> Path:
    """Download a GTFS zip archive from *url* into *cache_dir* and return its path."""
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:12]
    filename = f"gtfs_{digest}.zip"
    target = cache_path / filename

    if refresh or not target.exists():
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
        target.write_bytes(response.content)
    return target


def _clean_str(value: object) -> str | None:
    """Return stripped string, or None when *value* is missing, NaN, or blank."""
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    return text if text else None


def _resolve_route_agency_pairs(feed: gk.Feed) -> list[tuple[str | None, str | None]]:
    """Return per-row ``(agency_id, agency_name)`` pairs for *feed.routes*.

    In single-agency feeds, blank/missing ``routes.agency_id`` entries inherit the sole
    row from ``feed.agency``.
    """
    routes_df = getattr(feed, "routes", None)
    if routes_df is None or routes_df.empty:
        return []

    agency_df = getattr(feed, "agency", None)
    agency_name_by_id: dict[str, str | None] = {}
    single_agency: tuple[str | None, str | None] | None = None
    if agency_df is not None and not agency_df.empty:
        has_aid = "agency_id" in agency_df.columns
        has_aname = "agency_name" in agency_df.columns
        for _, arow in agency_df.iterrows():
            aid = _clean_str(arow["agency_id"]) if has_aid else None
            aname = _clean_str(arow["agency_name"]) if has_aname else None
            if aid is not None:
                agency_name_by_id[aid] = aname
        if len(agency_df) == 1:
            only = agency_df.iloc[0]
            single_agency = (
                _clean_str(only["agency_id"]) if has_aid else None,
                _clean_str(only["agency_name"]) if has_aname else None,
            )

    has_route_aid = "agency_id" in routes_df.columns
    pairs: list[tuple[str | None, str | None]] = []
    for _, row in routes_df.iterrows():
        raw_id = _clean_str(row["agency_id"]) if has_route_aid else None
        if raw_id is not None:
            pairs.append((raw_id, agency_name_by_id.get(raw_id)))
        elif single_agency is not None:
            pairs.append(single_agency)
        else:
            pairs.append((None, None))
    return pairs


def _resolve_feed_agencies(feed: gk.Feed) -> gk.Feed:
    """Return a copy of *feed* with pre-merge agency columns attached to ``routes``."""
    out = feed.copy()
    routes_df = getattr(out, "routes", None)
    if routes_df is None:
        return out
    routes_copy = routes_df.copy()
    pairs = _resolve_route_agency_pairs(out)
    routes_copy[_ORIG_AGENCY_ID_COL] = [aid for aid, _ in pairs]
    routes_copy[_ORIG_AGENCY_NAME_COL] = [aname for _, aname in pairs]
    out.routes = routes_copy
    return out


def _feeds_share_ids(feeds: Sequence[gk.Feed]) -> bool:
    """Return True if any core GTFS identifier collides across *feeds*."""
    id_tables = (
        ("routes", "route_id"),
        ("trips", "trip_id"),
        ("shapes", "shape_id"),
        ("stops", "stop_id"),
        ("calendar", "service_id"),
        ("calendar_dates", "service_id"),
    )
    for table_name, col in id_tables:
        seen: set[str] = set()
        for feed in feeds:
            df = getattr(feed, table_name, None)
            if df is None or col not in df.columns:
                continue
            ids = {str(val) for val in df[col].dropna().unique()}
            if seen & ids:
                return True
            seen.update(ids)
    return False


def _read_raw_feeds(
    sources: Sequence[str | Path],
    dist_units: str,
    cache_dir: str | Path,
    refresh: bool,
    timeout: int,
) -> list[tuple[str, gk.Feed]]:
    if not sources:
        raise ValueError("At least one GTFS feed source must be provided")
    raw_feeds: list[tuple[str, gk.Feed]] = []
    for source in sources:
        source_str = str(source)
        if source_str.startswith(("http://", "https://")):
            path = download_feed(
                source_str, cache_dir=cache_dir, refresh=refresh, timeout=timeout
            )
        else:
            path = Path(source)
        raw_feeds.append((source_str, gk.read_feed(path, dist_units=dist_units)))
    return raw_feeds


def _resolve_target_and_shared_fallback(
    raw_feeds: Sequence[tuple[str, gk.Feed]],
    service_date: str | datetime.date,
    *,
    fallback_to_nearest_weekday: bool,
    warning_stacklevel: int = 3,
) -> tuple[datetime.date, datetime.date | None]:
    target = parse_service_date(service_date)
    if fallback_to_nearest_weekday:
        target = _typical_weekday([feed for _, feed in raw_feeds], target) or target
        logger.info("Using default GTFS service date %s", target.isoformat())
    shared_cand: datetime.date | None = None
    if fallback_to_nearest_weekday and len(raw_feeds) > 1:
        cal_feeds: list[tuple[int, str, gk.Feed, list[datetime.date], set[str]]] = []
        for idx, (source_str, feed) in enumerate(raw_feeds):
            dates = feed.get_dates(as_date_obj=True)
            if dates:
                cal_feeds.append((idx, source_str, feed, dates, _trip_service_ids(feed)))
        if len(cal_feeds) > 1 and not all(
            _feed_has_active_trips(feed, target, sids)
            for _, _, feed, _, sids in cal_feeds
        ):
            common_dates = set.intersection(*(set(dates) for _, _, _, dates, _ in cal_feeds))
            for cand in _sorted_candidate_dates(common_dates, target):
                if all(
                    _feed_has_active_trips(feed, cand, sids)
                    for _, _, feed, _, sids in cal_feeds
                ):
                    shared_cand = cand
                    break
    if shared_cand is not None:
        kind = "weekday" if shared_cand.weekday() < _FIRST_WEEKEND_WEEKDAY else "date"
        warnings.warn(
            f"Not all GTFS feeds have active trips on default service_date "
            f"{target.isoformat()}; falling back across feeds to shared nearest active "
            f"{kind} {shared_cand.isoformat()}.",
            UserWarning,
            stacklevel=warning_stacklevel,
        )
    return target, shared_cand


def _combine_resolved_feeds(feeds: Sequence[gk.Feed]) -> gk.Feed:
    resolved = [_resolve_feed_agencies(feed) for feed in feeds]
    if len(resolved) == 1:
        return resolved[0]
    if _feeds_share_ids(resolved):
        return gk.combine_feeds(resolved)
    return gk.concatenate_feeds(resolved)


def load_feeds(
    sources: Sequence[str | Path],
    dist_units: str = "m",
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    refresh: bool = False,
    timeout: int = 60,
    service_date: str | datetime.date | None = None,
    *,
    fallback_to_nearest_weekday: bool = False,
) -> gk.Feed:
    """Load one or more GTFS URLs or local paths into a single ``gtfs_kit.Feed``.

    *service_date* restricts every feed to one date. With *fallback_to_nearest_weekday* it is only
    a default: the first typical weekday from that date is used (see ``_typical_weekday``), or the
    nearest active weekday when the feeds have none.
    """
    raw_feeds = _read_raw_feeds(sources, dist_units, cache_dir, refresh, timeout)

    if service_date is not None:
        target, shared_cand = _resolve_target_and_shared_fallback(
            raw_feeds,
            service_date,
            fallback_to_nearest_weekday=fallback_to_nearest_weekday,
        )
        if shared_cand is not None:
            date_str = shared_cand.strftime(_GTFS_DATE_FMT)
            feeds = [
                feed.restrict_to_dates([date_str]) if feed.get_dates(as_date_obj=True) else feed
                for _, feed in raw_feeds
            ]
        else:
            feeds = [
                restrict_feed_to_service_date(
                    feed,
                    target,
                    fallback_to_nearest_weekday=fallback_to_nearest_weekday,
                    source_label=source_str,
                    _warning_stacklevel=3,
                )
                for source_str, feed in raw_feeds
            ]
    else:
        feeds = [feed for _, feed in raw_feeds]

    return _combine_resolved_feeds(feeds)


def _mark_always_active_trips(feed: gk.Feed) -> gk.Feed:
    out = feed.copy()
    if getattr(out, "trips", None) is not None and not out.trips.empty:
        trips_copy = out.trips.copy()
        trips_copy[_ALWAYS_ACTIVE_TRIP_COL] = True
        out.trips = trips_copy
    return out


def _resolve_single_feed_date(
    feed: gk.Feed,
    target: datetime.date,
    *,
    fallback_to_nearest_weekday: bool,
    source_label: str,
    warning_stacklevel: int = 3,
) -> datetime.date:
    feed_dates = feed.get_dates(as_date_obj=True)
    if not feed_dates:
        return target
    trip_sids = _trip_service_ids(feed)
    if _feed_has_active_trips(feed, target, trip_sids):
        return target
    start_iso = feed_dates[0].isoformat()
    end_iso = feed_dates[-1].isoformat()
    if not fallback_to_nearest_weekday:
        raise ServiceDateError(
            f"GTFS feed {source_label!r} has no active trips on service_date "
            f"{target.isoformat()} (feed covers {start_iso} to {end_iso})."
        )
    for cand in _sorted_candidate_dates(feed_dates, target):
        if _feed_has_active_trips(feed, cand, trip_sids):
            kind = "weekday" if cand.weekday() < _FIRST_WEEKEND_WEEKDAY else "date"
            warnings.warn(
                f"GTFS feed {source_label!r} has no active trips on default service_date "
                f"{target.isoformat()} (feed covers {start_iso} to {end_iso}); falling back "
                f"to nearest active {kind} {cand.isoformat()}.",
                UserWarning,
                stacklevel=warning_stacklevel,
            )
            return cand
    raise ServiceDateError(
        f"GTFS feed {source_label!r} has no active trips on any date in {start_iso} to {end_iso}."
    )


def load_feeds_for_week(
    sources: Sequence[str | Path],
    service_date: str | datetime.date,
    dist_units: str = "m",
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    refresh: bool = False,
    timeout: int = 60,
    *,
    fallback_to_nearest_weekday: bool = False,
) -> tuple[gk.Feed, WeekScheduleInfo]:
    """Load GTFS feeds restricted to the Monday–Sunday week containing *service_date*.

    Requires *service_date* to be Monday–Friday (raises :class:`ServiceDateError` on weekends).
    Feeds that do not cover all 7 days of the week emit a :class:`UserWarning` and treat
    missing days as having no service.

    With *fallback_to_nearest_weekday* and several feeds, a feed that falls back to another
    date supplies the week around that date, re-dated onto the returned week.
    """
    if not fallback_to_nearest_weekday:
        require_weekday_service_date(service_date)

    raw_feeds = _read_raw_feeds(sources, dist_units, cache_dir, refresh, timeout)
    target, shared_cand = _resolve_target_and_shared_fallback(
        raw_feeds,
        service_date,
        fallback_to_nearest_weekday=fallback_to_nearest_weekday,
    )
    effective_date = shared_cand if shared_cand is not None else target
    # Feeds that fell back to a date of their own while other feeds stay on *target*.
    own_dates: dict[str, datetime.date] = {}
    if shared_cand is None and fallback_to_nearest_weekday:
        cal_feed_count = sum(1 for _, feed in raw_feeds if feed.get_dates(as_date_obj=True))
        for source_str, feed in raw_feeds:
            cand = _resolve_single_feed_date(
                feed,
                target,
                fallback_to_nearest_weekday=True,
                source_label=source_str,
                warning_stacklevel=3,
            )
            if cand != target:
                if cal_feed_count == 1:
                    effective_date = cand
                else:
                    own_dates[source_str] = cand
    elif shared_cand is None:
        for source_str, feed in raw_feeds:
            _resolve_single_feed_date(
                feed,
                target,
                fallback_to_nearest_weekday=False,
                source_label=source_str,
                warning_stacklevel=3,
            )

    require_weekday_service_date(effective_date)
    week_days = week_dates_for(effective_date)
    missing_by_feed: dict[str, tuple[datetime.date, ...]] = {}
    week_feeds: list[gk.Feed] = []
    for source_str, feed in raw_feeds:
        feed_dates = feed.get_dates(as_date_obj=True)
        if not feed_dates:
            week_feeds.append(_mark_always_active_trips(feed))
            continue
        feed_start, feed_end = feed_dates[0], feed_dates[-1]
        own_date = own_dates.get(source_str)
        source_days = (
            {day: day for day in week_days}
            if own_date is None
            else _fallback_week(week_days, effective_date, own_date, feed_start, feed_end)
        )
        missing = tuple(
            day for day, source in source_days.items() if not feed_start <= source <= feed_end
        )
        if missing:
            missing_by_feed[source_str] = missing
            missing_iso = ", ".join(d.isoformat() for d in missing)
            warnings.warn(
                f"GTFS feed {source_str!r} does not cover the full Monday–Sunday week "
                f"({week_days[0].isoformat()} to {week_days[-1].isoformat()}); feed covers "
                f"{feed_start.isoformat()} to {feed_end.isoformat()}. Treating missing "
                f"day(s) [{missing_iso}] as no service.",
                UserWarning,
                stacklevel=2,
            )
        covered = {day: src for day, src in source_days.items() if day not in missing}
        if not covered:
            week_feeds.append(_empty_feed_like(feed))
            continue
        restricted = feed.restrict_to_dates(
            sorted({src.strftime(_GTFS_DATE_FMT) for src in covered.values()})
        )
        if own_date is not None:
            restricted = _redate_feed(restricted, covered)
        week_feeds.append(restricted)

    combined = _combine_resolved_feeds(week_feeds)
    info = WeekScheduleInfo(
        service_date=effective_date,
        week_days=week_days,
        missing_days_by_feed=missing_by_feed,
    )
    return combined, info


def _fallback_week(
    week_days: Sequence[datetime.date],
    target: datetime.date,
    own_date: datetime.date,
    feed_start: datetime.date,
    feed_end: datetime.date,
) -> dict[datetime.date, datetime.date]:
    """Return ``{week day: date in the feed}`` for a feed that fell back to *own_date*.

    Each day comes from the week of *own_date*, or from the adjacent week where the feed starts
    or ends part way through it. The *target* weekday always uses *own_date* itself.
    """
    week = datetime.timedelta(days=_DAYS_PER_WEEK)
    own_week = week_dates_for(own_date)
    source_days: dict[datetime.date, datetime.date] = {}
    for day, source in zip(week_days, own_week):
        if source < feed_start:
            source += week
        elif source > feed_end:
            source -= week
        source_days[day] = source
    source_days[target] = own_date
    return source_days


def _redate_feed(feed: gk.Feed, source_days: Mapping[datetime.date, datetime.date]) -> gk.Feed:
    """Return a copy of *feed* that runs each source date's services on the mapped day."""
    rows = [
        {"service_id": sid, "date": day.strftime(_GTFS_DATE_FMT), "exception_type": 1}
        for day, source in source_days.items()
        for sid in feed.get_active_services(source.strftime(_GTFS_DATE_FMT))
    ]
    out = feed.copy()
    out.calendar = None
    out.calendar_dates = pd.DataFrame(rows, columns=["service_id", "date", "exception_type"])
    return out


def _empty_feed_like(feed: gk.Feed) -> gk.Feed:
    """Return a copy of *feed* with empty schedule tables preserving columns."""
    out = feed.copy()
    for name in ("routes", "trips", "stop_times", "shapes", "stops", "frequencies"):
        df = getattr(out, name, None)
        if df is not None:
            setattr(out, name, df.iloc[0:0].copy())
    return out


def _parse_gtfs_time_seconds(value: object, cache: dict[str, float | None]) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        fval = float(value)
        return None if math.isnan(fval) else fval
    if pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    if text in cache:
        return cache[text]
    parts = text.split(":")
    if len(parts) != _EXPECTED_TIME_PARTS:
        cache[text] = None
        return None
    try:
        hours = int(parts[0])
        minutes = int(parts[1])
        seconds = float(parts[2])
    except ValueError:
        cache[text] = None
        return None
    result = hours * _SECONDS_PER_HOUR + minutes * _SECONDS_PER_MINUTE + seconds
    cache[text] = result
    return result


def route_match_key(info: Mapping[str, object]) -> tuple[str | None, str]:
    """Return the cross-day route matching key ``(agency_key, label)``.

    Uses ``route_short_name`` if non-blank, else ``route_long_name`` if non-blank,
    else ``route_id``.
    """
    agency = info.get("agency")
    if agency is None:
        agency = info.get("agency_id") or info.get("agency_name")
    agency_key = _clean_str(agency)
    for field_name in ("route_short_name", "route_long_name", "route_id"):
        val = _clean_str(info.get(field_name))
        if val is not None:
            return (agency_key, val)
    return (agency_key, "")


def _route_sort_key(label: str) -> tuple[int, int, str]:
    number = label.split(" (", 1)[0]
    if number.isdigit():
        return (0, int(number), label)
    return (1, 0, label)


def _compute_trip_activity(
    schedule: gk.Feed,
    am_start_s: float,
    pm_end_s: float,
) -> tuple[dict[str, bool], dict[str, int]]:
    """Return ``(trip_is_daytime, trip_expanded_count)`` expanding ``frequencies.txt``."""
    stop_times = getattr(schedule, "stop_times", None)
    time_spans: dict[str, tuple[float, float]] = {}
    if stop_times is not None and not stop_times.empty:
        has_dep = "departure_time" in stop_times.columns
        has_arr = "arrival_time" in stop_times.columns
        if has_dep or has_arr:
            if has_dep and has_arr:
                raw_times = stop_times["departure_time"].where(
                    stop_times["departure_time"].notna(), stop_times["arrival_time"]
                )
            elif has_dep:
                raw_times = stop_times["departure_time"]
            else:
                raw_times = stop_times["arrival_time"]
            valid_mask = raw_times.notna()
            if valid_mask.any():
                cache: dict[str, float | None] = {}
                vals = [_parse_gtfs_time_seconds(v, cache) for v in raw_times.loc[valid_mask]]
                tmp = pd.DataFrame(
                    {
                        "trip_id": stop_times.loc[valid_mask, "trip_id"].astype(str).to_numpy(),
                        "t": vals,
                    }
                ).dropna(subset=["t"])
                if not tmp.empty:
                    agg = tmp.groupby("trip_id", sort=False)["t"].agg(["min", "max"])
                    for tid, row in agg.iterrows():
                        time_spans[str(tid)] = (float(row["min"]), float(row["max"]))

    trip_is_daytime: dict[str, bool] = {}
    trip_counts: dict[str, int] = {}
    for tid, (t_min, t_max) in time_spans.items():
        # Closed-open intersection with [am_start_s, pm_end_s) catches both stop times
        # and interpolated passing times between consecutive stops.
        trip_is_daytime[tid] = t_min < pm_end_s and t_max >= am_start_s
        trip_counts[tid] = 1

    freq_df = getattr(schedule, "frequencies", None)
    if freq_df is not None and not freq_df.empty:
        freq_cols = ["trip_id", "start_time", "end_time", "headway_secs"]
        if all(c in freq_df.columns for c in freq_cols):
            cache = {}
            freq_rows_by_trip: dict[str, list[tuple[float, float, float]]] = {}
            for row in freq_df[freq_cols].itertuples(index=False, name=None):
                tid = _clean_str(row[0])
                if tid is None:
                    continue
                start_s = _parse_gtfs_time_seconds(row[1], cache)
                end_s = _parse_gtfs_time_seconds(row[2], cache)
                hw_val = row[3]
                if start_s is None or end_s is None or hw_val is None or pd.isna(hw_val):
                    continue
                headway_s = float(hw_val)
                if headway_s <= 0 or start_s >= end_s:
                    continue
                freq_rows_by_trip.setdefault(tid, []).append((start_s, end_s, headway_s))
            for tid, rows in freq_rows_by_trip.items():
                span = time_spans.get(tid)
                duration_s = (span[1] - span[0]) if span is not None else 0.0
                count = 0
                has_daytime = False
                for start_s, end_s, headway_s in rows:
                    cur_t = start_s
                    while cur_t < end_s - _TIME_EPS_S:
                        count += 1
                        if span is not None and cur_t < pm_end_s and (cur_t + duration_s) >= am_start_s:
                            has_daytime = True
                        cur_t += headway_s
                trip_counts[tid] = count
                trip_is_daytime[tid] = has_daytime

    return trip_is_daytime, trip_counts


def _filter_feed_to_trips(schedule: gk.Feed, kept_trips: pd.DataFrame) -> gk.Feed:
    """Return a copy of *schedule* restricted to *kept_trips* and its referenced entities."""
    out = schedule.copy()
    trips_out = kept_trips.copy()
    if _ALWAYS_ACTIVE_TRIP_COL in trips_out.columns:
        trips_out = trips_out.drop(columns=[_ALWAYS_ACTIVE_TRIP_COL])
    out.trips = trips_out

    if trips_out.empty:
        for name in ("routes", "stop_times", "shapes", "stops", "frequencies"):
            df = getattr(out, name, None)
            if df is not None:
                setattr(out, name, df.iloc[0:0].copy())
        return out

    kept_trip_ids = set(trips_out["trip_id"].astype(str))
    kept_route_ids = set(trips_out["route_id"].astype(str))
    if getattr(out, "routes", None) is not None:
        out.routes = out.routes[out.routes["route_id"].astype(str).isin(kept_route_ids)].copy()

    if getattr(out, "stop_times", None) is not None and not out.stop_times.empty:
        out.stop_times = out.stop_times[
            out.stop_times["trip_id"].astype(str).isin(kept_trip_ids)
        ].copy()

    if getattr(out, "frequencies", None) is not None and not out.frequencies.empty:
        out.frequencies = out.frequencies[
            out.frequencies["trip_id"].astype(str).isin(kept_trip_ids)
        ].copy()

    if getattr(out, "shapes", None) is not None and not out.shapes.empty:
        if "shape_id" in trips_out.columns:
            kept_shape_ids = set(trips_out["shape_id"].dropna().astype(str))
            out.shapes = out.shapes[
                out.shapes["shape_id"].astype(str).isin(kept_shape_ids)
            ].copy()

    if (
        getattr(out, "stops", None) is not None
        and not out.stops.empty
        and getattr(out, "stop_times", None) is not None
    ):
        kept_stop_ids = set(out.stop_times["stop_id"].dropna().astype(str))
        stops_df = out.stops
        if "parent_station" in stops_df.columns:
            child_mask = stops_df["stop_id"].astype(str).isin(kept_stop_ids)
            parent_ids = set(stops_df.loc[child_mask, "parent_station"].dropna().astype(str))
            parent_ids.discard("")
            kept_stop_ids.update(parent_ids)
        out.stops = stops_df[stops_df["stop_id"].astype(str).isin(kept_stop_ids)].copy()

    return out


def filter_schedule_for_week(
    schedule: gk.Feed,
    week_info: WeekScheduleInfo,
    classification_cfg: ClassificationConfig,
    *,
    manual_route_levels: Mapping[str, str] | None = None,
) -> WeekFilterResult:
    """Apply the four Mon–Sun route visibility rules and return a filtered feed.

    Rules evaluated in exact order per route match key (``route_match_key``):
    1. Daytime trips on ``service_date``: kept normally on ``service_date``.
    2. Daytime trips on another weekday only: hidden unless given a manual ``service_level``.
    3. Weekday trips, none daytime: late-night-only; hidden unless ``show_late_night`` or
       manual ``service_level``.
    4. Weekend trips only (Sat/Sun, no weekday trips): weekend-only; hidden unless
       ``show_weekend_only`` or manual ``service_level``.

    Restored routes without trips on ``service_date`` keep only the single day of the week
    with the most trips (tie-break: earliest day Mon–Sun), marked with ``OFF_DAY_TRIP_COL``.
    """
    service_date = require_weekday_service_date(week_info.service_date)
    week_days = week_info.week_days
    weekdays = {d for d in week_days if d.weekday() < _FIRST_WEEKEND_WEEKDAY}
    weekend_days = {d for d in week_days if d.weekday() >= _FIRST_WEEKEND_WEEKDAY}
    manual_map = manual_route_levels if manual_route_levels is not None else {}

    trips_df = getattr(schedule, "trips", None)
    if trips_df is None or trips_df.empty:
        return WeekFilterResult(
            schedule=schedule.copy(),
            hidden_routes=HiddenRoutesSummary(),
        )

    route_meta = get_route_metadata(schedule)
    route_key_by_id: dict[str, tuple[str | None, str]] = {
        rid: route_match_key(info) for rid, info in route_meta.items()
    }
    route_ids_by_key: dict[tuple[str | None, str], list[str]] = {}
    for rid, rkey in route_key_by_id.items():
        route_ids_by_key.setdefault(rkey, []).append(rid)

    am_start_s = classification_cfg.windows.am_peak.start_s
    pm_end_s = classification_cfg.windows.pm_peak.end_s
    trip_is_daytime, trip_counts = _compute_trip_activity(schedule, am_start_s, pm_end_s)

    trip_ids_col = trips_df["trip_id"].astype(str)
    route_ids_col = trips_df["route_id"].astype(str)
    service_ids_col = trips_df["service_id"].astype(str)
    if _ALWAYS_ACTIVE_TRIP_COL in trips_df.columns:
        always_mask = trips_df[_ALWAYS_ACTIVE_TRIP_COL].fillna(False).astype(bool)
    else:
        always_mask = pd.Series(False, index=trips_df.index)

    # Precompute per-trip metadata arrays for fast daily aggregation.
    trip_keys = [
        route_key_by_id.get(rid, (None, rid))
        for rid in route_ids_col
    ]
    trip_daytime_arr = [trip_is_daytime.get(tid, False) for tid in trip_ids_col]
    trip_count_arr = [trip_counts.get(tid, 1) for tid in trip_ids_col]

    active_sids_by_day: dict[datetime.date, set[str]] = {}
    for day in week_days:
        date_str = day.strftime(_GTFS_DATE_FMT)
        active_sids_by_day[day] = set(schedule.get_active_services(date_str))

    counts_by_key_day: dict[tuple[str | None, str], dict[datetime.date, int]] = {}
    daytime_days_by_key: dict[tuple[str | None, str], set[datetime.date]] = {}
    service_id_list = service_ids_col.tolist()
    always_list = always_mask.tolist()

    for day in week_days:
        active_sids = active_sids_by_day[day]
        for rkey, sid, is_always, is_daytime, count in zip(
            trip_keys, service_id_list, always_list, trip_daytime_arr, trip_count_arr
        ):
            if not is_always and sid not in active_sids:
                continue
            day_counts = counts_by_key_day.setdefault(rkey, {})
            day_counts[day] = day_counts.get(day, 0) + count
            if is_daytime:
                daytime_days_by_key.setdefault(rkey, set()).add(day)

    # Report labels name the agency only where two agencies share a route name.
    label_counts: dict[str, int] = {}
    for _, name in counts_by_key_day:
        label_counts[name] = label_counts.get(name, 0) + 1

    hidden_other_weekday: list[str] = []
    hidden_late_night: list[str] = []
    hidden_weekend: list[str] = []
    chosen_day_by_key: dict[tuple[str | None, str], tuple[datetime.date, bool]] = {}
    restored_rule_by_key: dict[tuple[str | None, str], int] = {}
    manual_level_by_key: dict[tuple[str | None, str], str] = {}
    restored_days: dict[str, datetime.date] = {}

    for rkey, day_counts in counts_by_key_day.items():
        active_days = {d for d, cnt in day_counts.items() if cnt > 0}
        if not active_days:
            continue
        daytime_days = daytime_days_by_key.get(rkey, set())
        member_rids = route_ids_by_key.get(rkey, [])
        manual_level = next(
            (manual_map[rid] for rid in member_rids if rid in manual_map),
            None,
        )
        has_manual = manual_level is not None
        agency_key, label = rkey
        if label_counts[label] > 1 and agency_key is not None:
            label = f"{label} ({agency_key})"

        # Rules 1–4 in exact priority order.
        if service_date in daytime_days:
            chosen_day_by_key[rkey] = (service_date, False)
            continue

        if daytime_days & weekdays:
            if not has_manual:
                hidden_other_weekday.append(label)
                continue
            rule = 2
        elif active_days & weekdays:
            if not has_manual and not classification_cfg.show_late_night:
                hidden_late_night.append(label)
                continue
            rule = 3
        elif active_days & weekend_days:
            if not has_manual and not classification_cfg.show_weekend_only:
                hidden_weekend.append(label)
                continue
            rule = 4
        else:
            continue

        restored_rule_by_key[rkey] = rule
        if manual_level is not None:
            manual_level_by_key[rkey] = manual_level
        if service_date in active_days:
            chosen_day_by_key[rkey] = (service_date, False)
        else:
            best_day = min(active_days, key=lambda d: (-day_counts[d], d))
            chosen_day_by_key[rkey] = (best_day, True)
            restored_days[label] = best_day

    keep_mask: list[bool] = []
    off_day_flags: list[bool] = []
    default_route_levels: dict[str, str] = {}
    discovery_exclude_routes: set[str] = set()
    propagated_manual_levels: dict[str, str] = {}

    for rid, rkey, sid, is_always in zip(
        route_ids_col.tolist(), trip_keys, service_id_list, always_list
    ):
        choice = chosen_day_by_key.get(rkey)
        if choice is None:
            keep_mask.append(False)
            continue
        chosen_day, is_off_day = choice
        if not is_always and sid not in active_sids_by_day[chosen_day]:
            keep_mask.append(False)
            continue
        keep_mask.append(True)
        off_day_flags.append(is_off_day)
        rule = restored_rule_by_key.get(rkey)
        if rule is not None:
            discovery_exclude_routes.add(rid)
            if rkey in manual_level_by_key:
                if rid not in manual_map:
                    propagated_manual_levels[rid] = manual_level_by_key[rkey]
            else:
                default_route_levels[rid] = _INFREQUENT_LEVEL

    kept_trips = trips_df.loc[keep_mask].copy()
    kept_trips[OFF_DAY_TRIP_COL] = off_day_flags
    filtered_schedule = _filter_feed_to_trips(schedule, kept_trips)

    summary = HiddenRoutesSummary(
        other_weekday=tuple(sorted(hidden_other_weekday, key=_route_sort_key)),
        late_night_only=tuple(sorted(hidden_late_night, key=_route_sort_key)),
        weekend_only=tuple(sorted(hidden_weekend, key=_route_sort_key)),
        restored_days=restored_days,
    )
    return WeekFilterResult(
        schedule=filtered_schedule,
        hidden_routes=summary,
        default_route_levels=default_route_levels,
        discovery_exclude_routes=frozenset(discovery_exclude_routes),
        propagated_manual_levels=propagated_manual_levels,
    )


def get_shape_points(feed: gk.Feed) -> dict[str, list[tuple[float, float]]]:
    """Return ``{shape_id: [(lat, lon), ...]}`` ordered by ``shape_pt_sequence``."""
    if feed.shapes is None or feed.shapes.empty:
        return {}
    shapes_df = feed.shapes.sort_values(["shape_id", "shape_pt_sequence"])
    result: dict[str, list[tuple[float, float]]] = {}
    for shape_id, group in shapes_df.groupby("shape_id", sort=False):
        lats = group["shape_pt_lat"].astype(float)
        lons = group["shape_pt_lon"].astype(float)
        result[str(shape_id)] = list(zip(lats, lons))
    return result


def get_stop_bounding_box(feed: gk.Feed) -> tuple[float, float, float, float]:
    """Return ``(min_lat, min_lon, max_lat, max_lon)`` across all stops."""
    if feed.stops is None or feed.stops.empty:
        raise ValueError("GTFS feed has no stops")
    lats = feed.stops["stop_lat"].astype(float)
    lons = feed.stops["stop_lon"].astype(float)
    return float(lats.min()), float(lons.min()), float(lats.max()), float(lons.max())


def get_route_metadata(feed: gk.Feed) -> dict[str, dict[str, object]]:
    """Return per-route metadata including pre-merge ``agency_id``, ``agency_name``, and ``agency``."""
    routes_df = getattr(feed, "routes", None)
    if routes_df is None or routes_df.empty:
        return {}
    has_short = "route_short_name" in routes_df.columns
    has_long = "route_long_name" in routes_df.columns
    has_type = "route_type" in routes_df.columns
    has_color = "route_color" in routes_df.columns
    has_orig_aid = _ORIG_AGENCY_ID_COL in routes_df.columns
    has_orig_aname = _ORIG_AGENCY_NAME_COL in routes_df.columns
    if has_orig_aid or has_orig_aname:
        agency_pairs: list[tuple[str | None, str | None]] = [
            (
                _clean_str(row[_ORIG_AGENCY_ID_COL]) if has_orig_aid else None,
                _clean_str(row[_ORIG_AGENCY_NAME_COL]) if has_orig_aname else None,
            )
            for _, row in routes_df.iterrows()
        ]
    else:
        agency_pairs = _resolve_route_agency_pairs(feed)

    meta: dict[str, dict[str, object]] = {}
    for (_, row), (agency_id, agency_name) in zip(routes_df.iterrows(), agency_pairs):
        route_id = str(row["route_id"])
        short_name = _clean_str(row["route_short_name"]) if has_short else None
        long_name = _clean_str(row["route_long_name"]) if has_long else None
        raw_type = row["route_type"] if has_type else None
        route_type: int | None = None
        if raw_type is not None and not pd.isna(raw_type):
            try:
                route_type = int(raw_type)
            except (TypeError, ValueError):
                route_type = None
        raw_color = _clean_str(row["route_color"]) if has_color else None
        color = raw_color.lstrip("#") if raw_color is not None else None
        meta[route_id] = {
            "route_id": route_id,
            "route_short_name": short_name,
            "route_long_name": long_name,
            "route_type": route_type,
            "route_color": color,
            "agency_id": agency_id,
            "agency_name": agency_name,
            "agency": agency_id or agency_name,
        }
    return meta


def resolve_route_ids(feed: gk.Feed, route_refs: Sequence[str]) -> list[str]:
    """Resolve config route references (matching ``route_short_name`` or ``route_id``) to GTFS ``route_id``s."""
    if not route_refs:
        return []
    meta = get_route_metadata(feed)
    by_short: dict[str, list[str]] = {}
    for rid, info in meta.items():
        short = info["route_short_name"]
        if short is not None:
            by_short.setdefault(short, []).append(rid)

    resolved: list[str] = []
    seen: set[str] = set()
    for ref in route_refs:
        ref_str = str(ref).strip()
        if not ref_str:
            continue
        matches: list[str] = []
        if ref_str in by_short:
            matches.extend(by_short[ref_str])
        if ref_str in meta and ref_str not in matches:
            matches.append(ref_str)
        if not matches:
            matches = [ref_str]
        for rid in matches:
            if rid not in seen:
                seen.add(rid)
                resolved.append(rid)
    return resolved


def get_route_colors(
    feed: gk.Feed,
    default_color: str = "666666",
) -> dict[str, str]:
    """Return ``{route_id: hex_color}`` falling back to *default_color* when missing."""
    if feed.routes is None or feed.routes.empty:
        return {}
    has_color = "route_color" in feed.routes.columns
    colors: dict[str, str] = {}
    for _, row in feed.routes.iterrows():
        route_id = str(row["route_id"])
        raw = row["route_color"] if has_color else None
        if raw is None or pd.isna(raw) or str(raw).strip() == "":
            colors[route_id] = default_color
        else:
            colors[route_id] = str(raw).strip().lstrip("#")
    return colors


def get_trip_start_times(feed: gk.Feed) -> dict[str, float]:
    """Return ``{trip_id: start_seconds}`` using earliest stop time per trip."""
    if feed.stop_times is None or feed.stop_times.empty:
        return {}
    st = feed.stop_times[["trip_id", "arrival_time", "departure_time"]].copy()
    times = st["departure_time"].where(st["departure_time"].notna(), st["arrival_time"])
    valid = times.notna()
    if not valid.any():
        return {}
    st = st.loc[valid].copy()
    st["seconds"] = gk.helpers.timestr_to_seconds(times.loc[valid])
    grouped = st.groupby("trip_id", sort=False)["seconds"].min()
    return {str(trip_id): float(sec) for trip_id, sec in grouped.items()}


def index_stop_routes(
    feed: gk.Feed,
    route_ids: Sequence[str] | None = None,
) -> dict[str, set[str]]:
    """Map each ``stop_id`` in *feed* to the set of serving ``route_id`` strings."""
    wanted = None if route_ids is None else {str(r) for r in route_ids}
    if wanted is not None and not wanted:
        return {}
    if (
        getattr(feed, "trips", None) is None
        or feed.trips.empty
        or getattr(feed, "stop_times", None) is None
        or feed.stop_times.empty
    ):
        return {}

    trips_df = feed.trips[["trip_id", "route_id"]].dropna().copy()
    trips_df["route_id"] = trips_df["route_id"].astype(str)
    if wanted is not None:
        trips_df = trips_df[trips_df["route_id"].isin(wanted)]
    if trips_df.empty:
        return {}

    trip_to_route = dict(zip(trips_df["trip_id"].astype(str), trips_df["route_id"]))
    st_df = feed.stop_times[["trip_id", "stop_id"]].dropna()
    stop_routes: dict[str, set[str]] = {}
    for row in st_df.itertuples(index=False):
        r = trip_to_route.get(str(row.trip_id))
        if r is not None:
            stop_routes.setdefault(str(row.stop_id), set()).add(r)
    return stop_routes


def index_stop_route_order(
    feed: gk.Feed,
    route_ids: Sequence[str] | None = None,
) -> tuple[
    dict[tuple[str, str], int],
    set[tuple[str, str]],
    dict[tuple[str, str], frozenset[int]],
]:
    """Return ``(stop_route_seq, terminus_stop_routes, stop_route_dirs)`` from GTFS stop_times.

    ``stop_route_seq`` prefers ``direction_id == 0`` (or lowest available direction)
    per route and falls back to all trips for one-way stops only served in another
    direction. ``terminus_stop_routes`` marks the first and last stop of every trip.
    """
    wanted = None if route_ids is None else {str(r) for r in route_ids}
    if wanted is not None and not wanted:
        return {}, set(), {}
    trips = getattr(feed, "trips", None)
    stop_times = getattr(feed, "stop_times", None)
    if (
        trips is None
        or trips.empty
        or stop_times is None
        or stop_times.empty
        or "stop_sequence" not in stop_times.columns
    ):
        return {}, set(), {}

    has_dir = "direction_id" in trips.columns
    trip_cols = ["trip_id", "route_id"] + (["direction_id"] if has_dir else [])
    trips_df = trips[trip_cols].dropna(subset=["trip_id", "route_id"]).copy()
    trips_df["trip_id"] = trips_df["trip_id"].astype(str)
    trips_df["route_id"] = trips_df["route_id"].astype(str)
    if wanted is not None:
        trips_df = trips_df[trips_df["route_id"].isin(wanted)]
    if trips_df.empty:
        return {}, set(), {}

    st_df = stop_times[["trip_id", "stop_id", "stop_sequence"]].dropna().copy()
    st_df["stop_sequence"] = pd.to_numeric(st_df["stop_sequence"], errors="coerce")
    st_df = st_df.dropna(subset=["stop_sequence"])
    if st_df.empty:
        return {}, set(), {}
    st_df["trip_id"] = st_df["trip_id"].astype(str)
    st_df["stop_id"] = st_df["stop_id"].astype(str)
    st_df["stop_sequence"] = st_df["stop_sequence"].astype(int)

    merged = st_df.merge(trips_df, on="trip_id", how="inner")
    if merged.empty:
        return {}, set(), {}

    # Terminus flags: first and last stop of each trip across all directions.
    idx_min = merged.groupby("trip_id")["stop_sequence"].idxmin()
    idx_max = merged.groupby("trip_id")["stop_sequence"].idxmax()
    term_rows = merged.loc[pd.Index(idx_min).union(pd.Index(idx_max)), ["stop_id", "route_id"]]
    terminus_stop_routes = {(str(r.stop_id), str(r.route_id)) for r in term_rows.itertuples(index=False)}

    # Direction sets per (stop_id, route_id).
    dirs_acc: dict[tuple[str, str], set[int]] = {}
    if has_dir:
        dir_num = pd.to_numeric(merged["direction_id"], errors="coerce")
        dir_df = merged.loc[dir_num.notna(), ["stop_id", "route_id"]].copy()
        dir_df["dir_int"] = dir_num.loc[dir_num.notna()].astype(int)
        for pair, grp in dir_df.groupby(["stop_id", "route_id"], sort=False)["dir_int"]:
            dirs_acc[(str(pair[0]), str(pair[1]))] = {int(d) for d in grp.unique()}
    stop_route_dirs = {k: frozenset(v) for k, v in dirs_acc.items()}

    # Representative stop_sequence preferring direction_id == 0 (or min direction_id).
    all_min = merged.groupby(["stop_id", "route_id"], sort=False)["stop_sequence"].min()
    stop_route_seq = {(str(s), str(r)): int(seq) for (s, r), seq in all_min.items()}
    if has_dir:
        dir_num = pd.to_numeric(merged["direction_id"], errors="coerce")
        with_dir = merged.loc[dir_num.notna()].copy()
        if not with_dir.empty:
            with_dir["dir_int"] = dir_num.loc[dir_num.notna()].astype(int)
            pref_dir = with_dir.groupby("route_id", sort=False)["dir_int"].min()
            pref_df = with_dir.loc[with_dir["dir_int"] == with_dir["route_id"].map(pref_dir)]
            pref_min = pref_df.groupby(["stop_id", "route_id"], sort=False)["stop_sequence"].min()
            for (s, r), seq in pref_min.items():
                stop_route_seq[(str(s), str(r))] = int(seq)

    return stop_route_seq, terminus_stop_routes, stop_route_dirs


def get_route_stops(
    feed: gk.Feed,
    route_ids: Sequence[str] | None,
    *,
    stop_routes: dict[str, set[str]] | None = None,
) -> list[dict[str, object]]:
    """Return unique stops served by *route_ids* (or all routes when *route_ids* is None)."""
    wanted = None if route_ids is None else {str(r) for r in route_ids}
    if wanted is not None and not wanted:
        return []
    if getattr(feed, "stops", None) is None or feed.stops.empty:
        return []

    if stop_routes is None:
        filtered_routes = index_stop_routes(feed, route_ids)
    elif wanted is None:
        filtered_routes = stop_routes
    else:
        filtered_routes = {
            sid: rts & wanted for sid, rts in stop_routes.items() if rts & wanted
        }
    if not filtered_routes:
        return []

    has_parent = "parent_station" in feed.stops.columns
    has_name = "stop_name" in feed.stops.columns
    results: list[dict[str, object]] = []
    for _, row in feed.stops.iterrows():
        sid = str(row["stop_id"])
        if sid not in filtered_routes:
            continue
        lat = row["stop_lat"]
        lon = row["stop_lon"]
        if pd.isna(lat) or pd.isna(lon):
            continue
        raw_name = row["stop_name"] if has_name else None
        name = sid if raw_name is None or pd.isna(raw_name) or str(raw_name).strip() == "" else str(raw_name).strip()
        raw_parent = row["parent_station"] if has_parent else None
        parent = (
            None
            if raw_parent is None or pd.isna(raw_parent) or str(raw_parent).strip() == ""
            else str(raw_parent).strip()
        )
        results.append(
            {
                "stop_id": sid,
                "stop_name": name,
                "stop_lat": float(lat),
                "stop_lon": float(lon),
                "parent_station": parent,
                "routes": sorted(filtered_routes[sid]),
            }
        )
    return results


def _approx_dist_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Approximate planar distance in meters between two WGS84 points."""
    mean_lat = math.radians(0.5 * (lat1 + lat2))
    dy = (lat2 - lat1) * 111_320.0
    dx = (lon2 - lon1) * 111_320.0 * math.cos(mean_lat)
    return math.hypot(dx, dy)


def get_parent_stations(
    feed: gk.Feed,
    station_queries: Sequence[str],
    max_child_dist: float = 250.0,
    *,
    stop_routes: dict[str, set[str]] | None = None,
) -> list[dict[str, object]]:
    """Return GTFS parent stations (``location_type == 1``) matching *station_queries*.

    Each query matches either ``stop_name`` or ``stop_id`` (case-insensitive).
    Child stops farther than *max_child_dist* meters from the parent station
    are ignored when nearby child stops exist, preventing distant mis-tagged
    stops from skewing the station's route list.
    """
    wanted = {str(q).strip().lower() for q in station_queries if str(q).strip()}
    if not wanted:
        return []
    if (
        getattr(feed, "stops", None) is None
        or feed.stops.empty
        or "location_type" not in feed.stops.columns
    ):
        return []

    stops_df = feed.stops.copy()
    stops_df["stop_id"] = stops_df["stop_id"].astype(str)
    has_name = "stop_name" in stops_df.columns
    has_parent = "parent_station" in stops_df.columns

    if stop_routes is None:
        stop_routes = index_stop_routes(feed, None)

    # Index child stops by parent_station
    children_by_parent: dict[str, list[tuple[str, float, float, set[str]]]] = {}
    if has_parent:
        for _, row in stops_df.iterrows():
            raw_parent = row["parent_station"]
            if raw_parent is None or pd.isna(raw_parent) or str(raw_parent).strip() == "":
                continue
            lat, lon = row["stop_lat"], row["stop_lon"]
            if pd.isna(lat) or pd.isna(lon):
                continue
            sid = str(row["stop_id"])
            routes = stop_routes.get(sid, set())
            if not routes:
                continue
            children_by_parent.setdefault(str(raw_parent).strip(), []).append(
                (sid, float(lat), float(lon), routes)
            )

    results: list[dict[str, object]] = []
    for _, row in stops_df.iterrows():
        lt = row["location_type"]
        if pd.isna(lt):
            continue
        try:
            if int(lt) != 1:
                continue
        except (TypeError, ValueError):
            continue

        sid = str(row["stop_id"]).strip()
        raw_name = row["stop_name"] if has_name else None
        name = (
            sid
            if raw_name is None or pd.isna(raw_name) or str(raw_name).strip() == ""
            else str(raw_name).strip()
        )
        if sid.lower() not in wanted and name.lower() not in wanted:
            continue

        lat, lon = row["stop_lat"], row["stop_lon"]
        if pd.isna(lat) or pd.isna(lon):
            continue
        plat, plon = float(lat), float(lon)

        children = children_by_parent.get(sid, [])
        nearby = [
            c for c in children if _approx_dist_m(plat, plon, c[1], c[2]) <= max_child_dist
        ]
        selected = nearby if nearby else children
        routes = sorted({r for _, _, _, rts in selected for r in rts})
        if not routes:
            continue
        child_ids = sorted({c_id for c_id, _, _, _ in selected})

        results.append(
            {
                "stop_id": sid,
                "stop_name": name,
                "stop_lat": plat,
                "stop_lon": plon,
                "child_stop_ids": child_ids,
                "routes": routes,
            }
        )
    results.sort(key=lambda s: (str(s["stop_name"]).lower(), str(s["stop_id"])))
    return results
