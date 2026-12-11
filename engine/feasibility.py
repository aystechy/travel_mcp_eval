"""Feasibility oracle: can ANY itinerary built from the tool results pass ``validate_itinerary``?

Model-free and used only to label episodes for reporting; it never influences a policy decision.
The cost model is a sum of independent components (each flight, ferry leg, experience, and the hotel),
so taking the cheapest eligible option for each one gives the cheapest valid itinerary. That itinerary
is then judged by the same ``validate_itinerary`` the episodes use, so "feasible" means exactly
"a perfect planner could have passed the validator".
"""
from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Awaitable, Callable

from engine.plan_executor import nights_for, validate_itinerary

Call = Callable[[str, str, dict], Awaitable[tuple[Any, dict]]]


def _cheapest(items: list[dict], key: Callable[[dict], float | None]) -> dict | None:
    priced = [(key(i), i) for i in items if key(i) is not None]
    return min(priced, key=lambda p: p[0])[1] if priced else None


def _hotel_nightly(h: dict, nights: int) -> float | None:
    if h.get("price_per_night") is not None:
        return float(h["price_per_night"])
    return float(h["total_price"]) / nights if h.get("total_price") is not None else None


async def check_feasibility(task: dict, call: Call) -> dict:
    """Return ``{"feasible": bool | None, "min_feasible_cost": float | None, "infeasible_reasons": [str]}``.

    ``feasible`` is None when the oracle could not get the tool data (e.g. a replay miss).
    """
    dest, origin, cons = task["destination"], task["origin"], task.get("constraints") or {}
    dep, ret, gw = task["depart_date"], task["return_date"], dest["gateway_iata"]
    try:
        out: dict[str, Any] = {}
        for key, a, b, d in (("flight_out", origin["iata"], gw, dep), ("flight_back", gw, origin["iata"], ret)):
            res, _ = await call("kiwi", "search_flights", {"origin": a, "destination": b, "date": d})
            offers = [o for o in (res or {}).get("offers", []) if o.get("stops", 99) <= cons.get("max_stops", 99)]
            out[key] = _cheapest(offers, lambda o: o.get("price"))

        res, _ = await call("trivago", "search_hotels", {"city": dest["city"], "checkin": dep, "checkout": ret})
        nights = nights_for(task)
        hotels = [h for h in (res or {}).get("hotels", [])
                  if (h.get("rating") or 0) >= cons.get("min_hotel_rating", 0)
                  and (h.get("refundable") or not cons.get("refundable_only"))]
        out["hotel"] = _cheapest(hotels, lambda h: _hotel_nightly(h, nights))

        if ferry := dest.get("ferry"):
            for key, a, b, d in (("ferry_out", ferry["from_port"], ferry["to_port"], dep),
                                 ("ferry_back", ferry["to_port"], ferry["from_port"], ret)):
                res, _ = await call("ferryhopper", "search_ferries", {"from_port": a, "to_port": b, "date": d})
                out[key] = _cheapest((res or {}).get("sailings", []), lambda s: s.get("price"))

        if category := cons.get("include_experience"):
            # The validator checks only the category, so any day of the trip is allowed.
            found: list[dict] = []
            day, end = date.fromisoformat(dep), date.fromisoformat(ret)
            while day <= end:
                res, _ = await call("peek", "search_experiences",
                                    {"city": dest["city"], "date": day.isoformat(), "category": category})
                found += [e for e in (res or {}).get("experiences", []) if e.get("category") == category]
                day += timedelta(days=1)
            out["experience"] = _cheapest(found, lambda e: e.get("price"))

        if "max_transfer_minutes" in cons:
            to = ferry["from_port"] if ferry else dest["city"]
            times = []
            for profile in ("driving", "transit", "walking"):
                res, _ = await call("mapbox", "directions", {"from_place": gw, "to_place": to, "profile": profile})
                if (res or {}).get("found"):
                    times.append(res["duration_min"])
            out["transfer_minutes"] = min(times) if times else None
    except Exception as e:  # noqa: BLE001 - no data, no verdict
        return {"feasible": None, "min_feasible_cost": None, "infeasible_reasons": [f"oracle_error: {type(e).__name__}"]}

    out = {k: v for k, v in out.items() if v is not None}
    probe = validate_itinerary(task, {**out, "total_cost": 0})
    cost = probe.recomputed_total
    reasons = [v for v in probe.violations if not v.startswith("total_mismatch")]
    return {"feasible": not reasons, "min_feasible_cost": cost, "infeasible_reasons": reasons}
