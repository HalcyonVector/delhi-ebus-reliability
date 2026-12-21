import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.linalg import qr

from .pipeline import current_release, parquet
from .storage import atomic_path, write_json

FUEL_MIN = 0.8
FUEL_SHARE = 0.4


def summaries(frame, fields):
    if frame.empty:
        return pd.DataFrame(
            columns=[*fields, "vehicle_days", "service_km", "failures", "failures_per_10000_km"]
        )
    eligible = frame[frame.eligible].copy()
    eligible["service_day"] = eligible.service_day.astype(str)
    eligible["km"] = eligible["exposure_km"] if "exposure_km" in eligible else eligible["service_km"]
    grouped = eligible.groupby(fields, dropna=False)
    result = grouped.agg(service_km=("km", "sum"), failures=("failures", lambda col: col.sum(min_count=1)))
    identity_fields = list(dict.fromkeys([*fields, "vehicle_id", "service_day"]))
    pairs = eligible[identity_fields].drop_duplicates()
    result["vehicle_days"] = pairs.groupby(fields, dropna=False).size()
    result["service_hours"] = grouped.service_hours.sum()
    result["failures_per_10000_km"] = (
        result.failures * 10_000 / result.service_km.where(result.service_km > 0)
    )
    result["km_per_failure"] = result.service_km / result.failures.where(result.failures > 0)
    return result.reset_index()


def gate(days):
    eligible = days[days.eligible]
    known = eligible[eligible.fuel.isin(["electric", "cng"]) & eligible.fuel_confidence.ge(FUEL_MIN)]
    share = len(known) / len(eligible) if len(eligible) else 0.0
    unique = known.groupby("fuel").vehicle_id.nunique().to_dict()
    return {
        "eligible_days": len(eligible),
        "high_confidence_days": len(known),
        "fraction": share,
        "minimum_fraction": FUEL_SHARE,
        "minimum_vehicles_per_fuel": 10,
        "electric_vehicles": int(unique.get("electric", 0)),
        "cng_vehicles": int(unique.get("cng", 0)),
        "passes": share >= FUEL_SHARE and all(unique.get(fuel, 0) >= 10 for fuel in ["electric", "cng"]),
    }


def _coefficients(fit, terms, *, exponent=False):
    confidence = fit.conf_int()
    result = {}
    for term in terms:
        values = [fit.params[term], *confidence.loc[term]]
        if exponent:
            with np.errstate(over="ignore"):
                values = np.exp(values)
        if not np.isfinite(values).all():
            raise ValueError("Unstable standard errors or confidence intervals")
        result[term] = dict(zip(["estimate", "lo95", "hi95"], map(float, values)))
    return result


def _fit_rows(frame, outcome, terms, effects, *, offset=None):
    # Keep focal effects identifiable when a fixed effect or time-invariant covariate overlaps.
    design = pd.concat(
        [
            pd.Series(1.0, index=frame.index, name="intercept"),
            frame[terms],
            pd.get_dummies(frame[effects], columns=effects, drop_first=True, dtype=float),
        ],
        axis=1,
    ).astype(float)
    nuisance = design.drop(columns=terms)
    _, r, pivot = qr(nuisance.to_numpy(), mode="economic", pivoting=True, check_finite=False)
    rank = int((np.abs(r.diagonal()) > 1e-8).sum())
    columns = [nuisance.columns[index] for index in pivot[:rank]]
    design = design[[*columns, *terms]]
    if len(design) <= design.shape[1] or np.linalg.matrix_rank(design) < design.shape[1]:
        raise ValueError("Focal terms are not identifiable in the overlapping sample")
    kwargs = {"cov_type": "cluster", "cov_kwds": {"groups": frame.vehicle_id.to_numpy()}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if offset:
            fit = sm.GLM(
                frame[outcome].astype(float),
                design,
                family=sm.families.Poisson(),
                offset=np.log(frame[offset]),
            ).fit(maxiter=100, **kwargs)
            if not fit.converged:
                raise ValueError("Poisson model did not converge")
            return _coefficients(fit, terms, exponent=True)
        fit = sm.OLS(frame[outcome].astype(float), design).fit(**kwargs)
        return _coefficients(fit, terms)


def poisson(exposure, route_context=None):
    frame = (
        exposure[
            exposure.eligible
            & exposure.exposure_km.gt(0)
            & exposure.fuel.isin(["electric", "cng"])
            & exposure.fuel_confidence.ge(FUEL_MIN)
            & exposure.operator.ne("unknown")
        ]
        .dropna(subset=["failures", "temperature_c"])
        .copy()
    )
    if frame.empty:
        return {"status": "insufficient measured failure exposure with temperature"}
    frame["route_operator"] = frame.operator.astype(str) + "/" + frame.route_id.astype(str)
    frame["time_band"] = (frame.hour_local // 4).astype(str)
    frame["overlap"] = frame.route_operator + "/" + frame.time_band
    overlap = frame.groupby("overlap").fuel.nunique()
    frame = frame[frame.overlap.isin(overlap[overlap == 2].index)].copy()
    if frame.vehicle_id.nunique() < 20 or frame.failures.sum() < 10:
        return {"status": "insufficient failures or vehicles on overlapping routes and time bands"}
    frame["depot"] = frame.depot_id.fillna("unknown")
    frame["weekday"] = pd.to_datetime(frame.service_day).dt.dayofweek.astype(str)
    frame["electric"] = frame.fuel.eq("electric").astype(float)
    frame["temperature_per_5c"] = (frame.temperature_c.round() - 30) / 5
    frame["electric_x_temperature"] = frame.electric * frame.temperature_per_5c
    effects = ["overlap", "weekday"]
    terms = ["electric", "temperature_per_5c", "electric_x_temperature"]
    missing = {}
    if route_context is not None:
        context = pd.read_csv(route_context, dtype={"route_id": str})
        if "source" not in context or context.source.fillna("").str.strip().eq("").any():
            raise ValueError("Route context rows need a source")
        frame = frame.merge(context, on=["route_id", "hour_local"], how="left", validate="many_to_one")
    for column in ("vehicle_age_years", "congestion_index", "depot_id"):
        missing[column] = float(frame[column].isna().mean()) if column in frame else 1.0
    if frame.depot.nunique() > 1:
        effects.append("depot")
    # Report a complete-case adjusted estimate only where those measurements exist.
    adjusted = (
        frame.dropna(subset=["vehicle_age_years", "depot_id", "congestion_index"]).copy()
        if ("congestion_index" in frame)
        else frame.iloc[:0].copy()
    )
    results = {
        "status": "ok",
        "missing_covariate_fraction": missing,
        "route_gradient": "Time-invariant route characteristics are absorbed by route fixed effects.",
        "models": {},
    }
    for name, sample, controls in (
        ("route_time_temperature", frame, []),
        ("age_depot_congestion_complete_cases", adjusted, ["vehicle_age_years", "congestion_index"]),
    ):
        if sample.vehicle_id.nunique() < 20 or sample.failures.sum() < 10 or sample.fuel.nunique() < 2:
            results["models"][name] = {"status": "insufficient data"}
            continue
        group = ["vehicle_id", *terms, *controls, *effects]
        compact = sample.groupby(group, dropna=False, as_index=False)[["failures", "exposure_km"]].sum()
        try:
            estimates = _fit_rows(compact, "failures", terms + controls, effects, offset="exposure_km")
        except (ValueError, np.linalg.LinAlgError) as exc:
            results["models"][name] = {"status": str(exc)}
            continue
        results["models"][name] = {
            "status": "ok",
            "vehicles": int(compact.vehicle_id.nunique()),
            "observed_failures": int(compact.failures.sum()),
            "exposure_km": float(compact.exposure_km.sum()),
            "rate_ratios": estimates,
            "fixed_effects": effects,
        }
    if not any(model["status"] == "ok" for model in results["models"].values()):
        results["status"] = "no identifiable model"
    return results


def heat_and_midday(days, hot_c):
    available = days[days.eligible].copy()
    hot_days = sorted(pd.to_datetime(available.loc[available.daily_max_c.ge(hot_c), "service_day"].unique()))
    has_spell = any((hot_days[i] - hot_days[i - 2]).days == 2 for i in range(2, len(hot_days)))
    frame = (
        available[available.fuel.isin(["electric", "cng"]) & available.fuel_confidence.ge(FUEL_MIN)]
        .dropna(subset=["daily_max_c", "dominant_route"])
        .copy()
    )
    frame["electric"] = frame.fuel.eq("electric").astype(float)
    frame["heat_5c"] = (frame.daily_max_c - 30) / 5
    frame["electric_x_heat"] = frame.electric * frame.heat_5c
    frame["weekday"] = pd.to_datetime(frame.service_day).dt.dayofweek.astype(str)
    # Within-vehicle/route/depot comparisons hold constant the places a bus normally operates.
    frame["stratum"] = frame.vehicle_id + "/" + frame.dominant_route + "/" + frame.depot_id.fillna("unknown")
    both = frame.groupby("stratum").daily_max_c.agg(["size", "min", "max"])
    both = both[(both["size"] >= 3) & (both["min"] < hot_c) & (both["max"] >= hot_c)]
    frame = frame[frame.stratum.isin(both.index)].copy()
    result = {
        "observed_hot_spell": bool(has_spell),
        "threshold_c": hot_c,
        "hot_days": [day.date().isoformat() for day in hot_days],
        "models": {},
    }
    if not has_spell or frame.vehicle_id.nunique() < 20 or frame.fuel.nunique() != 2:
        result["status"] = "needs an observed hot spell and comparable vehicle-days for both fuels"
        return result
    for outcome in ["daily_km", "midday_depot_minutes"]:
        sample = frame if outcome == "daily_km" else frame[frame.depot_id.notna()]
        if sample.vehicle_id.nunique() < 20 or sample[outcome].nunique() < 2:
            result["models"][outcome] = {"status": "insufficient outcome or depot data"}
            continue
        terms = ["heat_5c", "electric_x_heat"]
        numeric = sample[[outcome, *terms]]
        transformed = numeric - numeric.groupby(sample.stratum).transform("mean")
        # Demean calendar controls as well so the estimate has vehicle/route/depot fixed effects.
        weekday = pd.get_dummies(sample.weekday, prefix="weekday", drop_first=True, dtype=float)
        weekday -= weekday.groupby(sample.stratum).transform("mean")
        design = pd.concat([transformed[terms], weekday], axis=1)
        design = design.loc[:, design.abs().sum() > 1e-9]
        try:
            if not set(terms) <= set(design) or np.linalg.matrix_rank(design) < len(design.columns):
                raise ValueError("Temperature effects are not identifiable")
            fit = sm.OLS(transformed[outcome], design).fit(
                cov_type="cluster", cov_kwds={"groups": sample.vehicle_id}
            )
            result["models"][outcome] = {
                "status": "ok",
                "effects_per_5c": _coefficients(fit, terms),
                "vehicles": int(sample.vehicle_id.nunique()),
                "vehicle_days": len(sample),
            }
        except (ValueError, np.linalg.LinAlgError) as exc:
            result["models"][outcome] = {"status": str(exc)}
    result["status"] = (
        "ok" if any(item["status"] == "ok" for item in result["models"].values()) else "no identifiable model"
    )
    return result


def external_check(days, reports: Path):
    reported = pd.read_csv(reports, dtype={"depot_id": str}).fillna({"depot_id": ""})
    required = {"first_day", "last_day", "operator", "depot_id", "reported_breakdowns", "source"}
    if not required <= set(reported):
        raise ValueError("External reported totals are missing required columns")
    result = []
    for row in reported.itertuples(index=False):
        selection = days[
            days.eligible
            & days.service_day.between(row.first_day, row.last_day)
            & days.operator.eq(row.operator)
        ]
        if row.depot_id:
            selection = selection[selection.depot_id.eq(row.depot_id)]
        total = selection.failures.sum(min_count=1)
        result.append(
            {
                "first_day": row.first_day,
                "last_day": row.last_day,
                "operator": row.operator,
                "depot_id": row.depot_id or None,
                "source": row.source,
                "reported_breakdowns": int(row.reported_breakdowns),
                "observed_days": int(selection.service_day.nunique()),
                "calendar_days": int((pd.Timestamp(row.last_day) - pd.Timestamp(row.first_day)).days + 1),
                "gps_proxy_count": int(total) if pd.notna(total) else None,
            }
        )
    return result


def analyze(output: Path, destination: Path, *, route_context=None, reports=None, hot_c=40):
    release = current_release(output)
    manifest = json.loads((release / "manifest.json").read_text(encoding="utf-8"))
    days = pd.read_parquet(release / "vehicle_days.parquet")
    events = pd.read_parquet(release / "events.parquet")
    exposure = pd.read_parquet(release / "exposure.parquet")
    fuel_gate = gate(days)
    route = summaries(exposure, ["route_id"])
    depot = summaries(days, ["depot_id"])
    fuel_days = days.copy()
    fuel_days["fuel"] = fuel_days.fuel.where(fuel_days.fuel_confidence.ge(FUEL_MIN), "unknown")
    breakdown = summaries(fuel_days, ["operator", "fuel"])
    classifier = manifest.get("classifier")
    ready = fuel_gate["passes"] and classifier is not None
    failure_model = (
        poisson(exposure, route_context)
        if ready
        else {"status": "fuel coverage or classifier gate is pending"}
    )
    heat = (
        heat_and_midday(days, hot_c) if fuel_gate["passes"] else {"status": "fuel coverage gate is pending"}
    )
    report = {
        "release": manifest["release"],
        "synthetic": manifest["synthetic"],
        "fuel_gate": fuel_gate,
        "classifier": classifier,
        "failure_model": failure_model,
        "heat_and_midday": heat,
        "reported_breakdowns_check": external_check(days, reports) if reports else [],
        "candidate_events": len(events),
        "vehicle_days": len(days),
        "matched_service_km": float(days.loc[days.eligible, "service_km"].sum()),
        "candidate_status_counts": {str(k): int(v) for k, v in events.status.value_counts().items()},
    }
    for name, frame in (("by_route", route), ("by_depot", depot), ("by_operator_and_fuel", breakdown)):
        parquet(frame, destination / f"{name}.parquet")
    write_json(destination / "findings.json", report)
    write_findings(destination / "FINDINGS.md", report, route, depot)
    return report


def write_findings(path, report, route, depot):
    fuel = report["fuel_gate"]
    scope = "Synthetic demonstration" if report["synthetic"] else "Delhi bus GPS sample"
    lines = [
        "# Delhi E-Bus Reliability",
        "",
        f"**{scope}**",
        "",
        f"Reconstruction produced {report['vehicle_days']:,} vehicle-days and {report['candidate_events']:,} review candidates.",
        f"Eligible observations cover {report['matched_service_km']:,.1f} matched in-service kilometres.",
        f"Fuel type is supported by high-confidence evidence on {fuel['fraction']:.1%} of eligible vehicle-days.",
        "",
    ]
    classifier = report["classifier"]
    if classifier:
        lines.append(
            f"Held-out event precision was {classifier['precision']:.1%} and recall was {classifier['recall']:.1%} "
            f"across {classifier['held_out_events']} reviewed events from {classifier['held_out_vehicles']} vehicles."
        )
    else:
        lines.append("The failure counts and rates await a trained and evaluated classifier.")
    lines.extend(["", "## Electric and CNG comparison", ""])
    if not fuel["passes"]:
        lines.append(
            "The comparison is pending. Use the available operator and depot summaries to assess coverage."
        )
    else:
        for name, model in report["failure_model"].get("models", {}).items():
            fuel_term = model.get("rate_ratios", {}).get("electric")
            if fuel_term:
                lines.append(
                    f"The {name.replace('_', ' ')} model estimates an electric to CNG failure rate ratio "
                    f"of {fuel_term['estimate']:.2f} at 30 °C (95% CI {fuel_term['lo95']:.2f}–{fuel_term['hi95']:.2f})."
                )
        if report["failure_model"]["status"] != "ok":
            lines.append(f"Fuel comparison pending. Status is {report['failure_model']['status']}.")
    lines.extend(["", "## Heat and midday depot visits", ""])
    heat = report["heat_and_midday"]
    lines.append(
        "GPS-derived daily distance measures observed driving. Midday depot dwell can include scheduled breaks and charging."
    )
    if heat["status"] != "ok":
        lines.append(f"Heat estimates pending. Status is {heat['status']}.")
    for outcome, model in heat.get("models", {}).items():
        term = model.get("effects_per_5c", {}).get("electric_x_heat")
        if term:
            lines.append(
                f"Per 5 °C increase, the electric–CNG difference in {outcome.replace('_', ' ')} was "
                f"{term['estimate']:.2f} (95% CI {term['lo95']:.2f}–{term['hi95']:.2f})."
            )
    lines.extend(["", "## Highest observed failure rates", ""])
    for table, key in ((route, "route_id"), (depot, "depot_id")):
        selected = table[table[key].notna() & table.service_km.ge(1000) & table.failures.gt(0)].nlargest(
            5, "failures_per_10000_km"
        )
        for row in selected.itertuples():
            lines.append(
                f"- {key.split('_')[0].title()} {getattr(row, key)} recorded {row.failures_per_10000_km:.1f} "
                f"GPS-inferred failures per 10,000 km over {row.service_km:,.0f} service km."
            )
    if lines[-1] == "":
        lines.append("No group met the exposure and event criteria for a ranking.")
    lines.extend(
        [
            "",
            "The companion JSON records model coverage and external breakdown totals for overlapping periods.",
            "",
        ]
    )
    with atomic_path(path) as temp:
        temp.write_text("\n".join(lines), encoding="utf-8")
