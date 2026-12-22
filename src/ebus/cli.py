import argparse
import json
import logging
import os
from datetime import date
from pathlib import Path

from dotenv import load_dotenv


def date_arg(value):
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use YYYY-MM-DD") from exc


def parser():
    app = argparse.ArgumentParser(prog="ebus", description="Delhi E-Bus Reliability data pipeline")
    app.add_argument("--data", type=Path, default=Path("data"), help="Raw archive, spool and normalized data")
    app.add_argument(
        "--output", type=Path, default=Path("artifacts"), help="Reconstruction release directory"
    )
    commands = app.add_subparsers(dest="command", required=True)
    known_feeds = ["otd", "chartr", "stack_archive", "stack_archive_sample", "demo"]

    collect = commands.add_parser("collect", help="Capture and archive GTFS-RT on an always-on host")
    collect.add_argument("--feed", choices=["otd", "chartr", "ttc"], required=True)
    collect.add_argument("--interval", type=int, default=30)
    collect.add_argument("--once", action="store_true")
    collect.add_argument("--duration", type=int, help="End capture after this many seconds")
    collect.add_argument(
        "--hash-only", action="store_true", help="Capture hashes without storing payload bytes"
    )

    export = commands.add_parser(
        "export-day", help="Export a consistent daily Parquet snapshot from the spool"
    )
    export.add_argument("--feed", choices=[*known_feeds, "ttc"], required=True)
    export.add_argument("day", type=date_arg)

    coverage = commands.add_parser("coverage", help="Compare observed fleet IDs and operator coverage")
    coverage.add_argument("--feeds", nargs="+", choices=known_feeds, default=["otd", "chartr"])
    coverage.add_argument("--day", type=date_arg)
    coverage.add_argument("--gtfs", type=Path)
    coverage.add_argument("--fleet", type=Path, default=Path("inputs/fleet_registry.csv"))

    fetch = commands.add_parser("fetch-stack-day", help="Range-download one public October 2026 GPS database")
    fetch.add_argument("day", type=date_arg)
    fetch.add_argument("--destination", type=Path, default=Path("data/inputs"))

    ingest = commands.add_parser(
        "import-stack", help="Import extracted public Transport Stack GPS SQLite files"
    )
    ingest.add_argument("databases", type=Path, nargs="+")
    ingest.add_argument(
        "--sample-every", type=int, default=1, help="Keep one deterministic vehicle cohort per N"
    )

    weather = commands.add_parser("weather", help="Download Open-Meteo hourly temperature")
    weather.add_argument("start", type=date_arg)
    weather.add_argument("end", type=date_arg)
    weather.add_argument("--destination", type=Path, default=Path("data/inputs/weather.csv"))
    weather.add_argument("--lat", type=float, default=28.6139)
    weather.add_argument("--lon", type=float, default=77.209)

    process = commands.add_parser(
        "process", help="Reconstruct, generate candidate events and publish a local release"
    )
    process.add_argument("--feed", choices=known_feeds, required=True)
    process.add_argument("--gtfs", type=Path, required=True)
    process.add_argument("--gtfs-source", required=True)
    process.add_argument("--fleet", type=Path, default=Path("inputs/fleet_registry.csv"))
    process.add_argument("--depots", type=Path, default=Path("inputs/depots.csv"))
    process.add_argument("--weather", type=Path)
    process.add_argument("--end", type=date_arg)
    process.add_argument("--model", type=Path)
    process.add_argument("--labels", type=Path)
    process.add_argument("--stationary-minutes", type=int, default=5)

    labeling = commands.add_parser("label-batch", help="Export candidate and context CSVs for manual review")
    labeling.add_argument("--destination", type=Path, default=Path("artifacts/review"))
    labeling.add_argument("--size", type=int, default=400)
    labeling.add_argument("--existing-labels", type=Path)
    labeling.add_argument("--seed", type=int, default=42)

    review = commands.add_parser("review-traces", help="Build evidence and apply reviewed trace labels")
    review.add_argument("queue", type=Path)
    review.add_argument("--overrides", type=Path)

    followup = commands.add_parser(
        "train-followup", help="Train and hold out vehicles for GPS review priority"
    )
    followup.add_argument("reviewed", type=Path)
    followup.add_argument("--destination", type=Path, required=True)
    followup.add_argument("--train-through", type=date_arg, help="Freeze the last development service day")

    validate = commands.add_parser(
        "evaluate-followup", help="Evaluate a frozen follow-up model on another day"
    )
    validate.add_argument("--model", type=Path, required=True)
    validation_days = validate.add_mutually_exclusive_group(required=True)
    validation_days.add_argument("--day", type=date_arg)
    validation_days.add_argument("--days", nargs="+", type=date_arg)
    validate.add_argument("--destination", type=Path, required=True)
    validate.add_argument(
        "--audit-reviewed", type=Path, help="Read independently sampled windows instead of candidates"
    )

    audit = commands.add_parser(
        "audit-windows", help="Review random service windows independently of event flags"
    )
    audit.add_argument("--gtfs", type=Path, required=True)
    audit.add_argument("--depots", type=Path, default=Path("inputs/depots.csv"))
    audit.add_argument("--days", nargs="+", type=date_arg, required=True)
    audit.add_argument("--per-day", type=int, default=100)
    audit.add_argument("--seed", type=int, default=42)
    audit.add_argument("--overrides", type=Path)
    audit.add_argument("--destination", type=Path, required=True)

    link = commands.add_parser(
        "link-incidents", help="Join independently reported breakdowns to GPS evidence"
    )
    link.add_argument("reports", type=Path)
    link.add_argument("--archive", type=Path, default=Path("data/inputs"))
    link.add_argument(
        "--community-archive",
        type=Path,
        help="Fallback directory of dated community position Parquet files, for GPS corroboration",
    )
    link.add_argument("--destination", type=Path, required=True)
    link.add_argument(
        "--gtfs", type=Path, help="Replay the event detector on identified archive vehicle traces"
    )
    link.add_argument("--depots", type=Path, default=Path("inputs/depots.csv"))

    verified = commands.add_parser(
        "verified-labels", help="Assemble independently supported failure training labels"
    )
    verified.add_argument("links", type=Path)
    verified.add_argument("--controls", type=Path)
    verified.add_argument("--destination", type=Path, required=True)

    prioritize = commands.add_parser(
        "score-followup", help="Attach review priority scores to a dataset release"
    )
    prioritize.add_argument("--model", type=Path, required=True)

    train = commands.add_parser("train", help="Fit LightGBM and evaluate on held-out vehicles")
    train.add_argument("labels", type=Path)
    train.add_argument("--destination", type=Path, default=Path("artifacts/model"))
    train.add_argument("--threshold", type=float, default=0.6)

    compare = commands.add_parser("analyze", help="Fit comparison models and write findings")
    compare.add_argument("--destination", type=Path, default=Path("artifacts/analysis"))
    compare.add_argument("--route-context", type=Path)
    compare.add_argument("--reports", type=Path, default=Path("inputs/reported_breakdowns.csv"))
    compare.add_argument("--hot-c", type=float, default=40)

    release = commands.add_parser(
        "release", help="Export pseudonymized Parquet tables and a provenance manifest"
    )
    release.add_argument("--destination", type=Path, default=Path("artifacts/dataset"))
    release.add_argument("--include-event-locations", action="store_true")

    web = commands.add_parser("web-export", help="Write the aggregate JSON bundle for the analysis site")
    web.add_argument("--destination", type=Path, default=Path("web/public/data"))
    web.add_argument("--hero-day", default="2026-10-28")

    serve = commands.add_parser("serve", help="Serve the dashboard and review API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--gtfs", type=Path)
    serve.add_argument("--fleet", type=Path, default=Path("inputs/fleet_registry.csv"))

    demo = commands.add_parser("demo", help="Run the offline pipeline on clearly marked synthetic inputs")
    demo.add_argument("--destination", type=Path, default=Path("data/demo"))
    demo.add_argument("--vehicles", type=int, default=24)
    demo.add_argument("--days", type=int, default=12)
    return app


def main(argv=None):
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    app = parser()
    args = app.parse_args(argv)
    try:
        result = dispatch(args)
    except (ValueError, OSError) as exc:
        app.exit(1, f"ebus: {exc}\n")
    except KeyboardInterrupt:
        return 130
    if result is not None:
        print(json.dumps(result, indent=2, default=str))
    return 0


def dispatch(args):
    if args.command == "collect":
        from .collector import collect

        if not collect(
            args.data, args.feed, args.interval, args.once, not args.hash_only, duration=args.duration
        ):
            raise ValueError("The feed did not return a healthy snapshot")
    elif args.command == "export-day":
        from .storage import Store

        store = Store(args.data, args.feed)
        if not store.spool(args.day).exists():
            raise ValueError(f"No spool for {args.feed} on {args.day}")
        return {"partition": store.export(args.day)}
    elif args.command == "coverage":
        from .coverage import coverage

        return coverage(args.data, args.feeds, args.day, args.gtfs, args.fleet)
    elif args.command == "fetch-stack-day":
        from .historical import fetch_archive_day

        return {"database": fetch_archive_day(args.day, args.destination)}
    elif args.command == "import-stack":
        from .historical import import_archive

        return [import_archive(args.data, database, args.sample_every) for database in args.databases]
    elif args.command == "weather":
        from .enrichment import fetch_weather

        count = fetch_weather(args.data, args.start, args.end, args.destination, args.lat, args.lon)
        return {"hours_with_temperature": int(count), "file": args.destination}
    elif args.command == "process":
        from .classifier import FailureModel, read_labels
        from .pipeline import run
        from .reconstruct import Rules

        if args.stationary_minutes < 1:
            raise ValueError("Stationary threshold must be at least one minute")
        model = FailureModel(args.model) if args.model else None
        labels = read_labels(args.labels) if args.labels else None
        release = run(
            args.data,
            args.output,
            args.feed,
            args.gtfs,
            args.gtfs_source,
            args.fleet,
            args.depots,
            args.weather,
            Rules(stall_seconds=args.stationary_minutes * 60),
            end=args.end,
            model=model,
            labels=labels,
        )
        return {"release": release}
    elif args.command in {"label-batch", "train"}:
        import pandas as pd

        from .classifier import read_labels, review_batch, train
        from .pipeline import current_release

        release = current_release(args.output)
        events = pd.read_parquet(release / "events.parquet")
        if args.command == "train":
            result = train(events, args.labels, args.destination, args.threshold)
            return {
                key: value for key, value in result.items() if key not in {"held_out_event_ids", "features"}
            }
        labels = read_labels(args.existing_labels) if args.existing_labels else None
        return {
            "review_events": review_batch(events, release, args.destination, args.size, labels, args.seed)
        }
    elif args.command == "review-traces":
        import pandas as pd

        from .pipeline import current_release
        from .review import adjudicate, review_inputs, summarize, write_csv

        release = current_release(args.output)
        events, traces = review_inputs(args.queue)
        original = pd.read_parquet(release / "events.parquet", columns=["event_id", "last_in_service_ts"])
        anchors = events[["event_id", "last_in_service_ts"]].merge(
            original, on=["event_id", "last_in_service_ts"], validate="one_to_one"
        )
        if len(anchors) != len(events):
            raise ValueError("The review queue was generated from a different dataset release")
        evidence = summarize(events, traces, pd.read_parquet(release / "fetch_manifest.parquet"))
        reviewed = adjudicate(evidence, args.overrides)
        write_csv(evidence, args.queue / "trace-evidence.csv")
        write_csv(reviewed, args.queue / "reviewed.csv")
        return {"reviewed": len(reviewed), "labels": reviewed.label.value_counts().to_dict()}
    elif args.command == "train-followup":
        import pandas as pd

        from .followup import train

        evidence = pd.read_csv(args.reviewed)
        if args.train_through:
            evidence = evidence[evidence.service_day.le(str(args.train_through))]
        if evidence.empty:
            raise ValueError("No reviewed windows match the development date range")
        model = train(
            evidence,
            args.destination,
            evidence_path=args.reviewed,
            future_test=bool(args.train_through),
        )
        return {"model": args.destination, "method": model["kind"], "held_out": model["evaluation"]}
    elif args.command in {"evaluate-followup", "score-followup"}:
        from .followup import FollowupModel, evaluate, release_evidence, score_release
        from .pipeline import current_release
        from .review import write_csv

        model = FollowupModel(args.model)
        if args.command == "evaluate-followup":
            import pandas as pd

            days = sorted({str(day) for day in (args.days or [args.day])})
            if args.audit_reviewed:
                evidence = pd.read_csv(args.audit_reviewed)
                evidence = evidence[evidence.service_day.isin(days)]
                if missing := set(days) - set(evidence.service_day):
                    raise ValueError(f"No audit windows for {', '.join(sorted(missing))}")
            else:
                release = current_release(args.output)
                evidence = pd.concat(
                    [release_evidence(release, day=day, observable_only=True) for day in days],
                    ignore_index=True,
                )
            write_csv(evidence, args.destination / "trace-evidence.csv")
            return evaluate(model, evidence, args.destination)
        return score_release(model, current_release(args.output), args.output)
    elif args.command == "audit-windows":
        from .audit import audit

        return audit(
            args.data,
            args.output,
            args.destination,
            args.gtfs,
            args.depots,
            args.days,
            args.per_day,
            args.seed,
            args.overrides,
        )
    elif args.command == "link-incidents":
        from .incidents import link

        return link(
            args.reports,
            args.output,
            args.archive,
            args.destination,
            static=args.gtfs,
            depot_path=args.depots,
            community_archive=args.community_archive,
        )
    elif args.command == "verified-labels":
        from .incidents import assemble_verified_labels

        return assemble_verified_labels(args.links, args.controls, args.destination)
    elif args.command == "analyze":
        from .analysis import analyze

        result = analyze(
            args.output,
            args.destination,
            route_context=args.route_context,
            reports=args.reports,
            hot_c=args.hot_c,
        )
        return {"findings": args.destination / "FINDINGS.md", "fuel_gate": result["fuel_gate"]}
    elif args.command == "release":
        from .release import export_dataset

        return {
            "dataset": export_dataset(
                args.output,
                args.destination,
                key=os.getenv("EBUS_EXPORT_KEY"),
                include_locations=args.include_event_locations,
            )
        }
    elif args.command == "web-export":
        from .webexport import build

        print(build(args.output, args.data, args.destination, args.hero_day))
    elif args.command == "serve":
        import uvicorn

        from .api import create_app

        uvicorn.run(create_app(args.data, args.output, args.gtfs, args.fleet), host=args.host, port=args.port)
    elif args.command == "demo":
        from .demo import demo

        return {"synthetic_dataset": demo(args.destination, args.vehicles, args.days)}
    return None


if __name__ == "__main__":
    raise SystemExit(main())
