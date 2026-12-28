"""Command line entry point. Results go to stdout as JSON; logs go to stderr."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from qfin_agent import __version__
from qfin_agent.config import configure_logging, get_settings
from qfin_agent.llm import ChatProvider, OpenAIProvider
from qfin_agent.policy import PolicyConfig, PortfolioSnapshot
from qfin_agent.report import to_markdown
from qfin_agent.runs import AnalysisRequest, InvestigationRequest, RunRecord, RunStore
from qfin_agent.sec import SecError

if TYPE_CHECKING:
    from qfin_agent.comparison.service import ComparisonService

COMMANDS = (
    "evaluate-comparisons",
    "compare",
    "ingest",
    "issuers",
    "coverage",
    "investigate",
    "evaluate-investigations",
    "demo",
    "ask",
    "scenario",
    "show",
    "view",
    "verify",
    "models",
    "refresh",
    "serve",
    "evaluate",
    "research",
)
WORKSPACE = Path("qfin-output")


def _add_research(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "research", help="Live news and price research (needs network)", description="Live research on one ticker."
    )
    parser.add_argument("ticker", type=str.upper)
    parser.add_argument("--period", default="6mo")
    parser.add_argument("--interval", default="1d", choices=["1d"])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--backtest", action="store_true", help="Simulate the price-only heuristic.")
    mode.add_argument("--rolling", "--walk-forward", action="store_true", help="Rolling diagnostics. Fits nothing.")
    parser.add_argument("--portfolio", type=Path, help="JSON file with cash_weight, positions and current_drawdown.")
    parser.add_argument("--propose-weight", type=float, help="Total issuer weight to check against policy.")
    parser.add_argument("--target-weight", "--position-size", type=float, help="Weight a simulated BUY proposes.")
    parser.add_argument("--lookback-bars", type=int, default=60)
    parser.add_argument("--transaction-cost-bps", type=float, default=2.0)
    parser.add_argument("--warmup-bars", "--train-bars", type=int, default=126)
    parser.add_argument("--window-bars", "--test-bars", type=int, default=63)
    parser.add_argument("--step-bars", type=int, default=63)
    parser.set_defaults(handler=_research)


def _research(args: argparse.Namespace) -> int:
    from qfin_agent import live
    from qfin_agent.backtest import RollingConfig

    settings = get_settings()
    if args.rolling:
        config = RollingConfig(
            ticker=args.ticker,
            warmup_bars=args.warmup_bars,
            window_bars=args.window_bars,
            step_bars=args.step_bars,
            fee_bps=args.transaction_cost_bps,
        )
        job = live.run_rolling(settings, config, period=args.period, target_weight=args.target_weight)
        print(asyncio.run(job).model_dump_json(indent=2))
    elif args.backtest:
        backtest = live.run_backtest(
            args.ticker,
            settings,
            period=args.period,
            target_weight=args.target_weight,
            fee_bps=args.transaction_cost_bps,
            lookback_bars=args.lookback_bars,
        )
        print(asyncio.run(backtest).model_dump_json(indent=2))
    else:
        portfolio = PortfolioSnapshot.model_validate_json(args.portfolio.read_text()) if args.portfolio else None
        report = live.run_research(
            args.ticker, settings, period=args.period, portfolio=portfolio, proposed_weight=args.propose_weight
        )
        print(json.dumps(asyncio.run(report), indent=2))
    return 0


def _add_workspace(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--workspace", type=Path, default=WORKSPACE, help="Folder for evidence and runs.")


def _add_analyst(subparsers: argparse._SubParsersAction) -> None:
    demo = subparsers.add_parser("demo", help="Run the offline demonstration and write the analyst page")
    _add_workspace(demo)
    demo.set_defaults(handler=_demo)

    ask = subparsers.add_parser("ask", help="Ask one margin question against stored evidence")
    ask.add_argument("question")
    investigation = subparsers.add_parser(
        "investigate", help="Investigate and verify a point-in-time research question"
    )
    choice = investigation.add_mutually_exclusive_group(required=True)
    choice.add_argument("question", nargs="?")
    choice.add_argument("--demo", action="store_true", help="Run the bundled compound filing question.")
    for command in (ask, investigation):
        command.add_argument("--as-of", help="ISO time with a zone, such as 2023-08-04T10:00:00-04:00. Default: now.")
        command.add_argument("--issuer")
        command.add_argument(
            "--portfolio", type=Path, help="JSON file with cash_weight, positions and current_drawdown."
        )
        command.add_argument("--portfolio-as-of", help="When the portfolio was observed. Default: the as-of time.")
        command.add_argument("--propose-weight", type=float, help="Total issuer weight to check against policy.")
        command.add_argument("--max-position-weight", type=float, default=PolicyConfig().max_position_weight)
        command.add_argument("--json", action="store_true", help="Print the full record.")
        _add_workspace(command)
    ask.add_argument(
        "--commentary", choices=["template", "model"], default="template", help="'model' needs OPENAI_API_KEY."
    )
    investigation.add_argument("--mode", choices=["offline", "model"], default="offline")
    investigation.add_argument("--max-calls", type=int, default=24)
    investigation.add_argument("--max-tools", type=int, default=24)
    investigation.add_argument("--concurrency", type=int, default=3)
    investigation.add_argument("--deadline-s", type=float, default=45)
    investigation.set_defaults(handler=_ask, commentary="template")
    ask.set_defaults(handler=_ask)

    scenario = subparsers.add_parser("scenario", help="Re-judge a stored run under another position cap")
    scenario.add_argument("run_id")
    scenario.add_argument("--max-position-weight", type=float, required=True)
    scenario.add_argument("--json", action="store_true")
    _add_workspace(scenario)
    scenario.set_defaults(handler=_scenario)

    show = subparsers.add_parser("show", help="Print a stored run without recomputing it")
    show.add_argument("run_id")
    show.add_argument("--json", action="store_true")
    _add_workspace(show)
    show.set_defaults(handler=_show)

    verify = subparsers.add_parser("verify", help="Recompute a stored run and check that nothing changed")
    verify.add_argument("run_id")
    _add_workspace(verify)
    verify.set_defaults(handler=_verify)

    models = subparsers.add_parser("models", help="List volatility models, or put an earlier one back in service")
    models.add_argument("--rollback", metavar="VERSION")
    models.add_argument("--reason", help="Required with --rollback.")
    _add_workspace(models)
    models.set_defaults(handler=_models)

    refresh = subparsers.add_parser("refresh", help="Add one filing's numbers from SEC (needs network, SEC_USER_AGENT)")
    refresh.add_argument("issuer", help="A stored issuer, such as AAPL.")
    refresh.add_argument("--accession", required=True, help="Such as 0000320193-23-000077.")
    _add_workspace(refresh)
    refresh.set_defaults(handler=_refresh)

    serve = subparsers.add_parser("serve", help="Serve the API and analyst page on this machine")
    serve.add_argument("--host", default="127.0.0.1", help="There is no login. Keep the default outside a container.")
    serve.add_argument("--port", type=int, default=8000)
    _add_workspace(serve)
    serve.set_defaults(handler=_serve)

    view = subparsers.add_parser("view", help="Write an analyst page for every stored run")
    _add_workspace(view)
    view.set_defaults(handler=_view)


def _add_evaluate(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("evaluate", help="Replay the retrieval experiment from recorded model outputs")
    parser.add_argument("--data", type=Path, default=Path("evals"), help="Folder with the frozen evaluation files.")
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--output", type=Path, help="Folder for summary.json and cases.jsonl.")
    parser.add_argument("--check", action="store_true", help="Fail if the published held-out results do not reproduce.")
    parser.set_defaults(handler=_evaluate)
    trial = subparsers.add_parser("evaluate-investigations", help="Compare paired v0.3 research workflows")
    trial.add_argument("--mode", choices=["offline", "model"], default="offline")
    trial.add_argument("--data", type=Path, default=Path("evals/v03"))
    trial.add_argument("--output", type=Path)
    trial.add_argument("--case-id")
    trial.add_argument("--check", action="store_true")
    trial.set_defaults(handler=_evaluate_investigations)


def _evaluate_investigations(args: argparse.Namespace) -> int:
    from qfin_agent.evals.investigation import evaluate

    if args.check and (args.mode == "model" or args.case_id):
        raise ValueError("--check needs the complete offline suite.")
    provider = _provider() if args.mode == "model" else None
    if args.mode == "model" and provider is None:
        raise ValueError("Model evaluation needs OPENAI_API_KEY. No evaluation was run.")
    result = asyncio.run(
        evaluate(provider=provider, check=args.check, output=args.output, data=args.data, case_id=args.case_id)
    )
    print(json.dumps(result, indent=2))
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    from qfin_agent.evals.experiment import differences, evaluate, load_recorded, table, write_results

    if args.check and args.split != "test":
        raise ValueError("--check compares held-out results, so it needs --split test")
    result = evaluate(load_recorded(args.data), args.split)
    print(table(result["summary"]))
    if args.output:
        write_results(result, args.output)
    if args.check:
        changed = differences(result, args.data / "results")
        print("Published results reproduced." if not changed else f"Results differ: {', '.join(changed)}")
        return 1 if changed else 0
    return 0


def _print_run(source: str, record: RunRecord, as_json: bool) -> None:
    if as_json:
        print(json.dumps({"source": source, "record": record.model_dump(mode="json")}, indent=2))
    else:
        print(f"Source: {source.replace('_', ' ')}\n\n{to_markdown(record)}")


def _demo(args: argparse.Namespace) -> int:
    from qfin_agent.demo import Demo

    print(Demo(args.workspace).run())
    return 0


def _ask(args: argparse.Namespace) -> int:
    from qfin_agent.workspace import open_service

    if args.command == "investigate" and args.demo:
        from qfin_agent.demo import APPLE_AS_OF, INVESTIGATION

        args.question = INVESTIGATION
        args.as_of = args.as_of or APPLE_AS_OF
    as_of = args.as_of or datetime.now(UTC).isoformat()
    portfolio = PortfolioSnapshot.model_validate_json(args.portfolio.read_text()) if args.portfolio else None
    fields = {
        "question": args.question,
        "as_of": as_of,
        "issuer": args.issuer,
        "portfolio": portfolio,
        "portfolio_as_of": (args.portfolio_as_of or as_of) if portfolio else None,
        "proposed_weight": args.propose_weight,
        "policy": {"max_position_weight": args.max_position_weight},
        "commentary": args.commentary,
    }
    investigation = args.command == "investigate"
    if investigation:
        request = InvestigationRequest.model_validate(
            {
                **fields,
                "mode": args.mode,
                "max_calls": args.max_calls,
                "max_tools": args.max_tools,
                "concurrency": args.concurrency,
                "deadline_s": args.deadline_s,
            }
        )
        service = open_service(args.workspace, _provider() if args.mode == "model" else None)
        record, timing = asyncio.run(service.investigate(request))
    else:
        provider = _provider() if args.commentary == "model" else None
        record, timing = asyncio.run(
            open_service(args.workspace, provider).analyze(AnalysisRequest.model_validate(fields))
        )
    RunStore(args.workspace / "runs").save(record, timing)
    if investigation:
        from qfin_agent.workspace import write_view

        page = write_view(args.workspace)
        if args.demo or not args.json:
            print(
                f"Run {record.run_id}\nReport {page.resolve()}\nOpen {page.resolve().as_uri()}#{record.run_id}",
                file=sys.stderr if args.json else sys.stdout,
            )
    _print_run("fresh_run", record, args.json)
    return 0


def _provider() -> ChatProvider | None:
    settings = get_settings()
    return OpenAIProvider(settings.agent_llm_model, settings.openai_api_key) if settings.openai_api_key else None


def _refresh(args: argparse.Namespace) -> int:
    from qfin_agent.sec import SecClient, reconcile, refresh_filing
    from qfin_agent.workspace import open_store

    store = open_store(args.workspace)
    issuer = next((i for i in store.issuers() if i.issuer_id == args.issuer.upper()), None)
    if issuer is None or issuer.cik is None:
        raise ValueError(f"{args.issuer} is not a stored issuer with a CIK.")
    client = SecClient(get_settings().sec_user_agent, args.workspace / "sec-cache")
    document = refresh_filing(client, issuer.issuer_id, issuer.cik, args.accession)
    if stored := store.document(document.doc_id):
        same, different = reconcile(stored, document)
        print(f"{stored.title} is already stored. {same} of {same + len(different)} shared values match SEC.")
        print("\n".join(different), end="\n" if different else "")
        return 1 if different else 0
    store.add_document(document)
    print(f"Added {document.title}: {len(document.facts)} values.")
    print(f"First usable {document.available_at:%Y-%m-%d %H:%M}Z ({document.availability_basis.replace('_', ' ')}).")
    return 0


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    from qfin_agent.api import create_app

    app = create_app(args.workspace, _provider())
    uvicorn.run(app, host=args.host, port=args.port, log_config=None, limit_concurrency=100, server_header=False)
    return 0


def _scenario(args: argparse.Namespace) -> int:
    from qfin_agent.service import counterfactual

    runs = RunStore(args.workspace / "runs")
    parent = runs.load(args.run_id)
    policy = PolicyConfig(**{**parent.request.policy.model_dump(), "max_position_weight": args.max_position_weight})
    child = counterfactual(parent, policy)
    runs.save(child)
    _print_run("fresh_run", child, args.json)
    return 0


def _show(args: argparse.Namespace) -> int:
    if args.run_id.startswith("cmp-"):
        from qfin_agent.comparison.records import ComparisonStore
        from qfin_agent.comparison.report import to_markdown as markdown

        record = ComparisonStore(args.workspace / "comparisons").load(args.run_id)
        print(record.model_dump_json() if args.json else markdown(record))
        return 0
    _print_run("stored_output", RunStore(args.workspace / "runs").load(args.run_id), args.json)
    return 0


def _verify(args: argparse.Namespace) -> int:
    if args.run_id.startswith("cmp-"):
        from qfin_agent.comparison.service import ComparisonService

        service = ComparisonService(args.workspace)
        try:
            result = asyncio.run(service.reproduce(args.run_id))
            print(args.run_id, result)
            return int(result == "mismatch")
        finally:
            service.store.close()
    from qfin_agent.workspace import open_service, reproduce

    runs = RunStore(args.workspace / "runs")
    same = asyncio.run(reproduce(open_service(args.workspace), runs, args.run_id))
    print(f"{args.run_id}: {'identical record recomputed' if same else 'the recomputed record differs'}")
    return 0 if same else 1


def _models(args: argparse.Namespace) -> int:
    from qfin_agent.workspace import open_registry, rollback

    if args.rollback:
        if not args.reason:
            raise ValueError("--rollback needs --reason")
        rollback(args.workspace, args.rollback, args.reason)
    registry = open_registry(args.workspace)
    for version in registry.versions():
        artifact = registry.get(version)
        trained = f"{artifact.data.series} through {artifact.data.last_session}"
        print(f"{version}  fitted {artifact.created_at:%Y-%m-%d} on {trained}")
    for a in registry.activations():
        print(f"  {a.available_at:%Y-%m-%d %H:%M}Z  {a.version}  {a.reason} ({a.basis} time)")
    return 0


def _view(args: argparse.Namespace) -> int:
    from qfin_agent.workspace import write_view

    print(write_view(args.workspace))
    return 0


def _add_comparisons(subparsers: argparse._SubParsersAction) -> None:
    for command in ("compare", "ingest", "issuers", "coverage"):
        parser = subparsers.add_parser(
            command,
            help={
                "compare": "Compare reported financial measures",
                "ingest": "Load SEC statements and optional commentary",
                "issuers": "List stored companies",
                "coverage": "Inspect metric availability",
            }[command],
        )
        _add_workspace(parser)
        parser.add_argument("--json", action="store_true")
        if command != "ingest":
            parser.add_argument("--as-of")
        if command == "coverage":
            parser.add_argument("issuer")
        if command in {"compare", "ingest"}:
            parser.add_argument("--issuer", action="append", default=[])
        if command == "compare":
            parser.add_argument("question", nargs="?")
            parser.add_argument("--demo", action="store_true")
            parser.add_argument("--metric", action="append", default=[])
            parser.add_argument("--html", type=Path)
            parser.add_argument("--mode", choices=("offline", "model"), default="offline")
            parser.add_argument(
                "--feedback", action=argparse.BooleanOptionalAction, default=False, help="Allow one corrective pass"
            )
            parser.add_argument("--no-commentary", action="store_true")
            parser.add_argument("--max-calls", type=int, default=16)
            parser.add_argument("--max-tools", type=int, default=48)
        if command == "ingest":
            parser.add_argument("--cik", type=int, action="append", default=[])
            parser.add_argument("--since")
            parser.add_argument("--commentary", action="store_true")
            parser.add_argument("--from-raw", action="store_true")
            parser.add_argument("--discard-html", action="store_true")
        parser.set_defaults(handler=_comparative)


def _comparative(args: argparse.Namespace) -> int:
    from qfin_agent.comparison.catalog import coverage, issuers
    from qfin_agent.comparison.intent import resolve_as_of
    from qfin_agent.comparison.service import ComparisonService

    service = ComparisonService(
        args.workspace, _provider() if args.command == "compare" and not args.demo and args.mode == "model" else None
    )
    try:
        if args.command == "compare":
            return asyncio.run(_compare(args, service))
        if args.command == "ingest":
            return _ingest(args, service)
        cutoff = resolve_as_of(args.as_of, "")
        if args.command == "issuers":
            companies = issuers(service, cutoff)
            if args.json:
                print(json.dumps([e.model_dump(mode="json") for e in companies]))
            else:
                for e in companies:
                    print(
                        e.issuer_id,
                        e.cik,
                        e.name,
                        e.latest_quarter,
                        e.filing_count,
                        "filings",
                        e.passage_count,
                        "passages",
                    )
        else:
            report = coverage(service, args.issuer, cutoff)
            if args.json:
                print(report.model_dump_json())
            else:
                print(report.issuer_id, report.as_of.isoformat())
                for cell in report.cells:
                    print(cell.metric_id, cell.end, cell.gap.detail if cell.gap else "available")
                for finding in report.findings:
                    print(finding.code, finding.detail)
                print("Unmapped tags", ", ".join(report.unmapped_tags))
        return 0
    finally:
        service.store.close()


async def _compare(args: argparse.Namespace, service: ComparisonService) -> int:
    from qfin_agent.comparison.contracts import ComparisonRequest
    from qfin_agent.comparison.demo import scenarios
    from qfin_agent.comparison.intent import resolve_as_of
    from qfin_agent.comparison.report import to_html
    from qfin_agent.comparison.report import to_markdown as markdown

    if args.demo:
        requests = [req for i, req in enumerate(scenarios()) if i != 1]
    else:
        if not (args.question or args.metric):
            raise ValueError("Provide a comparison question, --metric or --demo.")
        question = args.question or "Compare"
        requests = [
            ComparisonRequest(
                question=question,
                as_of=resolve_as_of(args.as_of, question),
                issuers=args.issuer,
                metrics=args.metric,
                mode=args.mode,
                feedback=args.feedback,
                commentary=not args.no_commentary,
                max_calls=args.max_calls,
                max_tools=args.max_tools,
            )
        ]
    outputs = []
    for req in requests:
        record, _ = await service.compare(req)
        outputs.append(record.model_dump(mode="json"))
        if not args.json:
            if args.demo:
                print(record.conclusion.headline, record.conclusion.detail, record.comparison_id)
            else:
                print(markdown(record))
        if len(outputs) == 1 and (args.html or args.demo):
            target = args.html or args.workspace / "comparison.html"
            target.write_text(to_html(record), encoding="utf-8")
            if not args.json:
                print("Export", target)
    if args.json:
        print(json.dumps(outputs if args.demo else outputs[0]))
    return 0


def _ingest(args: argparse.Namespace, service: ComparisonService) -> int:
    from datetime import date

    import structlog

    from qfin_agent.comparison.catalog import lookup
    from qfin_agent.financials.disclosures import disclosure_batch
    from qfin_agent.financials.edgar import SINCE, ArchiveClient, DataClient
    from qfin_agent.financials.ingest import RawClient, company_batch, save_raw
    from qfin_agent.runs import _write_atomic, canonical, digest

    keys = [*args.cik, *(lookup(service, key).cik for key in args.issuer)]
    if not keys or any(not 0 < k < 10**10 for k in keys):
        raise ValueError("Supply --issuer or a valid --cik.")
    since = date.fromisoformat(args.since) if args.since else SINCE
    raw = args.workspace / "raw"
    cache = args.workspace / "sec-cache"
    contact = None if args.from_raw else get_settings().sec_user_agent
    client = None if args.from_raw else DataClient(contact, cache)
    archive = ArchiveClient(contact, cache) if args.commentary and not args.from_raw else None
    results = []
    log = structlog.get_logger(__name__)
    for key in dict.fromkeys(keys):
        log.info("ingest_start", cik=key)
        batch, sources = company_batch(client or RawClient(raw, key), key, service.concepts, since)
        if client:
            for source in sources:
                save_raw(raw, source)
            _write_atomic(raw / f"CIK{key:010d}.json", canonical(batch.objects))
        if args.commentary:
            discussion = disclosure_batch(archive, raw, key, batch.filings, discard_html=args.discard_html)
            batch = batch.model_copy(
                update={
                    "passages": discussion.passages,
                    "objects": batch.objects + discussion.objects,
                    "input_sha256": digest([batch.input_sha256, *[o.sha256 for o in discussion.objects]]),
                    "findings": batch.findings + discussion.findings,
                }
            )
        result = service.store.ingest(batch)
        log.info("ingest_end", cik=key, **result.model_dump(exclude={"unmapped_tags"}))
        results.append({"cik": key, **result.model_dump()})
        if not args.json:
            print(
                key,
                result.status,
                result.filings,
                "filings",
                result.facts_new,
                "new facts",
                result.passages,
                "passages",
            )
    if args.json:
        print(json.dumps(results))
    return 0


def _evaluate_comparisons(args: argparse.Namespace) -> int:
    import tempfile

    from qfin_agent.evals import comparison, faults
    from qfin_agent.evals.seal import require_seal

    base = Path("evals/v04/results")
    if args.split == "heldout":
        require_seal(args.workspace)
        output = args.output or base / "heldout"
        if output.exists():
            raise ValueError("Use a new output directory for a logged held-out attempt.")
        if args.check or args.system:
            raise ValueError("The held-out protocol runs all offline systems once.")
        from qfin_agent.evals import commentary_study

        ok = comparison.evaluate(args.split, [], args.workspace, output)
        ok = commentary_study.evaluate(args.workspace, output) and ok
    else:
        output = args.output or (base if not args.system else Path("qfin-output/evaluation"))
        with tempfile.TemporaryDirectory() as folder:
            ok = comparison.evaluate("dev", args.system, Path(folder), output, check=args.check)
        if not args.system:
            ok = faults.evaluate(base if args.check else output, check=args.check) and ok
    print("Comparison evaluation complete" if ok else "Comparison result mismatch", output)
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="qfin-agent", description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)
    _add_analyst(subparsers)
    _add_evaluate(subparsers)
    evaluation = subparsers.add_parser("evaluate-comparisons", help="Replay comparative development studies")
    evaluation.add_argument("--split", choices=["dev", "heldout"], default="dev")
    evaluation.add_argument("--system", choices=["S1", "S2", "S3", "S4", "S5"], action="append", default=[])
    evaluation.add_argument("--output", type=Path)
    evaluation.add_argument("--check", action="store_true")
    _add_workspace(evaluation)
    evaluation.set_defaults(handler=_evaluate_comparisons)
    _add_comparisons(subparsers)
    _add_research(subparsers)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    configure_logging()
    args = list(sys.argv[1:] if argv is None else argv)
    if args and not args[0].startswith("-") and args[0] not in COMMANDS:
        args.insert(0, "research")  # `qfin-agent AAPL --backtest` predates subcommands.
    parsed = build_parser().parse_args(args)
    try:
        return parsed.handler(parsed)
    except KeyError as exc:
        print(f"error: no stored run {exc}", file=sys.stderr)
        return 2
    except (ValueError, OSError, SecError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
