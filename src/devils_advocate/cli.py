"""CLI for The Devil's Advocate (`devil`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from . import __version__
from .adr import ADRRecord, adr_to_trial, export_verdict_to_adr, import_adr_file, parse_adr
from .engine import DialecticalTrial, build_architecture_demo_trial, compute_sensitivity, evaluate_trial
from .mcp_server import MCPServer
from .models import ArgumentNode, InferenceRule, Premise
from .policy import ActionIntent, PolicyViolationError, ensure_contained_path
from .reports import format_output
from .storage import TrialStore


def _default_db_path(config: dict[str, Any], cwd: Path) -> Path:
    raw = config.get("db_path", ".devils_advocate/trials.db")
    p = Path(raw)
    return p if p.is_absolute() else (cwd / p)


def _load_config(config_path: str | None) -> dict[str, Any]:
    if not config_path:
        return {}
    p = Path(config_path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _write_or_print(content: str, output_path: str | None, dry_run: bool, quiet: bool) -> None:
    if output_path:
        if dry_run:
            if not quiet:
                print(f"[dry-run] Would write {len(content)} bytes to {output_path}", file=sys.stderr)
            return
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(content, encoding="utf-8")
        if not quiet:
            print(f"Dossier sealed at {out_p}", file=sys.stderr)
    else:
        print(content)


def _load_trial_or_demo(store: TrialStore, trial_id: str | None) -> DialecticalTrial:
    if trial_id:
        loaded = store.load_trial(trial_id)
        if loaded is not None:
            return loaded
        if trial_id == "trial-arch-split-vs-monolith":
            return build_architecture_demo_trial()
        raise KeyError(
            f"Trial '{trial_id}' not found in {store.db_path}. Run 'devil demo' or 'devil challenge' first."
        )
    trials = store.list_trials()
    if trials:
        loaded = store.load_trial(trials[0])
        if loaded is not None:
            return loaded
    return build_architecture_demo_trial()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="devil",
        description="The Devil's Advocate: ASPIC+ structured argumentation & Dung semantics.",
    )
    parser.add_argument("--version", action="version", version=f"devil {__version__}")
    parser.add_argument("--config", help="Path to JSON configuration file.")
    parser.add_argument("-o", "--output", help="Write formatted output to file.")
    parser.add_argument(
        "-f",
        "--format",
        choices=["text", "json", "jsonld", "markdown", "html"],
        default="text",
        help="Output format (default: text).",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Include full premise & rule traces.")
    parser.add_argument("-q", "--quiet", action="store_true", help="Suppress status chatter.")
    parser.add_argument("--dry-run", action="store_true", help="Simulate without writing to disk.")
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI color sequences.")

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="Inspect Python runtime, SQLite WAL support, and policy status.")

    demo_p = sub.add_parser("demo", help="Run the 7-argument architecture split vs monolith trial.")
    demo_p.add_argument("--seed", type=int, default=42, help="Deterministic seed (default: 42).")
    demo_p.add_argument("--save", action="store_true", help="Persist demo trial to SQLite WAL store.")

    insp_p = sub.add_parser("inspect", help="Inspect a stored or demo trial.")
    insp_p.add_argument("--trial-id", help="Trial identifier.")

    chal_p = sub.add_parser("challenge", help="Open a new ASPIC+ trial for a proposition.")
    chal_p.add_argument("--trial-id", required=True, help="Unique trial identifier.")
    chal_p.add_argument("--proposition", required=True, help="Decision or claim under trial.")
    chal_p.add_argument("--seed", type=int, default=42)

    arg_p = sub.add_parser("add-argument", help="Add a structured ASPIC+ argument to a trial.")
    arg_p.add_argument("--trial-id", required=True)
    arg_p.add_argument("--arg-id", required=True)
    arg_p.add_argument("--claim", required=True)
    arg_p.add_argument("--stance", choices=["pro", "con", "neutral"], required=True)
    arg_p.add_argument("--premise", required=True)
    arg_p.add_argument("--evidenced", action="store_true")
    arg_p.add_argument("--rule-kind", choices=["strict", "defeasible"], default="defeasible")
    arg_p.add_argument("--burden", choices=["proponent", "opponent", "shared"], default="proponent")

    atk_p = sub.add_parser("attack", help="Add a rebuttal, undermine, or undercut edge.")
    atk_p.add_argument("--trial-id", required=True)
    atk_p.add_argument("--attack-id", required=True)
    atk_p.add_argument("--attacker", required=True)
    atk_p.add_argument("--target", required=True)
    atk_p.add_argument("--kind", choices=["rebuttal", "undermine", "undercut"], required=True)
    atk_p.add_argument("--target-ref", required=True)
    atk_p.add_argument("--rationale", required=True)
    atk_p.add_argument("--lineage", default="")

    verd_p = sub.add_parser("verdict", help="Compute Dung Grounded, Preferred, and Stable extensions.")
    verd_p.add_argument("--trial-id")

    sens_p = sub.add_parser("sensitivity", help="List minimal missing evidence to break UNDECIDED ties.")
    sens_p.add_argument("--trial-id")

    sub.add_parser("verify", help="Verify the SQLite WAL SHA-256 event hash chain.")

    exp_p = sub.add_parser("export", help="Export trial and verdict.")
    exp_p.add_argument("--trial-id")

    adr_imp_p = sub.add_parser("import-adr", help="Import a MADR/Nygard ADR.md into an ASPIC+ trial.")
    adr_imp_p.add_argument("--path", required=True, help="Path to ADR.md file.")
    adr_imp_p.add_argument("--trial-id", help="Trial identifier (default derived from title).")
    adr_imp_p.add_argument("--save", action="store_true", help="Persist imported trial to SQLite WAL store.")

    adr_exp_p = sub.add_parser("export-adr", help="Export a grounded verdict back into an ADR.md decision section.")
    adr_exp_p.add_argument("--path", required=True, help="Path to ADR.md file.")
    adr_exp_p.add_argument("--trial-id", required=True, help="Trial identifier.")

    sub.add_parser("mcp", help="Start stdio MCP 2026 JSON-RPC 2.0 server.")

    host_p = sub.add_parser("install-host", help="Print MCP host registration snippet.")
    host_p.add_argument("host", choices=["claude", "antigravity", "codex"])

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cwd = Path.cwd()

    try:
        config = _load_config(args.config)
        db_path = _default_db_path(config, cwd)
        store = TrialStore(db_path, workspace_root=cwd)

        if args.command == "doctor":
            ok, count, msg = store.verify_chain()
            report = {
                "tool": "devils-advocate",
                "version": __version__,
                "python": sys.version.split()[0],
                "policy": "read-only default + ActionIntent + path-containment",
                "db_path": str(db_path),
                "chain_ok": ok,
                "events": count,
                "status": "ready" if ok else "degraded",
                "note": "Your idea looks bulletproof. Let's shoot at it until something rattles.",
                "chain_message": msg,
            }
            if args.format == "json":
                _write_or_print(json.dumps(report, indent=2), args.output, args.dry_run, args.quiet)
            else:
                lines = [
                    f"Devil's Advocate v{__version__} (Python {report['python']})",
                    f"Policy:   {report['policy']}",
                    f"Store:    {db_path}",
                    f"Chain:    {msg}",
                    f"Status:   {report['status']} -- {report['note']}",
                ]
                _write_or_print("\n".join(lines), args.output, args.dry_run, args.quiet)
            return 0

        if args.command == "demo":
            if not args.quiet:
                print("Convening the Devil's Advocate tribunal...", file=sys.stderr)
            trial = build_architecture_demo_trial(seed=args.seed)
            if args.save and not args.dry_run:
                ensure_contained_path(db_path, cwd)
                intent = ActionIntent.create("demo-save", db_path, trial.to_dict(), dry_run=args.dry_run)
                store.append_event(trial, "demo", trial.to_dict(), intent)
            rendered = format_output(
                trial,
                args.format,
                no_color=args.no_color,
                verbose=args.verbose,
            )
            _write_or_print(rendered, args.output, args.dry_run, args.quiet)
            return 0

        if args.command in ("inspect", "verdict", "export"):
            trial = _load_trial_or_demo(store, getattr(args, "trial_id", None))
            rendered = format_output(
                trial,
                args.format,
                no_color=args.no_color,
                verbose=args.verbose,
            )
            _write_or_print(rendered, args.output, args.dry_run, args.quiet)
            return 0

        if args.command == "sensitivity":
            trial = _load_trial_or_demo(store, args.trial_id)
            verdict = evaluate_trial(trial)
            items = compute_sensitivity(trial, verdict.grounded_undecided)
            if args.format in ("json", "jsonld"):
                payload = [i.to_dict() for i in items]
                _write_or_print(json.dumps(payload, indent=2), args.output, args.dry_run, args.quiet)
            else:
                if not items:
                    _write_or_print("No UNDECIDED arguments remain; no tie-breaking evidence needed.", args.output, args.dry_run, args.quiet)
                else:
                    lines = [
                        f"Sensitivity analysis for {trial.trial_id} (UNDECIDED: {verdict.grounded_undecided}):"
                    ]
                    for item in items:
                        lines.append(
                            f"  - {item.target_arg_id}.{item.target_premise_id} [{item.burden}]: "
                            f"{item.statement}\n    Impact: {item.impact_summary}"
                        )
                    _write_or_print("\n".join(lines), args.output, args.dry_run, args.quiet)
            return 0

        if args.command == "import-adr":
            trial = import_adr_file(args.path, trial_id=args.trial_id)
            rendered = format_output(
                trial,
                args.format,
                no_color=args.no_color,
                verbose=args.verbose,
            )
            _write_or_print(rendered, args.output, args.dry_run, args.quiet)
            if args.save and not args.dry_run:
                ensure_contained_path(db_path, cwd)
                intent = ActionIntent.create("import-adr", db_path, trial.to_dict())
                store.append_event(trial, "import-adr", trial.to_dict(), intent)
            return 0

        if args.command == "export-adr":
            trial = _load_trial_or_demo(store, args.trial_id)
            verdict = evaluate_trial(trial)
            ensure_contained_path(Path(args.path), cwd)
            new_content = export_verdict_to_adr(Path(args.path), trial, verdict, dry_run=args.dry_run)
            _write_or_print(
                f"Verdict injected into {args.path}"
                if not args.dry_run
                else f"[dry-run] Would inject verdict into {args.path}",
                args.output,
                args.dry_run,
                args.quiet,
            )
            return 0

        if args.command == "challenge":
            trial = DialecticalTrial(trial_id=args.trial_id, proposition=args.proposition, seed=args.seed)
            if args.dry_run:
                _write_or_print(f"[dry-run] Would create trial '{trial.trial_id}'.", args.output, True, args.quiet)
                return 0
            intent = ActionIntent.create("challenge", db_path, trial.to_dict())
            entry_hash = store.append_event(trial, "challenge", trial.to_dict(), intent)
            _write_or_print(f"Trial '{trial.trial_id}' opened (hash={entry_hash[:12]}).", args.output, False, args.quiet)
            return 0

        if args.command == "add-argument":
            trial = _load_trial_or_demo(store, args.trial_id)
            arg = ArgumentNode(
                arg_id=args.arg_id,
                claim=args.claim,
                stance=args.stance,
                premises=[
                    Premise(
                        premise_id=f"P-{args.arg_id}",
                        statement=args.premise,
                        status="evidenced" if args.evidenced else "hypothetical",
                    )
                ],
                rule=InferenceRule(
                    rule_id=f"R-{args.arg_id}",
                    kind=args.rule_kind,
                    label=f"Rule_{args.arg_id}",
                ),
                burden=args.burden,
            )
            trial.add_argument(arg)
            if args.dry_run:
                _write_or_print(f"[dry-run] Would add argument '{args.arg_id}'.", args.output, True, args.quiet)
                return 0
            intent = ActionIntent.create("add-argument", db_path, arg.to_dict())
            store.append_event(trial, "add-argument", arg.to_dict(), intent)
            _write_or_print(f"Argument '{args.arg_id}' added to '{trial.trial_id}'.", args.output, False, args.quiet)
            return 0

        if args.command == "attack":
            trial = _load_trial_or_demo(store, args.trial_id)
            edge, dedup = trial.add_attack(
                attack_id=args.attack_id,
                attacker_id=args.attacker,
                target_id=args.target,
                kind=args.kind,
                target_ref=args.target_ref,
                rationale=args.rationale,
                source_lineage=args.lineage,
            )
            if args.dry_run:
                _write_or_print(f"[dry-run] Would record attack '{edge.attack_id}'.", args.output, True, args.quiet)
                return 0
            intent = ActionIntent.create("attack", db_path, edge.to_dict())
            store.append_event(trial, "attack", edge.to_dict(), intent)
            note = " (merged duplicate paraphrase)" if dedup else ""
            _write_or_print(f"Attack '{edge.attack_id}' recorded{note}.", args.output, False, args.quiet)
            return 0

        if args.command == "verify":
            ok, count, msg = store.verify_chain()
            _write_or_print(msg, args.output, args.dry_run, args.quiet)
            return 0 if ok else 2

        if args.command == "mcp":
            MCPServer(db_path, workspace_root=cwd).serve()
            return 0

        if args.command == "install-host":
            snippet = {
                "mcpServers": {
                    "devils-advocate": {
                        "command": "devil",
                        "args": ["mcp"],
                    }
                }
            }
            header = f"# Host registration snippet for {args.host}"
            _write_or_print(f"{header}\n{json.dumps(snippet, indent=2)}", args.output, args.dry_run, args.quiet)
            return 0

    except (PolicyViolationError, KeyError, ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0
