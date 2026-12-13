"""MADR / Nygard ADR.md importer and exporter for ASPIC+ DialecticalTrial.

Parses Markdown Architectural Decision Records (MADR / Nygard style) into
ASPIC+ DialecticalTrial arguments, and injects grounded verdicts back into
ADR.md decision sections so a trial's outcome is persisted alongside the
record it evaluated.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .engine import DialecticalTrial, evaluate_trial
from .models import ArgumentNode, InferenceRule, Premise


ADR_SECTION_ORDER = ("status", "context", "decision", "consequences", "verdict")


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.strip().lower()).strip("-") or "adr"


@dataclass
class ADRRecord:
    """A parsed MADR / Nygard Architectural Decision Record."""

    title: str
    status: str = "proposed"
    context: str = ""
    decision: str = ""
    consequences: str = ""
    options: str = ""
    positive_consequences: str = ""
    negative_consequences: str = ""
    source_path: str = ""
    source_lineage: str = "adr"


def _split_adra_sections(text: str) -> tuple[str, dict[str, str]]:
    """Split ADR.md into ``(title, {heading_lower: body})``.

    Recognises the H1 title and any ``##``/``###`` section headings
    (case-insensitive), including the canonical MADR / Nygard sections
    Status, Context, Decision, and Consequences.
    """
    title = ""
    sections: dict[str, str] = {}
    current_key: str | None = None
    buf: list[str] = []

    def flush() -> None:
        nonlocal current_key, buf
        if current_key is not None:
            sections[current_key] = "\n".join(buf).strip()
        current_key = None
        buf = []

    for line in text.splitlines():
        h1 = re.match(r"^#\s+(?!#)(.+)$", line)
        if h1:
            flush()
            if not title:
                title = h1.group(1).strip()
            continue
        h2 = re.match(r"^##\s+(.+)$", line)
        if h2:
            flush()
            current_key = h2.group(1).strip().lower()
            continue
        h3 = re.match(r"^###\s+(.+)$", line)
        if h3:
            flush()
            current_key = h3.group(1).strip().lower()
            continue
        if current_key is not None:
            buf.append(line)
    flush()
    return title, sections


def _first_section(sections: dict[str, str], *names: str) -> str:
    for name in names:
        body = sections.get(name, "")
        if body.strip():
            return body
    return ""


def _list_items(text: str) -> list[str]:
    """Split a section body into individual list items.

    Strips blank lines and heading lines and removes leading bullet markers
    (``-``, ``*``, ``+``) so options and consequence entries become separate
    claims.
    """
    items: list[str] = []
    for raw in text.splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        s = re.sub(r"^[-*+]\s+", "", s).strip()
        if s:
            items.append(s)
    return items


def _is_chosen_option(option: str, chosen: str) -> bool:
    """Return True if ``option`` is the chosen option (exact or prefixed)."""
    c = chosen.strip().casefold()
    o = option.strip().casefold()
    return o == c or o.startswith(c + " ")


def _chosen_option(decision: str) -> str:
    """Return the option named by a MADR ``Chosen option:`` line, if any."""
    match = re.search(r"chosen option\s*:\s*(.+)", decision, re.IGNORECASE)
    if not match:
        return ""
    rest = match.group(1).strip()
    rest = rest.strip("\"'`")
    cut = re.search(r"[,\"'\n]|because\b", rest, re.IGNORECASE)
    if cut:
        rest = rest[: cut.start()]
    return rest.strip("\"'`").strip()


def _consequence_tail(text: str) -> str:
    stripped = re.sub(r"^(good|bad)\b[, ]*", "", text.strip(), count=1, flags=re.IGNORECASE)
    if stripped.lower().startswith("because"):
        stripped = stripped.split("because", 1)[1]
    return stripped.strip()


def _extract_pro_consequences(text: str) -> tuple[str, str]:
    """Return (positive, negative) from Positive/Negative or Good/Bad lines."""
    positive = ""
    negative = ""
    for raw in text.splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        low = s.lower()
        if low.startswith("positive:"):
            positive = positive or s.split(":", 1)[1].strip()
            continue
        if low.startswith("negative:"):
            negative = negative or s.split(":", 1)[1].strip()
            continue
        t = s.strip("-*").strip()
        if not positive and re.match(r"^good\b", t, re.IGNORECASE):
            positive = _consequence_tail(t)
        elif not negative and re.match(r"^bad\b", t, re.IGNORECASE):
            negative = _consequence_tail(t)
    return positive, negative


def _consequence_items(text: str) -> tuple[list[str], list[str]]:
    """Return every (positive, negative) consequence item in ``text``."""
    positives: list[str] = []
    negatives: list[str] = []
    for raw in text.splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        low = s.lower()
        if low.startswith("positive:"):
            item = s.split(":", 1)[1].strip()
            if item and item not in positives:
                positives.append(item)
            continue
        if low.startswith("negative:"):
            item = s.split(":", 1)[1].strip()
            if item and item not in negatives:
                negatives.append(item)
            continue
        t = s.strip("-*").strip()
        if re.match(r"^good\b", t, re.IGNORECASE):
            item = _consequence_tail(t)
            if item and item not in positives:
                positives.append(item)
        elif re.match(r"^bad\b", t, re.IGNORECASE):
            item = _consequence_tail(t)
            if item and item not in negatives:
                negatives.append(item)
    return positives, negatives


def parse_adr(text: str, source_path: str = "") -> ADRRecord:
    """Parse a MADR / Nygard ADR.md document into an :class:`ADRRecord`.

    Recognises the canonical Nygard/MADR headings (Status, Context, Decision,
    Consequences, Options, Positive/Negative Consequences) plus the standard
    MADR heading aliases (Context and Problem Statement, Decision Outcome,
    and Good/Bad consequence bullets).
    """
    title, sections = _split_adra_sections(text)
    lineage = _slugify(Path(source_path).stem) if source_path else _slugify(title)

    options = _first_section(sections, "options", "considered options")
    raw_consequences = _first_section(sections, "consequences")
    positive = _first_section(sections, "positive consequences")
    negative = _first_section(sections, "negative consequences")
    decision = _first_section(sections, "decision", "decision outcome")
    chosen_option = _chosen_option(decision)
    rejected_option_keys: list[str] = []
    if chosen_option:
        for name in _list_items(options) if options else []:
            if not _is_chosen_option(name, chosen_option):
                rejected_option_keys.append(name.casefold())

    consequences = ""
    if raw_consequences:
        consequences = raw_consequences.strip()
        extracted_positive, extracted_negative = _extract_pro_consequences(raw_consequences)
        positive = positive or extracted_positive
        negative = negative or extracted_negative
    elif positive or negative:
        if positive and negative:
            consequences = f"Positive: {positive}\nNegative: {negative}"
        elif positive:
            consequences = f"Positive: {positive}"
        else:
            consequences = f"Negative: {negative}"

    positive_items: list[str] = []
    negative_items: list[str] = []
    if positive:
        positive_items.append(positive)
    if negative:
        negative_items.append(negative)
    for key, body in sections.items():
        if not body.strip():
            continue
        if any(rk in key.casefold().split() for rk in rejected_option_keys):
            continue
        section_positive, section_negative = _consequence_items(body)
        for item in section_positive:
            if item not in positive_items:
                positive_items.append(item)
        for item in section_negative:
            if item not in negative_items:
                negative_items.append(item)
    positive = "\n".join(positive_items)
    negative = "\n".join(negative_items)

    return ADRRecord(
        title=title or "Untitled ADR",
        status=_first_section(sections, "status") or "proposed",
        context=_first_section(sections, "context", "context and problem statement"),
        decision=decision,
        consequences=consequences,
        options=options,
        positive_consequences=positive,
        negative_consequences=negative,
        source_path=source_path,
        source_lineage=lineage,
    )


def import_adr_file(path: str | Path, trial_id: str | None = None) -> DialecticalTrial:
    """Read an ADR.md file and convert it into a :class:`DialecticalTrial`."""
    adr = parse_adr(Path(path).read_text(encoding="utf-8"), str(path))
    return adr_to_trial(adr, trial_id=trial_id)


def adr_to_trial(adr: ADRRecord, trial_id: str | None = None) -> DialecticalTrial:
    """Convert an :class:`ADRRecord` into an ASPIC+ :class:`DialecticalTrial`.

    The ADR title becomes the trial proposition, the Decision section becomes
    a pro argument's claim, and the Context section becomes a jointly
    necessary premise. Status and Consequences are carried in the argument's
    notes so the original record is preserved verbatim. Alternatives
    (Options other than the chosen one) and downsides (Negative Consequences)
    become additional con arguments, so the record's counter-arguments show
    up in the trial.
    """
    trial_id = trial_id or f"adr-{_slugify(adr.title)}"
    trial = DialecticalTrial(trial_id=trial_id, proposition=adr.title)

    premises: list[Premise] = []
    if adr.context:
        premises.append(
            Premise(
                premise_id=f"{trial_id}-P1",
                statement=adr.context,
                status="hypothetical",
                source_lineage=adr.source_lineage,
            )
        )
    trial.add_argument(
        ArgumentNode(
            arg_id=f"{trial_id}-A1",
            claim=adr.decision or adr.title,
            stance="pro",
            premises=premises,
            rule=InferenceRule(
                rule_id=f"{trial_id}-R1",
                kind="defeasible",
                label=f"ADR Decision: {adr.title}",
                applicability_condition="ADR context holds",
            ),
            burden="proponent",
            source_lineage=adr.source_lineage,
            notes=(
                f"Status: {adr.status}\n"
                f"Options: {adr.options}\n"
                f"Positive Consequences: {adr.positive_consequences}\n"
                f"Negative Consequences: {adr.negative_consequences}\n"
                f"Source: {adr.source_path}"
            ).strip(),
        )
    )

    counter_claims: list[str] = []
    chosen_option = _chosen_option(adr.decision)
    for option in _list_items(adr.options):
        if chosen_option and _is_chosen_option(option, chosen_option):
            continue
        counter_claims.append(option)
    counter_claims.extend(_list_items(adr.negative_consequences))
    for idx, claim in enumerate(counter_claims, start=1):
        trial.add_argument(
            ArgumentNode(
                arg_id=f"{trial_id}-C{idx}",
                claim=claim,
                stance="con",
                premises=[],
                rule=InferenceRule(
                    rule_id=f"{trial_id}-CR{idx}",
                    kind="defeasible",
                    label=f"ADR Counterargument: {claim}",
                    applicability_condition="ADR context holds",
                ),
                burden="opponent",
                source_lineage=adr.source_lineage,
            )
        )
    return trial


def adr_verdict_section(trial: DialecticalTrial, verdict: Any) -> str:
    """Render a grounded verdict as an ADR.md ``## Verdict`` section."""
    status = "undecided"
    if verdict.grounded_in and not verdict.grounded_out:
        status = "accepted"
    elif verdict.grounded_out and not verdict.grounded_in:
        status = "rejected"

    return "\n".join(
        [
            "## Verdict (Devil's Advocate)",
            "",
            f"- **Proposition:** {trial.proposition}",
            f"- **Trial:** {trial.trial_id}",
            f"- **Grounded IN:** {', '.join(verdict.grounded_in) or 'none'}",
            f"- **Grounded OUT:** {', '.join(verdict.grounded_out) or 'none'}",
            f"- **Grounded UNDECIDED:** {', '.join(verdict.grounded_undecided) or 'none'}",
            f"- **Status:** {status}",
            "",
            f"*{verdict.summary}*",
            "",
        ]
    )


def render_adr(title: str, sections: dict[str, str]) -> str:
    """Re-render an ADR.md document from title and sections."""
    blocks = [f"# {title}"]
    for key in ADR_SECTION_ORDER:
        if key in sections:
            if key == "verdict":
                blocks.append(sections[key])
            else:
                blocks.append(f"## {key.capitalize()}")
                blocks.append(sections[key])
    for key, body in sections.items():
        if key not in ADR_SECTION_ORDER:
            blocks.append(f"## {key.capitalize()}")
            blocks.append(body)
    return "\n\n".join(blocks) + "\n"


def _line_body(line: str) -> str:
    return line.rstrip("\r\n")


def _is_heading_line(line: str) -> bool:
    return re.match(r"^\s{0,3}#{1,6}\s+\S", _line_body(line)) is not None


def _is_verdict_heading(line: str) -> bool:
    m = re.match(r"^\s{0,3}#{1,6}\s+(.+?)\s*$", _line_body(line))
    return bool(m) and m.group(1).strip().lower().startswith("verdict")


def _verdict_spans(lines: list[str]) -> list[tuple[int, int]]:
    """Return ``(start, end)`` index spans of every verdict section.

    A verdict section starts at a heading whose text starts with
    ``verdict`` and ends just before the next heading (or at EOF).
    """
    spans: list[tuple[int, int]] = []
    i = 0
    n = len(lines)
    while i < n:
        if _is_verdict_heading(lines[i]):
            start = i
            j = i + 1
            while j < n and not _is_heading_line(lines[j]):
                j += 1
            spans.append((start, j))
            i = j
        else:
            i += 1
    return spans


def export_verdict_to_adr(
    path: str | Path,
    trial: DialecticalTrial,
    verdict: Any,
    dry_run: bool = False,
) -> str:
    """Inject the grounded verdict into an ADR.md document.

    Reads the ADR at ``path``, replaces any existing verdict section with a
    ``## Verdict`` section derived from ``trial`` and ``verdict``, and writes
    the result back to ``path`` (unless ``dry_run``). Only the verdict
    section is touched; the rest of the ADR document is left alone.
    Returns the new document content.
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    spans = _verdict_spans(lines)
    drop = set()
    for start, end in spans:
        drop.update(range(start, end))
    kept = [line for idx, line in enumerate(lines) if idx not in drop]
    new_section = adr_verdict_section(trial, verdict)
    new_lines = new_section.splitlines(keepends=True)
    if not new_lines:
        new_lines = [""]

    if spans:
        # Replace the first verdict section in place; drop any extra ones.
        insert_at = spans[0][0]
        prefix = kept[:insert_at]
        suffix = kept[insert_at:]
    else:
        prefix = kept
        suffix = []

    while prefix and not prefix[-1].strip():
        prefix.pop()
    out = list(prefix)
    if out:
        if not out[-1].endswith("\n"):
            out[-1] = out[-1] + "\n"
        out.append("\n")
    out.extend(new_lines)
    if suffix:
        # Keep the sections after the verdict separated by a blank line.
        while out and not out[-1].strip():
            out.pop()
        if out:
            if not out[-1].endswith("\n"):
                out[-1] = out[-1] + "\n"
            out.append("\n")
    out.extend(suffix)
    content = "".join(out)
    if not dry_run:
        path.write_text(content, encoding="utf-8")
    return content
