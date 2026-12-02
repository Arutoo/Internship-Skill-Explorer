"""Safe HTML sentence-by-sentence highlighter for SKILL and KNOWLEDGE spans."""
from __future__ import annotations

import html
from collections.abc import Sequence
from dataclasses import dataclass

from .schema import KNOWLEDGE, SKILL, CharSpan, Posting

HIGHLIGHT_CSS = """
<style>
.se-doc {
  font-family: inherit;
  line-height: 1.7;
  color: inherit;
}
.se-sent {
  margin: 0 0 0.55rem 0;
  color: inherit;
}
.se-span {
  color: inherit;
  border-radius: 4px;
  padding: 0.08em 0.3em;
  box-decoration-break: clone;
  -webkit-box-decoration-break: clone;
}
.se-knowledge {
  background: rgba(37, 99, 235, 0.16);
  border: 1.5px solid rgba(59, 130, 246, 0.72);
}
.se-skill {
  background: rgba(217, 119, 6, 0.16);
  border: 1.5px dashed rgba(245, 158, 11, 0.8);
}
.se-span .se-span {
  padding: 0.03em 0.25em;
  margin: 0 0.1em;
}
.se-tag {
  display: inline-block;
  font-size: 0.65em;
  font-weight: 700;
  letter-spacing: 0.04em;
  line-height: 1.25;
  padding: 0.05em 0.35em;
  margin-left: 0.3em;
  border-radius: 3px;
  vertical-align: middle;
  user-select: none;
  color: #ffffff;
}
.se-tag-knowledge {
  background: #1d4ed8;
}
.se-tag-skill {
  background: #b45309;
}
.se-legend {
  display: flex;
  flex-wrap: wrap;
  gap: 0.75rem;
  align-items: center;
  margin-bottom: 0.75rem;
  font-size: 0.88em;
  color: inherit;
}
</style>
""".strip()


@dataclass(frozen=True)
class _NormSpan:
    span_id: int
    start: int
    end: int
    label: str


def _label_meta(label: str) -> tuple[str, str, str]:
    upper = (label or "").upper()
    if upper == KNOWLEDGE:
        return "se-knowledge", "se-tag-knowledge", "KNOWLEDGE"
    if upper == SKILL:
        return "se-skill", "se-tag-skill", "SKILL"
    safe_label = html.escape(upper or "SPAN", quote=True)
    return "se-skill", "se-tag-skill", safe_label


def _open_tag(sp: _NormSpan) -> str:
    span_cls, _, label_text = _label_meta(sp.label)
    return f'<mark class="se-span {span_cls}" data-label="{label_text}" title="{label_text}">'


def _close_tag(sp: _NormSpan, *, emit_badge: bool) -> str:
    if not emit_badge:
        return "</mark>"
    _, tag_cls, label_text = _label_meta(sp.label)
    return f'<span class="se-tag {tag_cls}" aria-label="{label_text}">{label_text}</span></mark>'


def legend_html(*, include_styles: bool = False) -> str:
    """Return an accessible HTML legend distinguishing KNOWLEDGE and SKILL without color alone."""
    body = (
        '<div class="se-legend" role="note" aria-label="Highlight legend">'
        '<span><mark class="se-span se-knowledge">Example tool'
        '<span class="se-tag se-tag-knowledge">KNOWLEDGE</span></mark> (solid border)</span>'
        '<span><mark class="se-span se-skill">Example ability phrase'
        '<span class="se-tag se-tag-skill">SKILL</span></mark> (dashed border)</span>'
        "</div>"
    )
    return f"{HIGHLIGHT_CSS}\n{body}" if include_styles else body


def render_sentence_html(
    text: str,
    sent_start: int,
    sent_end: int,
    spans: Sequence[CharSpan],
) -> str:
    """Render one sentence slice [sent_start, sent_end) with safely escaped nested highlights."""
    clipped: list[_NormSpan] = []
    seen_exact: set[tuple[int, int, str]] = set()
    for idx, sp in enumerate(spans):
        a = max(sp.start, sent_start)
        b = min(sp.end, sent_end)
        if a >= b:
            continue
        key = (a, b, sp.label)
        if key in seen_exact:
            continue
        seen_exact.add(key)
        clipped.append(_NormSpan(span_id=idx, start=a, end=b, label=sp.label))

    if not clipped:
        return html.escape(text[sent_start:sent_end], quote=True)

    def _open_order(sp: _NormSpan) -> tuple[int, int, int, int]:
        label_prio = 0 if sp.label == SKILL else 1
        return (sp.start, -(sp.end - sp.start), label_prio, sp.span_id)

    clipped.sort(key=_open_order)
    boundaries = sorted({sent_start, sent_end, *(sp.start for sp in clipped), *(sp.end for sp in clipped)})

    starts_at: dict[int, list[_NormSpan]] = {}
    ends_at: dict[int, list[_NormSpan]] = {}
    for sp in clipped:
        starts_at.setdefault(sp.start, []).append(sp)
        ends_at.setdefault(sp.end, []).append(sp)

    out: list[str] = []
    stack: list[_NormSpan] = []

    for i in range(len(boundaries) - 1):
        pos = boundaries[i]
        nxt = boundaries[i + 1]

        ending_here = ends_at.get(pos)
        if ending_here:
            ending_ids = {sp.span_id for sp in ending_here}
            reopen: list[_NormSpan] = []
            while stack and any(s.span_id in ending_ids for s in stack):
                top = stack.pop()
                if top.span_id in ending_ids:
                    out.append(_close_tag(top, emit_badge=True))
                else:
                    out.append(_close_tag(top, emit_badge=False))
                    reopen.append(top)
            for sp in reversed(reopen):
                out.append(_open_tag(sp))
                stack.append(sp)

        for sp in starts_at.get(pos, ()):
            out.append(_open_tag(sp))
            stack.append(sp)

        if pos < nxt:
            out.append(html.escape(text[pos:nxt], quote=True))

    while stack:
        top = stack.pop()
        out.append(_close_tag(top, emit_badge=True))

    return "".join(out)


def render_posting_html(
    posting: Posting,
    spans: Sequence[CharSpan],
    *,
    include_styles: bool = True,
    include_legend: bool = True,
) -> str:
    """Render a full posting sentence-by-sentence as safe, theme-adaptive HTML."""
    sentences = posting.sentences if posting.sentences else ([(0, len(posting.text))] if posting.text else [])
    parts: list[str] = []
    if include_styles:
        parts.append(HIGHLIGHT_CSS)
    parts.append('<div class="se-doc">')
    if include_legend:
        parts.append(legend_html(include_styles=False))
    for s, e in sentences:
        sent_html = render_sentence_html(posting.text, s, e, spans)
        parts.append(f'<p class="se-sent">{sent_html}</p>')
    parts.append("</div>")
    return "\n".join(parts)
