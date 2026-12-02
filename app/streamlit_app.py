"""Internship Skill Explorer — Streamlit demo application."""
from __future__ import annotations

import hashlib
import inspect
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import altair as alt
import pandas as pd
import streamlit as st

from app.precomputed import (
    load_valid_predictions,
    model_fingerprint,
    predictions_path,
    text_sha1,
)
from skillexplorer.aggregate import SkillFrequency, skill_frequencies, skill_gap
from skillexplorer.highlight import render_posting_html
from skillexplorer.ingest import IngestResult, is_safe_http_url, read_uploaded_csv
from skillexplorer.normalize import known_canonicals
from skillexplorer.paths import DATA, MODELS, POSTINGS, PROCESSED
from skillexplorer.schema import KNOWLEDGE, SKILL, CharSpan, Posting, load_postings
from skillexplorer.textprep import extract_posting

EXTRACTOR_PRIORITY = ("jobbert", "bert", "dictionary")
EXTRACTOR_LABELS = {
    "jobbert": "JobBERT (domain-adapted NER)",
    "bert": "BERT (fine-tuned NER)",
    "dictionary": "Dictionary (spaCy PhraseMatcher)",
}
RETRIEVER_OPTIONS = ("sbert", "tfidf_passage", "tfidf_doc")
RETRIEVER_LABELS = {
    "sbert": "Sentence-BERT (semantic passages)",
    "tfidf_passage": "TF-IDF (passages)",
    "tfidf_doc": "TF-IDF (full document)",
}
BUNDLED_ATTRIBUTION = (
    "2023–2024 LinkedIn snapshot from Kaggle "
    "(arshkon/linkedin-job-postings, CC BY-SA 4.0). "
    "Original listing links may have expired."
)


def _safe_markdown_url(url: str) -> str:
    return url.strip().replace("(", "%28").replace(")", "%29").replace(" ", "%20")


def _plain(text: str) -> str:
    """Escape Markdown so posting text shows literally ("$20 to $30" is not a formula)."""
    escaped = re.sub(r"([\\`*_{}\[\]<>()#+\-.!|$~:])", r"\\\1", text or "")
    return escaped.replace("\n", "  \n")


def _format_source_link(url: str, *, is_bundled: bool) -> str:
    if not is_safe_http_url(url):
        return ""
    safe = _safe_markdown_url(url)
    suffix = " *(snapshot link; may have expired)*" if is_bundled else ""
    return f"[View source listing]({safe}){suffix}"


def _ordered_extractors(names: list[str]) -> list[str]:
    priority_index = {name: idx for idx, name in enumerate(EXTRACTOR_PRIORITY)}
    return sorted(names, key=lambda n: (priority_index.get(n, len(EXTRACTOR_PRIORITY)), n))


def _discover_extractors() -> tuple[list[str], str | None]:
    try:
        from skillexplorer import extractors as ext_mod
    except ImportError:
        return [], (
            "The extraction module (`skillexplorer.extractors`) is not available yet. "
            "Extraction features will activate once it is installed."
        )
    try:
        avail = list(ext_mod.available_extractors())
    except Exception as exc:
        return [], f"Could not inspect available extractors: {exc}"
    if not avail:
        return [], (
            "No skill extractors are currently available. "
            "Ensure `data/dictionary/skills.csv` exists or train a NER model under `models/`."
        )
    return _ordered_extractors(avail), None


def _call_load_extractor(name: str):
    from skillexplorer import extractors as ext_mod

    load_fn = ext_mod.load_extractor
    sig = inspect.signature(load_fn)
    if "device" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    ):
        return load_fn(name, device="cpu")
    return load_fn(name)


def _call_load_retriever(name: str, postings: list[Posting], *, allow_disk_cache: bool):
    from skillexplorer import retrieval as ret_mod

    load_fn = ret_mod.load_retriever
    if name == "sbert":
        sig = inspect.signature(load_fn)
        accepts_kwargs = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        kwargs: dict[str, object] = {}
        if accepts_kwargs or "cache" in sig.parameters:
            kwargs["cache"] = allow_disk_cache
        if accepts_kwargs or "device" in sig.parameters:
            kwargs["device"] = "cpu"
        return load_fn(name, postings, **kwargs)
    return load_fn(name, postings)


@st.cache_data(show_spinner=False)
def _load_bundled_postings(path_str: str, mtime_ns: int) -> list[Posting]:
    del mtime_ns
    return load_postings(Path(path_str), split=None)


@st.cache_resource(show_spinner="Loading skill extractor...")
def _get_extractor(extractor_name: str):
    return _call_load_extractor(extractor_name)


@st.cache_resource(show_spinner="Building search index for bundled postings...")
def _get_bundled_retriever(retriever_name: str, postings_sig: str, _postings: list[Posting]):
    del postings_sig
    return _call_load_retriever(retriever_name, _postings, allow_disk_cache=True)


def _postings_signature(postings: list[Posting]) -> str:
    h = hashlib.sha1()
    for p in postings:
        h.update(p.id.encode("utf-8"))
        h.update(b":")
        h.update(text_sha1(p.text).encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()[:20]


@st.cache_data(show_spinner="Extracting skills from bundled postings...")
def _get_bundled_predictions(
    extractor_name: str,
    stamp: str,
    postings_sig: str,
    _postings: list[Posting],
) -> tuple[dict[str, list[CharSpan]], int, int]:
    del postings_sig
    pred_file = predictions_path(extractor_name, processed_dir=PROCESSED)
    cached = load_valid_predictions(pred_file, extractor_name, stamp, _postings)
    if len(cached) == len(_postings):
        return cached, len(cached), 0

    extractor = _get_extractor(extractor_name)
    if not stamp:
        stamp2 = model_fingerprint(extractor_name, extractor, models_dir=MODELS, data_dir=DATA)
        if stamp2:
            cached = load_valid_predictions(pred_file, extractor_name, stamp2, _postings)

    spans_by_posting: dict[str, list[CharSpan]] = dict(cached)
    live_count = 0
    for p in _postings:
        if p.id not in spans_by_posting:
            spans_by_posting[p.id] = extract_posting(extractor, p)
            live_count += 1
    return spans_by_posting, len(cached), live_count


def _get_user_predictions(
    upload_key: str,
    extractor_name: str,
    postings: list[Posting],
) -> dict[str, list[CharSpan]]:
    """Compute predictions for user uploads strictly in memory (never written to disk)."""
    cache_bucket: dict[tuple[str, str], dict[str, list[CharSpan]]] = st.session_state.setdefault(
        "_user_predictions", {}
    )
    key = (upload_key, extractor_name)
    if key not in cache_bucket:
        extractor = _get_extractor(extractor_name)
        cache_bucket.clear()
        cache_bucket[key] = {p.id: extract_posting(extractor, p) for p in postings}
    return cache_bucket[key]


def _get_user_retriever(
    upload_key: str,
    retriever_name: str,
    postings: list[Posting],
):
    """Build retriever for user uploads strictly in memory (SbertRetriever cache disabled)."""
    cache_bucket: dict[tuple[str, str], object] = st.session_state.setdefault(
        "_user_retrievers", {}
    )
    key = (upload_key, retriever_name)
    if key not in cache_bucket:
        cache_bucket.clear()
        cache_bucket[key] = _call_load_retriever(
            retriever_name, postings, allow_disk_cache=False
        )
    return cache_bucket[key]


def _display_label(sf: SkillFrequency, known: frozenset[str]) -> str:
    if sf.canonical in known:
        return sf.canonical
    return sf.display_name


def _date_range_label(postings: list[Posting]) -> str:
    dates = sorted(p.listed_date for p in postings if p.listed_date)
    if not dates:
        return "Dates unavailable"
    if dates[0] == dates[-1]:
        return dates[0]
    return f"{dates[0]} to {dates[-1]}"


def _posting_label(p: Posting) -> str:
    parts = [p.title or "Untitled"]
    if p.company:
        parts.append(p.company)
    label = " — ".join(parts)
    if p.listed_date:
        label += f" ({p.listed_date})"
    return label


def _render_find_internships(
    postings: list[Posting],
    spans_by_posting: dict[str, list[CharSpan]] | None,
    retriever_name: str,
    *,
    is_bundled: bool,
    upload_key: str | None,
) -> None:
    st.subheader("Find internships")
    st.caption(
        "Describe your interests, projects, or preferred technologies to rank matching "
        "internships and inspect the passage that matched. Your query stays in memory only."
    )

    col_q, col_k = st.columns([4, 1])
    with col_q:
        query = st.text_input(
            "What kind of internship are you looking for?",
            placeholder="e.g., Building machine learning pipelines in Python and deploying on AWS",
            key="interest_query",
        )
    with col_k:
        max_k = min(20, max(1, len(postings)))
        default_k = min(5, max_k)
        top_k = st.number_input(
            "Results",
            min_value=1,
            max_value=max_k,
            value=default_k,
            step=1,
            key="search_top_k",
        )

    if not query.strip():
        st.info("Enter an interest statement above to search this collection.")
        return

    try:
        if is_bundled:
            retriever = _get_bundled_retriever(
                retriever_name, _postings_signature(postings), postings
            )
        else:
            retriever = _get_user_retriever(upload_key or "upload", retriever_name, postings)
        hits = retriever.search(query.strip(), k=int(top_k))
    except ImportError:
        st.error(
            "The retrieval module (`skillexplorer.retrieval`) is not available yet. "
            "Search will activate once it is present."
        )
        return
    except Exception as exc:
        st.error(
            f"Could not run `{retriever_name}` search: {exc}. "
            "Try switching to a TF-IDF search method in the sidebar."
        )
        return

    if not hits:
        st.info("No matching postings were found for that query. Try broader keywords.")
        return

    by_id = {p.id: p for p in postings}
    st.caption(f"Showing top {len(hits)} of {len(postings)} postings using `{retriever_name}`.")

    for rank, hit in enumerate(hits, start=1):
        posting = by_id.get(hit.posting_id)
        if posting is None:
            continue

        with st.container(border=True):
            head_left, head_right = st.columns([4, 1])
            with head_left:
                st.markdown(f"### {rank}. {_plain(posting.title) or 'Untitled posting'}")
                meta_parts = [
                    part
                    for part in (
                        posting.company or "Company not listed",
                        posting.location or "Location not listed",
                        f"Listed: {posting.listed_date}" if posting.listed_date else "Date not listed",
                    )
                    if part
                ]
                st.caption(_plain(" · ".join(meta_parts)))
            with head_right:
                st.metric("Match score", f"{hit.score:.3f}")

            link_md = _format_source_link(posting.source_url, is_bundled=is_bundled)
            if link_md:
                st.markdown(link_md)

            a = max(0, min(hit.start, len(posting.text)))
            b = max(a, min(hit.end, len(posting.text)))
            passage = posting.text[a:b].strip()
            if passage:
                st.markdown("**Matching passage**")
                st.info(_plain(passage))

            with st.expander("Show full posting with highlighted skills"):
                if spans_by_posting is None:
                    st.warning("No skill extractor is active; showing plain text.")
                    st.text(posting.text)
                else:
                    posting_spans = spans_by_posting.get(posting.id, [])
                    if not posting_spans:
                        st.caption("No spans extracted for this posting by the current extractor.")
                    html_doc = render_posting_html(posting, posting_spans)
                    st.markdown(html_doc, unsafe_allow_html=True)


def _render_skill_overview(
    postings: list[Posting],
    spans_by_posting: dict[str, list[CharSpan]] | None,
    *,
    is_bundled: bool,
) -> None:
    st.subheader("Skill overview")
    st.info(
        f"Summary across **{len(postings)} postings** in the active collection. "
        "Each skill is counted at most once per posting. "
        "**These figures describe this collection only, not the whole internship market.**"
    )

    if spans_by_posting is None:
        st.warning("Skill extraction is unavailable because no extractor could be loaded.")
        return

    ctrl_left, ctrl_right = st.columns([3, 1])
    with ctrl_left:
        label_choice = st.radio(
            "Span type",
            options=[KNOWLEDGE, SKILL],
            index=0,
            horizontal=True,
            format_func=lambda x: (
                "KNOWLEDGE — tools, languages & domains (default)"
                if x == KNOWLEDGE
                else "SKILL — longer ability phrases"
            ),
            help=(
                "KNOWLEDGE is shown by default because SKILL spans are longer phrases "
                "that rarely repeat verbatim across postings."
            ),
            key="overview_label",
        )
    with ctrl_right:
        top_n = st.slider("Top skills shown", min_value=5, max_value=30, value=15, key="overview_top_n")

    freqs = skill_frequencies(postings, spans_by_posting, label=label_choice)
    if not freqs:
        st.info(f"No `{label_choice}` spans were found in this collection.")
        return

    known = known_canonicals()
    top_freqs = freqs[:top_n]

    rows = []
    for sf in top_freqs:
        rows.append(
            {
                "Skill": _display_label(sf, known),
                "Proportion": sf.proportion,
                "Percent": round(sf.proportion * 100.0, 1),
                "Postings": sf.count,
                "Total": len(postings),
                "SurfaceForms": ", ".join(sf.surface_forms[:5]),
            }
        )
    df = pd.DataFrame(rows)

    chart = (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X(
                "Proportion:Q",
                title="Proportion of postings",
                axis=alt.Axis(format="%"),
                scale=alt.Scale(domain=[0, min(1.0, max(0.1, float(df["Proportion"].max()) * 1.15))]),
            ),
            y=alt.Y("Skill:N", sort="-x", title=None),
            tooltip=[
                alt.Tooltip("Skill:N", title="Skill"),
                alt.Tooltip("Postings:Q", title="Postings mentioning"),
                alt.Tooltip("Total:Q", title="Collection size"),
                alt.Tooltip("Percent:Q", title="% of postings", format=".1f"),
                alt.Tooltip("SurfaceForms:N", title="Matched forms"),
            ],
        )
        .properties(height=max(240, 28 * len(df)))
    )
    st.altair_chart(chart, width="stretch")

    st.markdown("#### Supporting sentences")
    freq_labels = [
        f"{_display_label(sf, known)} — {sf.count}/{len(postings)} ({sf.proportion:.0%})"
        for sf in freqs
    ]
    selected_idx = st.selectbox(
        "Select a skill to inspect its evidence",
        options=list(range(len(freqs))),
        format_func=lambda i: freq_labels[i],
        key="overview_selected_skill",
    )
    selected = freqs[selected_idx]
    if len(selected.surface_forms) > 1:
        st.caption(f"Grouped surface forms: {', '.join(selected.surface_forms)}")

    for ev in selected.examples[:30]:
        with st.container(border=True):
            meta = " · ".join(
                part
                for part in (
                    ev.title or "Untitled posting",
                    ev.company,
                    f"Listed: {ev.listed_date}" if ev.listed_date else "",
                )
                if part
            )
            st.markdown(f"**{_plain(meta)}**")
            st.write(f"> {_plain(ev.sentence)}")
            link_md = _format_source_link(ev.source_url, is_bundled=is_bundled)
            if link_md:
                st.markdown(link_md)
    if len(selected.examples) > 30:
        st.caption(f"Showing 30 of {len(selected.examples)} supporting sentences.")


def _render_skill_gap(
    postings: list[Posting],
    spans_by_posting: dict[str, list[CharSpan]] | None,
    *,
    is_bundled: bool,
) -> None:
    st.subheader("Skill gap exploration")
    st.info(
        "Compare skills you already know against skills mentioned in postings you pick "
        "to plan what to explore next. **This is for career exploration only—it does not "
        "measure employability or hiring chances.** Your input stays in memory only."
    )

    if spans_by_posting is None:
        st.warning("Skill extraction is unavailable because no extractor could be loaded.")
        return

    user_input = st.text_input(
        "Skills you already have (comma-separated)",
        placeholder="e.g., Python, SQL, Git, JS, Machine Learning",
        key="gap_user_skills",
    )

    id_to_posting = {p.id: p for p in postings}
    posting_ids = [p.id for p in postings]
    default_selection = posting_ids[:1] if posting_ids else []

    sel_col, lbl_col = st.columns([3, 1])
    with sel_col:
        selected_ids = st.multiselect(
            "Select one or more postings to compare",
            options=posting_ids,
            default=default_selection,
            format_func=lambda pid: _posting_label(id_to_posting[pid]),
            key="gap_selected_postings",
        )
    with lbl_col:
        gap_label_choice = st.selectbox(
            "Span type",
            options=[KNOWLEDGE, SKILL, "ALL"],
            index=0,
            format_func=lambda v: "Both labels" if v == "ALL" else v,
            key="gap_label",
        )

    if not selected_ids:
        st.info("Select at least one posting above to compare skills.")
        return

    selected_postings = [id_to_posting[pid] for pid in selected_ids]
    selected_spans = {pid: spans_by_posting.get(pid, []) for pid in selected_ids}
    label_filter = None if gap_label_choice == "ALL" else gap_label_choice

    gap = skill_gap(
        user_input,
        selected_spans,
        postings=selected_postings,
        label=label_filter,
    )
    known = known_canonicals()

    if not gap.matched and not gap.additional:
        st.info(
            "No extracted skills of the chosen type were found in the selected posting(s)."
        )
        return

    col_m, col_a = st.columns(2)

    with col_m:
        st.markdown(f"#### Skills you listed ({len(gap.matched)})")
        if not gap.matched:
            st.caption("None of the skills you entered appeared in the selected posting(s).")
        for item in gap.matched:
            name = item.canonical if item.canonical in known else item.display_name
            with st.expander(f"{name} ({item.count}/{len(selected_postings)} posting(s))"):
                for ev in item.examples[:10]:
                    st.write(f"**{_plain(ev.title)}** ({_plain(ev.company) or 'Company not listed'})")
                    st.write(f"> {_plain(ev.sentence)}")
                    link_md = _format_source_link(ev.source_url, is_bundled=is_bundled)
                    if link_md:
                        st.markdown(link_md)

    with col_a:
        st.markdown(f"#### Additional skills mentioned ({len(gap.additional)})")
        if not gap.additional:
            st.caption("All extracted skills in the selected posting(s) were already in your list.")
        for item in gap.additional:
            name = item.canonical if item.canonical in known else item.display_name
            with st.expander(f"{name} ({item.count}/{len(selected_postings)} posting(s))"):
                for ev in item.examples[:10]:
                    st.write(f"**{_plain(ev.title)}** ({_plain(ev.company) or 'Company not listed'})")
                    st.write(f"> {_plain(ev.sentence)}")
                    link_md = _format_source_link(ev.source_url, is_bundled=is_bundled)
                    if link_md:
                        st.markdown(link_md)

    if gap.user_only:
        st.caption(
            "Listed skills not mentioned in the selected posting(s): "
            + ", ".join(gap.user_only)
        )


def main() -> None:
    st.set_page_config(
        page_title="Internship Skill Explorer",
        layout="wide",
    )

    st.title("Internship Skill Explorer")
    st.caption(
        "Explore technical skills mentioned in internship postings, search by interest, "
        "and compare skills for career exploration."
    )

    with st.sidebar:
        st.header("Settings")

        collection_choice = st.radio(
            "Collection",
            options=["Bundled postings", "Upload CSV"],
            index=0,
            key="collection_mode",
        )

        uploaded_result: IngestResult | None = None
        upload_key: str | None = None
        is_bundled = collection_choice == "Bundled postings"

        if not is_bundled:
            uploaded_file = st.file_uploader(
                "Upload a CSV file",
                type=["csv"],
                help=(
                    "Required column: description. Optional: title, company, location, "
                    "source_url, listed_date. Uploaded data stays in memory only."
                ),
                key="csv_uploader",
            )
            st.caption(
                "Privacy: uploaded postings are processed strictly in memory and are never "
                "saved to disk or logged."
            )
            if uploaded_file is not None:
                raw_bytes = uploaded_file.getvalue()
                upload_key = hashlib.sha256(raw_bytes).hexdigest()[:20]
                uploaded_result = read_uploaded_csv(raw_bytes)

        available_ext, ext_error = _discover_extractors()
        selected_extractor: str | None = None
        if available_ext:
            selected_extractor = st.selectbox(
                "Skill extractor",
                options=available_ext,
                index=0,
                format_func=lambda name: EXTRACTOR_LABELS.get(name, name),
                key="extractor_choice",
            )
        else:
            st.warning(ext_error or "No skill extractors available.")

        selected_retriever = st.selectbox(
            "Search method",
            options=list(RETRIEVER_OPTIONS),
            index=0,
            format_func=lambda name: RETRIEVER_LABELS.get(name, name),
            key="retriever_choice",
        )

        st.divider()
        st.markdown("**About the bundled data**")
        st.caption(BUNDLED_ATTRIBUTION)

    postings: list[Posting] = []
    if is_bundled:
        if not POSTINGS.exists():
            st.error(
                f"Bundled postings file not found at `{POSTINGS}`. "
                "Run `scripts/build_postings.py` or switch to **Upload CSV** in the sidebar."
            )
            return
        try:
            postings = _load_bundled_postings(str(POSTINGS), POSTINGS.stat().st_mtime_ns)
        except Exception as exc:
            st.error(f"Could not read bundled postings: {exc}")
            return
        with st.sidebar:
            st.caption(
                f"Loaded **{len(postings)}** bundled postings "
                f"({_date_range_label(postings)})."
            )
    else:
        if uploaded_result is None:
            st.info(
                "Upload a CSV file in the sidebar to explore your own collection of postings "
                "(a sample file is included at `data/sample_upload.csv`)."
            )
            return
        for err in uploaded_result.errors:
            st.error(err)
        if uploaded_result.warnings:
            with st.expander(f"Upload notices ({len(uploaded_result.warnings)})", expanded=not uploaded_result.postings):
                for warn in uploaded_result.warnings:
                    st.warning(warn)
        if not uploaded_result.postings:
            return
        postings = uploaded_result.postings
        with st.sidebar:
            st.caption(
                f"Loaded **{len(postings)}** uploaded postings in memory "
                f"(encoding: `{uploaded_result.encoding}`)."
            )

    spans_by_posting: dict[str, list[CharSpan]] | None = None
    if selected_extractor is not None:
        try:
            if is_bundled:
                stamp = model_fingerprint(selected_extractor, models_dir=MODELS, data_dir=DATA)
                spans_by_posting, n_cached, n_live = _get_bundled_predictions(
                    selected_extractor,
                    stamp,
                    _postings_signature(postings),
                    postings,
                )
                with st.sidebar:
                    if n_live == 0 and n_cached > 0:
                        st.caption(f"Predictions: precomputed ({n_cached} postings).")
                    elif n_cached > 0:
                        st.caption(f"Predictions: {n_cached} precomputed, {n_live} computed live.")
                    else:
                        st.caption(f"Predictions: computed live ({n_live} postings).")
            else:
                spans_by_posting = _get_user_predictions(
                    upload_key or "upload", selected_extractor, postings
                )
        except Exception as exc:
            st.error(
                f"Could not run extractor `{selected_extractor}`: {exc}. "
                "Try selecting another extractor in the sidebar."
            )
            spans_by_posting = None

    tab_find, tab_overview, tab_gap = st.tabs(
        ["Find internships", "Skill overview", "Skill gap"]
    )
    with tab_find:
        _render_find_internships(
            postings,
            spans_by_posting,
            selected_retriever,
            is_bundled=is_bundled,
            upload_key=upload_key,
        )
    with tab_overview:
        _render_skill_overview(postings, spans_by_posting, is_bundled=is_bundled)
    with tab_gap:
        _render_skill_gap(postings, spans_by_posting, is_bundled=is_bundled)


if __name__ == "__main__":
    main()
