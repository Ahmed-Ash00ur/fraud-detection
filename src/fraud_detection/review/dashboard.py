"""The analyst's screen: one queue, one open case, one decision.

`streamlit run src/fraud_detection/review/dashboard.py`

Most alerts are honest payments, so clearing one takes a single key, and the next case then
opens by itself. A verdict always carries the id of the case on screen, never a place in the list.
"""

from __future__ import annotations

import re
import time
from typing import Any

import httpx
import polars as pl
import streamlit as st

from fraud_detection.review import client
from fraud_detection.review.cases import (
    CAIRO,
    Case,
    CaseDetail,
    CaseList,
    Queue,
    Side,
    Typology,
    likely_typology,
    suggested_freeze,
)
from fraud_detection.review.network import to_dot
from fraud_detection.review.reasons import CHANNEL_NAMES

REFRESH_S = 5
READ_FIRST_S = 1.0  # a second key press must not decide a case nobody has seen
QUEUE_NAMES: dict[Queue, str] = {
    "waiting": "Waiting",
    "blocked": "Blocked automatically",
    "decided": "Decided",
}
FRAUD_TYPES: dict[Typology, str] = {
    "APP_SCAM": "Scam: the customer was tricked into paying",
    "ATO": "Account takeover",
    "MULE_HOP": "Mule: moving stolen money on",
    "CARD_TESTING": "Card testing",
}
state = st.session_state


def call(method: str, path: str, **kwargs: Any) -> httpx.Response | None:
    """The answer of the API, or None after telling the analyst why there is none."""
    if "api" not in state:
        state.api = client.connect()
    try:
        response: httpx.Response = state.api.request(method, path, **kwargs)
    except httpx.HTTPError:
        st.error("The analyst API does not answer. Start it with `make review`.")
        return None
    if response.status_code == 503:
        st.error("The analyst API cannot reach the database. Start it with `make up`.")
        return None
    return response


def egp(amount: float) -> str:
    return f"EGP {amount:,.0f}"


def plain(text: str) -> str:
    """Ids and names come from outside: show them as they are, never as links or formatting."""
    return re.sub(r"([^\w\s])", r"\\\1", text)


def open_case(transaction_id: int | None) -> None:
    if state.get("open") != transaction_id:
        state.open = transaction_id
        state.opened_at = time.monotonic()


def choose(transaction_id: int | None) -> None:
    """The analyst picked a case, or None for the first one of another queue."""
    state.pop("message", None)
    open_case(transaction_id)


def send(case: CaseDetail, *, fraud: bool) -> None:
    """Runs when a verdict button is pressed, before the page is drawn again."""
    if time.monotonic() - state.get("opened_at", 0.0) < READ_FIRST_S:
        state.message = ("warning", "Too fast: this case had only just opened. Nothing was saved.")
        return
    key = case.transaction_id
    body = {
        "transaction_id": key,
        "is_fraud": fraud,
        "typology": state[f"type-{key}"] if fraud else None,
        "freeze": state[f"freeze-{key}-{state[f'type-{key}']}"] if fraud else [],
        "analyst": state.analyst,
        "note": state.get(f"note-{key}", ""),
        "replaces": case.labels[0].label_id if case.labels else None,
    }
    response = call("POST", "/v1/feedback", json=body)
    if response is None:
        return
    if response.status_code == 409:
        reason = response.json()["detail"]
        state.message = ("warning", f"Not saved: {plain(reason)}. The case now shows it.")
        return
    if response.is_error:
        state.message = ("error", f"Not saved: {plain(response.text)}")
        return
    done = "Confirmed as fraud" if fraud else "Cleared as honest"
    payer = plain(case.payer_account_id)
    state.message = ("success", f"{done}: {egp(case.amount)} from {payer}.")
    state.last = key
    open_case(None)  # the next one in the queue


def header() -> Queue:
    title, name = st.columns([4, 1], vertical_alignment="bottom")
    title.title("Payments to review")
    name.text_input("Your name", key="analyst", value="Analyst 1")
    chosen = st.segmented_control(
        "Queue",
        list(QUEUE_NAMES),
        format_func=QUEUE_NAMES.__getitem__,
        default="waiting",
        required=True,
        key="queue",
        on_change=choose,
        args=(None,),
        label_visibility="collapsed",
    )
    return chosen or "waiting"


@st.fragment(run_every=REFRESH_S)
def queue_panel(queue: Queue) -> None:
    """Refreshes by itself. The open case stays open whatever arrives."""
    response = call("GET", "/v1/cases", params={"queue": queue})
    if response is None:
        return
    listed = CaseList.model_validate(response.json())
    s = listed.summary
    left, right = st.columns(2)
    left.metric("Waiting", f"{s.waiting:,}", help="Reviews without a verdict")
    right.metric("Reviews today", f"{s.reviews_today} of {s.budget}", help="On the payments' clock")
    if s.decided:
        st.caption(f"{s.fraud} of {s.decided} decided cases were fraud.")
    if not listed.cases:
        st.info("Nothing here.")
        return
    if state.get("open") is None:
        open_case(listed.cases[0].transaction_id)
        st.rerun()  # the case is drawn outside this fragment
    ids = [case.transaction_id for case in listed.cases]
    shown = ids.index(state.open) if state.get("open") in ids else None
    table = st.dataframe(
        rows(queue, listed.cases),
        # A new list is a new table, so a selected row can never point at another payment.
        key=f"queue-{queue}-{hash((*ids, shown))}",
        on_select="rerun",
        selection_mode="single-row",
        selection_default={"selection": {"rows": [] if shown is None else [shown]}},
        hide_index=True,
        height=620,
        column_config={
            "Amount": st.column_config.NumberColumn(format="%,.0f"),
            "Saves": st.column_config.NumberColumn(
                format="%,.0f", help="EGP that a review of this payment saves on average"
            ),
        },
    )
    selected = table.selection.rows
    if selected and selected[0] != shown:
        choose(ids[selected[0]])
        st.rerun()


def rows(queue: Queue, cases: list[Case]) -> pl.DataFrame:
    """The last column answers the question of its queue."""
    columns: dict[str, list[Any]] = {
        "Time": [f"{c.event_ts + CAIRO:%d %b %H:%M}" for c in cases],
        "Payment": [CHANNEL_NAMES[c.channel].capitalize() for c in cases],
        "Amount": [c.amount for c in cases],
    }
    if queue == "waiting":
        columns["Saves"] = [c.review_value_egp for c in cases]
    elif queue == "blocked":
        columns["Why"] = [f"Frozen {c.frozen}" if c.frozen else "Score" for c in cases]
    else:
        columns["Verdict"] = ["Fraud" if c.is_fraud else "Honest" for c in cases]
    return pl.DataFrame(columns)


def case_panel(transaction_id: int) -> None:
    response = call("GET", f"/v1/cases/{transaction_id}")
    if response is None:
        return
    if response.is_error:
        st.error(response.json()["detail"])
        return
    case = CaseDetail.model_validate(response.json())
    kind = CHANNEL_NAMES[case.channel]
    payer, payee = plain(case.payer_account_id), plain(case.payee_id)
    st.subheader(f"{egp(case.amount)} {kind}, {payer} to {payee}")
    st.caption(
        f"{case.event_ts + CAIRO:%A %d %B %Y, %H:%M} in Cairo · payment {case.transaction_id} · "
        f"{case.fraud_probability:.0%} likely to be fraud · {status(case)}"
    )
    verdict_form(case)
    why, facts = st.columns(2)
    with why:
        st.markdown("**What raised the score**")
        top = max((r.weight for r in case.reasons), default=1.0)
        for reason in case.reasons:
            st.progress(min(reason.weight / top, 1.0), text=reason.text)
    with facts:
        st.markdown("**Also good to know**")
        said = {reason.text for reason in case.reasons}
        st.markdown("\n".join(f"- {fact}" for fact in case.facts if fact not in said))
    st.markdown("**Transfers and withdrawals within 24 hours**")
    st.graphviz_chart(to_dot(case.network, case.payer_account_id, case.payee_id), width="stretch")
    if case.labels:
        st.markdown("**Verdicts, newest first**")
        for label in case.labels:
            kind = FRAUD_TYPES[label.typology] if label.typology else "Honest"
            note = f": {label.note}" if label.note else ""
            st.text(f"{label.analyst}, {label.created_at + CAIRO:%d %b %Y %H:%M}, {kind}{note}")


def status(case: CaseDetail) -> str:
    if case.frozen:
        return f"blocked because the {case.frozen} was frozen"
    return {"REVIEW": "held for review", "BLOCK": "blocked automatically"}.get(
        case.decision, "approved"
    )


def verdict_form(case: CaseDetail) -> None:
    key = case.transaction_id
    nameless = not state.get("analyst", "").strip()
    for freeze in case.freezes:
        effect = "is frozen" if freeze.live else "will be frozen as soon as `make feedback` runs"
        st.warning(f"The {freeze.kind} {plain(freeze.entity_id)} {effect}.")
    with st.container(border=True):
        honest, fraud = st.columns([1, 2])
        with honest:
            st.button(
                "Honest",
                key=f"honest-{key}",
                shortcut="H",
                type="primary",
                width="stretch",
                disabled=nameless,
                on_click=send,
                args=(case,),
                kwargs={"fraud": False},
            )
            st.text_input("Note (optional)", key=f"note-{key}", max_chars=1000)
        with fraud:
            st.button(
                "Fraud",
                key=f"fraud-{key}",
                shortcut="F",
                width="stretch",
                disabled=nameless,
                on_click=send,
                args=(case,),
                kwargs={"fraud": True},
            )
            kind = st.selectbox(
                "Type of fraud",
                list(FRAUD_TYPES),
                index=list(FRAUD_TYPES).index(likely_typology(case.channel)),
                format_func=FRAUD_TYPES.__getitem__,
                key=f"type-{key}",
            )
            names: dict[Side, str] = {"payer": f"Payer {case.payer_account_id}"}
            if case.payee_type == "ACCOUNT":
                names["payee"] = f"Payee {case.payee_id}"
            if case.device_id is not None:
                names["device"] = f"Device {case.device_id}"
            st.multiselect(
                "Freeze when it is fraud",
                list(names),
                default=suggested_freeze(kind, case.payee_type, case.device_id),
                format_func=names.__getitem__,
                key=f"freeze-{key}-{kind}",
                help="Later payments by or to a frozen account, or from the device, are blocked.",
            )


def message() -> None:
    """What happened to the last case. It stays until the next verdict or another case is chosen."""
    if "message" not in state:
        return
    level, text = state.message
    box, back = st.columns([5, 1], vertical_alignment="center")
    {"success": box.success, "warning": box.warning, "error": box.error}[level](text)
    if level == "success":
        back.button("Look again", on_click=choose, args=(state.last,), width="stretch")


def main() -> None:
    st.set_page_config(page_title="Payments to review", layout="wide")
    queue = header()
    message()
    left, right = st.columns([1, 2], gap="medium")
    with left:
        queue_panel(queue)
    with right:
        if state.get("open") is not None:
            case_panel(state.open)


main()
