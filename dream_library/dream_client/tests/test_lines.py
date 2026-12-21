"""Every error starts with one plain line for a person, then labelled lines: why, what to change, and the code
(`dream.errors.LINES`)."""

import pytest

import dream
from dream import errors

POOL_FULL = "DreamAPI refused the inference request: DA-2000 NO_CAPACITY (pool_full)"
DISCORD = f"Discord ({errors.DISCORD_URL})"


@pytest.mark.parametrize(
    ("retry_after_s", "wait"),
    [(None, "a moment"), (0.2, "1 second"), (29.6, "30 seconds"), (89.0, "89 seconds"), (150.0, "3 minutes")],
)
def test_a_refusal_leads_with_its_reasons_line_and_the_wait_the_gateway_gave(
    retry_after_s: float | None, wait: str
) -> None:
    refused = dream.DreamServerError(
        POOL_FULL,
        code="DA-2000",
        reason="pool_full",
        retry_after_s=retry_after_s,
        detail="The model is at max",
        hint="",
    )
    assert str(refused) == (
        f"Lots of robots are at work right now and we're at capacity. Please try again in {wait}. For more help, "
        f"email support@dreamlabs.co or ask on {DISCORD}.\nWhy:  The model is at max\nCode: DA-2000 pool_full"
    )
    assert refused.message == errors.message_of(refused) == POOL_FULL, "the gateway's words are kept for support"


def test_a_refusal_says_why_then_what_to_change_then_its_code_and_leaves_out_what_it_lacks() -> None:
    refused = dream.DreamAuthError("one line", code="DA-1000", reason="missing", detail=None, hint="pass api_key")
    assert str(refused) == (
        "Knock knock, no key! Add your access key and let's get building.\nFix:  pass api_key\nCode: DA-1000 missing"
    )
    # Raised without the answer's parts, the message is the why.
    bare = dream.DreamServerError(POOL_FULL, code="DA-2000", reason="pool_full")
    assert str(bare).endswith(f"\nWhy:  {POOL_FULL}\nCode: DA-2000 pool_full")


def test_an_error_the_client_raises_itself_leads_with_its_class_line() -> None:
    assert str(dream.DreamTimeout("no answer within 15000 ms")) == (
        "That took longer than it should have. Please try again in a moment. For more help, email "
        f"support@dreamlabs.co or ask on {DISCORD}.\nWhy:  no answer within 15000 ms\nCode: DreamTimeout"
    )
    assert errors.message_of(dream.DreamTimeout("no answer within 15000 ms")) == "no answer within 15000 ms"
    # A reason #LINES has no line for (`new` is never an error) leaves the message alone.
    assert str(dream.DreamSessionExpired("replaced", code="DA-0001", reason="new")) == "replaced"


def test_an_answer_with_no_reason_is_its_message_alone() -> None:
    # The embodiment, dataset, fine-tuning and model calls answer with the service's own codes and no reason.
    assert str(dream.DreamServerError("no such dataset", code="not_found")) == "no such dataset"


def test_every_line_is_one_line_of_plain_ascii() -> None:
    for key, line in errors.LINES.items():
        assert line.isascii() and "\n" not in line and line.endswith((".", "!")), key
