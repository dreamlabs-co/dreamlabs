"""Every error starts with one plain line for a person, then what the client knew (`dream.errors.LINES`)."""

import pytest

import dream
from dream import errors

POOL_FULL = "DreamAPI refused the inference request: DA-2000 NO_CAPACITY (pool_full)"


@pytest.mark.parametrize(
    ("retry_after_s", "wait"),
    [(None, "a moment"), (0.2, "1 second"), (29.6, "30 seconds"), (89.0, "89 seconds"), (150.0, "3 minutes")],
)
def test_a_refusal_leads_with_its_reasons_line_and_the_wait_the_gateway_gave(
    retry_after_s: float | None, wait: str
) -> None:
    refused = dream.DreamServerError(POOL_FULL, code="DA-2000", reason="pool_full", retry_after_s=retry_after_s)
    assert str(refused) == (
        f"Lots of robots are at work right now and we're at capacity. Please try again in {wait}. For more help, "
        f"email support@dreamlabs.co or ask on Discord.\n{POOL_FULL}"
    )
    assert refused.message == errors.message_of(refused) == POOL_FULL, "the gateway's words are kept for support"


def test_an_error_the_client_raises_itself_leads_with_its_class_line() -> None:
    assert str(dream.DreamTimeout("no answer within 15000 ms")) == (
        "That took longer than it should have. Please try again in a moment. For more help, email "
        "support@dreamlabs.co or ask on Discord.\nno answer within 15000 ms"
    )
    # A reason #LINES has no line for (`new` is never an error) leaves the message alone.
    assert str(dream.DreamSessionExpired("replaced", code="DA-0001", reason="new")) == "replaced"


def test_an_answer_with_no_reason_is_its_message_alone() -> None:
    # The embodiment, dataset, fine-tuning and model calls answer with the service's own codes and no reason.
    assert str(dream.DreamServerError("no such dataset", code="not_found")) == "no such dataset"


def test_every_line_is_one_line_of_plain_ascii() -> None:
    for key, line in errors.LINES.items():
        assert line.isascii() and "\n" not in line and line.endswith((".", "!")), key
