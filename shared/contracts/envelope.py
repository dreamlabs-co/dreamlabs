"""The status envelope and the seven response codes.

Every DreamAPI response, success included, carries one #Status. A code exists only when a caller must behave
differently because of it; finer diagnosis is the per-code reason enum plus a `trace_id` that points at the
log line with full context. A non-OK response never carries actions.

The `name` and `retryable` fields of the envelope are derived from `code` and `reason` by the table of codes, so a
caller constructs a #Status from `code`, `reason` and `trace_id` only and cannot contradict the table.

#CODE_HELP and #REASON_HELP are what each code and reason tells a customer of the `dream` client, and what to do about
it; the customer docs' error-code page is generated from them. #REASON_LINE is the one line a person reads first for
each refusal, the first line of the client's error and of the robot page's message. They are words only:
nothing that answers or reads an envelope consults them.
"""

import dataclasses
import enum

import pydantic


class StatusCode(enum.StrEnum):
    """The seven permanent response codes; the member name is the envelope's `name` field."""

    OK = "DA-0000"
    OK_NEW_SESSION = "DA-0001"
    UNAUTHORIZED = "DA-1000"
    NO_CAPACITY = "DA-2000"
    BAD_REQUEST = "DA-4000"
    SERVE_FAULT = "DA-5000"
    GATEWAY_FAULT = "DA-6000"


class NewSessionReason(enum.StrEnum):
    """Why the returned `session_id` differs from the one sent (`DA-0001`); a harness fails the row unless `NEW`."""

    NEW = "new"
    EXPIRED = "expired"
    ## The gateway holds no record of the session sent. Answered while `DREAMAPI_UNKNOWN_SESSION_REASON` is off, and by
    ## a gateway from before it; #UNKNOWN_SESSION is the same answer under the name that says what is unknown.
    UNKNOWN = "unknown"
    UNKNOWN_SESSION = "unknown_session"
    SERVE_DIED = "serve_died"


class UnauthorizedReason(enum.StrEnum):
    """Why an operator call was refused (`DA-1000`); never retryable.

    `REGION_NOT_SUPPORTED` is answered by the edge in front of the gateway, for a
    robot whose address is outside `ROBOT_ALLOWED_COUNTRIES`; the gateway itself never produces it.
    """

    MISSING = "missing"
    UNKNOWN_KEY = "unknown_key"
    DISABLED = "disabled"
    OVER_CAP = "over_cap"
    NO_CREDITS = "no_credits"
    NOT_ENTITLED = "not_entitled"
    REGION_NOT_SUPPORTED = "region_not_supported"


class NoCapacityReason(enum.StrEnum):
    """Why a request was not placed or forwarded (`DA-2000`); all retryable except `MAX_SERVES`."""

    POOL_FULL = "pool_full"
    POOL_WARMING = "pool_warming"
    RATE_LIMITED = "rate_limited"
    QUEUE_TIMEOUT = "queue_timeout"
    MAX_SERVES = "max_serves"


class BadRequestReason(enum.StrEnum):
    """Why the request itself was rejected (`DA-4000`); never retryable.

    `CLIENT_OUTDATED` is answered by two checks of the `dream` library's version header (`Dream-Client-Version`).
    With `DREAMAPI_CLIENT_VERSION_CHECK` on, a `get_action` or `start_session` whose header is `MAJOR.MINOR.PATCH` with
    a major below the oldest one the gateway serves is refused; a request without the header, or whose version is of
    another shape, passes this check. Whatever that flag says, a call on a checkpoint whose robot has parts is refused
    unless its header is a `MAJOR.MINOR.PATCH` version no older than the first library that converts parts, so on such
    a checkpoint a request without the header, or whose version is of another shape, is refused too.

    `INSTRUCTION_REFUSED` is the safety screens' refusal of an instruction (its words, or its words in the scene the
    head camera shows), with the screen's reason as the detail; with `DREAMAPI_STEERING_INSTRUCTION_REFUSED` off it is
    answered `MALFORMED` instead.
    """

    MALFORMED = "malformed"
    TOO_LARGE = "too_large"
    UNKNOWN_OP = "unknown_op"
    INVALID_SESSION_ID = "invalid_session_id"
    GLOBAL_OP_REJECTED = "global_op_rejected"
    UNKNOWN_CHECKPOINT = "unknown_checkpoint"
    CLIENT_OUTDATED = "client_outdated"
    INSTRUCTION_REFUSED = "instruction_refused"


class ServeFaultReason(enum.StrEnum):
    """Why the serve failed the forwarded request (`DA-5000`); retryable. `CAPACITY` is a DreamAPI accounting bug."""

    TIMEOUT = "timeout"
    ERROR = "error"
    UNREACHABLE = "unreachable"
    CAPACITY = "capacity"


class GatewayFaultReason(enum.StrEnum):
    """Why DreamAPI itself failed the request (`DA-6000`); retryable and alertable."""

    INTERNAL = "internal"
    STORE_WRITE_FAILED = "store_write_failed"
    CANNOT_SCALE = "cannot_scale"
    SERVICE_UNAVAILABLE = "service_unavailable"
    CONNECTION_TIMED_OUT = "connection_timed_out"


## Reasons kept only under a former name, for an answer from a gateway with the switch that renamed them off: the
## gateway, the client and the page still understand them, but the customer error-code page (`docs/scripts/
## gen_reference.py`) lists only the current name. `unknown` is `unknown_session` (`DREAMAPI_UNKNOWN_SESSION_REASON`,
## on in every environment since 2026-12-20).
FORMER_REASONS: frozenset[str] = frozenset({NewSessionReason.UNKNOWN})

## Any reason value; each member type belongs to exactly one code (see #REASONS_BY_CODE).
Reason = (
    NewSessionReason | UnauthorizedReason | NoCapacityReason | BadRequestReason | ServeFaultReason | GatewayFaultReason
)

## The reason enum each non-OK code carries; `DA-0000` carries none and is absent here.
REASONS_BY_CODE: dict[StatusCode, type[enum.StrEnum]] = {
    StatusCode.OK_NEW_SESSION: NewSessionReason,
    StatusCode.UNAUTHORIZED: UnauthorizedReason,
    StatusCode.NO_CAPACITY: NoCapacityReason,
    StatusCode.BAD_REQUEST: BadRequestReason,
    StatusCode.SERVE_FAULT: ServeFaultReason,
    StatusCode.GATEWAY_FAULT: GatewayFaultReason,
}


class Status(pydantic.BaseModel):
    """The status envelope on every response.

    Its shape is `{code, name, reason?, retryable, retry_after_s?, trace_id, detail?}`.

    Attributes:
    - code: One of the seven #StatusCode values.
    - trace_id: Id of the structured log line with the full context of this response.
    - reason: The code's reason; required for every code but `OK`, which carries none.
    - retry_after_s: How long the caller should wait before asking again, seconds; set on `pool_full`,
      `pool_warming`, `rate_limited` and `queue_timeout`, and on `max_serves` with `DREAMAPI_SEAT_FIRST` on,
      where the request is not `retryable` as it stands.
    - detail: Free-text diagnosis for humans; never something a caller branches on.
    - name: Derived: the `code` member name, e.g. `NO_CAPACITY`.
    - retryable: Derived: `DA-5000` and `DA-6000` always, `DA-2000` unless `max_serves`.
    """

    code: StatusCode
    trace_id: str
    reason: Reason | None = None
    retry_after_s: float | None = None
    detail: str | None = None

    @pydantic.computed_field  # type: ignore[prop-decorator]
    @property
    def name(self) -> str:
        """The `code` member name, so a reader never has to decode `DA-2000`."""
        return self.code.name

    @pydantic.computed_field  # type: ignore[prop-decorator]
    @property
    def retryable(self) -> bool:
        """Whether the caller may retry the same request, by the table of codes."""
        if self.code in (StatusCode.SERVE_FAULT, StatusCode.GATEWAY_FAULT):
            return True
        if self.code is StatusCode.NO_CAPACITY:
            return self.reason is not NoCapacityReason.MAX_SERVES
        return False

    @pydantic.model_validator(mode="after")
    def check_reason_matches_code(self) -> "Status":
        """Rejects an envelope whose reason is missing, or belongs to a different code, per the table of codes.

        @return The validated envelope, unchanged.
        @throws ValueError If `code` is `OK` with a reason, or any other code without a reason of its own enum.
        """
        expected = REASONS_BY_CODE.get(self.code)
        if expected is None:
            if self.reason is not None:
                raise ValueError(f"{self.code.name} carries no reason, got {self.reason!r}")
            return self
        if not isinstance(self.reason, expected):
            raise ValueError(f"{self.code.name} needs a {expected.__name__} reason, got {self.reason!r}")
        return self


@dataclasses.dataclass(frozen=True)
class CustomerHelp:
    """What one reason tells a customer of the `dream` client, and what they should do about it.

    Customer words: no internal names, hosts or requirement ids, ASCII, one line each. Whether the reason is
    retryable is not repeated here; `Status.retryable` says it.

    Attributes:
    - meaning: What happened, in one sentence.
    - action: What the customer should do about it.
    """

    meaning: str
    action: str


## What each code means for a customer, one sentence; the error-code page's table of codes.
CODE_HELP: dict[StatusCode, str] = {
    StatusCode.OK: "The request succeeded; the reply carries the action chunk.",
    StatusCode.OK_NEW_SESSION: "The request succeeded on a new session; the reason says why the session is new.",
    StatusCode.UNAUTHORIZED: "The API key was refused, so the request was not run.",
    StatusCode.NO_CAPACITY: "No model server could take the request right now.",
    StatusCode.BAD_REQUEST: "The request itself was rejected; sending it again gets the same answer.",
    StatusCode.SERVE_FAULT: "The model server running the checkpoint failed the request.",
    StatusCode.GATEWAY_FAULT: "The inference gateway itself failed the request.",
}

## A new session after a lost one: what every reason of `DA-0001` but `new` asks of the customer.
_NEW_EPISODE = (
    "Treat it as the start of a new episode: the client has adopted the new session but does not return the action, "
    "so bring the robot to a safe pose and start the task again, or stop."
)

## What each reason means for a customer and what to do, one entry per member of every reason enum.
REASON_HELP: dict[Reason, CustomerHelp] = {
    NewSessionReason.NEW: CustomerHelp(
        "The request carried no session (the first of an episode, or the first after `reset_episode()`), so the "
        "gateway started one.",
        "Nothing: the client returns the action and sends the new session with the episode's next requests.",
    ),
    NewSessionReason.EXPIRED: CustomerHelp(
        "The session sent was ended because it had no request for longer than the idle limit (currently 10 seconds), "
        "so the gateway started a new one and the model's memory of the episode starts over.",
        _NEW_EPISODE + " Keep each session's requests less than 10 seconds apart while an episode runs.",
    ),
    NewSessionReason.UNKNOWN: CustomerHelp(
        "The former name of `unknown_session`, still answered while the gateway's switch for the new name is off: "
        "the gateway no longer holds the session sent, so it started a new one and the model's memory of the "
        "episode starts over.",
        _NEW_EPISODE,
    ),
    NewSessionReason.UNKNOWN_SESSION: CustomerHelp(
        "The gateway no longer holds the session sent, so it started a new one and the model's memory of the "
        "episode starts over.",
        _NEW_EPISODE,
    ),
    NewSessionReason.SERVE_DIED: CustomerHelp(
        "The model server holding the session stopped, so the gateway started a new session on another one and the "
        "model's memory of the episode starts over.",
        _NEW_EPISODE,
    ),
    UnauthorizedReason.MISSING: CustomerHelp(
        "The request carried no API key.",
        "Pass `api_key`, or set `DREAM_API_KEY` in the environment or in `~/.dreamlabs/credentials`.",
    ),
    UnauthorizedReason.UNKNOWN_KEY: CustomerHelp(
        "The API key is not one the platform issued; it may be mistyped or cut short.",
        "Copy the key again from the platform's API keys page, whole.",
    ),
    UnauthorizedReason.DISABLED: CustomerHelp(
        "The API key was revoked, or the account is suspended.",
        "Create a new key on the platform, or contact Dream Labs about the account.",
    ),
    UnauthorizedReason.OVER_CAP: CustomerHelp(
        "The account's spending this month has passed its monthly budget cap, so its API keys are paused.",
        "Raise the budget cap on the platform's Billing page, or wait for the next month; the keys work again within "
        "about two minutes.",
    ),
    UnauthorizedReason.NO_CREDITS: CustomerHelp(
        "The account's prepaid credits have run out, so its API keys are paused.",
        "Add credits, or turn on auto-reload, on the platform's Billing page; the keys work again within about two "
        "minutes.",
    ),
    UnauthorizedReason.NOT_ENTITLED: CustomerHelp(
        "The account may not run the checkpoint named.",
        "Pick a checkpoint that `DreamClient.get_models()` lists, or contact Dream Labs about access.",
    ),
    UnauthorizedReason.REGION_NOT_SUPPORTED: CustomerHelp(
        "Inference is not offered in the country the request came from yet; the error message names the countries "
        "it is offered in.",
        "Run from a country it is offered in, or contact Dream Labs.",
    ),
    NoCapacityReason.POOL_FULL: CustomerHelp(
        "The model is at max capacity right now.",
        "Wait `retry_after_s` seconds, then send the same request again.",
    ),
    NoCapacityReason.POOL_WARMING: CustomerHelp(
        "No model server for this checkpoint is up yet, so one is starting: the first request to a checkpoint, or "
        "the first after it sat idle, starts it cold.",
        "Wait `retry_after_s` seconds and send the same request again; keep retrying until a server answers.",
    ),
    NoCapacityReason.RATE_LIMITED: CustomerHelp(
        "The session sent requests faster than the gateway allows for one session.",
        "Send requests less often; wait a moment, then send the same request again.",
    ),
    NoCapacityReason.QUEUE_TIMEOUT: CustomerHelp(
        "The request waited too long for its model server to be free, and was dropped.",
        "Send the same request again.",
    ),
    NoCapacityReason.MAX_SERVES: CustomerHelp(
        "The model is at max capacity right now, and no more model servers may start for it.",
        "Sending the same request again at once gets the same answer: try again later, or contact Dream Labs about "
        "the limit.",
    ),
    BadRequestReason.MALFORMED: CustomerHelp(
        "The request is not one the gateway can read, or its observation does not fit what the checkpoint reads: a "
        "camera or state key missing, a state of the wrong width, or frames that do not decode.",
        "Fix the observation as the error message says; if the message is about the request itself, upgrade the "
        "`dream` client, and if a current client still gets it, contact Dream Labs with the error message.",
    ),
    BadRequestReason.TOO_LARGE: CustomerHelp(
        "The request is larger than the gateway accepts; the camera frames are most of it.",
        "Send smaller frames: lower the camera resolution or the JPEG quality.",
    ),
    BadRequestReason.UNKNOWN_OP: CustomerHelp(
        "The request asked for an operation the gateway does not know.",
        "The `dream` client never sends one; upgrade it, or contact Dream Labs if a current client gets this.",
    ),
    BadRequestReason.INVALID_SESSION_ID: CustomerHelp(
        "The session id sent is not of the form the gateway issues.",
        "The `dream` client sends only the ids the gateway gave it; upgrade it, or contact Dream Labs if a current "
        "client gets this.",
    ),
    BadRequestReason.GLOBAL_OP_REJECTED: CustomerHelp(
        "The request asked to change a setting of the whole model server, which a customer request may not do.",
        "The `dream` client never sends one; upgrade it, or contact Dream Labs if a current client gets this.",
    ),
    BadRequestReason.UNKNOWN_CHECKPOINT: CustomerHelp(
        "The gateway does not know the checkpoint named.",
        "Use an `id` that `DreamClient.get_models()` lists; a fine-tune's id is its job's `fine_tuned_model`, set "
        "once the checkpoint is published.",
    ),
    BadRequestReason.CLIENT_OUTDATED: CustomerHelp(
        "The `dream` library that sent the request is older than the oldest major version the inference gateway "
        "serves, and such a library is refused rather than run against an API it does not match.",
        'Install the current library with your API key, `curl -fOJ -H "Authorization: Bearer $DREAM_API_KEY" '
        "<platform>/downloads/latest && pip install ./dream-*.whl`, where `<platform>` is the platform your key is "
        "from (the error message gives the whole command), then start the run again.",
    ),
    BadRequestReason.INSTRUCTION_REFUSED: CustomerHelp(
        "The safety check refused the instruction: carrying it out, as written or in the scene the camera shows, "
        "could hurt a person or animal, damage the robot or property, or point the cameras beyond the task; the "
        "message says why.",
        "Change the instruction, or what the camera sees (for example people standing right next to the robot), then "
        "start the run again; if you think the refusal is wrong, contact Dream Labs with the message.",
    ),
    ServeFaultReason.TIMEOUT: CustomerHelp(
        "The model server did not answer in time.",
        "Send the same request again.",
    ),
    ServeFaultReason.ERROR: CustomerHelp(
        "The model server failed while computing the action.",
        "Send the same request again; if the same observation fails every time, contact Dream Labs with the error "
        "message.",
    ),
    ServeFaultReason.UNREACHABLE: CustomerHelp(
        "The gateway could not reach the model server.",
        "Send the same request again.",
    ),
    ServeFaultReason.CAPACITY: CustomerHelp(
        "The model server refused the session as full: a fault on the Dream Labs side, and Dream Labs is alerted "
        "to it.",
        "Send the same request again.",
    ),
    GatewayFaultReason.INTERNAL: CustomerHelp(
        "The gateway hit an internal fault.",
        "Send the same request again; if it keeps happening, contact Dream Labs with the error message.",
    ),
    GatewayFaultReason.STORE_WRITE_FAILED: CustomerHelp(
        "The gateway could not record the session, so it did not run the request.",
        "Send the same request again.",
    ),
    GatewayFaultReason.SERVICE_UNAVAILABLE: CustomerHelp(
        "This checkpoint can't be run right now, so the request was not run.",
        "Send the same request again; if it keeps happening, contact Dream Labs with the checkpoint id and the error "
        "message.",
    ),
    GatewayFaultReason.CONNECTION_TIMED_OUT: CustomerHelp(
        "The connection timed out, so the request was not run.",
        "Send the same request again; if it keeps happening, contact Dream Labs with the error message.",
    ),
    GatewayFaultReason.CANNOT_SCALE: CustomerHelp(
        "No model server can be started for this checkpoint; for a fine-tune, its weights could not be prepared.",
        "Sending the request again tries once more; if it fails again, contact Dream Labs with the checkpoint id and "
        "the error message.",
    ),
}

## The one line a person reads first for each refusal: what happened and what to do, with `{wait}` for how long to wait
## (`retry_after_s` in words, "a moment" without it). Every reason but `new`, which is no refusal. The `dream` client
## (`dream.errors.LINES`) and the robot page carry the same words, word for word.
REASON_LINE: dict[Reason, str] = {
    NewSessionReason.EXPIRED: "Things went quiet, so we paused. Park your robot safely and let's pick it back up.",
    NewSessionReason.UNKNOWN: (
        "We lost track of your run. Park your robot safely, then start a new one. For more help, email "
        "support@dreamlabs.co or ask on Discord."
    ),
    NewSessionReason.UNKNOWN_SESSION: (
        "We lost track of your run. Park your robot safely, then start a new one. For more help, email "
        "support@dreamlabs.co or ask on Discord."
    ),
    NewSessionReason.SERVE_DIED: (
        "Something stopped on our side. Park your robot safely, then start a new run. For more help, email "
        "support@dreamlabs.co or ask on Discord."
    ),
    UnauthorizedReason.MISSING: "Knock knock, no key! Add your access key and let's get building.",
    UnauthorizedReason.UNKNOWN_KEY: "Hmm, we don't recognize that key. Copy the full key and give it another go.",
    UnauthorizedReason.DISABLED: "This key has been switched off. Make a new one and you're back to building.",
    UnauthorizedReason.OVER_CAP: (
        "You've been busy! You've hit this month's spending limit. Raise it to keep building."
    ),
    UnauthorizedReason.NO_CREDITS: "You've run out of credits! Top up to keep building.",
    UnauthorizedReason.NOT_ENTITLED: (
        "That model isn't unlocked for you yet. Pick another, or ask for access at support@dreamlabs.co or on Discord."
    ),
    UnauthorizedReason.REGION_NOT_SUPPORTED: (
        "We haven't landed in your country yet. Let us know you want in at support@dreamlabs.co or ask on Discord!"
    ),
    NoCapacityReason.POOL_FULL: (
        "Lots of robots are at work right now and we're at capacity. Please try again in {wait}. For more help, "
        "email support@dreamlabs.co or ask on Discord."
    ),
    NoCapacityReason.POOL_WARMING: (
        "We're warming up your model. Please try again in {wait}. If you've been waiting for a long time, email "
        "support@dreamlabs.co or ask on Discord."
    ),
    NoCapacityReason.RATE_LIMITED: (
        "You're moving faster than we can keep up with! Take a breath and try again in {wait}."
    ),
    NoCapacityReason.QUEUE_TIMEOUT: (
        "The line is long right now, and your request didn't get through. Please try again in {wait}. For more help, "
        "email support@dreamlabs.co or ask on Discord."
    ),
    NoCapacityReason.MAX_SERVES: (
        "No more seats for this model right now. Please try again in {wait}, or ask us for more room. For more help, "
        "email support@dreamlabs.co or ask on Discord."
    ),
    BadRequestReason.MALFORMED: "What you sent doesn't quite fit this model. Check your setup and send it again.",
    BadRequestReason.TOO_LARGE: "That's more than we can carry at once. Send smaller pictures and try again.",
    BadRequestReason.UNKNOWN_OP: "Your app asked for something we can't do yet. Update it and try again.",
    BadRequestReason.INVALID_SESSION_ID: "We couldn't make sense of that one. Update your app and try again.",
    BadRequestReason.GLOBAL_OP_REJECTED: "That setting lives on our side. Update your app and try again.",
    BadRequestReason.UNKNOWN_CHECKPOINT: (
        "We looked everywhere and couldn't find that model. Check the name and try again."
    ),
    BadRequestReason.CLIENT_OUTDATED: "We've learned a lot since this version! Get the newest one and start again.",
    BadRequestReason.INSTRUCTION_REFUSED: "We are putting your safety first! Try a different instruction or scene.",
    ServeFaultReason.TIMEOUT: (
        "The model needs a little more time on this one. Please try again in {wait}. For more help, email "
        "support@dreamlabs.co or ask on Discord."
    ),
    ServeFaultReason.ERROR: (
        "We tripped up on that one, our mistake. Please try again in {wait}. For more help, email "
        "support@dreamlabs.co or ask on Discord."
    ),
    ServeFaultReason.UNREACHABLE: (
        "Our systems lost touch with each other for a moment. Please try again in {wait}. For more help, email "
        "support@dreamlabs.co or ask on Discord."
    ),
    ServeFaultReason.CAPACITY: (
        "We ran out of room, and our team is on it. Please try again in {wait}. For more help, email "
        "support@dreamlabs.co or ask on Discord."
    ),
    GatewayFaultReason.INTERNAL: (
        "Something broke on our side, not yours. Please try again in {wait}. For more help, email "
        "support@dreamlabs.co or ask on Discord."
    ),
    GatewayFaultReason.STORE_WRITE_FAILED: (
        "Your run didn't save this time. Please try again in {wait}. For more help, email support@dreamlabs.co or "
        "ask on Discord."
    ),
    GatewayFaultReason.CANNOT_SCALE: (
        "We couldn't get your model started, and that's on us. Please try again in {wait}. For more help, email "
        "support@dreamlabs.co or ask on Discord."
    ),
    GatewayFaultReason.SERVICE_UNAVAILABLE: (
        "Your model is taking a short break on our side. Please try again in {wait}. For more help, email "
        "support@dreamlabs.co or ask on Discord."
    ),
    GatewayFaultReason.CONNECTION_TIMED_OUT: (
        "The connection dropped before we could finish. Please try again in {wait}. For more help, email "
        "support@dreamlabs.co or ask on Discord."
    ),
}
