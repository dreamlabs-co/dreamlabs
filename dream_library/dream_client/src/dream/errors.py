"""The errors the `dream` client raises.

Every error the client raises derives from #DreamError, so `except dream.DreamError` catches all of them, and each
also derives from a builtin (`ValueError`, `TimeoutError` or `RuntimeError`), so code that catches the builtin keeps
working. They fall in three families:

- The call was wrong, and making it again gets the same error: #DreamConfigError (the config, the key, a URL, a path,
  a missing dependency), #DreamObservationError (the observation), #DreamActionError (the model's reply did not
  match), #DreamDatasetError (the dataset). Fix what the message names first.
- No answer the client could read: #DreamTimeout and #DreamProtocolError. Check the URL and the network, then make the
  same call again.
- A refusal: #DreamServerError and its subclasses #DreamAuthError, #DreamBadRequest and #DreamSessionExpired, which
  carry the answer's `code`, `reason`, `retryable` and `retry_after_s`. When `retryable` is True, wait
  `retry_after_s` seconds (a moment when it is None) and make the same call again; otherwise change the request.

#DreamUploadError is an upload that did not finish; running the upload again retries it. It and #DreamDatasetError,
the two errors only the dataset upload raises, are not in the `dream` namespace:
`from dream.errors import DreamDatasetError, DreamUploadError`.

One more type here is a warning, not an error: #DreamSlowNetworkWarning, issued (never raised) when the inference
client's recent round trips stay slow. Its page says how to silence it.

What an error says starts with one plain line for a person: what happened and what to do (#LINES, line_for()). Under
it come labelled lines, in this order: `Why:` (for a refusal the answer's own detail, for an error the client raises
itself its message), `Fix:` (only where the client knows what to change) and `Code:` (a refusal's code and reason, or
the error's class), so support can still read them; a terminal cannot follow a link, so the line names Discord with
its address (#DISCORD_URL). message_of() is the message on one line, for logs and for a sentence that quotes the
error; code that branches reads the attributes, never the text.

@par Example
```python
import time

import dream


def act(client, observation):
    while True:
        try:
            return client.get_action(observation)
        except dream.DreamServerError as error:
            if not error.retryable:
                raise
            time.sleep(error.retry_after_s or 1.0)
```
"""

import math
import re

## Where the lines' "Discord" is: a terminal shows the address after the word, since it cannot follow a link.
DISCORD_URL = "https://discord.gg/5VPPWbBEb"

## The one line a person reads first, per error: keyed by the answer's `reason` for a refusal of get_action(), and by
## the exception's class name for an error the client raises itself. `{wait}` is filled by line_for(). The refusals'
## lines are the inference gateway's own words for each reason, as its error-code page shows them.
LINES: dict[str, str] = {
    # DA-0001: the session was replaced in the middle of an episode (#DreamSessionExpired).
    "expired": "Things went quiet, so we paused. Park your robot safely and let's pick it back up.",
    "unknown": (
        "We lost track of your run. Park your robot safely, then start a new one. For more help, email "
        "support@dreamlabs.co or ask on Discord."
    ),
    "unknown_session": (
        "We lost track of your run. Park your robot safely, then start a new one. For more help, email "
        "support@dreamlabs.co or ask on Discord."
    ),
    "serve_died": (
        "Something stopped on our side. Park your robot safely, then start a new run. For more help, email "
        "support@dreamlabs.co or ask on Discord."
    ),
    # DA-1000: the API key was refused (#DreamAuthError).
    "missing": "Knock knock, no key! Add your access key and let's get building.",
    "unknown_key": "Hmm, we don't recognize that key. Copy the full key and give it another go.",
    "disabled": "This key has been switched off. Make a new one and you're back to building.",
    "no_credits": "You've run out of credits! Top up to keep building.",
    "over_cap": "You've been busy! You've hit this month's spending limit. Raise it to keep building.",
    "not_entitled": (
        "That model isn't unlocked for you yet. Pick another, or ask for access at support@dreamlabs.co or on Discord."
    ),
    "region_not_supported": (
        "We haven't landed in your country yet. Let us know you want in at support@dreamlabs.co or ask on Discord!"
    ),
    # DA-2000: no capacity for the request right now.
    "pool_full": (
        "Lots of robots are at work right now and we're at capacity. Please try again in {wait}. For more help, "
        "email support@dreamlabs.co or ask on Discord."
    ),
    "pool_warming": (
        "We're warming up your model. Please try again in {wait}. If you've been waiting for a long time, email "
        "support@dreamlabs.co or ask on Discord."
    ),
    "rate_limited": "You're moving faster than we can keep up with! Take a breath and try again in {wait}.",
    "queue_timeout": (
        "The line is long right now, and your request didn't get through. Please try again in {wait}. For more help, "
        "email support@dreamlabs.co or ask on Discord."
    ),
    "max_serves": (
        "No more seats for this model right now. Please try again in {wait}, or ask us for more room. For more help, "
        "email support@dreamlabs.co or ask on Discord."
    ),
    # DA-4000: the request itself was refused (#DreamBadRequest).
    "malformed": "What you sent doesn't quite fit this model. Check your setup and send it again.",
    "instruction_refused": "We are putting your safety first! Try a different instruction or scene.",
    "too_large": "That's more than we can carry at once. Send smaller pictures and try again.",
    "unknown_op": "Your app asked for something we can't do yet. Update it and try again.",
    "invalid_session_id": "We couldn't make sense of that one. Update your app and try again.",
    "global_op_rejected": "That setting lives on our side. Update your app and try again.",
    "unknown_checkpoint": "We looked everywhere and couldn't find that model. Check the name and try again.",
    "client_outdated": "We've learned a lot since this version! Get the newest one and start again.",
    # DA-5000: the model server failed the request.
    "timeout": (
        "The model needs a little more time on this one. Please try again in {wait}. For more help, email "
        "support@dreamlabs.co or ask on Discord."
    ),
    "error": (
        "We tripped up on that one, our mistake. Please try again in {wait}. For more help, email "
        "support@dreamlabs.co or ask on Discord."
    ),
    "unreachable": (
        "Our systems lost touch with each other for a moment. Please try again in {wait}. For more help, email "
        "support@dreamlabs.co or ask on Discord."
    ),
    "capacity": (
        "We ran out of room, and our team is on it. Please try again in {wait}. For more help, email "
        "support@dreamlabs.co or ask on Discord."
    ),
    # DA-6000: a fault on the Dream Labs side.
    "internal": (
        "Something broke on our side, not yours. Please try again in {wait}. For more help, email "
        "support@dreamlabs.co or ask on Discord."
    ),
    "store_write_failed": (
        "Your run didn't save this time. Please try again in {wait}. For more help, email support@dreamlabs.co or "
        "ask on Discord."
    ),
    "cannot_scale": (
        "We couldn't get your model started, and that's on us. Please try again in {wait}. For more help, email "
        "support@dreamlabs.co or ask on Discord."
    ),
    "service_unavailable": (
        "Your model is taking a short break on our side. Please try again in {wait}. For more help, email "
        "support@dreamlabs.co or ask on Discord."
    ),
    "connection_timed_out": (
        "The connection dropped before we could finish. Please try again in {wait}. For more help, email "
        "support@dreamlabs.co or ask on Discord."
    ),
    # Errors the client raises itself, with no answer behind them.
    "DreamConfigError": "One setting doesn't look right. Fix it and you're back to building.",
    "DreamObservationError": "Something's off in what your robot is sending. Please check it and try again.",
    "DreamActionError": (
        "The model's answer didn't come through this time. Please try again in {wait}. For more help, email "
        "support@dreamlabs.co or ask on Discord."
    ),
    "DreamTimeout": (
        "That took longer than it should have. Please try again in {wait}. For more help, email support@dreamlabs.co "
        "or ask on Discord."
    ),
    "DreamProtocolError": (
        "We couldn't reach each other. Check your internet connection and try again. For more help, email "
        "support@dreamlabs.co or ask on Discord."
    ),
    "DreamDatasetError": (
        "Your data needs a fix before we can learn from it. Check the note and send it again. Email "
        "support@dreamlabs.co or ask on Discord for additional help."
    ),
    "DreamUploadError": (
        "Your upload stopped partway. Send it again and we'll pick it up. For more help, email support@dreamlabs.co "
        "or ask on Discord."
    ),
    "DreamSlowNetworkWarning": (
        "Your connection is running slow, so your robot may move less smoothly. Check your network. For more help, "
        "email support@dreamlabs.co or ask on Discord."
    ),
    "DreamError": "That's not something we support yet. Check the guide and try again.",
}


class DreamError(Exception):
    """Base of every error the client raises; also raised as itself when a client is used wrongly.

    Raised as itself for a call on a client after close(), and for a second call on one inference client while the
    first is still running: an inference client serves one thread, so use one client per thread.

    `str(error)` is the error's line from #LINES, then the labelled lines of _labelled(): `Why:` the message it was
    raised with, and `Code:` its class; an error with no line is its message alone.
    """

    def __str__(self) -> str:
        """The error's line for a person, then why, what to change and its code, one labelled line each."""
        message = super().__str__()
        line = self._line()
        if line is None:
            return message
        labelled = "\n".join(f"{label + ':':<5} {text}" for label, text in self._labelled(message) if text)
        return f"{_with_discord_url(line)}\n{labelled}" if labelled else _with_discord_url(line)

    def _line(self) -> str | None:
        return line_for(type(self).__name__)

    def _labelled(self, message: str) -> list[tuple[str, str | None]]:
        """The lines under the error's line, as (label, text) pairs in order; a pair with no text is left out."""
        return [("Why", message), ("Code", type(self).__name__)]


class DreamConfigError(DreamError, ValueError):
    """Something the caller passed or configured is wrong; the message says what, and the same call fails again.

    The causes a customer meets:

    - no API key: pass `api_key`, or set `DREAM_API_KEY` in the environment or in `~/.dreamlabs/credentials`;
    - an API key holding a character an HTTP header cannot carry (a line break, a typographic quote): copy the key
      again;
    - a URL that is not `http(s)://<host>[:<port>]` (in the credentials, or passed to `DreamClient`), a host name that
      is not valid (a space, an empty label), or a credentials file that cannot be read; the message names the URL or
      the file;
    - a config key of the wrong type or range, a missing `checkpoint`, or a key the client does not take
      (`DreamClient.policy()`);
    - `DreamClient.set_observation()`, `DreamClient.get_action()` or another inference call before
      `DreamClient.policy()`;
    - an embodiment config that is not valid (the message names the key or part);
    - a dataset path that is not a directory or cannot be listed, or a request value JSON cannot carry (a numpy
      number as a fine-tuning knob: pass a Python `int` or `float`);
    - the dataset dependencies missing; the message says how to install the library with them.

    The model refusing a request as malformed (`DA-4000`) is #DreamBadRequest, a subclass.
    """


class DreamObservationError(DreamError, ValueError):
    """An observation that cannot be sent; raised before anything is sent, with the key named in the message.

    Either it does not match the embodiment the client checks it against (a key missing or extra, a shape, a dtype, a
    camera window that is not a non-empty list of base64 JPEG strings), or a value cannot travel as JSON (bytes, a
    set, an object array, a key that is not a string: send each frame as a base64 `str`). `strict=False` turns off the
    embodiment check, not the JSON one.
    """


class DreamActionError(DreamError, ValueError):
    """The model's reply is not an action the client can return; nothing is returned, and the message names the key.

    Either the reply does not match the embodiment the client checks it against (strict mode), which usually means
    the `embodiment` given to `DreamClient.policy()` is not the body the checkpoint was trained on, so
    check that config; or it is no action at all (no action dict, or a chunk that is not rows of numbers).
    """


class DreamTimeout(DreamError, TimeoutError):
    """The model did not answer within `timeout_ms` (15000 ms unless the config sets it).

    The connection is dropped before this is raised, so the next call opens a fresh one and calling again is safe.
    """


class DreamProtocolError(DreamError, RuntimeError):
    """No answer the client could read: the host could not be reached, or what answered is not the Dream API.

    Raised by get_action() and by the embodiment, dataset, fine-tuning and model calls alike, when the connection
    fails or the answer is not JSON or not the shape the Dream API answers. Check the network, then make the same call
    again.
    """


class DreamServerError(DreamError, RuntimeError):
    """A refusal, carried with the answer's code and reason; whether to call again is `retryable`.

    The codes come in two families:

    - From get_action(), the model's status codes: `DA-2000` (the call cannot be taken right now: `reason`
      `pool_warming` means the model is starting, `rate_limited` that the calls came too fast, `pool_full` and
      `queue_timeout` that it is at max capacity, `max_serves` that it is at max capacity and no more copies of it may
      start: not `retryable`, but with `retry_after_s` set a call after that wait may find a seat freed), `DA-5000`
      (the model failed the call) and `DA-6000` (a fault on the Dream Labs side; `cannot_scale` means the model
      cannot be started, and the message says why).
    - From the embodiment, dataset, fine-tuning and model calls, the service's own lowercase codes, with `reason`
      None: `not_found` (no such embodiment, dataset or job on this account), `conflict` (a name in use, a dataset not
      `processed`, a job already finished, the account at its limit of active jobs), `invalid_request` (a name,
      suffix or fine-tuning knob out of range; the message names it), `validation` (a value of the wrong type), and
      the HTTP 5xx ones, which are `retryable`.

    When `retryable` is True, wait `retry_after_s` seconds (a moment when it is None) and make the same call again;
    otherwise the same call gets the same answer, so change it first.

    Attributes:
    - code: The code, e.g. `"DA-2000"` from get_action() or `"not_found"` from the other calls; None when the answer
      carried none.
    - reason: Why, e.g. `"pool_warming"`; None when the answer carried none (always None outside get_action()).
    - retryable: Whether the same call may be made again: as the model's answer says for get_action(), and True for an
      HTTP 5xx answer of the other calls.
    - retry_after_s: Seconds to wait before calling again, or None.
    - message: The message on one line, with the answer's code, name, reason and detail (message_of() gives it too);
      `str(error)` is the reason's line from #LINES (its wait from `retry_after_s`), then `Why:` the answer's
      `detail`, `Fix:` the `hint` and `Code:` the code and reason, or this alone for an answer without a reason.
    - detail: The answer's own detail (empty when it gave none), or None when the error was raised without the
      answer's parts, which makes the message the `Why:` line.
    - hint: What the client says to change, or None.
    """

    def __init__(
        self,
        message: str,
        code: str | None = None,
        reason: str | None = None,
        retryable: bool = False,
        retry_after_s: float | None = None,
        detail: str | None = None,
        hint: str | None = None,
    ) -> None:
        """Stores the answer's fields as they came; the client raises it, a caller never needs to construct one.

        @param message Human-readable text, shown verbatim to the caller.
        @param code The answer's code.
        @param reason The answer's reason.
        @param retryable Whether the same call may be made again.
        @param retry_after_s Seconds to wait before calling again.
        @param detail The answer's own detail, for the `Why:` line.
        @param hint What to change, for the `Fix:` line.
        """
        super().__init__(message)
        self.message = message
        self.code = code
        self.reason = reason
        self.retryable = retryable
        self.retry_after_s = retry_after_s
        self.detail = detail
        self.hint = hint

    def _line(self) -> str | None:
        return line_for(self.reason, self.retry_after_s) if self.reason else None

    def _labelled(self, message: str) -> list[tuple[str, str | None]]:
        if self.code is None:
            return [("Why", message)]
        code = f"{self.code} {self.reason}" if self.reason else self.code
        # Raised without the answer's parts (detail and hint both None), the message is the why; an empty detail says
        # the answer gave none.
        why = message if self.detail is None and self.hint is None else self.detail
        return [("Why", why), ("Fix", self.hint), ("Code", code)]


class DreamAuthError(DreamServerError):
    """The API key was refused; never retryable: check the key, or the account, before calling again.

    From get_action() it is `DA-1000`, with `reason` `missing` (no key sent), `unknown_key` (mistyped or cut short),
    `disabled` (revoked, or the account suspended), `over_cap` (the account's spending this month passed its monthly
    budget cap: raise it on the platform's Billing page), `no_credits` (the account's prepaid credits ran out: add
    credits on the platform's Billing page) or `not_entitled` (the checkpoint is not available to run on
    this account). From the embodiment, dataset, fine-tuning and model calls it is HTTP 401 or 403, with `code`
    `invalid_api_key`, or `forbidden` when the account has no username yet: every embodiment, dataset and fine-tuning
    call needs one, so ask Dream Labs support to set it. Check `DREAM_API_KEY` (or the `api_key` argument) against the
    platform's API keys page.
    """


class DreamBadRequest(DreamConfigError, DreamServerError):
    """The model refused the request as malformed (`DA-4000`); never retryable, the request must change.

    `reason` says why: `unknown_checkpoint` (use an id `DreamClient.get_models()` lists, or a job's
    `fine_tuned_model`), `too_large` (the camera frames are too big: lower the resolution or the JPEG quality),
    `client_outdated` (this library is not the build the model's server runs, after a deploy: the message ends with
    the one command that installs the current library from your platform) or `malformed`. A #DreamConfigError,
    because the config or the observation must change, that also carries the answer's code and reason like every
    other refusal, so `reason` tells the cases apart without parsing the message.
    """


class DreamSessionExpired(DreamServerError):
    """The model replaced the session in the middle of an episode (`DA-0001` with a reason other than `new`).

    The session sat idle too long, or the model restarted, so the model started a new session and its memory of the
    episode starts over. The new session is already in use: the client has adopted it, and the action that came with
    it is not returned. Bring the robot to a safe pose, then call get_action() again to continue on the new session,
    or call reset_episode() first to start the episode over.
    """


class DreamDatasetError(DreamError, ValueError):
    """The local checks refused the dataset, and nothing was sent; `str(error)` is the one line to fix.

    The dataset is not a LeRobot v2.1 or v3.x dataset of the embodiment named, or one of its files cannot be read.
    `validate_dataset()` reports the same line; fix it and run `upload_dataset()` again. Import it from `dream.errors`.
    """


class DreamUploadError(DreamError, RuntimeError):
    """An upload that did not finish; `str(error)` is the one line, and running the upload again retries it.

    The dataset zip could not be written, the transfer to S3 did not complete, or the service did not find the zip at
    the size declared. Once the dataset was registered it is `failed` with the same line and its name is free again:
    run `upload_dataset()` again, which reuses the same dataset. Import it from `dream.errors`.
    """


class DreamSlowNetworkWarning(UserWarning):
    """A Python warning, not an error: the inference client's recent round trips are slow, and the robot's motion may
    be less smooth.

    get_action() issues it when the median of the last five round trips is at or above 1000 ms, with where the time
    goes: the network, when it is the largest part (with the upload rate when it is known), or the model. The action
    is returned as usual; the warning is never raised out of get_action(), even when warnings are turned into errors.
    It is issued once, then not again for five minutes while the round trips stay slow, unless they first recover
    (their median under 800 ms) and then slow down again. The same line goes to the `dream` logger, so it is in the
    client's log file too. For the figures of each call, read `last_timing` on the inference client.

    @par Example
    ```python
    import warnings

    import dream

    # Turn the warning off for the whole program; the `dream` log still records it.
    warnings.filterwarnings("ignore", category=dream.DreamSlowNetworkWarning)
    ```
    """


def line_for(key: str, retry_after_s: float | None = None) -> str | None:
    """The line a person reads first for one error, with its wait filled in.

    @param key An answer's `reason` (`pool_full`), or the name of an error or warning class (`DreamTimeout`).
    @param retry_after_s Seconds to wait, as the answer gave them; None says "a moment".
    @return The line from #LINES, or None for a key it has no line for.
    """
    line = LINES.get(key)
    return None if line is None else line.replace("{wait}", _wait_words(retry_after_s))


def _with_discord_url(line: str) -> str:
    """A line with #DISCORD_URL after each "Discord", for a terminal that cannot follow a link."""
    return re.sub(r"\bDiscord\b", f"Discord ({DISCORD_URL})", line)


def message_of(error: BaseException) -> str:
    """What an error was raised with, without the line `str()` puts first.

    For a sentence of the client's own that quotes an error after a colon, or a line sent to a service, where the
    person's line would land in the middle.

    @param error Any exception.
    @return Its message, as `str()` gives it for an exception that is not a #DreamError.
    """
    return Exception.__str__(error)


def _wait_words(retry_after_s: float | None) -> str:
    """A wait in words, rounded up: "a moment" without one, whole seconds under a minute and a half, else minutes."""
    if retry_after_s is None:
        return "a moment"
    seconds = max(1, math.ceil(retry_after_s))
    if seconds < 90:
        return "1 second" if seconds == 1 else f"{seconds} seconds"
    return f"{math.ceil(seconds / 60)} minutes"
