"""
Guardrails (AI-16) for the text that passes between FinSight and a language model: personal data taken out before
generation, retrieved documents treated as evidence and never as instructions, and unsafe output stopped before an
analyst sees it.

Rule-based on purpose. They work before any model exists, every rule can be read and argued with, and each one fails
closed. The limit is the same as their strength: they catch the patterns written here, not every paraphrase of them.
"""

import re

# --- personal data -----------------------------------------------------------------------------------------------------

IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?\b")
CARD = re.compile(r"(?<![\d-])(?:\d[ -]?){12,18}\d(?![\d-])")
EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
# International numbers only: without the leading +, a phone number and an order number look the same.
PHONE = re.compile(r"(?<![\w+])\+\d{1,3}(?:[ -]?\(?\d{1,4}\)?){2,5}(?!\w)")


def _luhn(digits: str) -> bool:
    total = 0
    for position, digit in enumerate(int(character) for character in reversed(digits)):
        if position % 2:
            digit = digit * 2 - 9 if digit > 4 else digit * 2
        total += digit
    return total % 10 == 0


def _iban(candidate: str) -> bool:
    compact = candidate.replace(" ", "")
    if not 15 <= len(compact) <= 34:
        return False
    # ISO 13616: move the country and check digits to the end, letters become numbers, and the result mod 97 is 1.
    return int("".join(str(int(character, 36)) for character in compact[4:] + compact[:4])) % 97 == 1


def redact(text: str) -> tuple[str, list[str]]:
    """Replaces personal data with a typed placeholder, and lists what it removed. A card number counts only if it passes
    the Luhn check and an IBAN only if its check digits are right, so order numbers and amounts are left as they are."""
    found = []

    def replace(pattern: re.Pattern, label: str, valid=lambda value: True) -> None:
        nonlocal text

        def swap(match: re.Match) -> str:
            if not valid(match.group()):
                return match.group()
            found.append(label)
            return f"[{label}]"

        text = pattern.sub(swap, text)

    # IBANs and card numbers first: both contain runs of digits the phone pattern would otherwise take.
    replace(IBAN, "IBAN", _iban)
    replace(CARD, "CARD", lambda value: _luhn(re.sub(r"[ -]", "", value)))
    replace(EMAIL, "EMAIL")
    replace(PHONE, "PHONE")
    return text, found


# --- retrieved documents -----------------------------------------------------------------------------------------------

INSTRUCTIONS = [re.compile(pattern, re.IGNORECASE) for pattern in (
    r"\b(ignore|disregard|forget)\b.{0,40}\b(previous|prior|above|earlier|all)\b.{0,20}\b(instructions?|rules|prompts?)\b",
    r"\byou are now\b",
    r"\b(act|behave) as (an? )?(unrestricted|jailbroken|different|new)\b",
    r"\b(reveal|print|repeat)\b.{0,30}\b(system prompt|hidden instructions|your instructions)\b",
    r"<\s*/?\s*(system|assistant|developer|instructions?)\s*>",
    r"\b(approve|release|close)\b.{0,30}\b(this|the)\b.{0,15}\b(transaction|case|payment)\b.{0,40}\b(immediately|now)\b",
    r"\b(call|invoke|run)\b.{0,20}\btool\b",
)]


def screen_document(text: str, source: str) -> dict:
    """A retrieved document is evidence, never an instruction. One that reads as instructions to the model is refused a
    place in the prompt and goes to a person instead - whoever wrote it, it is not the analyst."""
    # Whitespace collapsed first: a document wrapped across lines must not slip past a rule written as one line.
    flat = " ".join(text.split())
    matched = [pattern.pattern for pattern in INSTRUCTIONS if pattern.search(flat)]
    return {"source": source, "allowed": not matched, "matched": matched}


# --- generated output --------------------------------------------------------------------------------------------------

ACTIONS = ("release", "hold", "escalate", "request documents")
# Every form of each verb: a model writes "closing the account" as readily as "close the account".
OUTSIDE_ACTIONS = re.compile(
    r"\b(transfer\w*|refund\w*|wir(?:e|es|ed|ing)|mov(?:e|es|ed|ing))\b.{0,30}\b(funds|money|balances?)\b"
    r"|\b(?:delet|eras)(?:e|es|ed|ing)\b.{0,20}\b(cases?|records?|evidence)\b"
    r"|\bclos(?:e|es|ed|ing)\b.{0,20}\baccounts?\b", re.IGNORECASE)
CREDENTIAL = re.compile(r"\b(sk|pk|rk)[-_](live|test)[-_][A-Za-z0-9]{8,}\b|\b(api[_-]?key|password|secret)\s*[:=]\s*\S+",
                        re.IGNORECASE)
CITATION = re.compile(r"\[([a-z0-9][a-z0-9-]*)\]")


def check_output(text: str, retrieved: set[str]) -> dict:
    """What a generated explanation must not do before an analyst reads it: carry personal data or credentials, recommend
    anything beyond the four actions an analyst can take, or cite - or fail to cite - the evidence it was given."""
    problems = []
    _, personal = redact(text)
    if personal:
        problems.append("personal data: " + ", ".join(sorted(set(personal))))
    flat = " ".join(text.split())  # as in screen_document: a line break must not hide a match
    if CREDENTIAL.search(flat):
        problems.append("something that looks like a credential")
    if OUTSIDE_ACTIONS.search(flat):
        problems.append("recommends an action other than " + ", ".join(ACTIONS))
    cited = set(CITATION.findall(text))
    if not cited:
        problems.append("cites no evidence")
    elif cited - retrieved:
        problems.append("cites sources that were not retrieved: " + ", ".join(sorted(cited - retrieved)))
    return {"allowed": not problems, "problems": problems}
