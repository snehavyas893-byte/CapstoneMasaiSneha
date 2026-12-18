"""Output guardrails: mask personal data and remove links outside an allow-list."""
import re

ALLOWED_DOMAINS = {"zomato.com", "www.zomato.com"}
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")
CARD = re.compile(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)")
PHONE = re.compile(r"(?<!\d)(?:\+91[ -]?)?\d{10}(?!\d)")
URL = re.compile(r"https?://[^\s)]+|www\.[^\s)]+")


def _link(match):
    host = re.sub(r"^https?://", "", match.group(0)).split("/")[0].lower()
    return match.group(0) if host in ALLOWED_DOMAINS else "[link removed]"


def mask_output(text):
    text = EMAIL.sub("[email hidden]", text)
    text = CARD.sub("[card hidden]", text)
    text = PHONE.sub("[phone hidden]", text)
    return URL.sub(_link, text)
