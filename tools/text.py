"""Conservative cleanup for already spoken-form text. Keep the checkpoint's expression markup."""
import re
import unicodedata

CONTROL = re.compile(
    r"\[(?:mundane|nervous|tender|angry|excited|stern|sad|contemplative|surprised|joyful)\]"
    r"|<(?:pause|sigh|gasp|laugh|giggle|sob|scoff|growl|um|gulp)>|\(\(\([^()\n]{1,80}\)\)\)", re.I)
URL = re.compile(r"(?:https?://|www\.)[a-z0-9./%:#?&=+_~@!$'*,-]+", re.I | re.ASCII)


def clean(text):
    skipped = []

    def skip(match):
        skipped.append(match.group())
        return " "

    chars = []
    for c in URL.sub(skip, text):
        if c.isspace():
            chars.append(" ")
        elif (unicodedata.category(c)[0] in "CS" or c in "\ufe0e\ufe0f\u20e3\ufffd") and c not in "<>":
            skipped.append(c)
            chars.append(" ")
        else:
            chars.append(c)
    return " ".join("".join(chars).split()), skipped
