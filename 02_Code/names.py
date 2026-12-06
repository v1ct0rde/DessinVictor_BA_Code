"""Developer and publisher names: splitting name lists, name keys, playtest flag."""
import re
import unicodedata

# Fragments left over when a comma-separated list splits "Studio, Inc." into two names
LEGAL_TOKENS = {"inc", "llc", "ltd", "co", "co ltd", "corp", "limited", "gmbh", "srl", "s r l", "sa",
                "sas", "ab", "oy", "bv", "kk", "pty ltd", "llp", "plc", "s a", "ltda", "s l", "sl"}


def name_list(s, sep=","):
    """Names in a comma list, without legal-form fragments."""
    out = []
    for x in str(s).split(sep):
        x = x.strip()
        if x and re.sub(r"[^\w\s]", " ", x.lower()).strip() not in LEGAL_TOKENS:
            out.append(x)
    return out


def norm_key(name):
    """Case-, punctuation- and width-insensitive key: "Tuomo's Games" == "TUOMO’S GAMES"."""
    s = unicodedata.normalize("NFKC", str(name)).lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def keys(names):
    """Set of name keys of a comma list ("" / NaN -> empty set)."""
    if not isinstance(names, str):
        return frozenset()
    return frozenset(k for k in (norm_key(x) for x in name_list(names)) if k)


def primary_dev_key(developers):
    """First listed developer as a key; '' if none. Developers are identified by this key."""
    n = name_list(developers)
    return norm_key(n[0]) if n else ""


def is_playtest(name):
    return bool(re.search(r"(?i)\bplaytest\b", str(name)))
