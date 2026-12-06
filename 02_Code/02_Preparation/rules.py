"""Classification rules for the analysis table. Pure functions on plain inputs.

Self-publishing (Appendix Table A1):
  name matching   exact_self / self_empty_publisher / normalized_self / fuzzy_self / co_published / third_party
  own label       a 'third party' publisher that, at the release date, had not released a game by another
                  developer is the developer's own label (main definition; broad: all releases of the publisher)
AI disclosure: keyword classification of the disclosure text. Categories: primary tag and primary genre.
"""
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from names import keys, name_list  # noqa: E402
from settings import CFG  # noqa: E402

P = CFG["publishing"]
SELF_CLASSES = {"exact_self", "normalized_self", "fuzzy_self", "self_empty_publisher", "exclusive_label"}

# --- name matching ----------------------------------------------------------------------------------
GENERIC_WORDS = (r"studios?|games?|gaming|gamer|entertainment|interactive|software|digital|productions?|"
                 r"publishing|publishers?|media|team|labs?|works|ltd|llc|inc|co|corp|corporation|gmbh|"
                 r"s\.?r\.?l|limited|company|group|the|international|global")
GLUED = r"(studios?|games?|gamer)$"                       # suffix glued to the name ("PinkPeachStudio")
CJK = r"(开发商|发行商|工作室|游戏|有限公司|株式会社|ゲームズ)"


def norm(name):
    """Name without capitalization, punctuation, generic words and trailing digits."""
    s = re.sub(CJK, " ", str(name).lower())
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(rf"\b({GENERIC_WORDS})\b", " ", s)
    s = " ".join(re.sub(GLUED, "", t) or t for t in s.split())
    return re.sub(r"\d+$", "", re.sub(r"\s+", " ", s).strip()).strip()


def split_names(s):
    return [x.strip() for x in str(s).split(",") if x.strip()]


def same_studio(d, p):
    """Similarity of two normalized names (0-100); a common beginning of >= 5 characters counts as 100."""
    if not d or not p:
        return 0.0
    if len(min(d, p, key=len)) >= P["prefix_min_chars"] and (d.startswith(p) or p.startswith(d)):
        return 100.0
    return max(fuzz.ratio(d, p), fuzz.token_set_ratio(d, p) if min(len(d), len(p)) >= P["prefix_min_chars"] else 0)


def classify_names(dev, pub):
    """exact_self / normalized_self / fuzzy_self / co_published (developer is one of several publishers) / third_party."""
    devs, pubs = split_names(dev), split_names(pub)
    if set(pubs) <= set(devs):
        return "exact_self"
    nd = [norm(d) for d in devs]
    scores = [max(same_studio(d, norm(p)) for d in nd) for p in pubs]
    if all(norm(p) in nd and norm(p) for p in pubs):
        return "normalized_self"
    if min(scores) >= P["fuzzy_threshold"]:
        return "fuzzy_self"
    if max(scores) >= P["fuzzy_threshold"]:
        return "co_published"
    return "third_party"


def pub_class_strict(dev, pub):
    """Name matching only. An empty publisher with a developer counts as self-published."""
    if not name_list(dev):
        return "missing_developer"
    if not name_list(pub):
        return "self_empty_publisher"
    return classify_names(",".join(name_list(dev)), ",".join(name_list(pub)))


def apply_own_label(strict_class, pub, own_labels):
    """Own-label rule on top of name matching. If only some of several publishers are own labels: co-published."""
    if strict_class != "third_party" or not own_labels:
        return strict_class
    own = keys(pub) & own_labels
    if not own:
        return strict_class
    return "exclusive_label" if own == keys(pub) else "co_published"


def own_labels_broad(devs, pubs):
    """Broad definition: publishers whose games (all years, later ones included) all share a developer."""
    common, n = {}, Counter()
    for d, p in zip(devs, pubs):
        dk = keys(d)
        if not dk:
            continue
        for pk in keys(p):
            common[pk] = dk if pk not in common else common[pk] & dk
            n[pk] += 1
    return {k for k, v in common.items() if v}


def own_labels_at_release(devs, pubs, releases, history):
    """Main definition. For each game: the set of its publishers that are the developer's own label at its
    release date, i.e. publishers without earlier releases or whose earlier releases all share a developer
    with this game. Only strictly earlier releases count (no look-ahead; same-day releases do not judge
    each other). history: mask of games that count as earlier releases (not playtests)."""
    rows = defaultdict(list)
    for i, (d, p, r, h) in enumerate(zip(devs, pubs, releases, history)):
        dk = keys(d)
        if pd.isna(r) or not dk:
            continue
        for pk in keys(p):
            rows[pk].append((r, i, dk, h))
    result = [set() for _ in range(len(devs))]
    for pk, games in rows.items():
        games.sort(key=lambda x: x[0])
        inter, j = None, 0          # developers common to all earlier games (None = no earlier game)
        while j < len(games):
            same = [g for g in games[j:] if g[0] == games[j][0]]
            for _, i, dk, _ in same:
                if inter is None or inter & dk:
                    result[i].add(pk)
            for _, _, dk, h in same:
                if h:
                    inter = set(dk) if inter is None else inter & dk
            j += len(same)
    return result


def is_self(pub_class):
    return np.nan if pub_class == "missing_developer" else float(pub_class in SELF_CLASSES)


def publisher_counts(pubs):
    c = Counter()
    for p in pubs:
        c.update(keys(p))
    return c


def large_threshold(counts, top):
    """Smallest release count among the largest `top` share of publishers."""
    s = pd.Series(counts, dtype=float).sort_values(ascending=False)
    return int(s.iloc[max(int(round(len(s) * top)) - 1, 0)]) if len(s) else 0


def publisher_size(pub, counts):
    return max((counts.get(k, 0) for k in keys(pub)), default=0)


def in_house_group(pub_class, size, threshold):
    """Same publishing group (e.g. Ubisoft Toronto -> Ubisoft): names match without being identical, or the
    developer is one of several publishers, and the publisher is large."""
    return pub_class in ("normalized_self", "fuzzy_self", "co_published") and size >= threshold


# --- developers ---------------------------------------------------------------------------------------
def prior_counts(dev_keys, releases, history):
    """Number of strictly earlier releases by the same developer (same-day releases do not count)."""
    df = pd.DataFrame({"k": list(dev_keys), "r": pd.to_datetime(pd.Series(list(releases))), "h": list(history)})
    out = np.full(len(df), np.nan)
    hist = df[df.h & df.r.notna() & (df.k != "")]
    dates = {k: np.sort(g.r.to_numpy()) for k, g in hist.groupby("k")}
    for i, (k, r) in enumerate(zip(df.k, df.r)):
        if k and pd.notna(r):
            out[i] = np.searchsorted(dates.get(k, np.array([], dtype="datetime64[ns]")), r.to_datetime64(), "left")
    return out


# --- AI disclosure --------------------------------------------------------------------------------------
# Keyword rules on the lower-cased disclosure text (English plus common Chinese/Japanese terms).
AI_RULES = {
    "ai_art": r"\b(art|artworks?|arts|images?|imagery|visuals?|graphics?|illustrations?|illustrated|sprites?|"
              r"textures?|portraits?|backgrounds?|icons?|concept art|concepts?|cgs?|2d|3d|drawings?|pictures?|"
              r"paintings?|character designs?|midjourney|stable diffusion|dall-?e)\b|美术|图像|图片|立绘|插画|背景|イラスト|画像",
    "ai_audio": r"\b(voices?|voiced|voice-?overs?|music|soundtracks?|sounds?|audio|sfx|tts|"
                r"text-to-speech|speech|songs?|vocals?|narrat(?:or|ors|ion|ed))\b|配音|音乐|音效|语音|音声|音楽|ボイス",
    "ai_text_writing": r"\b(texts?|dialogu?es?|dialogs?|writing|written|wrote|write|writes|scripts?|copywriting|lore|"
                       r"descriptions?|subtitles?|screenplay|chatgpt|gpt)\b|文本|文案|テキスト|シナリオ",
    "ai_code": r"\b(code|coding|programming|programmers?|scripting|functions?|copilot)\b|代码|编程|プログラム",
    "ai_translation": r"\b(translat\w*|locali[sz]\w*)\b|翻译|翻訳",
}
# Store and marketing assets are cut out first, so "store capsule art" does not count as development-side art.
STORE_SPAN = re.compile(
    r"\b(capsules?|key|header|banner|thumbnail|store|storefront|steam page|library|marketing|promotional|promo)\b"
    r"[^.,;:!?]{0,30}?\b(art|artworks?|images?|imagery|assets?|graphics?|visuals?|materials?|pictures?|"
    r"illustrations?|icons?)\b"
    r"|\b(capsules?|key art|trailers?|marketing|promotional|promo|advertis\w*|banners?|thumbnails?|header images?)\b"
    r"|宣传\w*|宣伝\w*|商店图")


def ai_flags(text, disclosed):
    """Development-side AI flags of one disclosure (NaN if the page was not checked, False without disclosure)."""
    if pd.isna(disclosed):
        return {k: np.nan for k in AI_RULES}
    if not disclosed:
        return {k: False for k in AI_RULES}
    t = str(text or "").lower()
    rest = STORE_SPAN.sub(" ", t).replace("text-to-speech", " tts ").replace("text to speech", " tts ")
    return {k: bool(re.search(p, rest)) for k, p in AI_RULES.items()}


def ai_dev_side(flags, disclosed):
    """Disclosed and at least one of art / audio / text / code / translation."""
    if pd.isna(disclosed):
        return np.nan
    return bool(disclosed) and any(bool(flags.get(f)) for f in CFG["ai"]["dev_flags"])


# --- categories -------------------------------------------------------------------------------------------
def split_list(s):
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return []
    return [x.strip() for x in re.split(r"[,|]", str(s)) if x.strip()]


def primary_genre(genres, tags):
    """The content genre that ranks highest in the vote-ordered user tags (Steam lists genres alphabetically).
    Without a tag match: first content genre; 'Indie only' if the game has only meta genres; else 'Other'."""
    g = split_list(genres)
    if not g:
        return np.nan
    content = [x for x in g if x in CFG["categories"]["content_genres"]]
    lower = {x.lower(): x for x in content}
    for t in split_list(tags):
        if t.lower() in lower:
            return lower[t.lower()]
    if content:
        return content[0]
    return "Indie only" if all(x in CFG["categories"]["meta"] for x in g) else "Other"


def primary_tag(tags):
    """Most-voted user tag other than Indie / Early Access / Free to Play; NaN without tags."""
    meta = {m.lower() for m in CFG["categories"]["meta"]}
    for t in split_list(tags):
        if t.lower() not in meta:
            return t
    return np.nan


def top_tags(primary_tags, n):
    return [t for t, _ in Counter(x for x in primary_tags if isinstance(x, str)).most_common(n)]


def price_bin(price):
    if pd.isna(price):
        return np.nan
    e, lab = CFG["price_bins"]["edges"], CFG["price_bins"]["labels"]
    return str(pd.cut([price], e, labels=lab, right=False)[0])


def quarter(ts):
    return f"{ts.year}Q{(ts.month - 1) // 3 + 1}" if pd.notna(ts) else np.nan
