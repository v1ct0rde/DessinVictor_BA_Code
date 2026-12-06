"""Steam store endpoints and their parsers (all public, no API key).

  store page         store.steampowered.com/app/<appid>/        user tags, AI disclosure
  appdetails         store.steampowered.com/api/appdetails      metadata of games released after the base dataset
  review histogram   store.steampowered.com/appreviewhistogram/  monthly positive / negative reviews
  store search       store.steampowered.com/search/results/      newest games (candidates for appdetails)
"""
import re

import pandas as pd
from bs4 import BeautifulSoup

STOREPAGE_URL = "https://store.steampowered.com/app/{appid}/"
STOREPAGE_PARAMS = {"l": "english", "cc": "us"}
APPDETAILS_URL = "https://store.steampowered.com/api/appdetails"
HISTOGRAM_URL = "https://store.steampowered.com/appreviewhistogram/{appid}"
HISTOGRAM_PARAMS = {"l": "english", "review_score_preference": 0}
SEARCH_URL = "https://store.steampowered.com/search/results/"
PAGE_SIZE = 100

# Age gates are passed with these cookies; pages are requested in English with US prices.
AGE_COOKIES = {"birthtime": "631152001", "lastagecheckage": "1-January-1990",
               "wants_mature_content": "1", "mature_content": "1", "Steam_Language": "english"}


# --- store page ------------------------------------------------------------------------------------
AI_HEADING = re.compile(r"AI Generated Content", re.I)
BOILERPLATE = re.compile(r"The developers describe how their game uses AI Generated Content like this:?", re.I)
THIRD_PARTY = re.compile(r"Connects to 3rd-Party Service for AI Content Generation:?", re.I)


def storepage_throttled(body):
    return len(body) < 2000


def page_status(html):
    if 'id="app_agegate"' in html or "agegate_birthday_selector" in html or "/agecheck/" in html[:5000]:
        return "age_gate"
    if 'class="apphub_AppName"' not in html and 'id="appHubAppName"' not in html:
        return "not_app_page"   # redirected to the store front: adult-only, removed, region-locked or unlisted
    return "ok"


def parse_storepage(appid, html):
    """Extracted variables of one store page:
    <div id="game_area_content_descriptors"> <h2>AI Generated Content Disclosure</h2> <p>..</p> <p><i>TEXT</i></p>"""
    soup = BeautifulSoup(html, "lxml")
    out = {"appid": appid, "page_status": page_status(html),
           "raw_string_hit": "AI Generated Content Disclosure" in html}
    name = soup.select_one("#appHubAppName, .apphub_AppName")
    out["page_name"] = name.get_text(strip=True) if name else None
    ai_text, ai_service, ai_found, mature_found = None, None, False, False
    for h2 in soup.find_all("h2"):
        title = h2.get_text(" ", strip=True)
        if AI_HEADING.search(title):
            ai_found = True
            section = h2.parent
            # live generation is flagged by a separate "Connects to 3rd-Party Service ..." line
            for p in section.find_all("p"):
                if THIRD_PARTY.search(p.get_text(" ", strip=True)):
                    ai_service = THIRD_PARTY.sub("", p.get_text(" ", strip=True)).strip(" :") or "unnamed"
                    p.decompose()
            parts = [s for s in section.stripped_strings if s != title]
            ai_text = BOILERPLATE.sub("", " ".join(parts)).strip()
        elif "Mature Content Description" in title:
            mature_found = True
    out.update({"has_ai_disclosure": ai_found, "ai_disclosure_text": ai_text, "ai_text_len": len(ai_text or ""),
                "ai_live_service": ai_service, "has_mature_section": mature_found})
    devs = {}
    for row in soup.select(".dev_row"):
        label = row.select_one(".subtitle")
        if label:
            devs[label.get_text(strip=True).rstrip(":").lower()] = "|".join(a.get_text(strip=True) for a in row.select("a"))
    out["page_developer"] = devs.get("developer")
    out["page_publisher"] = devs.get("publisher")
    out["user_tags"] = "|".join(a.get_text(strip=True) for a in soup.select("a.app_tag"))   # in vote order
    return out


# --- appdetails ------------------------------------------------------------------------------------
def appdetails_throttled(body):
    return body.strip() in ("", "null")


def parse_appdetails(appid, payload):
    entry = payload.get(str(appid), {})
    if not entry.get("success"):
        return {"appid": appid, "success": False}
    d = entry["data"]
    rel, price, cd = d.get("release_date") or {}, d.get("price_overview") or {}, d.get("content_descriptors") or {}
    return {
        "appid": appid, "success": True, "type": d.get("type"), "name": d.get("name"),
        "developers": "|".join(d.get("developers") or []),
        "publishers": "|".join(p for p in (d.get("publishers") or []) if p),
        "coming_soon": rel.get("coming_soon"), "release_date": rel.get("date"),
        "genres": "|".join(g["description"] for g in d.get("genres") or []),
        "categories": "|".join(c["description"] for c in d.get("categories") or []),
        "is_free": d.get("is_free"), "price_usd": (price.get("initial") or 0) / 100 if price else None,
        "recommendations": (d.get("recommendations") or {}).get("total"),
        "content_descriptor_ids": "|".join(map(str, cd.get("ids") or [])),
    }


# --- review histogram --------------------------------------------------------------------------------
def histogram_rows(appid, results):
    """One row per month; a game without reviews keeps one zero row (no date) so it counts as fetched."""
    roll, rt = results.get("rollups") or [], results.get("rollup_type")
    if not roll:
        return [{"appid": appid, "date": pd.NaT, "n": 0, "up": 0, "down": 0, "rollup_type": rt}]
    return [{"appid": appid, "date": pd.to_datetime(r["date"], unit="s"),
             "n": r["recommendations_up"] + r["recommendations_down"],
             "up": r["recommendations_up"], "down": r["recommendations_down"], "rollup_type": rt} for r in roll]


# --- store search --------------------------------------------------------------------------------------
def search_params(start):
    return {"query": "", "start": start, "count": PAGE_SIZE, "sort_by": "Released_DESC", "category1": 998,
            "infinite": 1, "l": "english", "cc": "us"}


def search_throttled(body):
    return not body.strip() or '"success":1' not in body.replace(" ", "")


def parse_search_page(html):
    soup = BeautifulSoup(html, "lxml")
    rows = []
    for a in soup.select("a.search_result_row"):
        if a.get("data-ds-bundleid") or a.get("data-ds-packageid"):
            continue
        appid = a.get("data-ds-appid")
        if not appid or "," in appid:
            continue
        title, rel = a.select_one("span.title"), a.select_one("div.search_released")
        rows.append({"appid": int(appid), "name": title.get_text(strip=True) if title else None,
                     "released": rel.get_text(strip=True) if rel else None})
    return rows
