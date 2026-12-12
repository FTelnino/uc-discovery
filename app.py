"""Urban Company — Voice of Customer explorer.

Run:  python3 -m streamlit run app.py
Data: all_reviews.csv (columns text, rating, source) built by combine_reviews.py

Every review is tagged with themes by keyword/phrase matching (English + common
Hinglish). Tags are a fast first pass, not ground truth — always read the quotes.
"""
import html
import json
import os
import math
import re
from collections import Counter

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "all_reviews.csv")

ORANGE = "#F15A29"
INK = "#1F2933"
MUTED = "#6B7280"
SENTIMENT_COLORS = {"Negative": ORANGE, "Neutral": "#C5CCD3", "Positive": "#2C7A7B"}
SOURCE_COLORS = {"Play Store": ORANGE, "App Store": "#334E68", "YouTube": "#9AA5B1"}

# ---------------------------------------------------------------------------
# Research questions and the themes that answer them
# ---------------------------------------------------------------------------
QUESTIONS = {
    1: "What do customers expect after the service is complete?",
    2: "How do they decide a home service is needed?",
    3: "Who do they turn to when they need the same service again?",
    "4a": "Why do customers rebook? (what 4–5★ store reviews say)",
    "4b": "Why don't customers rebook? (what 1–2★ store reviews say)",
    5: "What do they do outside the app (local providers, WhatsApp, neighbours)?",
    6: "What separates returners from non-returners in their own words?",
    7: "How do patterns differ by service category or city?",
    8: "What unmet needs appear consistently?",
}

# kind: complaint (feeds the complaint chart) | behaviour (journey signal) | positive
# Patterns are regex fragments; ASCII ones get word boundaries automatically.
THEMES = {
    "No-show & delays": dict(kind="complaint", q=[], p=[
        r"no[- ]?show", r"did(?:n'?t| not) (?:show|come|turn up|arrive)\w*",
        r"never (?:came|showed|turned up|arrived)", r"not (?:turn(?:ed)? up|arrived?)",
        r"late", r"delay\w*", r"wait(?:ed|ing)",
        r"(?:professional|technician|beautician|banda|didi|koi) n(?:a)?h?i aa?y[ae]"]),
    "Cancellations": dict(kind="complaint", q=[4], p=[r"cancel+\w*", r"reschedul\w*"]),
    "Updates & communication": dict(kind="complaint", q=[1], p=[
        r"no updates?", r"updates?", r"notif\w*", r"no (?:call|message|sms|info\w*)",
        r"(?:did(?:n'?t| not)|never) (?:inform|call|update|notify)\w*",
        r"track\w*", r"not reachable", r"unreachable"]),
    "Work quality": dict(kind="complaint", q=[1, 4], p=[
        r"poor (?:quality|service|work|job)", r"bad (?:service|work|job|quality)",
        r"not (?:properly|clean(?:ed)?)", r"incomplete", r"partial\w*", r"damag\w*",
        r"broken", r"unprofessional", r"not satisf\w*", r"half[- ]done",
        r"shoddy", r"sloppy", r"careless"]),
    "Professional behaviour": dict(kind="complaint", q=[4], p=[
        r"rude\w*", r"misbehav\w*", r"attitude", r"argu\w*", r"pressur\w*",
        r"forc(?:ed|ing) (?:me|us)", r"threat\w*", r"abus\w*"]),
    "Upselling & extra charges": dict(kind="complaint", q=[4], p=[
        r"upsell\w*", r"extra (?:charge|money|cost|amount)\w*", r"hidden (?:charge|cost|fee)\w*",
        r"additional (?:charge|cost)\w*", r"(?:spare|parts?) (?:cost|charge|price)\w*",
        r"visit(?:ing)? charge\w*", r"inspection (?:charge|fee)\w*"]),
    "Price & value": dict(kind="complaint", q=[4], p=[
        r"pric(?:e|es|ey|ing)", r"expensive", r"costly", r"overpriced", r"over[- ]?charg\w*",
        r"rates?", r"too (?:high|much)", r"mah?e?n?ga", r"commission",
        r"value for money", r"not worth"]),
    "Refunds, warranty & rework": dict(kind="complaint", q=[1, 8], p=[
        r"refund\w*", r"warrant\w*", r"guarantee\w*", r"replacement", r"re-?do\w*",
        r"re-?work", r"free (?:service|visit|replacement)", r"claim\w*", r"money back"]),
    "Customer support": dict(kind="complaint", q=[4, 8], p=[
        r"customer (?:support|care|service)", r"support", r"help ?line", r"chat ?bots?", r"bots?",
        r"ai chat", r"no ?(?:one|body) (?:responds?|answers?|helps?|cares?)", r"no response",
        r"call ?back", r"escalat\w*", r"tickets?", r"complain\w*"]),
    "Trust, fraud & safety": dict(kind="complaint", q=[4], p=[
        r"fraud\w*", r"scam\w*", r"cheat\w*", r"theft", r"thie(?:f|ves)", r"stol(?:e|en)", r"fake",
        r"loot\w*", r"lut\w*", r"unsafe", r"safety", r"harass\w*", r"dhokh?a", r"chor\w*",
        "धोखा", "लूट"]),
    "Slots & availability": dict(kind="complaint", q=[8], p=[
        r"(?<!support )(?<!care )(?<!agent )(?<!customer service )(?:not available|unavailable)",
        r"slots?", r"not serviceable",
        r"(?:my|our|this) (?:area|city|locality)", r"expand\w*", r"pin ?code",
        r"no professionals?"]),
    "App & payment issues": dict(kind="complaint", q=[8], p=[
        r"app (?:is )?(?:not working|crash\w*|hang\w*|slow)", r"crash\w*", r"bugs?", r"glitch\w*",
        r"log ?in", r"otp", r"payment (?:fail\w*|stuck|issue\w*|problem\w*|not \w+|gateway|error)",
        r"(?:money|amount|paisa|payment) (?:got |was |is )?(?:deducted|debited|cut|kat\w*)",
        r"double (?:charged|payment|deduct\w*)", r"wallet", r"uc credits?",
        r"not opening", r"error"]),
    "Won't use again": dict(kind="complaint", q=[4, 6], p=[
        r"never (?:again|use|book|recommend)\w*", r"never (?:\w+ ){1,2}(?:re)?book\w*",
        r"(?:won'?t|will not|would not|wouldn'?t) (?:use|book|recommend)\w*",
        r"uninstall\w*", r"delet(?:e|ed|ing) (?:the |this )?app", r"stop(?:ped)? using",
        r"last time", r"switch(?:ed|ing)? to", r"not recommend\w*", r"kabhi (?:nahi|nhi|mat)",
        r"avoid\w*"]),
    "Feature & service requests": dict(kind="behaviour", q=[8], p=[
        r"please (?:add|start|include|introduce|provide|launch|bring)",
        r"(?:should|must|could) (?:add|include|introduce|provide|have)", r"wish",
        r"would (?:be (?:great|nice|good)|love|like)", r"option (?:to|for)",
        r"do you (?:also )?(?:have|provide)", r"kindly (?:add|start)", r"features?"]),
    "Trigger: something broke": dict(kind="behaviour", q=[2], p=[
        r"not working", r"stopped working", r"break ?down", r"leak\w*", r"repair\w*", r"fix\w*",
        r"kharab", r"kaam nahi kar\w*", r"(?:not|no) cooling", r"chok(?:e|ed|ing)", r"blocked",
        r"short circuit", r"tripp\w*"]),
    "Trigger: routine & upkeep": dict(kind="behaviour", q=[2], p=[
        r"regular(?:ly)?", r"every (?:month|week|year|\d+ (?:months|weeks))", r"monthly",
        r"annual\w*", r"routine", r"maintenance", r"servicing", r"filters?", r"amc",
        r"before (?:summer|winter|monsoon)", r"deep clean\w*"]),
    "Trigger: occasions & life events": dict(kind="behaviour", q=[2], p=[
        r"wedding", r"shaadi", r"(?<!third )(?<!third-)party", r"functions?", r"festiv\w*", r"diwali", r"guests?",
        r"bridal", r"special occasions?",r"shift(?:ed|ing) (?:house|home)", r"new (?:house|home|flat)"]),
    "Same professional again": dict(kind="behaviour", q=[3, 6], p=[
        r"same (?:professional|person|partner|guy|lady|technician|beautician|girl|didi|bhaiya|expert)",
        r"(?:favou?rite) (?:professional|beautician|technician)",
        r"request(?:ed)? (?:him|her|the same)", r"(?:his|her) number",
        r"book(?:ed)? (?:him|her) again", r"rebook\w*"]),
    "Repeat use of the app": dict(kind="behaviour", q=[3, 4, 6], p=[
        r"every ?time (?:i|we) (?:book|use|order|call|need)\w*", r"always (?:book|use|go|choose|prefer)\w*", r"regular (?:customer|user)",
        r"loyal\w*", r"(?:been|am) using (?:it |this |uc |urban company )?(?:for|since)",
        r"using (?:it |this |uc |urban company )?for (?:years|\d+ years|many years)",
        r"(?:used|booked|ordered|availed) (?:\w+ ){0,2}(?:many|multiple|several) times", r"again and again",
        r"(?:book|use|order)(?:ed|ing)? (?:it |them |uc |urban company )?again",
        r"will (?:definitely )?(?:book|use) again", r"repeat (?:customer|user|booking|order)s?",
        r"multiple times",
        r"(?:2nd|second|third|3rd|\d+th) time", r"old customer", r"since \d{4}"]),
    "Local & off-app alternatives": dict(kind="behaviour", q=[5], p=[
        r"local (?:\w+ )?(?:guy|person|vendor|shop|technician|plumber|electrician|salon|parlou?r|"
        r"service|mechanic|provider|people|maid)s?", r"locally", r"outside (?:the )?app",
        r"(?:off|outside) (?:the )?platform", r"(?:hire|hired|call|called|book|booked) (?:\w+ )?directly",
        r"whats ?app", r"neighbou?rs?",
        r"society", r"(?:my|our) (?:own|regular) (?:guy|person|maid|plumber|electrician|technician|beautician)",
        r"bahar se", r"offline", r"just ?dial", r"(?:other|another) (?:app|platform|company)",
        r"no ?broker", r"housejoy", r"snabbit", r"pronto", r"yes ?madam"]),
    "Pro offers direct / cash deal": dict(kind="behaviour", q=[5], p=[
        r"personal (?:number|contact|no)", r"(?:pay|paid|in) cash", r"cash",
        r"without (?:the )?app", r"(?:call|contact) (?:me |him |her )?directly",
        r"give (?:you )?(?:my|his|her) number", r"book (?:me )?directly"]),
    "Praise & satisfaction": dict(kind="positive", q=[4], p=[
        r"good", r"great", r"excellent", r"nice", r"awesome", r"amazing", r"perfect",
        r"satisf(?:ied|action|actory)", r"happy", r"thank\w*", r"best", r"polite", r"lov(?:e|ed|ing)",
        r"helpful", r"on time", r"punctual", r"ac+h+a", r"badh?iya", r"mast", "बढ़िया", "अच्छा"]),
}

CATEGORIES = {
    "AC & appliances": [r"ac", r"a\.c\.?", r"air ?condition\w*", r"fridge", r"refrigerator",
                        r"washing machine", r"geyser", r"microwave", r"chimney", r"appliances?"],
    "Water purifier": [r"ro", r"water purifier", r"purifier", r"tds", r"native"],
    "Cleaning & house help": [r"clean\w*", r"bathroom", r"sofa", r"instahelp", r"maid",
                              r"house ?help", r"utensils?", r"dish\w*"],
    "Salon, spa & beauty": [r"salon", r"wax\w*", r"facial", r"make ?up", r"beautician", r"threading",
                            r"hair ?cut", r"massage", r"spa", r"pedicure", r"manicure", r"bridal", r"parlou?r"],
    "Plumbing, electrical & carpentry": [r"plumb\w*", r"electrician", r"electrical", r"carpent\w*",
                                         r"wiring", r"tap", r"switch(?:board)?", r"fan", r"drill\w*"],
    "Pest control": [r"pest\w*", r"cockroach\w*", r"termite\w*", r"bed ?bugs?"],
    "Painting": [r"paint\w*", r"waterproof\w*"],
    "Smart locks & products": [r"smart lock", r"locks?"],
}

CITIES = {
    "Bengaluru": [r"bangalore", r"bengaluru", r"blr"], "Delhi NCR": [r"delhi", r"gurgaon", r"gurugram",
                                                                    r"noida", r"ncr", r"faridabad"],
    "Mumbai": [r"mumbai", r"bombay", r"thane", r"navi mumbai"], "Pune": [r"pune"],
    "Hyderabad": [r"hyderabad"], "Chennai": [r"chennai"], "Kolkata": [r"kolkata", r"calcutta"],
    "Ahmedabad": [r"ahmedabad"], "Jaipur": [r"jaipur"], "Lucknow": [r"lucknow"],
    "Chandigarh": [r"chandigarh"],
}

# YouTube comments written by service professionals (not customers)
PARTNER_PATTERNS = [r"join(?:ing)?", r"as a partner", r"partners? (?:ki|ka|ke|ko)",
                    r"(?:id|account) (?:block|band|deactivat)\w*", r"salary", r"earn\w*", r"income",
                    r"kama(?:i|te|ta|na)", r"training", r"uniform", r"vacanc\w*", r"hiring",
                    r"naukri", "पार्टनर", "जॉब"]

POS_WORDS = [r"good", r"great", r"nice", r"best", r"excellent", r"awesome", r"love\w*", r"helpful",
             r"thanks?", r"thank you", r"satisfied", r"amazing", r"perfect", r"ac+h+a", r"badh?iya",
             r"mast", r"shandar", "बढ़िया", "अच्छा"]
NEG_WORDS = [r"worst", r"bad", r"poor", r"fraud\w*", r"scam\w*", r"cheat\w*", r"loot\w*", r"lut\w*",
             r"pathetic", r"terrible", r"horrible", r"waste", r"useless", r"rude", r"never",
             r"disappoint\w*", r"bekar", r"bakwas", r"ghatiya", r"kharab", r"chor\w*", r"loss",
             "बेकार", "घटिया", "धोखा"]

STOPWORDS = set("""
a about above after again against all also am an and any are as at be because been before being below
between both but by can could did do does doing don down during each even ever every few for from further
get got had has have having he her here hers him his how i if in into is it its itself just let like
made make many me more most my no nor not now of off on once one only or other our out over own same
she should so some such than that the their them then there these they this those through to too
under until up us very was we were what when where which while who whom why will with would you your
yours dont didnt doesnt cant wont im ive isnt wasnt also really much still even get got go going
urban company app uc service services urbanclap please sir bro bhai ji video videos thanks thank
hai hain ho hota hoti tha thi the nahi nhi na kya kar karo karna kiya kiye ki ka ke ko se me mein mai
main bhi aur ye yeh wo woh toh to par pe hi ek koi kuch sab jo ab
""".split())


def _compile(patterns):
    parts = [rf"\b(?:{p})\b" if p.isascii() else f"(?:{p})" for p in patterns]
    return re.compile("|".join(parts), re.IGNORECASE)


for _spec in THEMES.values():
    _spec["rx"] = _compile(_spec["p"])
CATEGORY_RX = {k: _compile(v) for k, v in CATEGORIES.items()}
CITY_RX = {k: _compile(v) for k, v in CITIES.items()}
PARTNER_RX, POS_RX, NEG_RX = _compile(PARTNER_PATTERNS), _compile(POS_WORDS), _compile(NEG_WORDS)
THEME_NAMES = list(THEMES)
COMPLAINT_THEMES = [t for t in THEME_NAMES if THEMES[t]["kind"] == "complaint"]


def first_match(text_series, rx_map, default):
    out = pd.Series(default, index=text_series.index, dtype="object")
    for name in reversed(list(rx_map)):  # reversed so the first-listed match wins
        out = out.mask(text_series.str.contains(rx_map[name]), name)
    return out


@st.cache_data(show_spinner="Tagging reviews…")
def load_data(path, _mtime):
    df = pd.read_csv(path)
    df = df.dropna(subset=["text"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"] != ""].reset_index(drop=True)
    if "rating" not in df:
        df["rating"] = pd.NA
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce").astype("Int64")
    src = df.get("source", pd.Series("Unknown", index=df.index)).fillna("Unknown").astype(str)
    df["channel"] = src.where(~src.str.startswith("YouTube"), "YouTube")
    df["video"] = src.str.extract(r"^YouTube: (.*) \(https?://[^)]+\)\s*$")[0]
    df["url"] = src.str.extract(r"\((https?://[^)]+)\)\s*$")[0]

    text = df["text"]
    for name, spec in THEMES.items():
        df[name] = text.str.contains(spec["rx"])
    df["n_themes"] = df[THEME_NAMES].sum(axis=1)

    rated = df["rating"].notna()
    r = df["rating"].fillna(0).astype(int)
    pos, neg = text.str.count(POS_RX), text.str.count(NEG_RX)
    df["sentiment"] = np.select(
        [rated & (r >= 4), rated & (r == 3), rated & (r <= 2), pos > neg, neg > pos],
        ["Positive", "Neutral", "Negative", "Positive", "Negative"], "Neutral")
    df["sentiment_basis"] = np.where(rated, "Star rating", "Keyword estimate")
    df["rating_label"] = np.where(rated, r.astype(str) + " ★", "Unrated")

    df["partner_voice"] = (df["channel"] == "YouTube") & text.str.contains(PARTNER_RX)
    df["category"] = first_match(text, CATEGORY_RX, "Not mentioned")
    df["city"] = first_match(text, CITY_RX, "Not mentioned")

    repeat = df["Repeat use of the app"] | df["Same professional again"]
    churn = df["Won't use again"]
    df["segment"] = np.select([repeat & ~churn, churn & ~repeat, repeat & churn],
                              ["Returner", "Non-returner", "Lapsed regular"], "No signal")
    return df


# ---------------------------------------------------------------------------
# Presentation helpers
# ---------------------------------------------------------------------------
CSS = f"""
<style>
.block-container {{padding-top: 2rem; max-width: 1250px;}}
.uc-header {{background: linear-gradient(90deg, {ORANGE} 0%, #F7834F 100%); color: #fff;
  border-radius: 14px; padding: 22px 26px; margin-bottom: 18px;}}
.uc-header h1 {{color:#fff; font-size: 1.75rem; margin: 0 0 4px; padding: 0;}}
.uc-header p {{color:#FFF1EA; margin: 0; font-size: .95rem;}}
div[data-testid="stMetric"] {{background:#fff; border:1px solid #EEE7E3; border-left:4px solid {ORANGE};
  border-radius:10px; padding:12px 16px;}}
div[data-testid="stMetricLabel"] p {{color:{MUTED}; font-size:.85rem;}}
.qcard {{border:1px solid #ECE6E2; border-left:4px solid {ORANGE}; border-radius:10px;
  padding:12px 14px; margin:0 0 10px; background:#fff; line-height:1.5; color:{INK};}}
.qcard.pos {{border-left-color:{SENTIMENT_COLORS['Positive']};}}
.qcard.neu {{border-left-color:#C5CCD3;}}
.qmeta {{font-size:12px; color:{MUTED}; margin-top:8px;}}
.qmeta a {{color:{ORANGE}; text-decoration:none;}}
.chip {{display:inline-block; padding:1px 9px; border-radius:999px; background:#FDEBE4; color:#B8401C;
  font-size:11.5px; margin-right:6px;}}
.qcard mark {{background:#FDDCCD; color:inherit; padding:0 2px; border-radius:3px;}}
.note {{font-size:.85rem; color:{MUTED};}}
.thin {{display:inline-block; font-size:11px; padding:1px 8px; border-radius:999px;
  background:#F3F4F6; color:{MUTED}; margin-left:6px;}}
</style>
"""


def style_fig(fig, height=None):
    fig.update_layout(template="plotly_white", font=dict(family="Inter, system-ui, sans-serif", color=INK),
                      margin=dict(l=10, r=10, t=30, b=10), legend_title_text="",
                      hoverlabel=dict(bgcolor="white"))
    if height:
        fig.update_layout(height=height)
    return fig


def highlight(text, rx):
    if rx is None:
        return html.escape(text)
    out, last = [], 0
    for m in rx.finditer(text):
        out.append(html.escape(text[last:m.start()]))
        out.append(f"<mark>{html.escape(m.group(0))}</mark>")
        last = m.end()
    out.append(html.escape(text[last:]))
    return "".join(out)


def pick_quotes(frame, n):
    """Prefer substantive quotes and rotate across sources so one channel doesn't dominate."""
    if frame.empty:
        return frame
    f = frame.copy()
    length = f["text"].str.len()
    f["_score"] = length.clip(upper=450) + np.where(length.between(50, 700), 300, 0)
    f["_rank"] = f.groupby("channel")["_score"].rank(ascending=False, method="first")
    return f.sort_values(["_rank", "_score"], ascending=[True, False]).head(n)


def quote_card(row, rx=None):
    text = row.text if len(row.text) <= 700 else row.text[:700].rsplit(" ", 1)[0] + " …"
    cls = {"Positive": "pos", "Neutral": "neu"}.get(row.sentiment, "")
    stars = ("★" * int(row.rating) + "☆" * (5 - int(row.rating))) if pd.notna(row.rating) else "No rating"
    meta = [f'<span class="chip">{html.escape(row.channel)}</span>', stars,
            f" · {row.sentiment}" + (" (est.)" if row.sentiment_basis == "Keyword estimate" else "")]
    if pd.notna(row.url):
        title = html.escape(str(row.video)[:70]) if pd.notna(row.video) else "video"
        meta.append(f' · <a href="{html.escape(row.url)}" target="_blank">{title} ↗</a>')
    return f'<div class="qcard {cls}">{highlight(text, rx)}<div class="qmeta">{"".join(meta)}</div></div>'


def show_quotes(frame, n, rx=None, empty_msg="No matching quotes for the current filters."):
    q = pick_quotes(frame, n)
    if q.empty:
        st.caption(empty_msg)
        return
    st.markdown("".join(quote_card(r, rx) for r in q.itertuples()), unsafe_allow_html=True)


def theme_share_table(frame, themes):
    n = max(len(frame), 1)
    counts = frame[themes].sum().astype(int)
    return (pd.DataFrame({"theme": themes, "count": counts.values, "share": counts.values / n * 100})
            .sort_values("count", ascending=True))


def evidence_tag(count):
    return '<span class="thin">thin evidence</span>' if count < 10 else ""


REBOOK_PHRASES = {  # keyword phrases for Q4a: what 4-5 star reviewers praise (approximate, not engine themes)
    "Quality of the work": r"(?:good|excellent|great|nice|best|amazing|superb|perfect|wonderful|well)\W+(?:work|job|cleaning|result|done|quality)|work(?:ed)? (?:well|perfectly)|clean(?:ed)? (?:well|nicely|properly)|quality|neat|thorough",
    "Service Professional behaviour": r"well[- ]?(?:mannered|trained|behaved)|polite|courteous|respectful|professional|friendly|humble|cooperative|knowledgeable|skilled|experienced",
    "On time and quick": r"on[- ]?time|punctual|timely|quick(?:ly)?|prompt|fast",
    "Easy and convenient": r"easy|convenient|hassle|user[- ]friendly|smooth|doorstep|at home",
    "Would recommend": r"recommend",
    "Trust and safety": r"trust\w*|safe|reliable|verified|honest|dependable",
}


SUPPORT_REASONS = {  # inside "Customer support" complaints (Q4b); keyword groups, approximate
    "Chatbot only, no human": r"chat ?bots?|\bai\b|\bbots?\b|\bria\b|automated|\bhuman\b|real person|helpline|help line|(?:no|not|cannot|can't|unable to|hard to|difficult to)[^.]{0,40}(?:contact|reach|connect|number|talk|speak)|hang\w* up|hung up",
    "No response or no fix": r"no response|no reply|not respon\w+|didn.?t respon\w+|no one (?:responds?|answers?|helps?|cares?|is reachable)|unresolved|not resolved|no resolution|no solution|no help|zero support|no support|non ?existent|ignor\w+|no action|call ?back|not reachable|unreachable|still waiting|no update",
    "Refund or money not returned": r"refund|money (?:deducted|not|got|was)|deducted|not (?:received|returned)|cashback|compensat\w+|charged",
}


ROOT_CAUSES = ["Cancellations", "No-show & delays", "Work quality", "Professional behaviour", "Upselling & extra charges",
               "Price & value", "Trust, fraud & safety", "Slots & availability", "Updates & communication",
               "App & payment issues"]
ROOT_OUTCOMES = ["Customer support", "Refunds, warranty & rework"]


def root_cause_weights(frame):
    """Each review counts once. Customer support and refunds are what went wrong afterwards, so a review that
    also names a root cause goes to that cause (split equally if it names several). Only reviews with no other
    problem named stay under support-only / refund-only; reviews with no theme are 'No theme matched'."""
    R = frame[ROOT_CAUSES].to_numpy(dtype=float)
    O = frame[ROOT_OUTCOMES].to_numpy(dtype=float)
    W = np.zeros((len(frame), len(ROOT_CAUSES) + 3))
    for i in range(len(frame)):
        if R[i].sum() > 0:
            W[i, :len(ROOT_CAUSES)] = R[i] / R[i].sum()
        elif O[i].sum() > 0:
            W[i, len(ROOT_CAUSES):len(ROOT_CAUSES) + 2] = O[i] / O[i].sum()
        else:
            W[i, -1] = 1
    names = ROOT_CAUSES + ["Support only (no other problem named)", "Refund only (no other problem named)",
                           "No theme matched"]
    return W, names


def sign_test_p(a, b):
    """Two-sided exact sign test on rows that carry only one of two themes (a vs b)."""
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


TOKEN_RX = re.compile(r"[a-z][a-z']{2,}")
PHRASE_JUNK = set("a an the and or to of is it i my me for in on this that was with be are at as so but "
                  "they them their you your we our he she his her its by from".split())


@st.cache_data
def keyword_counts(texts, mode, top_n):
    c = Counter()
    for t in texts:
        toks = [w.strip("'") for w in TOKEN_RX.findall(t.lower())]
        if mode == "Words":
            c.update(w for w in toks if w not in STOPWORDS and len(w) > 2)
        else:
            c.update(f"{a} {b}" for a, b in zip(toks, toks[1:])
                     if a not in PHRASE_JUNK and b not in PHRASE_JUNK
                     and not (a in STOPWORDS and b in STOPWORDS) and a != b)
    return pd.DataFrame(c.most_common(top_n), columns=["term", "count"])


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Bias correction, opportunity sizing and confidence
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STORE_FILE = os.path.join(BASE_DIR, "store_ratings.json")
CHANNELS = ["Play Store", "App Store", "YouTube"]
# "Won't use again" is the outcome we size against, so it is not itself an opportunity
IMPACT_THEMES = [t for t in COMPLAINT_THEMES if t != "Won't use again"]
SHRINK_M = 15  # pseudo-count pulling small themes toward the average (avoids 2-of-3 = 67% flukes)
IMPACT_COLORS = {"High": ORANGE, "Medium": "#F7A27F", "Low": "#9AA5B1"}
CONF_COLORS = {"High": "#2C7A7B", "Medium": "#F7A27F", "Low": "#9AA5B1"}

FALSE_POSITIVE_FIXES = [
    ("No-show & delays", "“samajh nhi aaya” (= didn't understand) matched “nhi aaya” (= didn't come)",
     "Hinglish no-show phrase now needs a subject: “professional / technician / didi nahi aaya”"),
    ("Trigger: occasions & life events", "“third-party”, “both parties” matched “party”; “multiple occasions” matched “occasion”",
     "Exclude “third party”; only singular “party” and “special occasion” count"),
    ("Repeat use of the app", "“repeated complaints”, “many times I raised an issue”, “no service for 2 years” read as loyalty",
     "Require usage context: “repeat customer”, “booked … many times”, “using UC for 5 years”, “every time I book”"),
    ("Local & off-app alternatives", "“contact support directly” counted as going off-app",
     "“directly” only counts after hire / call / book"),
    ("Slots & availability", "“customer support not available” counted as no service in the area",
     "Ignore “not available” right after support / care / agent"),
    ("App & payment issues", "Any “payment” mention (e.g. “additional payment”) tagged as a payment bug",
     "Only failures, deductions, double charges, wallet / credits"),
    ("Won't use again", "“never gonna rebook again” was missed", "Added “never … (re)book”"),
    ("All themes (YouTube)", "Comments from UC service professionals (joining, earnings, ID blocks) mixed with customers",
     "Detected by keyword, excluded by default via the sidebar toggle"),
]


@st.cache_data
def load_store_ratings(path, _mtime):
    with open(path) as f:
        return json.load(f)


def population_star_share(store):
    hist = store["play_store"]["histogram"]
    total = sum(hist.values())
    return {int(k): v / total for k, v in hist.items()}


def star_weights(frame, pop_share):
    """Weight each rated review so each store's star mix matches the store-wide rating histogram.

    Apple publishes no histogram, so the Play Store histogram is used for both stores
    (their averages are near-identical: see store_ratings.json)."""
    w = pd.Series(1.0, index=frame.index)
    if not pop_share:
        return w
    pop = pd.Series(pop_share)
    for ch in ("Play Store", "App Store"):
        m = (frame["channel"] == ch) & frame["rating"].notna()
        if not m.any():
            continue
        stars = frame.loc[m, "rating"].astype(int)
        sample = stars.value_counts(normalize=True)
        p = pop.reindex(sample.index).fillna(0)
        w.loc[m] = stars.map(p / p.sum() / sample).values
    return w


def estimate_table(frame, themes, weights, yt_weight):
    """Per-theme mention rates: raw, star-reweighted, and source-blended."""
    rows = []
    app = frame[frame["channel"].isin(["Play Store", "App Store"])]
    for t in themes:
        r = {"theme": t, "raw_pooled": frame[t].mean() * 100,
             "raw_app": app[t].mean() * 100 if len(app) else np.nan}
        rw = []
        for ch in CHANNELS:
            part = frame[frame["channel"] == ch]
            r[f"raw_{ch}"] = part[t].mean() * 100 if len(part) else np.nan
            if ch != "YouTube" and len(part):
                wt = weights.loc[part.index]
                r[f"rw_{ch}"] = (part[t] * wt).sum() / wt.sum() * 100
                rw.append(r[f"rw_{ch}"])
        app_est = np.mean(rw) if rw else np.nan
        yt = r.get("raw_YouTube", np.nan)
        if np.isnan(app_est):
            r["est"] = yt
        elif np.isnan(yt):
            r["est"] = app_est
        else:
            r["est"] = (1 - yt_weight) * app_est + yt_weight * yt
        r["rw_app"] = app_est
        rows.append(r)
    return pd.DataFrame(rows)


def impact_table(frame, themes):
    """Proxy for impact on repeat booking: how much more often a theme co-occurs with
    'won't use again' language than the average complaint does (shrunk for small n)."""
    complaints = frame[frame[themes].any(axis=1)]
    base = complaints["Won't use again"].mean() if len(complaints) else 0
    rated = complaints[complaints["rating"].notna()]
    base1 = (rated["rating"] == 1).mean() if len(rated) else 0
    rows = []
    for t in themes:
        sub = frame[frame[t]]
        n, k = len(sub), int(sub["Won't use again"].sum())
        lift = ((k + SHRINK_M * base) / (n + SHRINK_M)) / base if base else np.nan
        rs = sub[sub["rating"].notna()]
        lift1 = (((rs["rating"] == 1).sum() + SHRINK_M * base1) / (len(rs) + SHRINK_M)) / base1 if base1 else np.nan
        level = "High" if lift >= 1.5 else "Medium" if lift >= 0.9 else "Low"
        rows.append({"theme": t, "n": n, "churn_mentions": k, "lift": lift, "one_star_lift": lift1,
                     "avg_rating": rs["rating"].mean() if len(rs) else np.nan, "impact": level})
    return pd.DataFrame(rows), base


def confidence_table(frame, themes):
    """High = ≥30 mentions in ≥2 sources; Medium = ≥10 mentions and (≥2 sources or ≥30);
    Low otherwise. A source 'counts' when it has ≥5 mentions and ≥1% of its rows."""
    rows = []
    for t in themes:
        r = {"theme": t, "n": int(frame[t].sum())}
        present = []
        for ch in CHANNELS:
            part = frame[frame["channel"] == ch]
            cnt = int(part[t].sum()) if len(part) else 0
            rate = cnt / len(part) * 100 if len(part) else 0
            r[ch] = cnt
            r[f"{ch} %"] = rate
            if cnt >= 5 and rate >= 1:
                present.append(ch)
        r["sources"] = len(present)
        r["seen_in"] = ", ".join(present) if present else "—"
        n = r["n"]
        r["confidence"] = ("High" if n >= 30 and len(present) >= 2 else
                           "Medium" if n >= 10 and (len(present) >= 2 or n >= 30) else "Low")
        rows.append(r)
    return pd.DataFrame(rows)


def csv_date_range(path, col):
    try:
        d = pd.to_datetime(pd.read_csv(path, usecols=[col])[col], errors="coerce", utc=True).dropna()
        return f"{d.min():%d %b %Y} – {d.max():%d %b %Y}" if len(d) else "—"
    except Exception:
        return "—"


st.set_page_config(page_title="UC Voice of Customer", page_icon="🧰", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

if not os.path.exists(DATA_FILE):
    st.error("all_reviews.csv not found. Run `python3 combine_reviews.py` first.")
    st.stop()

data = load_data(DATA_FILE, os.path.getmtime(DATA_FILE))

# ---- Sidebar filters ------------------------------------------------------
with st.sidebar:
    st.markdown(f"<h3 style='color:{ORANGE};margin-bottom:0'>Filters</h3>", unsafe_allow_html=True)
    channel_opts = [c for c in ["Play Store", "App Store", "YouTube"] if c in set(data["channel"])]
    channel_opts += sorted(set(data["channel"]) - set(channel_opts))
    sel_channels = st.multiselect("Source", channel_opts, default=channel_opts)
    rating_opts = ["5 ★", "4 ★", "3 ★", "2 ★", "1 ★", "Unrated"]
    sel_ratings = st.multiselect("Rating", rating_opts, default=rating_opts,
                                 help="YouTube comments have no star rating — they appear as 'Unrated'.")
    excl_partner = st.toggle("Exclude service-provider comments", value=True,
                             help="Many YouTube comments are from UC professionals (joining, earnings, ID "
                                  "blocks), not customers. Detected by keywords.")
    st.markdown("**Estimation settings**")
    yt_weight = st.slider(
        "YouTube weight in blended estimates (%)", 0, 100, 33, 1,
        help="Opportunity sizing blends star-reweighted app-store rates with YouTube rates. "
             "33% gives each of the three sources an equal voice. YouTube comments come from a "
             "different context (people browsing videos, not people who just had a bad booking).") / 100
    st.caption("Opportunity sizing, bias and method tabs use all sources and ratings; "
               "only the service-provider toggle applies there.")
    st.divider()
    st.caption(f"{len(data):,} rows loaded from all_reviews.csv")
    with st.expander("How tagging works"):
        st.markdown(
            "- Each row is matched against keyword/phrase lists (English + common Hinglish) for "
            f"{len(THEMES)} themes. A row can carry several themes.\n"
            "- **Sentiment**: star rating where available (4–5 positive, 3 neutral, 1–2 negative); "
            "YouTube uses a keyword estimate, marked *(est.)*.\n"
            "- **Returner** = mentions repeat use / same professional; **Non-returner** = says they won't "
            "use again; **Lapsed regular** = both.\n"
            "- Category and city come from the first keyword match in the text; most reviews mention neither.\n"
            "- Keyword matching misses sarcasm and negation (\"not good\" can count as praise). "
            "Read quotes before drawing conclusions.")

df = data[data["channel"].isin(sel_channels) & data["rating_label"].isin(sel_ratings)]
if excl_partner:
    df = df[~df["partner_voice"]]
if df.empty:
    st.warning("No reviews match these filters.")
    st.stop()

n_total = len(df)
st.markdown(
    f"""<div class="uc-header"><h1>Urban Company · Voice of Customer</h1>
    <p>{n_total:,} reviews and comments from {", ".join(sel_channels)} — tagged against
    {len(THEMES)} themes to answer 8 discovery questions.</p></div>""", unsafe_allow_html=True)

# ---- Shared estimates (sidebar source/rating filters intentionally NOT applied) ----
cust = data[~data["partner_voice"]] if excl_partner else data
store = load_store_ratings(STORE_FILE, os.path.getmtime(STORE_FILE)) if os.path.exists(STORE_FILE) else None
pop_share = population_star_share(store) if store else None
weights = star_weights(cust, pop_share)
est = estimate_table(cust, IMPACT_THEMES, weights, yt_weight)
imp, churn_base = impact_table(cust, IMPACT_THEMES)
conf = confidence_table(cust, THEME_NAMES)
opp = est.merge(imp, on="theme").merge(conf[["theme", "confidence", "seen_in"]], on="theme")
opp["priority"] = opp["est"] * opp["lift"]
x_split = opp["est"].median()
opp["quadrant"] = np.select(
    [(opp["est"] >= x_split) & (opp["lift"] >= 1), (opp["est"] < x_split) & (opp["lift"] >= 1),
     (opp["est"] >= x_split) & (opp["lift"] < 1)],
    ["Fix first", "Targeted fix", "Hygiene / monitor"], "Deprioritise")
opp = opp.sort_values("priority", ascending=False).reset_index(drop=True)

rated_app = cust[cust["rating"].notna()]
sample_neg = (rated_app["rating"] <= 2).mean() * 100 if len(rated_app) else np.nan
pop_neg = (pop_share[1] + pop_share[2]) * 100 if pop_share else np.nan

tab_overview, tab_opp, tab_rq, tab_seg, tab_cat, tab_bias, tab_how = st.tabs(
    ["Overview", "Opportunity sizing", "Research questions", "Returners vs non-returners",
     "Category & city", "Data bias & limitations", "How we built this"])

# ---- Overview -------------------------------------------------------------
with tab_overview:
    if pop_share:
        st.warning(
            f"**Read with care:** {sample_neg:.0f}% of the app-store reviews here are 1–2★, versus "
            f"{pop_neg:.1f}% of all {store['play_store']['ratings']:,} Play Store ratings. Written reviews "
            "over-represent bad experiences, so raw counts below show *what people complain about*, not *how many "
            "customers are affected*. See **Data bias & limitations** and **Opportunity sizing** for corrected figures.")
    neg_share = (df["sentiment"] == "Negative").mean() * 100
    rated = df["rating"].dropna()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Reviews analyzed", f"{n_total:,}")
    k2.metric("Tagged with ≥1 theme", f"{(df['n_themes'] > 0).mean() * 100:.0f}%")
    k3.metric("Negative sentiment", f"{neg_share:.0f}%")
    k4.metric("Avg star rating", f"{rated.mean():.2f} ★" if len(rated) else "—",
              help=f"Based on {len(rated):,} rated app-store reviews")

    st.write("")
    left, right = st.columns([1.35, 1])
    with left:
        st.subheader("Top complaint themes")
        basis = st.radio("Count within", ["Negative reviews", "All reviews"], horizontal=True,
                         label_visibility="collapsed")
        base = df[df["sentiment"] == "Negative"] if basis == "Negative reviews" else df
        ct = theme_share_table(base, COMPLAINT_THEMES)
        ct = ct[ct["count"] > 0]
        if ct.empty:
            st.caption("No complaint themes in the current selection.")
        else:
            fig = px.bar(ct, x="count", y="theme", orientation="h", text="count",
                         custom_data=["share"], color_discrete_sequence=[ORANGE])
            fig.update_traces(hovertemplate="<b>%{y}</b><br>%{x} reviews (%{customdata[0]:.1f}%)<extra></extra>",
                              textposition="outside", cliponaxis=False)
            fig.update_layout(xaxis_title=f"Reviews mentioning theme (of {len(base):,} {basis.lower()})",
                              yaxis_title="")
            event = st.plotly_chart(style_fig(fig, height=430),
                                    on_select="rerun", selection_mode="points", key="complaint_chart")
            st.caption("Click a bar to open its quotes in the theme explorer below.")
            points = event.selection.points if event and event.selection else []
            if points:
                clicked = points[0].get("y")
                if clicked in THEMES and clicked != st.session_state.get("_last_click"):
                    st.session_state["_last_click"] = clicked
                    st.session_state["theme_pick"] = clicked

    with right:
        st.subheader("Sentiment split")
        sent = df["sentiment"].value_counts().reindex(["Positive", "Neutral", "Negative"]).fillna(0)
        fig = px.pie(values=sent.values, names=sent.index, hole=0.6, color=sent.index,
                     color_discrete_map=SENTIMENT_COLORS)
        fig.update_traces(textinfo="percent", sort=False,
                          hovertemplate="%{label}: %{value} (%{percent})<extra></extra>")
        st.plotly_chart(style_fig(fig, height=230))
        by_src = (df.groupby(["channel", "sentiment"]).size().rename("n").reset_index())
        by_src["pct"] = by_src["n"] / by_src.groupby("channel")["n"].transform("sum") * 100
        fig = px.bar(by_src, x="pct", y="channel", color="sentiment", orientation="h",
                     color_discrete_map=SENTIMENT_COLORS, custom_data=["n"],
                     category_orders={"sentiment": ["Negative", "Neutral", "Positive"]})
        fig.update_traces(hovertemplate="%{y} · %{fullData.name}: %{x:.0f}% (%{customdata[0]})<extra></extra>")
        fig.update_layout(xaxis_title="% of source", yaxis_title="", barmode="stack",
                          legend=dict(orientation="h", y=-0.35))
        st.plotly_chart(style_fig(fig, height=210))
        if "YouTube" in sel_channels:
            st.caption("YouTube sentiment is a keyword estimate (no star ratings).")

    st.divider()
    st.subheader("Theme explorer")
    if st.session_state.get("theme_pick") not in THEMES:
        st.session_state["theme_pick"] = ct["theme"].iloc[-1] if not ct.empty else THEME_NAMES[0]
    c1, c2, c3 = st.columns([1.4, 1, 1])
    theme = c1.selectbox("Theme", THEME_NAMES, key="theme_pick")
    sent_pick = c2.multiselect("Sentiment", ["Negative", "Neutral", "Positive"],
                               default=["Negative", "Neutral", "Positive"])
    n_quotes = c3.slider("Quotes to show", 3, 40, 10)
    search = st.text_input("Search within this theme", placeholder="e.g. refund, AC, beautician")

    tdf = df[df[theme] & df["sentiment"].isin(sent_pick)]
    if search:
        tdf = tdf[tdf["text"].str.contains(re.escape(search), case=False)]
    n_theme = int(df[theme].sum())
    mix = df[df[theme]]["channel"].value_counts()
    st.markdown(
        f"**{n_theme:,}** reviews mention *{theme}* ({n_theme / n_total * 100:.1f}% of selection) · "
        + " · ".join(f"{k}: {v}" for k, v in mix.items())
        + (f" · {(df[df[theme]]['sentiment'] == 'Negative').mean() * 100:.0f}% negative" if n_theme else "")
        + evidence_tag(n_theme), unsafe_allow_html=True)
    with st.expander("Keywords used for this theme"):
        st.code(", ".join(THEMES[theme]["p"]), language=None)
    show_quotes(tdf, n_quotes, THEMES[theme]["rx"])

    st.divider()
    st.subheader("What people say most")
    k1, k2, k3 = st.columns(3)
    kw_mode = k1.radio("Show", ["Two-word phrases", "Words"], horizontal=True)
    kw_sent = k2.selectbox("From", ["Negative reviews", "Positive reviews", "All reviews"])
    kw_n = k3.slider("How many", 10, 40, 20)
    kdf = df if kw_sent == "All reviews" else df[df["sentiment"] == kw_sent.split()[0]]
    kc = keyword_counts(tuple(kdf["text"]), kw_mode, kw_n)
    if kc.empty:
        st.caption("Not enough text for this selection.")
    else:
        fig = px.bar(kc.iloc[::-1], x="count", y="term", orientation="h",
                     color_discrete_sequence=[ORANGE if kw_sent != "Positive reviews" else SENTIMENT_COLORS["Positive"]])
        fig.update_layout(xaxis_title="Mentions", yaxis_title="")
        st.plotly_chart(style_fig(fig, height=max(320, kw_n * 22)))
    st.caption("Common filler words (English and Hinglish) and brand names are excluded.")

# ---- Research questions -----------------------------------------------------
with tab_rq:
    st.caption("Each question is answered by the themes mapped to it. Bars show the share of the current "
               "selection that mentions each theme; expand for representative quotes. Themes with fewer "
               "than 10 mentions are flagged as thin evidence — treat them as leads, not findings.")
    for qid, question in QUESTIONS.items():
        st.markdown(f"#### Q{qid}. {question}")
        if qid == 6:
            seg = df["segment"].value_counts().reindex(["Returner", "Lapsed regular", "Non-returner"]).fillna(0)
            st.markdown(f"Returners: **{int(seg['Returner'])}** · Lapsed regulars: **{int(seg['Lapsed regular'])}** · "
                        f"Non-returners: **{int(seg['Non-returner'])}**. See the **Returners vs non-returners** "
                        "tab for the side-by-side comparison.")
            st.divider()
            continue
        if qid == 7:
            known = df[df["category"] != "Not mentioned"]
            top = known["category"].value_counts().head(3)
            cities = (df["city"] != "Not mentioned").sum()
            st.markdown(f"{len(known):,} reviews name a service category (most often: "
                        + ", ".join(f"{k} ({v})" for k, v in top.items())
                        + f"); only {cities} name a city. See the **Category & city** tab.")
            st.divider()
            continue
        if qid in ("4a", "4b"):
            rated = df[(df["channel"] != "YouTube") & df["rating"].notna()]
            sub = rated[rated["rating"] >= 4] if qid == "4a" else rated[rated["rating"] <= 2]
            n = len(sub)
            st.caption(f"Based on {n:,} star-rated Play Store and App Store reviews "
                       f"({'4–5★' if qid == '4a' else '1–2★'}); 3★ and YouTube are left out. Shares are % of these reviews.")
            if n == 0:
                st.info("No reviews in the current selection.")
                st.divider()
                continue
            if qid == "4a":
                low = sub["text"].astype(str).str.lower()
                masks = {k: low.str.contains(rx, regex=True) for k, rx in REBOOK_PHRASES.items()}
                any_reason = pd.concat(list(masks.values()), axis=1).any(axis=1)
                rows = [(k, int(m.sum())) for k, m in masks.items()]
                rows.append(("General words only (no reason)", int((~any_reason).sum())))
            else:
                W, wnames = root_cause_weights(sub)
                rows = [(nm, round(float(w), 1)) for nm, w in zip(wnames, W.sum(0))]
            tbl = (pd.DataFrame(rows, columns=["theme", "count"]).assign(share=lambda d: d["count"] / n * 100)
                   .sort_values("count", ascending=True))
            fig = px.bar(tbl, x="share", y="theme", orientation="h", text="count",
                         color="theme", color_discrete_sequence=[ORANGE, "#A48CF0", "#D9CFFA", "#000000", "#555555"])
            fig.update_traces(hovertemplate="<b>%{y}</b><br>%{x:.1f}% · %{text} reviews<extra></extra>",
                              textposition="outside", cliponaxis=False)
            fig.update_layout(showlegend=False, xaxis_title="% of these reviews (each review counted once)" if qid == "4b" else "% of these reviews", yaxis_title="")
            st.plotly_chart(style_fig(fig, height=70 + 46 * len(tbl)), key=f"rq_{qid}")
            if qid == "4a":
                rep = int(sub["Repeat use of the app"].sum())
                st.markdown("**Thin evidence.** Most praise is only a general word (good, excellent, thanks) with no "
                            "reason. A review can give several reasons, so the reasons do not add up. Reasons are keyword "
                            f"phrases, approximate. Only {rep} of {n:,} reviews mention using Urban Company again.")
                for k, m in masks.items():
                    with st.expander(f"{k} — {int(m.sum())} mentions"):
                        show_quotes(sub[m.values], 4, re.compile(REBOOK_PHRASES[k], re.I))
            else:
                W, wnames = root_cause_weights(sub)
                named = [j for j, nm in enumerate(wnames) if nm != "No theme matched"]
                tot = W.sum(0)
                order = sorted(named, key=lambda j: -tot[j])
                j1, j2 = order[0], order[1]
                rng = np.random.default_rng(0)
                idx = [rng.integers(0, n, n) for _ in range(2000)]
                wins = sum(W[ix][:, j1].sum() > W[ix][:, j2].sum() for ix in idx)
                nsup = int(sub["Customer support"].sum()); nref = int(sub["Refunds, warranty & rework"].sum())
                st.markdown(f"**{wnames[j1]}** is the biggest named cause ({tot[j1] / n * 100:.1f}%), ahead of "
                            f"**{wnames[j2]}** ({tot[j2] / n * 100:.1f}%); it stays ahead in {wins / 20:.0f}% of 2,000 "
                            "resamples of the reviews. Each review counts once: support and refunds are what went wrong "
                            f"afterwards, so {nsup} reviews that mention support and {nref} that mention refunds are "
                            "placed under the problem they also name, and split equally when they name several. "
                            "This shows the order is not chance in this sample, not that it holds for all customers.")
            if qid == "4b":
                sup = sub[sub["Customer support"]]
                if len(sup):
                    low = sup["text"].astype(str).str.lower()
                    sm = {k: low.str.contains(rx, regex=True) for k, rx in SUPPORT_REASONS.items()}
                    anyr = pd.concat(list(sm.values()), axis=1).any(axis=1)
                    srows = [(k, int(m.sum())) for k, m in sm.items()] + [("Poor support, no detail given", int((~anyr).sum()))]
                    sdf = (pd.DataFrame(srows, columns=["reason", "count"]).assign(share=lambda d: d["count"] / len(sup) * 100)
                           .sort_values("count", ascending=True))
                    st.markdown(f"**Inside “Customer support”** — what the {len(sup)} support complaints say "
                                "(a review can fit more than one group; keyword groups, approximate)")
                    sfig = px.bar(sdf, x="share", y="reason", orientation="h", text="count", color="reason",
                                  color_discrete_sequence=[ORANGE, "#A48CF0", "#D9CFFA", "#000000"])
                    sfig.update_traces(hovertemplate="<b>%{y}</b><br>%{x:.1f}% · %{text} reviews<extra></extra>",
                                       textposition="outside", cliponaxis=False)
                    sfig.update_layout(showlegend=False, xaxis_title=f"% of the {len(sup)} support reviews", yaxis_title="")
                    st.plotly_chart(style_fig(sfig, height=70 + 46 * len(sdf)), key="rq_4b_support")
                    for k, m in sm.items():
                        with st.expander(f"{k} — {int(m.sum())} mentions"):
                            show_quotes(sup[m.values], 4, re.compile(SUPPORT_REASONS[k], re.I))
            for t in (tbl.sort_values("count", ascending=False)["theme"] if qid == "4b" else []):
                if t in THEMES:
                    cnt = int(sub[t].sum())
                    with st.expander(f"{t} — {cnt} mentions" + (" (thin evidence)" if cnt < 10 else "")):
                        show_quotes(sub[sub[t]], 4, THEMES[t]["rx"])
            st.divider()
            continue
        themes = [t for t in THEME_NAMES if qid in THEMES[t]["q"]]
        tbl = theme_share_table(df, themes)
        fig = px.bar(tbl, x="share", y="theme", orientation="h", text="count",
                     color="theme", color_discrete_sequence=[ORANGE, "#F7834F", "#FBA67F", "#334E68", "#627D98"])
        fig.update_traces(hovertemplate="<b>%{y}</b><br>%{x:.1f}% · %{text} reviews<extra></extra>",
                          textposition="outside", cliponaxis=False)
        fig.update_layout(showlegend=False, xaxis_title="% of selected reviews", yaxis_title="")
        st.plotly_chart(style_fig(fig, height=70 + 46 * len(themes)),
                        key=f"rq_{qid}")
        for t in tbl.sort_values("count", ascending=False)["theme"]:
            cnt = int(df[t].sum())
            with st.expander(f"{t} — {cnt} mentions" + (" (thin evidence)" if cnt < 10 else "")):
                show_quotes(df[df[t]], 4, THEMES[t]["rx"])
        st.divider()

# ---- Returners vs non-returners ---------------------------------------------
with tab_seg:
    st.caption("Segments come from what people say about themselves: **Returners** mention repeat use or "
               "rebooking the same professional; **Non-returners** say they won't use the app again; "
               "**Lapsed regulars** say both (\"used it for years, never again\").")
    seg_order = ["Returner", "Lapsed regular", "Non-returner"]
    seg_counts = df["segment"].value_counts()
    cols = st.columns(4)
    for col, s in zip(cols, seg_order + ["No signal"]):
        col.metric(s, f"{int(seg_counts.get(s, 0)):,}")

    sdf = df[df["segment"].isin(seg_order)]
    if sdf.empty:
        st.info("No returner/non-returner signals in the current selection.")
    else:
        compare = [t for t in THEME_NAMES if t not in ("Won't use again", "Repeat use of the app",
                                                        "Same professional again")]
        rows = []
        for s in seg_order:
            part = sdf[sdf["segment"] == s]
            if len(part):
                for t in compare:
                    rows.append({"segment": s, "theme": t, "share": part[t].mean() * 100,
                                 "count": int(part[t].sum()), "n": len(part)})
        comp = pd.DataFrame(rows)
        order = (comp.groupby("theme")["share"].max().sort_values(ascending=False).head(12).index.tolist())
        comp = comp[comp["theme"].isin(order)]
        fig = px.bar(comp, x="share", y="theme", color="segment", orientation="h", barmode="group",
                     custom_data=["count", "n"], category_orders={"theme": order, "segment": seg_order},
                     color_discrete_map={"Returner": "#2C7A7B", "Lapsed regular": "#F7A27F",
                                         "Non-returner": ORANGE})
        fig.update_traces(hovertemplate="%{fullData.name}: %{x:.0f}% (%{customdata[0]} of %{customdata[1]})<extra></extra>")
        fig.update_layout(xaxis_title="% of segment mentioning theme", yaxis_title="",
                          legend=dict(orientation="h", y=1.06))
        st.subheader("What each group talks about")
        st.plotly_chart(style_fig(fig, height=560))
        if seg_counts.reindex(seg_order).fillna(0).min() < 20:
            st.caption("At least one segment has fewer than 20 reviews — differences may be noise.")

        st.subheader("In their own words")
        q1, q2, q3 = st.columns(3)
        seg_rx = _compile(THEMES["Repeat use of the app"]["p"] + THEMES["Same professional again"]["p"]
                          + THEMES["Won't use again"]["p"])
        for col, s in zip((q1, q2, q3), seg_order):
            with col:
                st.markdown(f"**{s}s**")
                show_quotes(sdf[sdf["segment"] == s], 6, seg_rx)

# ---- Category & city -------------------------------------------------------
with tab_cat:
    cat_df = df[df["category"] != "Not mentioned"]
    st.caption(f"{len(cat_df):,} of {n_total:,} reviews ({len(cat_df) / n_total * 100:.0f}%) mention a service "
               "category. Shares below are % of that category's reviews mentioning each complaint theme.")
    if cat_df.empty:
        st.info("No category mentions in the current selection.")
    else:
        cat_n = cat_df["category"].value_counts()
        heat = cat_df.groupby("category")[COMPLAINT_THEMES].mean().mul(100).loc[cat_n.index]
        heat.index = [f"{c} (n={cat_n[c]})" for c in heat.index]
        fig = px.imshow(heat.round(0), text_auto=".0f", aspect="auto",
                        color_continuous_scale=["#FFFFFF", "#FDD3C1", ORANGE, "#A63A12"])
        fig.update_layout(coloraxis_colorbar=dict(title="%"), xaxis_title="", yaxis_title="")
        fig.update_xaxes(tickangle=-35)
        st.subheader("Complaint themes by service category")
        st.plotly_chart(style_fig(fig, height=120 + 42 * len(heat)))

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Sentiment by category")
            sc = cat_df.groupby(["category", "sentiment"]).size().rename("n").reset_index()
            sc["pct"] = sc["n"] / sc.groupby("category")["n"].transform("sum") * 100
            fig = px.bar(sc, x="pct", y="category", color="sentiment", orientation="h",
                         color_discrete_map=SENTIMENT_COLORS, custom_data=["n"],
                         category_orders={"sentiment": ["Negative", "Neutral", "Positive"],
                                          "category": list(cat_n.index)})
            fig.update_traces(hovertemplate="%{y} · %{fullData.name}: %{x:.0f}% (%{customdata[0]})<extra></extra>")
            fig.update_layout(barmode="stack", xaxis_title="% of category", yaxis_title="",
                              legend=dict(orientation="h", y=-0.2))
            st.plotly_chart(style_fig(fig, height=380))
        with c2:
            st.subheader("City mentions")
            city_n = df.loc[df["city"] != "Not mentioned", "city"].value_counts()
            if city_n.empty:
                st.caption("No city names in the current selection.")
            else:
                fig = px.bar(city_n.iloc[::-1], orientation="h", color_discrete_sequence=[ORANGE])
                fig.update_layout(showlegend=False, xaxis_title="Reviews naming the city", yaxis_title="")
                st.plotly_chart(style_fig(fig, height=380))
                st.caption(f"Only {city_n.sum()} reviews name a city, so city-level comparisons are "
                           "directional at best. Use the quotes below.")

        st.subheader("Read a category or city")
        r1, r2 = st.columns(2)
        pick_cat = r1.selectbox("Category", ["(any)"] + list(cat_n.index))
        pick_city = r2.selectbox("City", ["(any)"] + list(df.loc[df["city"] != "Not mentioned", "city"]
                                                           .value_counts().index))
        rdf = df
        if pick_cat != "(any)":
            rdf = rdf[rdf["category"] == pick_cat]
        if pick_city != "(any)":
            rdf = rdf[rdf["city"] == pick_city]
        if pick_cat == "(any)" and pick_city == "(any)":
            st.caption("Pick a category or city to read its reviews.")
        else:
            rx = _compile((CATEGORIES.get(pick_cat, []) if pick_cat != "(any)" else [])
                          + (CITIES.get(pick_city, []) if pick_city != "(any)" else []))
            st.markdown(f"**{len(rdf)}** matching reviews")
            show_quotes(rdf, 10, rx)

# ---- Opportunity sizing ----------------------------------------------------
with tab_opp:
    st.markdown(
        "<style>.ogrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px;margin:6px 0 18px}"
        f".ocard{{border:1px solid #ECE6E2;border-top:4px solid {ORANGE};border-radius:10px;padding:12px 14px;background:#fff}}"
        f".orank{{font-size:11.5px;color:{ORANGE};font-weight:700;text-transform:uppercase;letter-spacing:.05em}}"
        ".otitle{font-size:1.08rem;font-weight:600;margin:3px 0 4px}"
        f".ometa{{font-size:12.5px;color:{MUTED}}}</style>", unsafe_allow_html=True)
    st.markdown("**Which problem should a PM fix first to move the 90-day repeat booking rate?** Each complaint theme "
                "is placed by how many customers it likely touches (*frequency, bias-corrected*) and how strongly it "
                "is tied to customers saying they will stop using Urban Company (*rebooking impact*).")
    if not pop_share:
        st.info("store_ratings.json not found. Run `python3 fetch_store_ratings.py` to enable star reweighting; "
                "frequencies below are unweighted.")

    cards = "".join(
        f'<div class="ocard"><div class="orank">#{i + 1} priority · {html.escape(r.quadrant)}</div>'
        f'<div class="otitle">{html.escape(r.theme)}</div>'
        f'<div class="ometa">≈{r.est:.1f}% of customers · {r.lift:.1f}× churn link · {r.impact} impact · '
        f'{r.confidence} confidence</div></div>'
        for i, r in enumerate(opp.head(3).itertuples()))
    st.markdown(f'<div class="ogrid">{cards}</div>', unsafe_allow_html=True)

    st.subheader("Priority matrix")
    xmax = max(opp["est"].max() * 1.18, 0.5)
    ymax = max(opp["lift"].max() * 1.12, 1.6)
    ymin = min(opp["lift"].min() * 0.85, 0.8)
    fig = px.scatter(opp, x="est", y="lift", size="n", color="impact", text="theme", size_max=44,
                     color_discrete_map=IMPACT_COLORS, category_orders={"impact": ["High", "Medium", "Low"]},
                     custom_data=["n", "churn_mentions", "confidence", "quadrant", "raw_app"])
    fig.update_traces(
        textposition="top center", textfont_size=11, marker=dict(line=dict(width=1, color="white")),
        hovertemplate="<b>%{text}</b><br>≈%{x:.1f}% of customers affected (raw app reviews: %{customdata[4]:.1f}%)"
                      "<br>Churn link: %{y:.2f}× the average complaint<br>%{customdata[0]} mentions · "
                      "%{customdata[1]} also say they'll stop<br>%{customdata[3]} · %{customdata[2]} confidence"
                      "<extra></extra>")
    fig.add_vline(x=x_split, line_dash="dot", line_color="#9AA5B1")
    fig.add_hline(y=1, line_dash="dot", line_color="#9AA5B1")
    for x, y, label, xa, ya, color in [(xmax, ymax, "FIX FIRST", "right", "top", ORANGE),
                                       (0, ymax, "TARGETED FIX", "left", "top", MUTED),
                                       (xmax, ymin, "HYGIENE / MONITOR", "right", "bottom", MUTED),
                                       (0, ymin, "DEPRIORITISE", "left", "bottom", MUTED)]:
        fig.add_annotation(x=x, y=y, text=f"<b>{label}</b>", showarrow=False, xanchor=xa, yanchor=ya,
                           font=dict(size=11, color=color))
    fig.update_xaxes(range=[0, xmax], title="Frequency → estimated % of customers affected (bias-corrected)",
                     ticksuffix="%")
    fig.update_yaxes(range=[ymin, ymax], title="Rebooking impact → churn-language lift vs average complaint",
                     ticksuffix="×")
    fig.update_layout(legend=dict(orientation="h", y=1.08, title_text="Rebooking impact"))
    st.plotly_chart(style_fig(fig, height=560))
    st.caption(f"Bubble size = number of mentions. Dotted lines: median frequency ({x_split:.1f}%) and 1.0× "
               "(as churn-linked as the average complaint).")

    st.subheader("Ranked opportunities")
    show = opp.assign(rank=np.arange(1, len(opp) + 1))[
        ["rank", "theme", "quadrant", "est", "raw_app", "impact", "lift", "avg_rating", "n", "confidence", "seen_in"]]
    st.dataframe(show, hide_index=True, width="stretch", column_config={
        "rank": st.column_config.NumberColumn("#", width="small"),
        "theme": "Theme", "quadrant": "Quadrant",
        "est": st.column_config.ProgressColumn("Est. % affected", format="%.1f%%", min_value=0.0,
                                               max_value=float(max(opp["est"].max(), 1))),
        "raw_app": st.column_config.NumberColumn("Raw % of app reviews", format="%.1f%%"),
        "impact": "Rebooking impact",
        "lift": st.column_config.NumberColumn("Churn link", format="%.2f×"),
        "avg_rating": st.column_config.NumberColumn("Avg ★ when mentioned", format="%.2f"),
        "n": "Mentions", "confidence": "Confidence", "seen_in": "Strong in sources"})

    with st.expander("How these numbers are calculated — and what they are not"):
        st.markdown(f"""
**Est. % affected (x-axis).** Share of customers who would mention the theme, after two corrections:
1. App-store reviews are **reweighted** so their star mix matches all store ratings (see *Data bias* tab).
   A 1★ review counts for much less than a 5★ one, because 1★ raters are heavily over-represented in written reviews.
2. Play Store and App Store rates are averaged, then blended with the YouTube rate at **{yt_weight:.0%}** weight
   (sidebar setting).

This is a *floor*: people mention only what was salient, and customers who left silently aren't in the data.

**Rebooking impact (y-axis).** Among reviews mentioning the theme, the share that also say they'll stop using,
uninstall or never book again, divided by the same share across all complaint reviews ({churn_base:.1%}). Each theme
is pulled toward the average by {SHRINK_M} pseudo-reviews so tiny themes can't spike. **High** ≥ 1.5×,
**Medium** 0.9–1.5×, **Low** < 0.9×.

**This is stated intent, not a measured 90-day repeat rate.** To validate, join support tickets tagged with these
themes to booking data and compare the 90-day repeat rate of customers who hit each issue with those who didn't.
That difference should replace the y-axis.

**Priority** = est. % affected × churn link. Quadrants split at median frequency and at 1.0×.
""")
        low_lift = opp[opp["impact"] == "Low"]["theme"].tolist()
        if low_lift:
            st.markdown(f"**Caution on low-impact themes ({', '.join(low_lift)}):** a low churn link means people "
                        "complaining about these *still* use the app. It doesn't prove they don't drive churn: "
                        "customers who leave over price or availability tend to leave quietly (see survivorship bias).")

# ---- Data bias & limitations ----------------------------------------------
with tab_bias:
    st.markdown("Online reviews are not a random sample of customers. Three biases shape this dataset. Here is how "
                "big each one is, and what the app does about it.")

    st.subheader("1. Negativity bias: unhappy customers write more")
    if pop_share:
        ps = store["play_store"]

        def neg_pct(ch):
            s = cust[(cust["channel"] == ch) & cust["rating"].notna()]["rating"]
            return (s <= 2).mean() * 100 if len(s) else np.nan

        b1, b2, b3, b4 = st.columns(4)
        b1.metric("1–2★ in all Play ratings", f"{pop_neg:.1f}%", help=f"{ps['ratings']:,} ratings, all-time")
        b2.metric("1–2★ in our Play reviews", f"{neg_pct('Play Store'):.0f}%")
        b3.metric("1–2★ in our App Store reviews", f"{neg_pct('App Store'):.0f}%")
        b4.metric("Over-representation", f"{sample_neg / pop_neg:.0f}×",
                  help="Share of 1–2★ in our reviews ÷ share in all Play Store ratings")

        dist = [{"group": f"All Play ratings ({ps['ratings'] / 1e6:.1f}M)", "star": f"{s}★", "pct": pop_share[s] * 100}
                for s in range(1, 6)]
        for ch in ("Play Store", "App Store"):
            s = cust[(cust["channel"] == ch) & cust["rating"].notna()]["rating"].astype(int)
            if len(s):
                vc = s.value_counts(normalize=True)
                dist += [{"group": f"Our {ch} reviews ({len(s)})", "star": f"{k}★", "pct": vc.get(k, 0) * 100}
                         for k in range(1, 6)]
        fig = px.bar(pd.DataFrame(dist), x="star", y="pct", color="group", barmode="group", text_auto=".0f",
                     color_discrete_sequence=["#334E68", ORANGE, "#F7A27F"])
        fig.update_layout(yaxis_title="% of ratings", xaxis_title="", legend=dict(orientation="h", y=1.12))
        fig.update_traces(hovertemplate="%{x}: %{y:.1f}%<extra>%{fullData.name}</extra>")
        st.plotly_chart(style_fig(fig, height=360))
        st.markdown(f"""
**What this means for interpretation**
- Raw counts show **what goes wrong, not how often**. A theme in 10% of reviews may touch well under 1% of customers.
- Happy customers mostly tap 5★ and leave, so **positive experiences are under-described**. Praise themes are undercounted.
- Every frequency in *Opportunity sizing* is reweighted to the store-wide star mix (method below).

**Caveat:** our reviews are the most recent ~500 per store, while the store histogram is all-time
(fetched {store['fetched']}). Part of the gap could be a recent dip in quality rather than pure self-selection.
This data can't separate the two. Check the recent rating trend in Play Console.
""")
    else:
        st.info("Run `python3 fetch_store_ratings.py` to compare against store-wide ratings.")

    st.markdown("**Positive vs negative split by source** (current data, service-provider comments excluded)")
    sent_tbl = (cust.groupby("channel")["sentiment"].value_counts(normalize=True).mul(100).unstack()
                .reindex(columns=["Negative", "Neutral", "Positive"]).fillna(0)
                .reindex([c for c in CHANNELS if c in set(cust["channel"])]))
    sent_tbl["Rows"] = cust["channel"].value_counts()
    sent_tbl["Basis"] = ["Keyword estimate" if c == "YouTube" else "Star rating" for c in sent_tbl.index]
    st.dataframe(sent_tbl, width="stretch", column_config={
        c: st.column_config.NumberColumn(c, format="%.0f%%") for c in ["Negative", "Neutral", "Positive"]})

    st.subheader("2. Survivorship bias: people who leave quietly leave no trace")
    if store and store["play_store"].get("installs"):
        ps = store["play_store"]
        inst, rat, wr = ps["installs"], ps["ratings"], ps["written_reviews"]
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Play Store installs", f"{inst / 1e6:.1f}M")
        s2.metric("Ever left a star rating", f"{rat / inst:.1%}")
        s3.metric("Ever wrote a review", f"{wr / inst:.2%}")
        s4.metric("Silent majority", f"{1 - wr / inst:.1%}", help="Installs that never produced a written review")
        st.markdown(f"""
For every person who wrote a Play Store review, about **{inst / wr:,.0f}** installed the app and never wrote one.
A customer who booked once, found a local plumber through a neighbour and never opened the app again is invisible
here. The churn we *can* see ({int(cust["Won't use again"].sum())} "won't use again" mentions) comes only from
**loud leavers**, usually after a dramatic failure.
""")
        loud = cust[cust["Won't use again"]]
        if len(loud):
            top_loud = loud[IMPACT_THEMES].mean().mul(100).sort_values(ascending=False).head(4)
            quiet = [t for t in ["Price & value", "Slots & availability"] if t in set(opp["theme"])]
            quiet_txt = ", ".join(f"{t} ({opp.set_index('theme').loc[t, 'lift']:.2f}× churn link)" for t in quiet)
            st.markdown(
                "**What loud leavers cite most:** " + ", ".join(f"{t} ({v:.0f}%)" for t, v in top_loud.items())
                + f".  \n**Likely under-counted among silent leavers:** {quiet_txt}, plus one-off needs and "
                  "switching to local providers. These rarely trigger an angry review, so they look low-impact here "
                  "but may drive much of the real drop-off. Treat this as a hypothesis to test, not a finding.")
        with st.expander("Illustrative: how many silent leavers might each review represent?"):
            p = st.slider("Assume this % of lapsed customers write a review explaining why", 0.1, 5.0,
                          round(wr / inst * 100, 1), 0.1, key="silent_rate")
            st.markdown(f"Then each \"won't use again\" review stands for about **{100 / p:,.0f}** customers who "
                        "left without saying anything. The default is the overall write rate. This is an "
                        "assumption for scale, not a measurement. The real figure needs cohort data "
                        "(customers whose last booking was more than 90 days ago) or an exit survey.")
    else:
        st.info("Run `python3 fetch_store_ratings.py` for install and rating counts.")

    st.subheader("3. How the app corrects for this")
    st.markdown(f"""
1. **Star reweighting (app stores).** Each rated review gets weight = (share of that star in all store ratings) ÷
   (share in our sample), separately for each store. Apple doesn't publish a star histogram, so the Play Store
   histogram is used for both; their averages are near-identical
   ({store['play_store']['average']:.2f} vs {store['app_store']['average']:.2f}).""" if store else
                "1. **Star reweighting** is off until `store_ratings.json` exists.")
    if pop_share:
        wt = pd.DataFrame({"Star": [f"{s}★" for s in range(1, 6)],
                           "All ratings": [pop_share[s] * 100 for s in range(1, 6)]})
        for ch in ("Play Store", "App Store"):
            s = cust[(cust["channel"] == ch) & cust["rating"].notna()]["rating"].astype(int)
            vc = s.value_counts(normalize=True)
            wt[f"{ch} sample"] = [vc.get(k, 0) * 100 for k in range(1, 6)]
            wt[f"{ch} weight"] = [pop_share[k] / vc[k] if vc.get(k, 0) else np.nan for k in range(1, 6)]
        st.dataframe(wt, hide_index=True, width="stretch", column_config={
            **{c: st.column_config.NumberColumn(c, format="%.1f%%")
               for c in ["All ratings", "Play Store sample", "App Store sample"]},
            **{c: st.column_config.NumberColumn(c, format="%.2f×") for c in ["Play Store weight", "App Store weight"]}})
    st.markdown(f"""
2. **YouTube weighted separately.** YouTube commenters are people watching review or complaint videos, not people
   who just had a bad booking. Their sentiment is lower-stakes, many comments are off-topic, and there are no star
   ratings to reweight. Mixing them into one pool would let the largest source ({int((cust['channel'] == 'YouTube').sum()):,}
   comments) dominate. Instead, each theme's rate is computed **per source**, and YouTube is blended in at a fixed
   weight (**{yt_weight:.0%}**, set in the sidebar; 33% gives each source an equal voice).
3. **Service-provider comments excluded.** {int(data['partner_voice'].sum())} YouTube comments from UC
   professionals are removed (sidebar toggle).
4. **What this can't fix:** silent churn (above), sarcasm or negation in keyword matching, and the fact that
   *mentioning* an issue is not the same as being *affected* by it.
""")
    comp = est.melt(id_vars="theme", value_vars=["raw_app", "rw_app", "raw_YouTube", "est"],
                    var_name="measure", value_name="pct")
    comp["measure"] = comp["measure"].map({"raw_app": "Raw % of app reviews", "rw_app": "App stores, star-reweighted",
                                           "raw_YouTube": "YouTube (separate)", "est": "Blended estimate"})
    order = est.sort_values("raw_app", ascending=False)["theme"].tolist()
    fig = px.bar(comp.dropna(), x="pct", y="theme", color="measure", orientation="h", barmode="group",
                 category_orders={"theme": order}, color_discrete_sequence=["#C5CCD3", "#334E68", "#9AA5B1", ORANGE])
    fig.update_traces(hovertemplate="%{y}<br>%{fullData.name}: %{x:.1f}%<extra></extra>")
    fig.update_layout(xaxis_title="% mentioning theme", yaxis_title="", legend=dict(orientation="h", y=1.05),
                      xaxis_ticksuffix="%")
    st.markdown("**Effect of the corrections on each complaint theme**")
    st.plotly_chart(style_fig(fig, height=640))

# ---- How we built this ------------------------------------------------------
with tab_how:
    st.markdown("How the data was collected, how themes were found, what was automated and what was not, and how "
                "much to trust each insight.")

    st.subheader("1. Data sources and collection")
    cnt = cust["channel"].value_counts()
    src_rows = [
        {"Source": "Google Play Store (India)", "Rows used": f'{int(cnt.get("Play Store", 0)):,}',
         "Collected with": "google-play-scraper (Python), newest first, English",
         "Window": csv_date_range(os.path.join(BASE_DIR, "playstore_reviews.csv"), "at"),
         "Limits": "Newest 500 only: a ~10-day snapshot"},
        {"Source": "Apple App Store (India)", "Rows used": f'{int(cnt.get("App Store", 0)):,}',
         "Collected with": "Apple public RSS review feed (requests); app-store-scraper package was broken",
         "Window": csv_date_range(os.path.join(BASE_DIR, "appstore_reviews.csv"), "date"),
         "Limits": "Feed caps at the 500 most recent"},
        {"Source": "YouTube comments", "Rows used": f'{int(cnt.get("YouTube", 0)):,}',
         "Collected with": "YouTube Data API v3: top 20 videos × 2 searches, ≤100 top-level comments each",
         "Window": "Not recorded", "Limits": "Search ranking picks the videos; replies excluded; many off-topic"},
        {"Source": "Store-wide ratings", "Rows used": f"{store['play_store']['ratings']:,} ratings" if store else "—",
         "Collected with": "google-play-scraper app() + iTunes lookup API",
         "Window": f"All-time, fetched {store['fetched']}" if store else "—",
         "Limits": "Used only for bias correction; Apple gives no histogram"},
        {"Source": "Reddit, Trustpilot", "Rows used": "0", "Collected with": "Tried; both blocked by bot checks",
         "Window": "—", "Limits": "Not bypassed. Reddit needs OAuth (scrape_reddit.py, PRAW); Trustpilot needs an API key"},
    ]
    st.dataframe(pd.DataFrame(src_rows), hide_index=True, width="stretch")
    st.markdown("**Pipeline:** `scrape_playstore.py`, `scrape_appstore.py`, `scrape_youtube.py` → "
                "`combine_reviews.py` (→ `all_reviews.csv`) → `fetch_store_ratings.py` (→ `store_ratings.json`) → "
                "`app.py` tags every row when it loads.")

    st.subheader("2. How themes were identified")
    st.markdown(f"""
- **Keyword and phrase matching**, not machine learning. Each of the {len(THEMES)} themes has a list of regular
  expressions (English plus common Hinglish and a few Hindi words). Matching ignores case and respects word
  boundaries, so "late" doesn't match "latest".
- A review can carry **several themes**. A theme counts once per review, however many keywords hit.
- **Sentiment** uses the star rating where one exists (4–5 positive, 3 neutral, 1–2 negative). YouTube uses a
  positive/negative word count, labelled *(est.)* everywhere.
- **Service category and city** come from the first keyword match; most reviews name neither.
- The theme list was drafted by reading samples from each source, then mapped to the 8 research questions.
""")
    with st.expander("Full keyword list for every theme"):
        st.dataframe(pd.DataFrame([{"Theme": t, "Type": THEMES[t]["kind"],
                                    "Questions": ", ".join(f"Q{q}" for q in THEMES[t]["q"]),
                                    "Keywords / patterns": " · ".join(THEMES[t]["p"])} for t in THEME_NAMES]),
                     hide_index=True, width="stretch")

    st.subheader("3. How false positives were handled")
    st.markdown("Random matches from every theme were read, and patterns that caught the wrong meaning were tightened:")
    st.dataframe(pd.DataFrame(FALSE_POSITIVE_FIXES, columns=["Theme", "False positive found", "Fix"]),
                 hide_index=True, width="stretch")
    st.markdown("**Known remaining issues:** negation (\"not good\" can count as praise), sarcasm, misspellings and "
                "transliteration variants that aren't in the lists, and off-topic YouTube comments. Precision has "
                "**not** been formally measured; use the audit tool in section 7.")

    st.subheader("4. What the AI did vs what was manual")
    st.dataframe(pd.DataFrame([
        ("Research questions, project brief, source choice", "You", "From the project brief"),
        ("Checking which sources allow access", "AI (Claude Code)",
         "Found Reddit and Trustpilot blocked by bot checks; chose not to bypass them"),
        ("Scraper and combine scripts", "AI wrote; AI ran store scrapers",
         "You ran the YouTube scraper with your own API key"),
        ("Theme taxonomy and keyword lists", "AI", "Drafted after reading sample reviews; mapped to your 8 questions"),
        ("False-positive review", "AI", "Read random matches per theme and tightened 7 patterns (section 3)"),
        ("Bias correction, impact proxy, confidence rules, thresholds", "AI proposed",
         "Documented here; YouTube weight adjustable in the sidebar"),
        ("Human validation of tags", "Not yet done", "Use the audit tool below: aim for 20 per top-priority theme"),
    ], columns=["Step", "Done by", "Notes"]), hide_index=True, width="stretch")

    st.subheader("5. Confidence per insight")
    st.markdown("**High** = 30+ mentions and strong in 2+ sources · **Medium** = 10+ mentions and either 2+ sources "
                "or 30+ mentions · **Low** = everything else. A source counts as *strong* for a theme when it has "
                "≥5 mentions and ≥1% of that source's rows.")
    ctab = conf.sort_values(["sources", "n"], ascending=False)
    st.dataframe(ctab[["theme", "confidence", "n", "sources", "seen_in", "Play Store %", "App Store %", "YouTube %"]],
                 hide_index=True, width="stretch", column_config={
                     "theme": "Theme", "confidence": "Confidence", "n": "Mentions",
                     "sources": st.column_config.NumberColumn("Strong in # sources", format="%d"),
                     "seen_in": "Strong in",
                     **{f"{c} %": st.column_config.NumberColumn(f"{c} %", format="%.1f%%") for c in CHANNELS}})

    st.subheader("6. Cross-source signal")
    multi = conf[conf["sources"] >= 2].sort_values("n", ascending=False)
    single = conf[conf["sources"] == 1].sort_values("n", ascending=False)
    none_ = conf[conf["sources"] == 0].sort_values("n", ascending=False)
    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(f"**Stronger: seen across sources ({len(multi)})**")
        st.markdown("\n".join(f"- {r.theme} · {r.seen_in}" for r in multi.itertuples()) or "—")
    with m2:
        st.markdown(f"**Weaker: one source only ({len(single)})**")
        st.markdown("\n".join(f"- {r.theme} · {r.seen_in}" for r in single.itertuples()) or "—")
    with m3:
        st.markdown(f"**Too thin to call ({len(none_)})**")
        st.markdown("\n".join(f"- {r.theme} ({r.n})" for r in none_.itertuples()) or "—")
    st.caption("A theme that shows up independently in app reviews and YouTube is unlikely to be an artefact of one "
               "platform's audience. Single-source themes may still be real, but need corroboration.")

    st.subheader("7. Audit a theme yourself")
    st.caption("Tick any quote that does NOT belong in the theme. Precision = share of correct matches. "
               "Labels last for this session only, so download them to keep a record.")
    a1, a2 = st.columns([3, 1])
    audit_theme = a1.selectbox("Theme to audit", THEME_NAMES, key="audit_theme")
    if a2.button("Draw a new sample", width="stretch"):
        st.session_state["audit_seed"] = st.session_state.get("audit_seed", 0) + 1
    seed = st.session_state.get("audit_seed", 0)
    pool = cust[cust[audit_theme]]
    sample = pool.sample(min(10, len(pool)), random_state=seed) if len(pool) else pool
    labels = []
    for row in sample.itertuples():
        c_chk, c_txt = st.columns([0.14, 0.86])
        wrong = c_chk.checkbox("Wrong match", key=f"audit_{audit_theme}_{seed}_{row.Index}")
        c_txt.markdown(quote_card(row, THEMES[audit_theme]["rx"]), unsafe_allow_html=True)
        labels.append({"theme": audit_theme, "text": row.text, "channel": row.channel,
                       "correct": not wrong})
    if labels:
        prec = sum(l["correct"] for l in labels) / len(labels)
        p1, p2 = st.columns([1, 2])
        p1.metric("Precision in this sample", f"{prec:.0%}", help=f"{len(labels)} quotes reviewed")
        p2.download_button("Download labels (CSV)", pd.DataFrame(labels).to_csv(index=False).encode(),
                           file_name=f"audit_{re.sub(r'[^a-z0-9]+', '_', audit_theme.lower())}_{seed}.csv",
                           mime="text/csv")
    else:
        st.caption("No matches for this theme.")
