"""
Spelled-out Arabic numbers -> Western digits, for search queries and voice transcripts.

The gazette collection stores every number as digits ("قرار رقم 4", "العدد 15"), but
speech-to-text sometimes writes them as words ("رقم اربعه لعام الفين وخمسه وعشرين").
numbers_to_digits() rewrites the numbers and leaves every other word as written.

Handles MSA and Lebanese forms, with or without hamza/ta marbuta:
    الفين وخمسه وعشرين         -> 2025
    ثلاثه عشر الفا ومئه وخمسين  -> 13150
    مية وتلاتة وعشرين           -> 123
    العدد الخامس عشر            -> العدد 15   (ordinals only right after العدد)
    ٢٠٢٥ / ۲۰۲۵                 -> 2025       (Arabic-Indic and Persian digits)
Words that are also ordinary words (احد, ست, سبع, عشر, ثمان, ميه, تنين) are only
converted inside a longer number, never on their own.
"""

import re

_TASHKEEL = re.compile(r"[ً-ٰٟـ]")
_PUNCT_SPLIT = re.compile(r"^([^\w]*)(.*?)([^\w]*)$", re.DOTALL)
_EASTERN_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def normalize_word(word: str) -> str:
    """Spelling-insensitive form: no tashkeel, أإآ->ا, ة->ه, ى->ي."""
    word = _TASHKEEL.sub("", word)
    word = re.sub("[أإآ]", "ا", word)
    return word.replace("ة", "ه").replace("ى", "ي")


# ------------------------------------------------------------------
# Vocabulary: normalized word -> (kind, value)
# ------------------------------------------------------------------
_WORDS: dict[str, tuple[str, int]] = {}


def _add(kind: str, value: int, *forms: str) -> None:
    for form in forms:
        _WORDS[normalize_word(form)] = (kind, value)


_add("unit", 0, "صفر")
_add("unit", 1, "واحد", "واحدة", "احد", "احدى")
_add("unit", 2, "اثنان", "اثنين", "اثنتان", "اثنتين", "اثنا", "اثنتا", "اتنين", "تنين", "اتنان")
_add("unit", 3, "ثلاث", "ثلاثة", "تلات", "تلاتة")
_add("unit", 4, "اربع", "اربعة")
_add("unit", 5, "خمس", "خمسة")
_add("unit", 6, "ست", "ستة")
_add("unit", 7, "سبع", "سبعة")
_add("unit", 8, "ثمان", "ثماني", "ثمانية", "تمان", "تماني", "تمانية")
_add("unit", 9, "تسع", "تسعة")
_add("ten", 10, "عشر", "عشرة")
# Lebanese one-word teens
_add("teen", 11, "حدعش", "احدعش")
_add("teen", 12, "اتنعش", "اثنعش", "طنعش")
_add("teen", 13, "تلطعش", "تلتطعش")
_add("teen", 14, "اربعطعش", "ربعطعش")
_add("teen", 15, "خمسطعش", "خمستعش")
_add("teen", 16, "ستعش", "سطعش")
_add("teen", 17, "سبعطعش", "سبعتعش")
_add("teen", 18, "تمنطعش", "تمانطعش")
_add("teen", 19, "تسعطعش", "تسعتعش")
_add("tens", 20, "عشرون", "عشرين")
_add("tens", 30, "ثلاثون", "ثلاثين", "تلاتين")
_add("tens", 40, "اربعون", "اربعين")
_add("tens", 50, "خمسون", "خمسين")
_add("tens", 60, "ستون", "ستين")
_add("tens", 70, "سبعون", "سبعين")
_add("tens", 80, "ثمانون", "ثمانين", "تمانين")
_add("tens", 90, "تسعون", "تسعين")
_add("hundred", 100, "مئة", "مائة", "مية", "ميه")
_add("hundred", 200, "مئتان", "مئتين", "مائتان", "مائتين", "ميتين")
for _stems, _value in [
    (("ثلاث", "تلت", "تلات"), 300), (("اربع", "ربع"), 400), (("خمس",), 500), (("ست",), 600),
    (("سبع",), 700), (("ثمان", "ثمن", "تمن", "تمان"), 800), (("تسع",), 900),
]:
    for _stem in _stems:
        _add("hundred", _value, *(_stem + s for s in ("مئة", "مائة", "مية")))
_add("thousand", 1000, "الف", "الفا", "الاف", "آلاف")
_add("thousand_val", 2000, "الفان", "الفين")
_add("million", 1_000_000, "مليون", "مليونا", "ملايين")
_add("million_val", 2_000_000, "مليونان", "مليونين")

# Ordinary words that are only numbers when part of a longer number.
_AMBIGUOUS_ALONE = {normalize_word(w) for w in ("احد", "احدى", "ست", "سبع", "عشر", "ثمان", "ميه", "مية", "تنين")}

# Ordinals, used only right after "العدد" (issue numbers).
_ORDINALS = {normalize_word(w): v for w, v in {
    "الاول": 1, "الحادي": 1, "الثاني": 2, "الثالث": 3, "الرابع": 4, "الخامس": 5,
    "السادس": 6, "السابع": 7, "الثامن": 8, "التاسع": 9, "العاشر": 10,
}.items()}
_ORDINAL_TENS = {normalize_word(w): v for w, v in {
    "العشرون": 20, "العشرين": 20, "الثلاثون": 30, "الثلاثين": 30, "الاربعون": 40,
    "الاربعين": 40, "الخمسون": 50, "الخمسين": 50, "الستون": 60, "الستين": 60,
}.items()}
_ISSUE_WORDS = {normalize_word(w) for w in ("العدد", "عدد", "بالعدد", "للعدد", "والعدد", "وعدد")}


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def _split(word: str) -> tuple[str, str, str]:
    """(leading punctuation, core, trailing punctuation)."""
    m = _PUNCT_SPLIT.match(word)
    return m.group(1), m.group(2), m.group(3)


def _lookup(core: str):
    """(kind, value, has_wa_prefix) for a number word, else None."""
    n = normalize_word(core)
    if n in _WORDS:
        return (*_WORDS[n], False)
    if len(n) > 2 and n.startswith("و") and n[1:] in _WORDS:
        return (*_WORDS[n[1:]], True)
    return None


# kinds after which a new word of this kind starts a NEW number instead of adding
_NEW_NUMBER_AFTER = {
    "unit": {"unit", "teen", "ten"},
    "ten": {"ten", "teen", "tens"},
    "teen": {"unit", "teen", "ten", "tens"},
    "tens": {"tens", "teen"},
    "hundred": {"hundred", "tens", "teen"},
    "thousand_val": {"unit", "ten", "teen", "tens", "hundred", "thousand", "thousand_val"},
    "million_val": {"unit", "ten", "teen", "tens", "hundred", "thousand", "thousand_val",
                    "million", "million_val"},
}


def _parse_cardinals(words: list[str], i: int):
    """Number groups starting at words[i]: ([(start, end, value)], next index)."""
    groups = []
    start, total, cur, last = None, 0, 0, None

    def close(end):
        nonlocal start, total, cur, last
        if start is not None:
            groups.append((start, end, total + cur))
        start, total, cur, last = None, 0, 0, None

    k, n = i, len(words)
    while k < n:
        pre, core, suf = _split(words[k])
        # a lone "و" between two number words: "خمسه و عشرين"
        if normalize_word(core) == "و" and start is not None and k + 1 < n \
                and _lookup(_split(words[k + 1])[1]) and not pre and not suf:
            k += 1
            continue
        info = _lookup(core)
        if info is None:
            break
        kind, value, _ = info
        if pre or (start is not None and last in _NEW_NUMBER_AFTER.get(kind, set())):
            close(k - 1)
        if start is None:
            start = k

        if kind in ("unit", "teen", "tens"):
            cur += value
        elif kind == "ten":
            cur += 10                      # ثلاثه عشر -> 13, عشره -> 10
        elif kind == "hundred":
            if value == 100 and last == "unit" and 0 < cur < 10:
                cur *= 100                 # ثلاث مئه -> 300
            else:
                cur += value
        elif kind == "thousand":
            total += (cur or 1) * 1000
            cur = 0
        elif kind == "million":
            total = (total + (cur or 1)) * 1_000_000
            cur = 0
        else:                              # thousand_val, million_val
            total += value
        last = kind

        if suf:                            # punctuation ends the number
            close(k)
        k += 1
    close(k - 1)
    return groups, k


def _parse_ordinal(words: list[str], k: int):
    """An issue ordinal at words[k] ("الخامس عشر"): (next index, value) or (k, None)."""
    if k >= len(words):
        return k, None
    _, core, suf = _split(words[k])
    n = normalize_word(core)
    if n in _ORDINAL_TENS:
        return k + 1, _ORDINAL_TENS[n]
    if n not in _ORDINALS:
        return k, None
    value, j = _ORDINALS[n], k + 1
    if suf or j >= len(words):
        return j, value
    nxt = normalize_word(_split(words[j])[1])
    if nxt in ("عشر", "عشره"):
        return j + 1, value + 10           # الخامس عشر -> 15
    if nxt.startswith("و") and nxt[1:] in _ORDINAL_TENS:
        return j + 1, value + _ORDINAL_TENS[nxt[1:]]   # الحادي والعشرون -> 21
    return j, value


# ------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------
def numbers_to_digits(text: str) -> str:
    """Replace spelled-out Arabic numbers in text with Western digits."""
    if not text or not re.search(r"[؀-ۿ]", text):
        return text
    text = text.translate(_EASTERN_DIGITS)
    parts = re.split(r"(\s+)", text)
    words = parts[0::2]
    out: list = list(words)

    def replace(a: int, b: int, digits: str) -> None:
        pre, core, _ = _split(words[a])
        suf = _split(words[b])[2]
        wa = "و" if (_lookup(core) or (None, None, False))[2] else ""
        out[a] = f"{pre}{wa}{digits}{suf}"
        for x in range(a + 1, b + 1):
            out[x] = None

    i = 0
    while i < len(words):
        if normalize_word(_split(words[i])[1]) in _ISSUE_WORDS:
            j, value = _parse_ordinal(words, i + 1)
            if value:
                replace(i + 1, j - 1, str(value))
                i = j
                continue
        groups, j = _parse_cardinals(words, i)
        for a, b, value in groups:
            single = a == b and normalize_word(_split(words[a])[1]).lstrip("و") in _AMBIGUOUS_ALONE
            if not single:
                replace(a, b, str(value))
        i = j if j > i else i + 1

    result = []
    for k, w in enumerate(out):
        if w is None:
            continue
        if result:
            result.append(parts[2 * k - 1])
        result.append(w)
    return "".join(result)
