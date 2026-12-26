"""Localized TTS notices. Language hints affect only the rejection message."""

import re

from .voices import language


NOTICES = {
    "ar": "يرجى استخدام اللغة الطبيعية.",
    "my": "သဘာဝဘာသာစကားကို အသုံးပြုပါ။",
    "zh": "请使用自然语言。",
    "da": "Brug venligst naturligt sprog.",
    "nl": "Gebruik alstublieft natuurlijke taal.",
    "en": "Please use natural language.",
    "fi": "Käytä luonnollista kieltä.",
    "fr": "Veuillez utiliser le langage naturel.",
    "de": "Bitte verwenden Sie natürliche Sprache.",
    "el": "Παρακαλώ χρησιμοποιήστε φυσική γλώσσα.",
    "he": "נא להשתמש בשפה טבעית.",
    "hi": "कृपया प्राकृतिक भाषा का उपयोग करें।",
    "id": "Harap gunakan bahasa alami.",
    "it": "Si prega di usare il linguaggio naturale.",
    "ja": "自然言語を使ってください。",
    "km": "សូមប្រើភាសាធម្មជាតិ។",
    "ko": "자연어를 사용해 주세요.",
    "lo": "ກະລຸນາໃຊ້ພາສາທຳມະຊາດ.",
    "ms": "Sila gunakan bahasa semula jadi.",
    "no": "Vennligst bruk naturlig språk.",
    "pl": "Proszę używać języka naturalnego.",
    "pt": "Por favor, use linguagem natural.",
    "ru": "Пожалуйста, используйте естественный язык.",
    "es": "Por favor, utiliza lenguaje natural.",
    "sw": "Tafadhali tumia lugha ya asili.",
    "sv": "Använd naturligt språk, tack.",
    "tl": "Mangyaring gumamit ng natural na wika.",
    "th": "กรุณาใช้ภาษาธรรมชาติ",
    "tr": "Lütfen doğal dil kullanın.",
    "vi": "Vui lòng sử dụng ngôn ngữ tự nhiên.",
}


def language_code(value: str) -> str:
    match = re.fullmatch(r"([a-z]{2,3})(?:[-_][a-z0-9]{2,8})*", value.lower())
    if value == "auto":
        return value
    if match:
        code = {"fil": "tl", "nb": "no", "nn": "no"}.get(match[1], match[1])
        if code in NOTICES:
            return code
    raise ValueError("Unsupported language. Use auto or a supported language code.")


def notice_for(hint, prose):
    if hint != "auto":
        return NOTICES[hint]
    if re.search(r"[ぁ-ヿ]", prose):
        return NOTICES["ja"]
    if re.search(r"[가-힣]", prose):
        return NOTICES["ko"]
    if re.search(r"[\u3400-\u9fff]", prose):
        return NOTICES["zh"]
    # An opaque token or a variable name provides no language evidence.
    if len(re.findall(r"[^\W\d_]{2,}", prose)) >= 2:
        if re.search(r"\b(?:please|this|here|the|your|following)\b", prose, re.I):
            return NOTICES["en"]
        detected = language(prose)
        if detected in NOTICES:
            return NOTICES[detected]
    return NOTICES["zh"]
