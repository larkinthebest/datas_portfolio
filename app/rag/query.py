from __future__ import annotations

import re
from dataclasses import dataclass

from app.domain.german import normalize_german_text

GERMAN_EXPANSIONS: dict[str, tuple[str, ...]] = {
    "отоплен": ("Heizkosten", "Heizkostenabrechnung", "Heizung"),
    "коммуналь": (
        "Betriebskosten",
        "Betriebskostenabrechnung",
        "Nebenkosten",
        "Heizkosten",
        "Wasserkosten",
    ),
    "налог": ("Steuer", "Steuerbescheid", "Finanzamt", "Grundsteuer"),
    "кредит": ("Darlehen", "Darlehensvertrag", "Tilgung", "Zinsen"),
    "процент": ("Zinsen", "Darlehenszinsen"),
    "страхов": ("Versicherung", "Versicherungsbeitrag"),
    "аренд": (
        "Miete",
        "Mietvertrag",
        "Mieter",
        "Mietpartei",
        "Mietbeginn",
        "Vertragsbeginn",
    ),
    "площад": ("Wohnfläche", "Fläche", "Quadratmeter", "m²", "qm"),
    "квартир": ("Wohnung", "Wohneinheit"),
    "телефон": ("Tel", "Telefon", "Telefonnummer", "Mobilnummer", "Handy"),
    "контакт": ("Kontakt", "Tel", "Telefon", "Telefonnummer", "Mobilnummer"),
    "последн": ("aktuell", "letzte", "neueste", "Mietbeginn", "Vertragsbeginn"),
    "счет": ("Rechnung", "Rechnungsnummer", "Gesamtbetrag"),
    "расход": ("Ausgaben", "Betriebsausgaben", "Kosten"),
    "доход": ("Einnahmen", "Gutschrift"),
}

DOCUMENT_TYPE_PREFERENCES: dict[str, tuple[str, ...]] = {
    "аренд": ("contract", "correspondence"),
    "площад": ("contract", "property_document"),
    "телефон": ("contract", "correspondence"),
    "контакт": ("contract", "correspondence"),
    "налог": ("tax_document",),
    "кредит": ("loan_document", "bank_statement"),
    "страхов": ("insurance_document",),
    "коммуналь": ("utility_bill",),
    "отоплен": ("utility_bill",),
}

IDENTIFIER_PATTERNS = (
    re.compile(r"\b[A-Z]{1,6}-\d{4}-[A-Z0-9-]+\b", re.I),
    re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]){11,30}\b", re.I),
    re.compile(r"\b(?:TEST|E2E|REF)[-A-Z0-9]{3,}\b", re.I),
    re.compile(r"\b\d{6,}\b"),
)

UNIT_IDENTIFIER_PATTERN = re.compile(
    r"\b(?:we|wohnung|wohneinheit|apartment|квартир[а-я]*|номер|№)"
    r"\s*(?:(?:nummer|number|nr)\.?\s*)?[:#-]?\s*(\d{1,4}[a-z]?)\b",
    re.I,
)

RECENCY_STEMS = ("последн", "актуальн", "текущ", "новейш", "latest", "current", "aktuell")
QUERY_STOP_WORDS = {
    "назови",
    "скажи",
    "покажи",
    "найди",
    "какая",
    "какой",
    "какие",
    "сколько",
    "номер",
    "квартиры",
    "квартире",
}


@dataclass(frozen=True, slots=True)
class NormalizedQuery:
    original_query: str
    normalized_query: str
    expanded_terms: tuple[str, ...]
    exact_identifiers: tuple[str, ...]
    entity_aliases: tuple[str, ...]
    preferred_document_types: tuple[str, ...]
    prefer_recent: bool

    @property
    def search_text(self) -> str:
        return " ".join((self.original_query, *self.expanded_terms, *self.entity_aliases))

    @property
    def lexical_search_text(self) -> str:
        query_terms = (
            term
            for term in re.findall(r"[0-9A-Za-zА-Яа-яЁёÄÖÜäöüß]+", self.normalized_query)
            if (len(term) > 2 or term.isdigit()) and term not in QUERY_STOP_WORDS
        )
        terms = tuple(
            dict.fromkeys((*self.expanded_terms, *self.entity_aliases, *query_terms))
        )
        return " OR ".join(f'"{term}"' if " " in term else term for term in terms)


def normalize_query(query: str) -> NormalizedQuery:
    normalized = normalize_german_text(query).casefold()
    expanded: list[str] = []
    for stem, terms in GERMAN_EXPANSIONS.items():
        if stem in normalized:
            expanded.extend(terms)
    identifiers = {
        match.group(0).replace(" ", "")
        for pattern in IDENTIFIER_PATTERNS
        for match in pattern.finditer(query)
    }
    identifiers.update(match.group(1) for match in UNIT_IDENTIFIER_PATTERN.finditer(query))
    entity_aliases: list[str] = []
    for identifier in sorted(identifiers):
        if re.fullmatch(r"\d{1,4}[a-z]?", identifier, re.I):
            entity_aliases.extend(
                (
                    f"WE{identifier}",
                    f"WE {identifier}",
                    f"Wohnung {identifier}",
                    f"Wohneinheit {identifier}",
                )
            )
    preferred_types = [
        document_type
        for stem, document_types in DOCUMENT_TYPE_PREFERENCES.items()
        if stem in normalized
        for document_type in document_types
    ]
    return NormalizedQuery(
        original_query=query,
        normalized_query=normalized,
        expanded_terms=tuple(dict.fromkeys(expanded)),
        exact_identifiers=tuple(sorted(identifiers)),
        entity_aliases=tuple(dict.fromkeys(entity_aliases)),
        preferred_document_types=tuple(dict.fromkeys(preferred_types)),
        prefer_recent=any(stem in normalized for stem in RECENCY_STEMS),
    )
