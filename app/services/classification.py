from __future__ import annotations

from app.domain.models import DocumentType

_SIGNALS: tuple[tuple[DocumentType, tuple[str, ...]], ...] = (
    (DocumentType.BANK_STATEMENT, ("kontoauszug", "bank/", "buchungsdatum", "kontostand")),
    (DocumentType.CREDIT_NOTE, ("gutschrift", "stornorechnung")),
    (DocumentType.INVOICE, ("rechnung", "rechnungsnummer", "gesamtbetrag")),
    (DocumentType.UTILITY_BILL, ("betriebskosten", "nebenkosten", "heizkosten", "hausgeld")),
    (DocumentType.TAX_DOCUMENT, ("steuerbescheid", "finanzamt", "grundsteuer", "steuernummer")),
    (DocumentType.LOAN_DOCUMENT, ("darlehen", "tilgung", "darlehensvertrag")),
    (DocumentType.CONTRACT, ("vertrag", "vertragsbeginn", "vertragsende")),
    (DocumentType.INSURANCE_DOCUMENT, ("versicherung", "versicherungsbeitrag")),
    (DocumentType.SPREADSHEET_REGISTER, (".xlsx", "tabelle", "register")),
)


def classify_document(*, file_name: str, folder_path: str, text: str) -> DocumentType:
    source_path = f"{folder_path}/{file_name}".casefold()
    # A document's canonical title/path is stronger evidence of its purpose than
    # incidental clauses in the body (for example, every lease mentions utilities).
    if any(term in source_path for term in ("heizkostenabrechnung", "betriebskostenabrechnung", "nebenkostenabrechnung")):
        return DocumentType.UTILITY_BILL
    if any(term in source_path for term in ("grundriss", "wohnflaeche", "wohnfläche", "teilungserklärung")):
        return DocumentType.PROPERTY_DOCUMENT
    if any(term in source_path for term in ("korrespondenz", "anschreiben", "brief")):
        return DocumentType.CORRESPONDENCE
    if "mietvertrag" in source_path:
        return DocumentType.CONTRACT
    haystack = f"{folder_path}/{file_name}\n{text[:10000]}".casefold()
    scored = [
        (sum(signal in haystack for signal in signals), document_type)
        for document_type, signals in _SIGNALS
    ]
    score, result = max(scored, key=lambda item: item[0])
    return result if score else DocumentType.UNKNOWN
