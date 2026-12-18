from app.domain.models import DocumentType
from app.services.classification import classify_document


def test_lease_title_wins_over_utility_terms_in_body() -> None:
    document_type = classify_document(
        file_name="Mietvertrag — Schützenstr.41 WE354.pdf",
        folder_path="354/05_Mieter/Akca",
        text="Betriebskosten, Nebenkosten, Heizkosten und Hausgeld",
    )

    assert document_type is DocumentType.CONTRACT
