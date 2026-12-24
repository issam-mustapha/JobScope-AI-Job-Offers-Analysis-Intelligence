import json

from app.rag.chunking import create_chunks


def test_create_chunks(tmp_path):
    input_file = tmp_path / "software_skill.json"
    output_file = tmp_path / "chunks.json"

    data = {
        "table_id": "software_skills",
        "title": "Software Skills",
        "description": "Software examples",
        "row": [
            {
                "onetsoc_code": "11-1011.00",
                "title": "Chief Executives",
                "workplace_example": "Adobe Acrobat",
                "element_name": "Document management software",
            },
            {
                "onetsoc_code": "15-1252.00",
                "title": "Software Developers",
                "workplace_example": "Python",
            },
        ],
    }

    input_file.write_text(
        json.dumps(data),
        encoding="utf-8",
    )

    chunks = create_chunks(
        json_path=str(input_file),
        output_path=str(output_file),
    )

    assert len(chunks) == 2

    assert chunks[0]["chunk_id"] == (
        "software_skills_11-1011.00"
    )

    assert "Chief Executives" in chunks[0]["text"]
    assert "Adobe Acrobat" in chunks[0]["text"]

    assert chunks[0]["metadata"]["onetsoc_code"] == "11-1011.00"

    assert output_file.exists()

    saved_chunks = json.loads(
        output_file.read_text(encoding="utf-8")
    )

    assert len(saved_chunks) == 2