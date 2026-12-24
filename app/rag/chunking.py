import json
from pathlib import Path
from typing import Any


def load_json(file_path: str) -> dict[str, Any]:
    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def value_to_text(value: Any) -> str:
    """Convert JSON values into readable text."""
    if value is None:
        return ""

    if isinstance(value, list):
        return ", ".join(str(item) for item in value)

    if isinstance(value, dict):
        return ", ".join(
            f"{key}: {val}" for key, val in value.items()
        )

    return str(value)


def create_chunks(
    json_path: str,
    output_path: str = "data/corpus_B/onet_chunks.json",
) -> list[dict]:
    data = load_json(json_path)

    table_id = data.get("table_id", "onet_table")
    table_title = data.get("title", table_id)
    table_description = data.get("description", "")

    rows = data.get("row", [])

    if isinstance(rows, dict):
        rows = [rows]

    if not isinstance(rows, list):
        raise ValueError("The JSON 'row' field must be a list or an object.")

    chunks = []

    for index, row in enumerate(rows):

        if not isinstance(row, dict):
            continue

        content = [
            "Dataset: O*NET",
            f"Table: {table_title}",
        ]

        if table_description:
            content.append(f"Description: {table_description}")

        for key, value in row.items():
            text_value = value_to_text(value)

            if text_value:
                readable_key = key.replace("_", " ").title()
                content.append(f"{readable_key}: {text_value}")

        chunk_text = "\n".join(content)

        row_identifier = (
            row.get("onetsoc_code")
            or row.get("element_id")
            or row.get("id")
            or str(index)
        )

        chunks.append({
            "chunk_id": f"{table_id}_{row_identifier}",
            "text": chunk_text,
            "metadata": {
                "source": Path(json_path).name,
                "table_id": table_id,
                "table_title": table_title,
                "row_index": index,
                **row,
            },
        })

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", encoding="utf-8") as file:
        json.dump(chunks, file, ensure_ascii=False, indent=2)

    print(f"Created {len(chunks)} chunks.")
    print(f"Output: {output_path}")

    return chunks


if __name__ == "__main__":
    create_chunks(
        json_path="data/corpus_B/software_skill.json"
    )