
import json
import re
from pathlib import Path
from typing import Any

from pyld import jsonld
from rdflib import Dataset, Graph, Namespace, URIRef


CTDL = Namespace("https://purl.org/ctdlasn/terms/")

COMPETENCY_TEXT = CTDL.competencyText
COMPETENCY_CATEGORY = CTDL.competencyCategory
IS_CHILD_OF = CTDL.isChildOf
HAS_CHILD = CTDL.hasChild


class GraphRetriever:
    """
    Load the O*NET Software Skills JSON-LD knowledge graph
    and retrieve competencies with their graph relationships.
    """

    def __init__(self, jsonld_path: str | Path | None = None):
        project_root = Path(__file__).resolve().parents[2]

        self.jsonld_path = (
            Path(jsonld_path)
            if jsonld_path
            else project_root
            / "data"
            / "corpus_B"
            / "graph_data_software_skill"
            / "Software_Skills_Competencies.json"
        )

        self.dataset = Dataset()
        self.graph = Graph()

        # Graph indexes
        self.labels: dict[str, str] = {}
        self.categories: dict[str, set[str]] = {}
        self.parents: dict[str, set[str]] = {}
        self.children: dict[str, set[str]] = {}

        self.load_graph()
        self.build_indexes()

    @staticmethod
    def normalize(text: str) -> str:
        """Normalize text for case-insensitive keyword matching."""
        return re.sub(r"\s+", " ", text.lower()).strip()

    @staticmethod
    def tokenize(text: str) -> set[str]:
        """Extract simple alphanumeric tokens."""
        return set(re.findall(r"[a-z0-9]+", text.lower()))

    def load_graph(self) -> None:
        """Convert JSON-LD into N-Quads and load it into RDFLib."""

        if not self.jsonld_path.exists():
            raise FileNotFoundError(
                f"JSON-LD file not found: {self.jsonld_path}"
            )

        print("[Graph] Loading JSON-LD file...")

        with self.jsonld_path.open("r", encoding="utf-8") as file:
            jsonld_data = json.load(file)

        print("[Graph] Converting JSON-LD to N-Quads...")

        nquads_data = jsonld.to_rdf(
            jsonld_data,
            options={"format": "application/n-quads"},
        )

        print("[Graph] Parsing N-Quads...")

        self.dataset.parse(
            data=nquads_data,
            format="nquads",
        )

        # Merge named graphs into one graph for querying.
        for subject, predicate, obj, graph_name in self.dataset.quads(
            (None, None, None, None)
        ):
            self.graph.add((subject, predicate, obj))

        print("[Graph] Loading completed.")
        print(f"[Graph] RDF triples: {len(self.graph):,}")

    def build_indexes(self) -> None:
        """Build lookup indexes from RDF triples."""

        print("[Graph] Building competency indexes...")

        # Read competency labels using SPARQL.
        query = """
        PREFIX ctdl: <https://purl.org/ctdlasn/terms/>

        SELECT ?resource ?label
        WHERE {
            ?resource ctdl:competencyText ?label .
        }
        """

        for row in self.graph.query(query):
            resource = str(row.resource)
            label = str(row.label).strip()

            if label:
                self.labels[resource] = label

        # Read competency categories.
        for subject, obj in self.graph.subject_objects(
            COMPETENCY_CATEGORY
        ):
            self.categories.setdefault(str(subject), set()).add(
                str(obj)
            )

        # Read parent relationships.
        for child, parent in self.graph.subject_objects(IS_CHILD_OF):
            child_uri = str(child)
            parent_uri = str(parent)

            self.parents.setdefault(child_uri, set()).add(parent_uri)
            self.children.setdefault(parent_uri, set()).add(child_uri)

        # Also read explicit hasChild relationships.
        for parent, child in self.graph.subject_objects(HAS_CHILD):
            parent_uri = str(parent)
            child_uri = str(child)

            self.children.setdefault(parent_uri, set()).add(child_uri)
            self.parents.setdefault(child_uri, set()).add(parent_uri)

        print(f"[Graph] Competency labels: {len(self.labels):,}")
        print(f"[Graph] Resources with categories: {len(self.categories):,}")
        print(f"[Graph] Resources with parents: {len(self.parents):,}")
        print(f"[Graph] Resources with children: {len(self.children):,}")

    def _resource_details(self, resource_uri: str) -> dict[str, Any]:
        """Return the label and direct relationships of one resource."""

        parent_uris = sorted(self.parents.get(resource_uri, set()))
        child_uris = sorted(self.children.get(resource_uri, set()))

        return {
            "uri": resource_uri,
            "label": self.labels.get(resource_uri, resource_uri.rsplit("/", 1)[-1]),
            "categories": sorted(self.categories.get(resource_uri, set())),
            "parents": [
                {
                    "uri": uri,
                    "label": self.labels.get(
                        uri, uri.rsplit("/", 1)[-1]
                    ),
                }
                for uri in parent_uris
            ],
            "children": [
                {
                    "uri": uri,
                    "label": self.labels.get(
                        uri, uri.rsplit("/", 1)[-1]
                    ),
                }
                for uri in child_uris
            ],
        }

    def search_competencies(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """
        Search competency labels using lexical matching.

        This is graph keyword retrieval, not semantic vector search.
        """

        query = self.normalize(query)

        if not query:
            return []

        query_tokens = self.tokenize(query)
        results = []

        for resource_uri, label in self.labels.items():
            normalized_label = self.normalize(label)
            label_tokens = self.tokenize(normalized_label)

            overlap = query_tokens.intersection(label_tokens)

            if not overlap and query not in normalized_label:
                continue

            # Exact phrase matches receive a higher score.
            score = len(overlap) / max(len(query_tokens), 1)

            if query in normalized_label:
                score += 1.0

            details = self._resource_details(resource_uri)
            details["score"] = round(score, 4)

            results.append(details)

        results.sort(
            key=lambda item: item["score"],
            reverse=True,
        )

        return results[:top_k]

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """
        Retrieve matching competencies and their direct graph context.
        """

        matches = self.search_competencies(
            query=query,
            top_k=top_k,
        )

        return {
            "query": query,
            "matches_count": len(matches),
            "matches": matches,
        }

    @staticmethod
    def format_context(result: dict[str, Any]) -> str:
        """Format graph results as context for an LLM."""

        if not result["matches"]:
            return "No matching competencies were found in the knowledge graph."

        sections = []

        for index, item in enumerate(result["matches"], start=1):
            lines = [
                f"Competency {index}: {item['label']}",
                f"Resource URI: {item['uri']}",
            ]

            if item["categories"]:
                lines.append(
                    f"Categories: {', '.join(item['categories'])}"
                )

            if item["parents"]:
                parent_names = [
                    parent["label"] for parent in item["parents"]
                ]
                lines.append(
                    f"Parent competencies: {', '.join(parent_names)}"
                )

            if item["children"]:
                child_names = [
                    child["label"] for child in item["children"]
                ]
                lines.append(
                    f"Child competencies: {', '.join(child_names)}"
                )

            sections.append("\n".join(lines))

        return "\n\n".join(sections)


if __name__ == "__main__":
    retriever = GraphRetriever()

    # This competency was observed in the RDF conversion output.
    question = "Halogen e360"

    result = retriever.retrieve(
        query=question,
        top_k=5,
    )

    print("\n=== GRAPH RETRIEVAL RESULTS ===")
    print(json.dumps(result, indent=2, ensure_ascii=False))

    print("\n=== LLM CONTEXT ===")
    print(retriever.format_context(result))
