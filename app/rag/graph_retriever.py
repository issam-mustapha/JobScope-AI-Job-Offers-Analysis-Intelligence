
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from pyld import jsonld
from rdflib import Dataset, Graph, Namespace


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

GRAPH_DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "corpus_B"
    / "graph_data_software_skill"
)

DEFAULT_JSONLD_PATH = (
    GRAPH_DATA_DIR / "Software_Skills_Competencies.json"
)

REMOTE_CONTEXT_URL = (
    "https://credreg.net/ctdlasn/schema/context/json"
)

LOCAL_CONTEXT_PATH = (
    GRAPH_DATA_DIR / "ctdlasn_context.json"
)


# ============================================================
# RDF Namespaces and predicates
# ============================================================

CTDL = Namespace("https://purl.org/ctdlasn/terms/")

COMPETENCY_TEXT = CTDL.competencyText
COMPETENCY_CATEGORY = CTDL.competencyCategory
IS_CHILD_OF = CTDL.isChildOf
HAS_CHILD = CTDL.hasChild


# ============================================================
# Local JSON-LD Context Loader
# ============================================================

def local_jsonld_document_loader(
    url: str,
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Load the CTDL-ASN JSON-LD context from the local filesystem.

    This avoids remote HTTP requests during JSON-LD conversion.
    """

    if url != REMOTE_CONTEXT_URL:
        raise ValueError(
            f"Unexpected JSON-LD context URL: {url}"
        )

    if not LOCAL_CONTEXT_PATH.exists():
        raise FileNotFoundError(
            "Local JSON-LD context not found:\n"
            f"{LOCAL_CONTEXT_PATH}\n"
            "Download ctdlasn_context.json before loading the graph."
        )

    with LOCAL_CONTEXT_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        context_document = json.load(file)

    return {
        "contextUrl": None,
        "documentUrl": url,
        "document": context_document,
    }


# ============================================================
# Graph Retriever
# ============================================================

class GraphRetriever:
    """
    Load the O*NET Software Skills JSON-LD knowledge graph
    and retrieve competencies with their graph relationships.
    """

    def __init__(
        self,
        jsonld_path: str | Path | None = None,
    ) -> None:

        self.jsonld_path = (
            Path(jsonld_path)
            if jsonld_path
            else DEFAULT_JSONLD_PATH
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

    # ========================================================
    # Text utilities
    # ========================================================

    @staticmethod
    def normalize(text: str) -> str:
        """Normalize text for case-insensitive keyword matching."""

        return re.sub(
            r"\s+",
            " ",
            text.lower(),
        ).strip()

    @staticmethod
    def tokenize(text: str) -> set[str]:
        """Extract simple alphanumeric tokens."""

        return set(
            re.findall(
                r"[a-z0-9]+",
                text.lower(),
            )
        )

    # ========================================================
    # Load RDF Graph
    # ========================================================

    def load_graph(self) -> None:
        """
        Convert JSON-LD into N-Quads using the local context
        and load the resulting RDF data into RDFLib.
        """

        if not self.jsonld_path.exists():
            raise FileNotFoundError(
                f"JSON-LD file not found: {self.jsonld_path}"
            )

        if not LOCAL_CONTEXT_PATH.exists():
            raise FileNotFoundError(
                "Local JSON-LD context not found: "
                f"{LOCAL_CONTEXT_PATH}"
            )

        print("[Graph] Loading JSON-LD file...")

        with self.jsonld_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            jsonld_data = json.load(file)

        print("[Graph] Converting JSON-LD to N-Quads...")
        print("[Graph] Using local CTDL-ASN context...")

        nquads_data = jsonld.to_rdf(
            jsonld_data,
            options={
                "format": "application/n-quads",
                "documentLoader": local_jsonld_document_loader,
            },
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
            self.graph.add(
                (subject, predicate, obj)
            )

        print("[Graph] Loading completed.")
        print(f"[Graph] RDF triples: {len(self.graph):,}")

    # ========================================================
    # Build Graph Indexes
    # ========================================================

    def build_indexes(self) -> None:
        """Build lookup indexes from RDF triples."""

        print("[Graph] Building competency indexes...")

        # ----------------------------------------------------
        # Competency labels
        # ----------------------------------------------------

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

        # ----------------------------------------------------
        # Competency categories
        # ----------------------------------------------------

        for subject, obj in self.graph.subject_objects(
            COMPETENCY_CATEGORY
        ):
            self.categories.setdefault(
                str(subject),
                set(),
            ).add(str(obj))

        # ----------------------------------------------------
        # Parent relationships: isChildOf
        # ----------------------------------------------------

        for child, parent in self.graph.subject_objects(
            IS_CHILD_OF
        ):
            child_uri = str(child)
            parent_uri = str(parent)

            self.parents.setdefault(
                child_uri,
                set(),
            ).add(parent_uri)

            self.children.setdefault(
                parent_uri,
                set(),
            ).add(child_uri)

        # ----------------------------------------------------
        # Child relationships: hasChild
        # ----------------------------------------------------

        for parent, child in self.graph.subject_objects(
            HAS_CHILD
        ):
            parent_uri = str(parent)
            child_uri = str(child)

            self.children.setdefault(
                parent_uri,
                set(),
            ).add(child_uri)

            self.parents.setdefault(
                child_uri,
                set(),
            ).add(parent_uri)

        print(
            f"[Graph] Competency labels: {len(self.labels):,}"
        )
        print(
            f"[Graph] Resources with categories: "
            f"{len(self.categories):,}"
        )
        print(
            f"[Graph] Resources with parents: "
            f"{len(self.parents):,}"
        )
        print(
            f"[Graph] Resources with children: "
            f"{len(self.children):,}"
        )

    # ========================================================
    # Resource Details
    # ========================================================

    def _resource_details(
        self,
        resource_uri: str,
    ) -> dict[str, Any]:
        """Return the label and direct relationships of a resource."""

        parent_uris = sorted(
            self.parents.get(resource_uri, set())
        )

        child_uris = sorted(
            self.children.get(resource_uri, set())
        )

        return {
            "uri": resource_uri,

            "label": self.labels.get(
                resource_uri,
                resource_uri.rsplit("/", 1)[-1],
            ),

            "categories": sorted(
                self.categories.get(resource_uri, set())
            ),

            "parents": [
                {
                    "uri": uri,
                    "label": self.labels.get(
                        uri,
                        uri.rsplit("/", 1)[-1],
                    ),
                }
                for uri in parent_uris
            ],

            "children": [
                {
                    "uri": uri,
                    "label": self.labels.get(
                        uri,
                        uri.rsplit("/", 1)[-1],
                    ),
                }
                for uri in child_uris
            ],
        }

    # ========================================================
    # Competency Search
    # ========================================================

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

        if not query or top_k <= 0:
            return []

        query_tokens = self.tokenize(query)

        if not query_tokens:
            return []

        results: list[dict[str, Any]] = []

        for resource_uri, label in self.labels.items():

            normalized_label = self.normalize(label)
            label_tokens = self.tokenize(normalized_label)

            overlap = query_tokens.intersection(
                label_tokens
            )

            if not overlap and query not in normalized_label:
                continue

            # Exact phrase matches receive a higher score.
            score = (
                len(overlap) / max(len(query_tokens), 1)
            )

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

    # ========================================================
    # Retrieve
    # ========================================================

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

    # ========================================================
    # Format LLM Context
    # ========================================================

    @staticmethod
    def format_context(
        result: dict[str, Any],
    ) -> str:
        """Format graph results as context for an LLM."""

        if not result.get("matches"):
            return (
                "No matching competencies were found "
                "in the knowledge graph."
            )

        sections = []

        for index, item in enumerate(
            result["matches"],
            start=1,
        ):

            lines = [
                f"Competency {index}: {item['label']}",
                f"Resource URI: {item['uri']}",
            ]

            if item["categories"]:
                lines.append(
                    "Categories: "
                    + ", ".join(item["categories"])
                )

            if item["parents"]:
                parent_names = [
                    parent["label"]
                    for parent in item["parents"]
                ]

                lines.append(
                    "Parent competencies: "
                    + ", ".join(parent_names)
                )

            if item["children"]:
                child_names = [
                    child["label"]
                    for child in item["children"]
                ]

                lines.append(
                    "Child competencies: "
                    + ", ".join(child_names)
                )

            sections.append(
                "\n".join(lines)
            )

        return "\n\n".join(sections)


# ============================================================
# Standalone Test
# ============================================================

if __name__ == "__main__":

    retriever = GraphRetriever()

    question = "Halogen e360"

    result = retriever.retrieve(
        query=question,
        top_k=5,
    )

    print("\n=== GRAPH RETRIEVAL RESULTS ===")

    print(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
        )
    )

    print("\n=== LLM CONTEXT ===")

    print(
        retriever.format_context(result)
    )
