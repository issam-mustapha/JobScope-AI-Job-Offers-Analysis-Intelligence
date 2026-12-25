# JobScope AI — Semantic Search, RAG & GraphRAG for Job Skills Intelligence

**Master Intelligence Artificielle et Cybersécurité — S3**  
**Text Mining & Social Media Analysis**  
**Université Sultan Moulay Slimane — FSA Béni Mellal**  
**Année universitaire : 2026–2027**

---

# 1. Présentation du projet

**JobScope AI** est un projet de Text Mining visant à exploiter des données professionnelles afin d'analyser les offres d'emploi, les professions et les compétences technologiques associées.

Le projet s'appuie sur deux corpus complémentaires :

- **Corpus A :** données d'offres d'emploi destinées à l'analyse, à la classification et à l'extraction d'informations.
- **Corpus B :** données de référence O*NET décrivant les professions, les logiciels et les compétences technologiques associées.

Dans le cadre de ce projet, nous avons développé un système de recherche intelligente permettant d'interroger les données O*NET en langage naturel.

Le système combine plusieurs approches :

- Semantic Search basée sur les embeddings.
- Recherche vectorielle avec Qdrant.
- Filtrage par métadonnées.
- Retrieval-Augmented Generation (RAG).
- Construction et exploitation d'un Knowledge Graph à partir de données RDF/JSON-LD.
- GraphRAG pour exploiter les relations entre logiciels, compétences et professions.
- Évaluation quantitative de la qualité de la récupération.

L'objectif est de dépasser une simple recherche par mots-clés en exploitant à la fois la similarité sémantique et les relations structurées présentes dans les données.

# 2. Architecture générale

Le système développé est organisé autour de deux approches complémentaires.

**Approche 1 — Semantic Search & Vector RAG**

Cette approche transforme les enregistrements O*NET en représentations vectorielles afin de retrouver les informations pertinentes à partir d'une question utilisateur.

**Approche 2 — Knowledge Graph & GraphRAG**

Cette approche exploite les relations présentes dans la taxonomie RDF des compétences logicielles et les associations entre professions et logiciels dans O*NET.

```text
                       JOBSCOPE AI
                            |
              +-------------+-------------+
              |                           |
              v                           v
      SEMANTIC SEARCH                 GRAPH RAG
        & VECTOR RAG               & KNOWLEDGE GRAPH
              |                           |
              v                           v
      O*NET software_skill.json    O*NET software_skill.json
              |                           |
              v                           v
      Data Transformation          JSON-LD RDF Dataset
              |                           |
              v                           v
         Text Chunking               RDF Parsing
              |                           |
              v                           v
       Embedding Generation        Knowledge Graph
              |                           |
              v                           v
           Qdrant                 Software Mapping
              |                           |
              v                           v
      Vector Retrieval             Graph Retrieval
              |                           |
              v                           v
      Metadata Filtering          Occupation Retrieval
              |                           |
              v                           v
       Context Building           RDF Relationships
              |                           |
              v                           v
          OpenAI LLM                 Graph Context
              |                           |
              v                           v
       Natural Language Answer   Retrieved Graph Results
              |                           |
              +-------------+-------------+
                            |
                            v
                    FastAPI Integration
```

# 3. Semantic Search — Recherche sémantique

## 3.1. Principe

La recherche sémantique consiste à retrouver des informations en fonction du sens d'une question plutôt que de rechercher uniquement des correspondances exactes entre les mots.

Par exemple, une question telle que :

```text
Which software skills are associated with Labor Relations Specialists?
```

est transformée en représentation vectorielle afin de rechercher les enregistrements les plus proches dans l'espace des embeddings.

Cette approche permet de comparer les significations représentées par les vecteurs.

## 3.2. Modèle d'embedding utilisé

Nous utilisons le modèle :

```text
text-embedding-3-small
```

Il est utilisé pour encoder :

- Les chunks issus des données O*NET.
- Les questions formulées par les utilisateurs.

Les deux types de textes sont ainsi représentés dans le même espace vectoriel.

## 3.3. Similarité cosinus

La comparaison entre le vecteur de la question et les vecteurs des documents repose sur la distance cosinus.

\[
\operatorname{CosineSimilarity}(A,B)=
\frac{A\cdot B}{\|A\|\times\|B\|}
\]

Une similarité élevée indique une proximité entre les représentations vectorielles.

Il est important de noter que le score représente une mesure de similarité et non une probabilité de véracité.

# 4. Source de données : O*NET

## 4.1. Dataset Software Skills

Le système exploite principalement le fichier :

```text
data/corpus_B/software_skill.json
```

Ce dataset contient **31 821 enregistrements** associant des professions à des logiciels utilisés dans leur environnement professionnel.

Les principaux champs exploités sont :

| Champ | Description |
|---|---|
| `onetsoc_code` | Identifiant de la profession |
| `title` | Intitulé de la profession |
| `workplace_example` | Exemple de logiciel utilisé |
| `element_id` | Identifiant de l'élément |
| `element_name` | Catégorie ou description du logiciel |
| `hot_technology` | Indicateur Hot Technology |
| `in_demand` | Indicateur In Demand |

Exemple :

```json
{
  "onetsoc_code": "11-1011.00",
  "title": "Chief Executives",
  "workplace_example": "Adobe Acrobat",
  "element_id": "2.E.5.b",
  "element_name": "Document management software",
  "hot_technology": "Y",
  "in_demand": "N"
}
```

Les valeurs originales sont conservées afin de garantir la traçabilité des informations récupérées.

# 5. Préparation des données et Chunking

Avant l'indexation vectorielle, les enregistrements structurés sont transformés en représentations textuelles.

Le processus comprend :

1. Chargement du fichier JSON.
2. Extraction des champs pertinents.
3. Construction d'un contenu textuel descriptif.
4. Conservation des métadonnées.
5. Génération des chunks.

Exemple de représentation textuelle :

```text
Occupation: Chief Executives.
Software: Adobe Acrobat.
Software category: Document management software.
Hot technology: Y.
In demand: N.
```

Chaque enregistrement constitue une unité d'information associée à une profession et à un logiciel.

Le processus a généré :

**31 821 chunks**

Fichier intermédiaire :

```text
data/corpus_B/onet_chunks.json
```

# 6. Indexation vectorielle avec Qdrant

## 6.1. Présentation

Nous utilisons **Qdrant** comme base de données vectorielle.

Il permet de stocker les embeddings ainsi que les métadonnées associées aux chunks.

La collection utilisée est :

```text
onet_software_skills
```

Configuration :

```env
QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=onet_software_skills
```

Qdrant est exécuté localement avec Docker.

## 6.2. Structure des données indexées

Chaque point contient :

- Un identifiant.
- Un vecteur numérique.
- Un payload contenant le texte et les métadonnées.

Exemple simplifié :

```json
{
  "id": 1,
  "vector": [0.012, -0.034, 0.056],
  "payload": {
    "title": "Chief Executives",
    "onetsoc_code": "11-1011.00",
    "workplace_example": "Adobe Acrobat",
    "element_name": "Document management software",
    "hot_technology": "Y",
    "in_demand": "N"
  }
}
```

La collection est configurée avec la distance :

```text
COSINE
```

# 7. Vector RAG — Retrieval-Augmented Generation

## 7.1. Fonctionnement

Le module RAG permet de répondre à des questions en utilisant les informations réellement présentes dans la base O*NET.

Le pipeline est composé des étapes suivantes :

1. Réception de la question.
2. Génération de son embedding.
3. Application des filtres de métadonnées disponibles.
4. Recherche vectorielle dans Qdrant.
5. Récupération des chunks pertinents.
6. Construction du contexte.
7. Transmission du contexte et de la question au LLM.
8. Génération de la réponse.

## 7.2. Metadata Filtering

La recherche vectorielle est combinée avec des filtres structurés.

Les champs utilisés comprennent :

| Champ | Fonction |
|---|---|
| `title` | Filtrage par profession |
| `onetsoc_code` | Filtrage par code O*NET |
| `hot_technology` | Filtrage des technologies Hot |
| `in_demand` | Filtrage des logiciels demandés |

Exemple :

```python
models.Filter(
    must=[
        models.FieldCondition(
            key="title",
            match=models.MatchValue(
                value="Chief Executives"
            )
        )
    ]
)
```

Cette approche permet de limiter les documents candidats avant leur classement par similarité vectorielle.

## 7.3. Top-K Retrieval

La récupération utilise la méthode `query_points` de Qdrant.

Exemple :

```python
response = qdrant_client.query_points(
    collection_name=COLLECTION_NAME,
    query=query_vector,
    query_filter=metadata_filter,
    limit=4,
    with_payload=True,
    with_vectors=False
)
```

Le système récupère au maximum quatre chunks dans cette configuration.

## 7.4. Context Building et génération

Les informations récupérées sont transformées en contexte documentaire.

Le contexte est ensuite transmis à un modèle de langage via l'API OpenAI.

Le LLM est chargé de synthétiser les informations disponibles et de produire une réponse en langage naturel.

Les valeurs manquantes doivent être traitées explicitement :

- `Y` : valeur positive.
- `N` : valeur négative.
- Valeur vide : information non renseignée.

Le LLM ne doit pas interpréter une valeur vide comme une valeur positive ou négative.

# 8. Knowledge Graph — Construction du graphe de connaissances

## 8.1. Source RDF

En complément du dataset tabulaire O*NET, nous avons exploité un fichier RDF au format JSON-LD :

```text
data/corpus_B/graph_data_software_skill/
    Software_Skills_Competencies.json
```

Ce fichier représente une taxonomie de compétences logicielles issue du modèle de contenu O*NET.

La structure JSON-LD contient :

```text
@context
@id
@graph
```

Le graphe contient **9 069 ressources** dans son tableau `@graph`.

## 8.2. Conversion RDF

Le fichier JSON-LD est converti en représentation RDF à l'aide de PyLD, puis chargé et exploité avec RDFLib.

Le processus réalisé est :

```text
JSON-LD
   |
   v
PyLD Conversion
   |
   v
N-Quads
   |
   v
RDFLib
   |
   v
RDF Graph
```

Résultat de la conversion :

| Élément | Nombre |
|---|---:|
| Ressources JSON-LD | 9 069 |
| Triples RDF | 64 076 |
| `competencyText` | 9 068 |
| `isPartOf` | 9 068 |
| `isChildOf` | 9 051 |
| `competencyCategory` | 9 051 |
| `hasChild` | 151 |

## 8.3. Relations exploitées

Nous avons identifié et exploité plusieurs propriétés RDF :

| Propriété | Signification |
|---|---|
| `competencyText` | Libellé de la compétence |
| `isPartOf` | Relation d'appartenance |
| `isChildOf` | Relation avec un parent |
| `hasChild` | Relation avec un enfant |
| `competencyCategory` | Catégorie de compétence |
| `isTopChildOf` | Relation avec un élément supérieur |
| `hasTopChild` | Relation avec les éléments supérieurs |

Les relations hiérarchiques permettent de retrouver le contexte d'une compétence logicielle au-delà de son simple libellé.

## 8.4. Construction des index du graphe

Le module :

```text
app/rag/graph_retriever.py
```

permet de charger le graphe RDF et de construire des index internes :

- Index des labels.
- Index des catégories.
- Index des parents.
- Index des enfants.

Il fournit également une recherche lexicale de compétences à partir d'une question.

La recherche retourne les ressources correspondantes ainsi que leurs relations RDF.

# 9. Software Mapping — Liaison entre O*NET et RDF

## 9.1. Problématique

Le dataset `software_skill.json` associe directement des logiciels à des professions.

En revanche, le graphe RDF représente principalement une taxonomie de compétences logicielles et leurs relations hiérarchiques.

Les deux sources ne possèdent donc pas nécessairement une relation directe entre une profession et une ressource RDF.

Pour les exploiter ensemble, nous avons développé une étape de mapping entre les noms des logiciels présents dans O*NET et les labels des ressources RDF.

## 9.2. Stratégie de mapping

Le fichier utilisé est :

```text
app/rag/graph_indexer.py
```

La stratégie implémentée repose sur :

1. Chargement des enregistrements O*NET.
2. Extraction des noms de logiciels depuis `workplace_example`.
3. Normalisation des noms.
4. Recherche de correspondances exactes dans les labels RDF.
5. Association des ressources RDF correspondantes aux enregistrements O*NET.
6. Enregistrement des résultats enrichis.

Le fichier généré est :

```text
data/processed/onet_software_skills_graph.json
```

## 9.3. Résultats du mapping

Le processus a produit les résultats suivants :

| Indicateur | Résultat |
|---|---:|
| Total des enregistrements O*NET | 31 821 |
| Enregistrements correspondants | 31 179 |
| Enregistrements sans correspondance | 642 |
| Noms de logiciels uniques recherchés | 8 751 |
| Noms de logiciels manquants | 0 |

Le taux de correspondance au niveau des enregistrements est :

\[
Mapping\ Rate =
\frac{31179}{31821}\times100
\]

\[
Mapping\ Rate \approx 97.98\%
\]

Ce résultat représente la couverture du mapping exact. Il ne constitue pas, à lui seul, une mesure indépendante de la précision sémantique de chaque correspondance.

## 9.4. Validation du mapping

Nous avons également développé un script de validation :

```text
app/rag/validate_graph_mapping.py
```

Il génère plusieurs fichiers de contrôle :

```text
data/processed/graph_validation/
│
├── summary.json
├── unmatched_records.json
├── unmatched_software_names.json
└── multiple_rdf_matches.json
```

Ces fichiers permettent d'identifier :

- Les enregistrements sans correspondance.
- Les noms de logiciels non retrouvés.
- Les logiciels associés à plusieurs ressources RDF.

Les correspondances multiples sont conservées afin de ne pas supprimer des relations potentiellement pertinentes.

# 10. GraphRAG — Retrieval basé sur le Knowledge Graph

## 10.1. Objectif

Le GraphRAG exploite conjointement :

- Les associations profession → logiciel issues d'O*NET.
- Les ressources et relations hiérarchiques du graphe RDF.

Contrairement au Vector RAG, qui classe les chunks selon leur similarité vectorielle, cette approche utilise les correspondances entre les professions et les ressources du Knowledge Graph.

## 10.2. Architecture

Le module principal est :

```text
app/rag/graph_rag_retriever.py
```

Son fonctionnement est organisé comme suit :

```text
             User Question
                   |
                   v
          Occupation Search
                   |
                   v
         O*NET Occupation Records
                   |
                   v
          Software Associations
                   |
                   v
           RDF Resource Mapping
                   |
                   v
        Knowledge Graph Relations
                   |
                   v
            Context Building
                   |
                   v
          Retrieved Graph Results
```

## 10.3. Fonctionnalités implémentées

Le GraphRAG Retriever réalise les opérations suivantes :

1. Chargement du mapping O*NET/RDF.
2. Regroupement des enregistrements par profession.
3. Recherche lexicale des professions à partir de la question.
4. Extraction des logiciels associés à chaque profession.
5. Déduplication des ressources RDF à partir de leurs URI.
6. Récupération des détails des ressources dans le graphe.
7. Extraction des parents et des enfants.
8. Construction du contexte final.

Si aucune profession n'est retrouvée, le système utilise une recherche directe dans les compétences RDF comme solution de repli.

## 10.4. Exemple de question

```text
Which software skills are associated with Chief Executives?
```

Le système recherche la profession, récupère ses associations logicielles dans O*NET, puis enrichit les logiciels retrouvés avec les informations disponibles dans le graphe RDF.

Les résultats peuvent contenir :

- Le nom de la profession.
- Les logiciels associés.
- Les labels RDF correspondants.
- Les URI des ressources.
- Les relations parentes.
- Les relations enfants.
- Les catégories disponibles.

**Limitation actuelle :** la recherche des professions repose principalement sur une correspondance lexicale. Le module ne constitue pas encore une recherche sémantique d'occupations basée sur des embeddings.

# 11. Évaluation quantitative du GraphRAG

## 11.1. Objectif

Nous avons développé une évaluation quantitative pour mesurer la capacité du GraphRAG à retrouver les logiciels associés aux professions.

L'évaluation utilise un fichier de référence :

```text
data/corpus_B/software_occupation_ground_truth.json
```

Ce fichier contient les associations de référence entre les noms de logiciels et les professions.

Le script d'évaluation est :

```text
app/rag/evaluate_graph_rag.py
```

Les résultats sont enregistrés dans :

```text
results/graph_rag_evaluation/
    graph_rag_quantitative_evaluation.json
```

## 11.2. Métriques utilisées

L'évaluation utilise les métriques suivantes :

| Métrique | Description |
|---|---|
| Precision@K | Proportion des résultats récupérés qui sont pertinents |
| Recall@K | Proportion des éléments pertinents retrouvés |
| F1@K | Moyenne harmonique de la précision et du rappel |
| MRR | Rang moyen du premier résultat pertinent |
| Coverage | Proportion des questions ayant obtenu au moins un résultat |

La configuration utilisée pour l'évaluation est :

```text
Number of occupation questions: 90
Top-K: 10
```

## 11.3. Résultats obtenus

<details>
<summary>Résultats de l'évaluation GraphRAG</summary>

| Métrique | Résultat |
|---|---:|
| Macro Precision@10 | 0.127778 |
| Macro Recall@10 | 0.957407 |
| Macro F1@10 | 0.220888 |
| Micro Precision@10 | 0.127778 |
| Micro Recall@10 | 0.942623 |
| Micro F1@10 | 0.225049 |
| MRR | 0.426086 |
| Coverage | 1.000000 |

</details>

Autres résultats :

| Indicateur | Résultat |
|---|---:|
| Questions évaluées | 90 |
| Logiciels attendus | 122 |
| Logiciels pertinents retrouvés | 115 |
| Questions avec résultats | 90 |

## 11.4. Interprétation

Les résultats montrent que :

- Le système a retourné au moins un résultat pour les 90 questions.
- Le rappel micro atteint environ 94.26 %.
- Le système a retrouvé 115 des 122 associations attendues.
- La précision micro à 10 est d'environ 12.78 %.
- Le MRR atteint environ 42.61 %.

Le rappel élevé indique que le système retrouve une grande partie des logiciels attendus.

En revanche, la précision relativement faible montre que les résultats retournés contiennent également de nombreux éléments non présents dans les associations de référence.

Ces résultats montrent que la récupération fonctionne, mais que le classement et la sélection des professions doivent encore être améliorés.

**Important :** ces métriques évaluent la récupération par rapport au ground truth utilisé. Elles ne mesurent pas directement la qualité des réponses générées par un LLM.

# 12. API REST avec FastAPI

Afin de rendre le système accessible depuis d'autres applications, nous avons développé une API REST avec FastAPI.

## 12.1. Architecture

```text
             Client / Swagger
                    |
                    v
                 FastAPI
                    |
                    v
                API Router
                    |
             +------+------+
             |             |
             v             v
          Vector RAG     GraphRAG
             |             |
             v             v
           Qdrant      Knowledge Graph
             |             |
             +------+------+
                    |
                    v
              JSON Response
```

## 12.2. Endpoints

Les endpoints déjà présents dans la version précédente comprennent :

| Méthode | Endpoint | Description |
|---|---|---|
| GET | `/` | Présentation de l'API |
| GET | `/health` | Vérification de l'état de l'API |
| POST | `/api/v1/rag/ask` | Interrogation du module RAG |

Les fonctionnalités GraphRAG sont développées dans des modules dédiés. Leur exposition via l'API doit correspondre aux routes effectivement intégrées dans `router.py`.

## 12.3. Documentation Swagger

FastAPI fournit une interface interactive :

```text
http://localhost:8000/docs
```

Elle permet de consulter et tester les endpoints disponibles.

# 13. Structure du projet

La structure actuelle du projet comprend les principaux modules suivants :

```text
JobScope-AI/
│
├── app/
│   ├── main.py
│   │
│   ├── api/
│   │   └── router.py
│   │
│   └── rag/
│       ├── chunking.py
│       ├── qdrant_store.py
│       ├── retrieval.py
│       ├── graph_retriever.py
│       ├── graph_indexer.py
│       ├── graph_rag_retriever.py
│       └── evaluate_graph_rag.py
│
├── data/
│   ├── corpus_A/
│   │   └── fake_job_postings_without_label.csv
│   │
│   ├── corpus_B/
│   │   ├── meta_data_software_skill.json
│   │   ├── onet_chunks.json
│   │   ├── software_skill.json
│   │   ├── software_occupation_ground_truth.json
│   │   └── graph_data_software_skill/
│   │       └── Software_Skills_Competencies.json
│   │
│   └── processed/
│       ├── onet_software_skills_graph.json
│       └── graph_validation/
│
├── notebooks/
│   ├── 00_Project_Overview.ipynb
│   ├── Integration/
│   ├── Member_A_Issam/
│   └── Member_B/
│
├── results/
│   └── graph_rag_evaluation/
│
├── tests/
│
├── .env
├── .env.example
├── docker-compose.yml
├── Dockerfile
├── pyproject.toml
├── poetry.lock
└── README.md
```

# 14. Technologies utilisées

| Technologie | Utilisation |
|---|---|
| Python 3.11 | Développement |
| Poetry | Gestion des dépendances |
| Pandas | Manipulation des données |
| OpenAI API | Génération des embeddings et réponses |
| `text-embedding-3-small` | Modèle d'embeddings |
| Qdrant | Stockage et recherche vectorielle |
| Cosine Similarity | Similarité entre embeddings |
| RDF / JSON-LD | Représentation des connaissances |
| PyLD | Conversion JSON-LD vers RDF |
| RDFLib | Chargement et interrogation du graphe |
| FastAPI | Développement de l'API REST |
| Uvicorn | Serveur ASGI |
| Pydantic | Validation des données |
| Docker | Conteneurisation des services |

# 15. Installation et exécution

## 15.1. Prérequis

- Python 3.11
- Poetry
- Docker Desktop
- Clé API OpenAI valide

## 15.2. Cloner le dépôt

```powershell
git clone <GITHUB_REPOSITORY_URL>
cd JobScope-AI
```

## 15.3. Installer les dépendances

```powershell
poetry install
```

## 15.4. Configurer les variables d'environnement

Créer un fichier `.env` :

```env
OPENAI_API_KEY=your_openai_api_key

OPENAI_CHAT_MODEL=your_available_model
OPENAI_EMBEDDING_MODEL=text-embedding-3-small

QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=onet_software_skills
```

Ne jamais publier la clé API sur GitHub.

## 15.5. Démarrer Qdrant

```powershell
docker compose up -d
```

Vérifier :

```powershell
Invoke-RestMethod http://localhost:6333/
```

## 15.6. Lancer l'API

```powershell
poetry run uvicorn app.main:app --reload
```

API :

```text
http://localhost:8000
```

Documentation :

```text
http://localhost:8000/docs
```

# 16. Réalisations actuelles

## Semantic Search & Vector RAG

- [x] Identification et exploration du dataset O*NET.
- [x] Chargement de 31 821 enregistrements.
- [x] Transformation des données structurées en texte.
- [x] Génération de 31 821 chunks.
- [x] Génération des embeddings avec `text-embedding-3-small`.
- [x] Configuration de Qdrant.
- [x] Stockage des vecteurs et métadonnées.
- [x] Recherche vectorielle par similarité cosinus.
- [x] Filtrage par profession et code O*NET.
- [x] Filtrage par `hot_technology` et `in_demand`.
- [x] Récupération Top-K.
- [x] Construction du contexte.
- [x] Génération de réponses avec OpenAI.

## Knowledge Graph

- [x] Exploration du fichier JSON-LD.
- [x] Conversion JSON-LD vers RDF.
- [x] Chargement du graphe avec RDFLib.
- [x] Exploration des 64 076 triples.
- [x] Extraction des labels et catégories.
- [x] Extraction des relations parentes et enfants.
- [x] Construction des index RDF.
- [x] Recherche lexicale de compétences.

## Software Mapping

- [x] Extraction des logiciels depuis O*NET.
- [x] Normalisation des noms.
- [x] Mapping exact entre les logiciels O*NET et les labels RDF.
- [x] Génération du fichier enrichi.
- [x] Couverture du mapping de 97.98 % au niveau des enregistrements.
- [x] Identification des correspondances manquantes.
- [x] Identification des correspondances multiples.
- [x] Génération des rapports de validation.

## GraphRAG

- [x] Chargement des associations O*NET/RDF.
- [x] Regroupement des données par profession.
- [x] Recherche lexicale des professions.
- [x] Extraction des logiciels associés.
- [x] Déduplication des ressources RDF.
- [x] Enrichissement avec les relations du graphe.
- [x] Construction du contexte GraphRAG.
- [x] Recherche directe de compétences RDF en fallback.

## Évaluation

- [x] Préparation du ground truth.
- [x] Évaluation sur 90 questions de professions.
- [x] Calcul de Precision@K.
- [x] Calcul de Recall@K.
- [x] Calcul de F1@K.
- [x] Calcul de MRR.
- [x] Calcul de Coverage.
- [x] Génération du rapport JSON.

# 17. Limites et perspectives d'amélioration

Les travaux actuels constituent une première version fonctionnelle du système. Plusieurs améliorations restent à réaliser.

## 17.1. Amélioration du GraphRAG

La recherche actuelle des professions est principalement lexicale.

Des améliorations possibles sont :

- Extraction automatique des noms de professions.
- Recherche sémantique des professions.
- Amélioration du classement des occupations candidates.
- Réduction des résultats non pertinents.
- Exploitation plus approfondie des relations du Knowledge Graph.

## 17.2. Recherche hybride

Une approche hybride pourrait combiner :

- Recherche vectorielle.
- Recherche lexicale.
- Recherche structurée.
- Recherche dans le Knowledge Graph.

Cette combinaison pourrait améliorer la pertinence des résultats.

## 17.3. Reranking

L'intégration d'un mécanisme de reranking permettrait de réordonner les résultats récupérés selon leur pertinence réelle par rapport à la question.

## 17.4. Évaluation complémentaire

Les prochaines expérimentations pourront inclure :

- Comparaison de plusieurs valeurs de K.
- Analyse des résultats par profession.
- Comparaison Vector RAG et GraphRAG.
- Évaluation de la qualité des réponses générées.
- Mesure de la latence et des coûts.
- Évaluation avec des métriques adaptées à la génération, comme RAGAS.

## 17.5. Intégration avec les modèles de Machine Learning

Le projet global comprend également l'exploitation du Corpus A et du Corpus B pour les tâches de Text Mining et de Machine Learning.

Les représentations textuelles et les modèles de classification étudiés dans les notebooks pourront être intégrés dans une architecture globale d'analyse des offres d'emploi et des compétences.

# 18. Conclusion

JobScope AI met en place une architecture de recherche intelligente combinant la recherche sémantique, le RAG et les graphes de connaissances.

La première approche exploite les embeddings et Qdrant pour retrouver les informations O*NET selon leur proximité sémantique, avec un filtrage par métadonnées.

La seconde approche exploite les ressources RDF et leurs relations hiérarchiques afin d'enrichir les associations entre professions et logiciels.

Le mapping entre O*NET et RDF atteint une couverture de correspondance exacte de 97.98 % au niveau des enregistrements. Le GraphRAG a également été évalué sur 90 questions, avec un rappel micro de 94.26 % et une précision micro à 10 de 12.78 %, ce qui met en évidence un besoin d'amélioration du classement des résultats.

Le projet constitue ainsi une base pour développer un système plus complet d'intelligence des compétences professionnelles, combinant données structurées, recherche sémantique, graphes de connaissances et modèles de langage.

---

**Project:** JobScope AI  
**Module:** Text Mining & Social Media Analysis  
**Domain:** Semantic Search, RAG, Knowledge Graph & GraphRAG  
**Formation:** Master Intelligence Artificielle et Cybersécurité — S3  
**Academic Year:** 2026–2027