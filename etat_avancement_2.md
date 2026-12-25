# JobScope AI — Intelligent Job Skills Search with Hybrid RAG & Knowledge Graph

**Master Intelligence Artificielle et Cybersécurité — S3**  
**Module : Text Mining & Social Media Analysis**  
**Université Sultan Moulay Slimane — Faculté des Sciences Appliquées, Béni Mellal**  
**Année universitaire : 2026–2027**

---

## Table of Contents

1. [Présentation du projet](#1-présentation-du-projet)
2. [Problématique et objectifs](#2-problématique-et-objectifs)
3. [Organisation des corpus](#3-organisation-des-corpus)
4. [Architecture générale](#4-architecture-générale)
5. [Source O*NET : Software Skills](#5-source-onet--software-skills)
6. [Préparation des données et Chunking](#6-préparation-des-données-et-chunking)
7. [Semantic Search et Vector Database](#7-semantic-search-et-vector-database)
8. [Metadata Filtering](#8-metadata-filtering)
9. [Vector RAG](#9-vector-rag)
10. [Knowledge Graph et RDF](#10-knowledge-graph-et-rdf)
11. [Software Mapping : O*NET vers RDF](#11-software-mapping--onet-vers-rdf)
12. [GraphRAG](#12-graphrag)
13. [Hybrid Search et Hybrid RAG](#13-hybrid-search-et-hybrid-rag)
14. [Évaluation du GraphRAG](#14-évaluation-du-graphrag)
15. [API REST avec FastAPI](#15-api-rest-avec-fastapi)
16. [Visualisation du Knowledge Graph](#16-visualisation-du-knowledge-graph)
17. [Structure du projet](#17-structure-du-projet)
18. [Technologies utilisées](#18-technologies-utilisées)
19. [Installation et exécution](#19-installation-et-exécution)
20. [État d'avancement](#20-état-davancement)
21. [Limites et perspectives](#21-limites-et-perspectives)
22. [Conclusion](#22-conclusion)

---

# 1. Présentation du projet

**JobScope AI** est un projet de Text Mining et d'intelligence des compétences professionnelles. Il vise à exploiter des données relatives aux offres d'emploi, aux professions et aux compétences technologiques afin de développer un système intelligent de recherche et d'analyse.

Le projet s'inscrit dans le cadre du mini-projet intégrateur du module *Text Mining & Social Media Analysis* du Master Intelligence Artificielle et Cybersécurité.

Il s'appuie sur deux ensembles de données complémentaires :

- **Corpus A :** offres d'emploi collectées, principalement en anglais, destinées à l'analyse et à l'application des modèles de Text Mining.
- **Corpus B :** données de référence utilisées pour les expérimentations de représentation textuelle et de Machine Learning, selon l'organisation retenue par le groupe.

En complément du travail de Text Mining demandé dans le cadre du cours, nous avons développé une architecture spécialisée pour l'intelligence des compétences logicielles à partir des données O*NET.

Cette architecture exploite notamment :

- Semantic Search basée sur les embeddings.
- Recherche vectorielle avec Qdrant.
- Metadata Filtering.
- Retrieval-Augmented Generation (RAG).
- Knowledge Graph basé sur RDF et JSON-LD.
- GraphRAG pour exploiter les relations entre professions et compétences.
- Hybrid Search combinant recherche sémantique et recherche par graphe.
- Génération de réponses avec un Large Language Model.
- Évaluation quantitative de la récupération des informations.

L'objectif est de dépasser une recherche classique par mots-clés en combinant les représentations vectorielles, les métadonnées structurées et les relations présentes dans les graphes de connaissances.

# 2. Problématique et objectifs

## 2.1. Problématique

Les données professionnelles contiennent plusieurs types d'informations :

- Intitulés de professions.
- Descriptions de postes.
- Logiciels utilisés dans les environnements professionnels.
- Catégories de logiciels.
- Compétences techniques.
- Associations entre professions et technologies.

Une recherche classique par mots-clés ne permet pas toujours de retrouver les informations pertinentes lorsque la formulation de la question diffère de celle des données.

La recherche vectorielle permet de retrouver des informations proches sémantiquement, mais elle n'exploite pas directement toutes les relations structurées entre les entités.

De son côté, un Knowledge Graph permet d'exploiter les relations explicites entre les ressources, mais nécessite une stratégie de recherche adaptée pour identifier les entités pertinentes à partir d'une question en langage naturel.

Nous proposons donc une architecture combinant ces approches.

## 2.2. Objectifs

Les principaux objectifs sont :

1. Collecter et préparer les données textuelles.
2. Explorer les caractéristiques des corpus.
3. Expérimenter différentes représentations numériques des textes.
4. Entraîner et comparer plusieurs modèles de Machine Learning et de Deep Learning.
5. Exploiter les données O*NET pour construire une base de connaissances sur les compétences logicielles.
6. Développer une recherche sémantique basée sur les embeddings.
7. Intégrer le filtrage par métadonnées.
8. Construire un Knowledge Graph à partir des données RDF/JSON-LD.
9. Développer un système GraphRAG.
10. Combiner Semantic RAG et GraphRAG dans une architecture Hybrid RAG.
11. Évaluer la pertinence des résultats récupérés.
12. Exposer les fonctionnalités à travers une API REST.

# 3. Organisation des corpus

Le projet distingue deux corpus selon leur rôle dans la chaîne de traitement.

## 3.1. Corpus A — Offres d'emploi

Le Corpus A contient des offres d'emploi collectées et exploitées pour l'analyse de données professionnelles.

Le fichier identifié dans le projet est :

```text
data/corpus_A/fake_job_postings_without_label.csv
```

Les champs observés dans les données comprennent :

| Champ | Description |
|---|---|
| `title` | Intitulé de l'offre |
| `location` | Localisation |
| `department` | Département |
| `company_profile` | Présentation de l'entreprise |
| `description` | Description du poste |
| `requirements` | Exigences du poste |
| `employment_type` | Type de contrat |
| `required_experience` | Expérience demandée |
| `required_education` | Niveau d'études |
| `industry` | Secteur d'activité |

Exemple de données :

```text
Title: Marketing Intern
Location: US, NY, New York
Department: Marketing
Employment Type: Internship
Description: ...
Requirements: ...
```

Les travaux sur ce corpus comprennent :

- Exploration des données.
- Identification des valeurs manquantes.
- Suppression ou analyse des doublons.
- Nettoyage des textes.
- Normalisation.
- Représentation numérique.
- Application des modèles retenus.
- Analyse des résultats.

Le nombre exact d'enregistrements et les statistiques définitives du prétraitement devront être renseignés à partir du notebook final.

## 3.2. Corpus B — Données de référence et expérimentation

Le Corpus B est destiné aux expérimentations de représentation numérique et de modélisation supervisée.

Les travaux prévus dans la répartition du groupe comprennent notamment :

- BoW.
- TF-IDF.
- BERT.
- SBERT.
- ELMo.
- Naive Bayes.
- Régression logistique.
- SVM.
- Random Forest.
- BERT fine-tuné.

Les deux membres doivent utiliser le même corpus nettoyé et partager un découpage commun des données :

| Ensemble | Proportion |
|---|---:|
| Train | 70 % |
| Validation | 15 % |
| Test | 15 % |

Le fichier de séparation partagé est :

```text
split.csv
```

Cette organisation permet d'assurer une comparaison cohérente des modèles et de limiter les risques de Data Leakage.

**Remarque :** les données O*NET `software_skill.json` constituent également une source de référence spécifique à notre sous-système d'intelligence des compétences. Elles ne doivent pas être confondues automatiquement avec le dataset étiqueté utilisé pour entraîner les classifieurs du Corpus B.

## 3.3. Répartition des tâches

D'après la répartition de travail définie par le groupe :

| Membre | Responsabilités |
|---|---|
| Membre A — Issam | Collecte et prétraitement du Corpus A, Word2Vec, GloVe, FastText, Doc2Vec, RNN, LSTM et GRU |
| Membre B | Exploration du Corpus B, BoW, TF-IDF, BERT, SBERT, ELMo, Naive Bayes, Logistic Regression, SVM, Random Forest et BERT fine-tuné |
| Travail commun | Préparation du corpus partagé, split 70/15/15, comparaison des résultats, rapport et présentation |

Chaque membre doit documenter ses expérimentations, présenter les métriques obtenues et analyser les erreurs des modèles.

# 4. Architecture générale

Le système JobScope AI comporte deux grandes approches complémentaires.

**Approche 1 — Semantic Search & Vector RAG**

Cette approche utilise les embeddings pour retrouver les enregistrements O*NET les plus proches sémantiquement d'une question utilisateur. Qdrant permet d'exploiter les vecteurs et les métadonnées associées.

**Approche 2 — Knowledge Graph & GraphRAG**

Cette approche exploite les associations profession → logiciel issues d'O*NET ainsi que les relations hiérarchiques entre compétences présentes dans le graphe RDF.

**Approche 3 — Hybrid Search & Hybrid RAG**

Cette approche combine les résultats de la recherche vectorielle avec les résultats issus du Knowledge Graph afin de construire un contexte plus complet pour le LLM.

```text
                         JOBSCOPE AI
                              |
              +---------------+---------------+
              |               |               |
              v               v               v
          CORPUS A         CORPUS B       ONET DATA
        Job Postings     Reference Data   Software Skills
              |               |               |
              v               v               v
         Preprocessing   Text Processing   Data Transformation
              |               |               |
              v               v               v
       Text Represent.   ML / DL Models    Semantic Search
              |               |               |
              v               v               v
        RNN / LSTM / GRU  Model Evaluation  Embeddings
                              |               |
                              |               v
                              |            QDRANT
                              |               |
                              |               v
                              |       Metadata Filtering
                              |               |
                              |               v
                              |        Vector Retrieval
                              |               |
                              |               |
                              |        +------+------+
                              |        |             |
                              |        v             v
                              |    Vector RAG    GraphRAG
                              |        |             |
                              |        |       O*NET Mapping
                              |        |             |
                              |        |       RDF Knowledge Graph
                              |        |             |
                              |        |       Graph Retrieval
                              |        |             |
                              |        +------+------+
                              |               |
                              |               v
                              |         Hybrid Search
                              |               |
                              |               v
                              |        Context Building
                              |               |
                              |               v
                              |            OpenAI LLM
                              |               |
                              +---------------+
                                              |
                                              v
                                         FastAPI
                                              |
                                              v
                                       Client Application
```

# 5. Source O*NET : Software Skills

## 5.1. Présentation

Le système de recherche intelligente exploite le dataset O*NET Software Skills.

Fichier source :

```text
data/corpus_B/software_skill.json
```

Ce dataset contient **31 821 enregistrements** associant des professions à des logiciels utilisés dans leur environnement professionnel.

Chaque enregistrement décrit une association entre une profession et un logiciel.

## 5.2. Structure des données

Les principaux champs utilisés sont :

| Champ | Description |
|---|---|
| `onetsoc_code` | Identifiant de la profession |
| `title` | Intitulé de la profession |
| `workplace_example` | Exemple de logiciel utilisé |
| `element_id` | Identifiant de l'élément O*NET |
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

Ces champs sont exploités pour construire les représentations textuelles, générer les embeddings et effectuer le filtrage par métadonnées.

# 6. Préparation des données et Chunking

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

Chaque enregistrement constitue une unité d'information associant une profession à un logiciel.

Le processus a généré :

<details>
<summary>Résultats de la préparation</summary>

| Indicateur | Résultat |
|---|---:|
| Enregistrements O*NET | 31 821 |
| Chunks générés | 31 821 |

Fichier intermédiaire :

```text
data/corpus_B/onet_chunks.json
```

</details>

Les métadonnées originales sont conservées afin de garantir la traçabilité des informations récupérées.

# 7. Semantic Search et Vector Database

## 7.1. Principe de la recherche sémantique

La recherche sémantique permet de retrouver des informations en fonction du sens d'une question plutôt que de rechercher uniquement des correspondances exactes entre les mots.

Par exemple :

```text
Which software skills are associated with Labor Relations Specialists?
```

La question est transformée en représentation vectorielle. Cette représentation est ensuite comparée aux embeddings des documents indexés.

Cette approche permet de retrouver des documents pertinents même lorsque la formulation de la question diffère de celle des données.

## 7.2. Modèle d'embedding

Le modèle utilisé est :

```text
text-embedding-3-small
```

Il est utilisé pour encoder :

- Les chunks issus des données O*NET.
- Les questions formulées par les utilisateurs.

Les deux types de textes sont représentés dans le même espace vectoriel.

## 7.3. Similarité cosinus

La comparaison entre le vecteur de la question et les vecteurs des documents repose sur la similarité cosinus :

\[
\operatorname{CosineSimilarity}(A,B)=
\frac{A\cdot B}{\|A\|\times\|B\|}
\]

Une valeur élevée indique une proximité entre les représentations vectorielles.

Le score de similarité ne représente pas une probabilité de véracité.

## 7.4. Indexation avec Qdrant

Nous utilisons **Qdrant** comme base de données vectorielle.

Configuration :

```env
QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=onet_software_skills
```

La collection utilisée est :

```text
onet_software_skills
```

Chaque point contient :

- Un identifiant.
- Un vecteur numérique.
- Un payload comprenant le contenu textuel et les métadonnées.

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

La collection utilise la distance :

```text
COSINE
```

Qdrant est exécuté localement avec Docker.

# 8. Metadata Filtering

## 8.1. Objectif

La recherche vectorielle est complétée par un filtrage structuré des métadonnées.

Cette fonctionnalité permet de limiter les résultats aux enregistrements répondant à certaines conditions.

Par exemple, l'utilisateur peut rechercher les logiciels associés à une profession précise ou limiter les résultats aux technologies identifiées comme Hot Technology.

Les champs exploités comprennent :

| Champ | Fonction |
|---|---|
| `title` | Filtrage par profession |
| `onetsoc_code` | Filtrage par code O*NET |
| `hot_technology` | Filtrage des technologies Hot |
| `in_demand` | Filtrage des logiciels demandés |

## 8.2. Fonctionnement

Le filtrage est intégré à la requête de recherche Qdrant à l'aide de conditions structurées.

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

Le système peut ainsi combiner :

- Une question représentée par un embedding.
- Un filtre sur la profession.
- Des conditions sur les indicateurs `hot_technology` et `in_demand`.

## 8.3. Exemple de recherche filtrée

Question :

```text
Which software skills are used by Chief Executives?
```

Filtre :

```json
{
  "title": "Chief Executives"
}
```

La recherche vectorielle est effectuée en tenant compte du filtre de métadonnées.

Cette combinaison permet de réduire les résultats provenant d'autres professions et d'améliorer la pertinence du contexte récupéré.

## 8.4. Top-K Retrieval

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

La configuration actuelle de l'API impose une limite maximale de quatre résultats pour le paramètre `top_k` de la recherche sémantique.

Cette limite est une configuration de l'API et peut être modifiée indépendamment de la capacité de Qdrant.

# 9. Vector RAG

## 9.1. Principe

Le Retrieval-Augmented Generation permet de générer des réponses à partir des informations récupérées dans une base documentaire.

Le système ne repose donc pas uniquement sur les connaissances internes du modèle de langage.

Le pipeline est composé des étapes suivantes :

1. Réception de la question.
2. Génération de son embedding.
3. Construction du filtre de métadonnées, lorsque nécessaire.
4. Recherche vectorielle dans Qdrant.
5. Récupération des chunks pertinents.
6. Construction du contexte documentaire.
7. Transmission de la question et du contexte au LLM.
8. Génération de la réponse.

## 9.2. Context Building

Les résultats récupérés sont transformés en contexte documentaire.

Exemple :

```text
Occupation: Chief Executives
Software: Adobe Acrobat
Software category: Document management software
Hot technology: Y
In demand: N
```

Le contexte est transmis au modèle de langage avec des instructions lui demandant de répondre à partir des informations fournies.

## 9.3. Gestion des valeurs

Les valeurs des indicateurs sont interprétées comme suit :

- `Y` : valeur positive.
- `N` : valeur négative.
- Valeur vide : information non renseignée.

Une valeur vide ne doit pas être interprétée comme une valeur positive ou négative.

Le système doit éviter d'inventer des informations absentes des données récupérées.

# 10. Knowledge Graph et RDF

## 10.1. Source RDF

En complément des données tabulaires O*NET, nous exploitons une taxonomie de compétences au format JSON-LD.

Fichier source :

```text
data/corpus_B/graph_data_software_skill/
    Software_Skills_Competencies.json
```

Le fichier représente des ressources et leurs relations au sein du modèle de compétences.

La structure JSON-LD utilise notamment :

```text
@context
@id
@graph
```

Le tableau `@graph` contient 9 069 ressources.

## 10.2. Conversion JSON-LD vers RDF

Le fichier JSON-LD est converti en représentation RDF à l'aide de PyLD, puis chargé et exploité avec RDFLib.

Pipeline :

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
| Ressources dans `@graph` | 9 069 |
| Triples RDF | 64 076 |
| Labels `competencyText` | 9 068 |
| Ressources avec catégories | 9 051 |
| Ressources avec parents | 9 051 |
| Ressources avec enfants | 151 |

Ces valeurs correspondent aux index et statistiques observés lors du chargement du graphe.

## 10.3. Gestion du contexte JSON-LD

Le contexte JSON-LD utilise une URL distante :

```text
https://credreg.net/ctdlasn/schema/context/json
```

Une difficulté a été rencontrée lors du chargement du graphe : PyLD tentait de télécharger ce contexte, mais la résolution réseau échouait.

Pour résoudre ce problème, une copie locale du contexte a été utilisée :

```text
data/corpus_B/graph_data_software_skill/
    ctdlasn_context.json
```

Le module `graph_retriever.py` utilise un `documentLoader` personnalisé afin de charger ce contexte local.

Cette solution permet de convertir le JSON-LD sans dépendre du téléchargement du contexte distant à chaque exécution.

## 10.4. Relations RDF exploitées

Les principales propriétés identifiées sont :

| Propriété RDF | Signification |
|---|---|
| `competencyText` | Libellé de la compétence |
| `competencyCategory` | Catégorie de compétence |
| `isChildOf` | Relation avec une compétence parente |
| `hasChild` | Relation avec une compétence enfant |
| `isPartOf` | Relation d'appartenance |
| `isTopChildOf` | Relation avec un élément supérieur |
| `hasTopChild` | Relation avec les éléments descendants supérieurs |

Les relations hiérarchiques permettent de retrouver le contexte d'une compétence au-delà de son simple libellé.

## 10.5. Construction des index RDF

Le module principal est :

```text
app/rag/graph_retriever.py
```

Il assure :

- Le chargement du fichier JSON-LD.
- La conversion en N-Quads.
- Le chargement du graphe avec RDFLib.
- L'extraction des labels.
- L'indexation des catégories.
- La construction des index de parents.
- La construction des index d'enfants.
- La recherche de compétences.

Les statistiques observées lors du chargement sont :

```text
[Graph] Loading JSON-LD file...
[Graph] Converting JSON-LD to N-Quads...
[Graph] Using local CTDL-ASN context...
[Graph] Parsing N-Quads...
[Graph] Loading completed.
[Graph] RDF triples: 64,076
[Graph] Building competency indexes...
[Graph] Competency labels: 9,068
[Graph] Resources with categories: 9,051
[Graph] Resources with parents: 9,051
[Graph] Resources with children: 151
```

Le chargement du graphe RDF et la construction des index ont été testés avec succès.

# 11. Software Mapping : O*NET vers RDF

## 11.1. Problématique

Le dataset O*NET `software_skill.json` associe directement des logiciels à des professions.

En revanche, le graphe RDF représente principalement une taxonomie de compétences logicielles et leurs relations hiérarchiques.

Les deux sources ne possèdent donc pas nécessairement une relation directe entre une profession et une ressource RDF.

Pour les exploiter conjointement, nous avons développé une étape de mapping entre les noms des logiciels présents dans O*NET et les labels des ressources RDF.

## 11.2. Stratégie de mapping

Le processus repose sur :

1. Chargement des enregistrements O*NET.
2. Extraction des noms de logiciels depuis `workplace_example`.
3. Normalisation des noms.
4. Recherche de correspondances dans les labels RDF.
5. Association des ressources RDF correspondantes aux enregistrements O*NET.
6. Enregistrement des résultats enrichis.

Fichier généré :

```text
data/processed/onet_software_skills_graph.json
```

## 11.3. Résultats du mapping

Le mapping a produit les résultats suivants :

| Indicateur | Résultat |
|---|---:|
| Total des enregistrements O*NET | 31 821 |
| Enregistrements correspondants | 31 179 |
| Enregistrements sans correspondance | 642 |
| Noms de logiciels uniques recherchés | 8 751 |
| Noms de logiciels manquants dans la liste de recherche | 0 |

Le taux de correspondance au niveau des enregistrements est :

\[
Mapping\ Rate =
\frac{31179}{31821}\times100
\]

\[
Mapping\ Rate \approx 97.98\%
\]

Ce taux représente la couverture du mapping exact au niveau des enregistrements.

Il ne constitue pas, à lui seul, une mesure indépendante de la précision sémantique de chaque correspondance.

## 11.4. Validation du mapping

Le script de validation est :

```text
app/rag/validate_graph_mapping.py
```

Il génère plusieurs fichiers :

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

## 11.5. Distinction des relations

Il est important de distinguer les relations issues des deux sources.

| Relation | Source |
|---|---|
| Occupation → Software Skill | Associations O*NET |
| Software Skill → RDF Resource | Mapping construit entre les deux sources |
| Competency → Parent Competency | RDF |
| Competency → Child Competency | RDF |
| Competency → Category | RDF |

La relation Occupation → Software Skill est issue des données O*NET et non d'une propriété RDF native.

De même, le mapping entre un logiciel et une ressource RDF constitue une correspondance construite à partir des données disponibles.

# 12. GraphRAG

## 12.1. Objectif

Le GraphRAG exploite les associations profession → logiciel issues d'O*NET et les relations hiérarchiques du Knowledge Graph RDF.

Contrairement au Vector RAG, qui classe les documents selon leur similarité vectorielle, le GraphRAG utilise des associations structurées pour retrouver et enrichir les informations.

## 12.2. Architecture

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

## 12.3. Fonctionnalités

Le GraphRAG Retriever réalise les opérations suivantes :

1. Chargement du mapping O*NET/RDF.
2. Regroupement des enregistrements par profession.
3. Recherche lexicale des professions à partir de la question.
4. Extraction des logiciels associés.
5. Déduplication des ressources RDF à partir de leurs URI.
6. Récupération des détails des ressources dans le graphe.
7. Extraction des relations parentes et enfants.
8. Construction du contexte final.

Lorsque aucune profession n'est retrouvée, le système peut utiliser une recherche directe dans les compétences RDF comme solution de repli.

## 12.4. Exemple de question

```text
Which software skills are associated with Chief Executives?
```

Le système :

1. Identifie la profession recherchée.
2. Récupère ses associations logicielles depuis O*NET.
3. Identifie les correspondances RDF disponibles.
4. Récupère les détails des compétences.
5. Explore les relations hiérarchiques.
6. Construit un contexte structuré.

Les résultats peuvent contenir :

- Nom de la profession.
- Code O*NET.
- Logiciels associés.
- Labels RDF correspondants.
- URI des ressources.
- Relations parentes.
- Relations enfants.
- Catégories disponibles.

## 12.5. Limites actuelles

La recherche des professions repose principalement sur une correspondance lexicale.

Le module ne constitue pas encore une recherche sémantique d'occupations basée sur des embeddings.

Une amélioration du classement des professions candidates est nécessaire pour limiter les associations non pertinentes.

# 13. Hybrid Search et Hybrid RAG

## 13.1. Pourquoi une approche hybride ?

Les approches Semantic RAG et GraphRAG apportent des informations complémentaires.

La recherche sémantique permet de retrouver des documents proches du sens de la question.

Le filtrage par métadonnées permet de contrôler les enregistrements candidats à partir de critères structurés.

Le GraphRAG permet d'exploiter les associations entre professions et logiciels ainsi que les relations présentes dans le Knowledge Graph.

La combinaison de ces approches constitue notre architecture **Hybrid Search / Hybrid RAG**.

## 13.2. Composants de l'architecture hybride

Le système combine trois mécanismes :

| Composant | Rôle |
|---|---|
| Semantic Search | Recherche par similarité vectorielle |
| Metadata Filtering | Restriction des résultats selon les attributs structurés |
| GraphRAG | Recherche et enrichissement à partir des relations du Knowledge Graph |

Ces mécanismes sont complémentaires et ne doivent pas être confondus avec une simple fusion de scores vectoriels et lexicaux.

## 13.3. Pipeline Hybrid RAG

Le fonctionnement global est organisé comme suit :

```text
                    User Question
                          |
                          v
                  Question Processing
                          |
                 +--------+--------+
                 |                 |
                 v                 v
           Semantic RAG         GraphRAG
                 |                 |
                 v                 v
          Query Embedding     Occupation Search
                 |                 |
                 v                 v
              Qdrant          O*NET Mapping
                 |                 |
                 v                 v
        Metadata Filtering    RDF Knowledge Graph
                 |                 |
                 v                 v
         Vector Retrieval     Graph Retrieval
                 |                 |
                 v                 v
        Semantic Context       Graph Context
                 |                 |
                 +--------+--------+
                          |
                          v
                  Context Combination
                          |
                          v
                     OpenAI LLM
                          |
                          v
                 Natural Language Answer
                          |
                          v
                    API JSON Response
```

## 13.4. Semantic Search avec Metadata Filtering

La branche sémantique utilise :

- `text-embedding-3-small` pour les embeddings.
- Qdrant pour la recherche vectorielle.
- La collection `onet_software_skills`.
- Les métadonnées O*NET pour filtrer les résultats.
- Le paramètre `top_k` pour contrôler le nombre de résultats.

Exemple :

```text
Question:
Which software skills are associated with Chief Executives?

Metadata filter:
title = Chief Executives

Vector retrieval:
Qdrant Top-K search
```

Le filtrage permet de réduire les résultats provenant d'autres professions lorsque la question porte explicitement sur une profession.

## 13.5. Branche GraphRAG

La branche GraphRAG utilise :

- Le fichier O*NET enrichi par le mapping RDF.
- Les index de professions et de logiciels.
- Le graphe RDF chargé avec RDFLib.
- Les relations parentes et enfants.
- Les catégories des compétences.
- La construction d'un contexte graphique et textuel.

Elle permet de retrouver les relations disponibles dans les données structurées.

## 13.6. Context Combination

Les résultats des deux branches sont réunis dans un contexte combiné.

Le contexte sémantique apporte les enregistrements récupérés depuis Qdrant.

Le contexte GraphRAG apporte les associations et les relations du Knowledge Graph.

Le contexte combiné est ensuite transmis au LLM.

L'objectif est de fournir au modèle :

- Des informations documentaires issues d'O*NET.
- Des informations structurées sur les professions et les logiciels.
- Des relations hiérarchiques issues du graphe RDF.
- Une meilleure traçabilité des sources utilisées.

## 13.7. Structure de la réponse

La réponse de l'architecture hybride est conçue pour exposer plusieurs informations :

```json
{
  "success": true,
  "question": "Which software skills are associated with Chief Executives?",
  "answer": {
    "text": "...",
    "model": "...",
    "status": "..."
  },
  "retrieval": {
    "strategy": "hybrid",
    "semantic_rag": {},
    "graph_rag": {}
  },
  "sources": {
    "semantic": [],
    "graph": []
  },
  "graph_visualization": {
    "nodes": [],
    "edges": [],
    "statistics": {}
  },
  "contexts": {
    "semantic": "...",
    "graph": "...",
    "combined": "..."
  },
  "warnings": []
}
```

Cette structure représente le format cible de l'intégration. Les champs effectivement retournés doivent être vérifiés à partir de la réponse réelle de l'API.

## 13.8. État actuel de l'intégration

Les composants Semantic RAG et GraphRAG ont été développés séparément.

L'intégration hybride est en cours de mise en place dans :

```text
app/rag/hybrid_rag.py
```

L'objectif est d'orchestrer les deux retrievers, de construire un contexte commun et de générer une réponse à partir des informations récupérées.

La validation de bout en bout doit encore confirmer :

- Le bon fonctionnement des deux branches sur les mêmes questions.
- La cohérence des filtres de métadonnées.
- La pertinence des occupations retrouvées.
- La qualité du contexte combiné.
- La structure complète de la réponse JSON.
- La cohérence des nœuds et relations retournés pour la visualisation.
- La latence et les performances globales.

**Important :** aucune amélioration chiffrée de la précision ou du rappel du Hybrid RAG n'est annoncée tant qu'une évaluation comparative spécifique n'a pas été exécutée.

# 14. Évaluation du GraphRAG

## 14.1. Objectif

Une évaluation quantitative a été développée pour mesurer la capacité du GraphRAG à retrouver les logiciels associés aux professions.

Le fichier de référence est :

```text
data/corpus_B/software_occupation_ground_truth.json
```

Le script d'évaluation est :

```text
app/rag/evaluate_graph_rag.py
```

Les résultats sont enregistrés dans :

```text
results/graph_rag_evaluation/
    graph_rag_quantitative_evaluation.json
```

## 14.2. Configuration

L'évaluation utilise :

```text
Number of occupation questions: 90
Top-K: 10
```

## 14.3. Métriques

| Métrique | Description |
|---|---|
| Precision@K | Proportion des résultats récupérés qui sont pertinents |
| Recall@K | Proportion des éléments pertinents retrouvés |
| F1@K | Moyenne harmonique de la précision et du rappel |
| MRR | Rang moyen du premier résultat pertinent |
| Coverage | Proportion des questions ayant obtenu au moins un résultat |

Les formules principales sont :

\[
Precision@K =
\frac{\text{Nombre de résultats pertinents dans Top-K}}{K}
\]

\[
Recall@K =
\frac{\text{Nombre de résultats pertinents retrouvés}}{\text{Nombre total de résultats pertinents attendus}}
\]

\[
F1@K =
2 \times \frac{Precision@K \times Recall@K}{Precision@K + Recall@K}
\]

\[
MRR =
\frac{1}{N}\sum_{i=1}^{N}\frac{1}{rank_i}
\]

## 14.4. Résultats obtenus

Les résultats de l'évaluation GraphRAG sont :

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

Autres indicateurs :

| Indicateur | Résultat |
|---|---:|
| Questions évaluées | 90 |
| Logiciels attendus | 122 |
| Logiciels pertinents retrouvés | 115 |
| Questions avec résultats | 90 |

## 14.5. Interprétation

Les résultats montrent que :

- Le système a retourné au moins un résultat pour les 90 questions.
- Le rappel micro atteint environ 94.26 %.
- Le système a retrouvé 115 des 122 associations attendues.
- La précision micro à 10 est d'environ 12.78 %.
- Le MRR atteint environ 42.61 %.

Le rappel élevé indique que le système retrouve une grande partie des logiciels attendus.

En revanche, la précision relativement faible montre que les résultats retournés contiennent également de nombreux éléments absents des associations de référence.

Ces résultats indiquent que la récupération fonctionne, mais que la sélection des occupations candidates et le classement des résultats doivent être améliorés.

**Limite méthodologique :** ces métriques évaluent la récupération par rapport au ground truth utilisé. Elles ne mesurent pas directement la qualité des réponses générées par le LLM.

## 14.6. Évaluation à réaliser pour le Hybrid RAG

Une nouvelle expérimentation devra comparer les différentes stratégies sur un même jeu de questions et avec les mêmes références.

| Stratégie | Objectif |
|---|---|
| Semantic Search seul | Évaluer la récupération vectorielle |
| Semantic Search + Metadata Filtering | Mesurer l'apport du filtrage |
| GraphRAG seul | Évaluer la récupération par relations |
| Hybrid RAG | Évaluer la combinaison des deux approches |

Les métriques à mesurer comprennent :

- Precision@K.
- Recall@K.
- F1@K.
- MRR.
- Coverage.
- Latence moyenne.
- Nombre de résultats récupérés.
- Qualité des réponses générées.

Les métriques RAGAS pourront également être étudiées pour évaluer la qualité des réponses, notamment la fidélité au contexte et la pertinence des réponses.

# 15. API REST avec FastAPI

## 15.1. Objectif

Une API REST est développée avec FastAPI afin de rendre les fonctionnalités de recherche accessibles depuis une application cliente.

Elle constitue la couche d'intégration entre les retrievers, le LLM et l'application.

## 15.2. Architecture

```text
               Client / Swagger
                      |
                      v
                   FastAPI
                      |
                      v
                   API Router
                      |
                      v
                Hybrid RAG Module
                      |
              +-------+-------+
              |               |
              v               v
          Semantic RAG     GraphRAG
              |               |
              v               v
            Qdrant       Knowledge Graph
              |               |
              +-------+-------+
                      |
                      v
                Context Builder
                      |
                      v
                   OpenAI
                      |
                      v
                 JSON Response
```

## 15.3. Endpoints

L'API contient notamment les routes de base suivantes :

| Méthode | Endpoint | Description |
|---|---|---|
| GET | `/` | Présentation de l'API |
| GET | `/health` | Vérification de l'état de l'API |
| POST | `/chat` | Interrogation de l'architecture hybride, selon l'intégration actuelle |

Les chemins exacts doivent être confirmés dans `app/api/router.py` et dans Swagger après chaque évolution de l'API.

## 15.4. Validation des paramètres

Les paramètres de requête sont validés avec Pydantic.

Une erreur HTTP 422 a notamment été observée lorsque la valeur de `top_k` dépassait la limite définie dans le schéma de requête.

Exemple :

```json
{
  "question": "Which software skills are associated with Chief Executives?",
  "top_k": 4,
  "graph_top_k": 5
}
```

La configuration actuelle limite `top_k` à quatre résultats maximum pour la branche sémantique.

Le paramètre `graph_top_k` est distinct et contrôle le nombre de résultats de la branche GraphRAG.

## 15.5. Documentation Swagger

FastAPI fournit une interface interactive :

```text
http://127.0.0.1:8000/docs
```

Elle permet de consulter les endpoints disponibles et de tester les requêtes HTTP.

# 16. Visualisation du Knowledge Graph

## 16.1. Objectif

La visualisation du Knowledge Graph constitue une fonctionnalité complémentaire du système.

L'objectif est de présenter les entités et les relations effectivement explorées pendant la recherche.

Il ne s'agit pas d'afficher systématiquement les 64 076 triples du graphe RDF, mais de représenter le sous-graphe pertinent pour la question posée.

## 16.2. Types de nœuds

La visualisation pourra distinguer plusieurs types d'entités :

| Type | Description |
|---|---|
| Occupation | Profession issue d'O*NET |
| Software Skill | Logiciel associé à une profession |
| RDF Competency | Compétence issue du graphe RDF |
| Competency Category | Catégorie de compétence |

## 16.3. Types de relations

| Relation | Signification | Source |
|---|---|---|
| `HAS_SOFTWARE_SKILL` | Profession associée à un logiciel | O*NET |
| `MATCHES_COMPETENCY` | Correspondance entre logiciel et ressource RDF | Mapping |
| `IS_CHILD_OF` | Compétence liée à un parent | RDF |
| `HAS_CHILD` | Compétence possédant un enfant | RDF |
| `HAS_CATEGORY` | Compétence associée à une catégorie | RDF |

Une relation ne doit être affichée que si elle est réellement établie par les données récupérées.

## 16.4. Technologie envisagée

Pour l'application Next.js, **React Flow** est la solution envisagée pour construire un explorateur interactif.

Site officiel :

https://reactflow.dev/

Ses fonctionnalités permettent notamment :

- Affichage des nœuds et relations.
- Zoom et déplacement.
- Sélection des entités.
- Affichage des détails d'une entité.
- Personnalisation des nœuds.
- Exploration du sous-graphe retourné par l'API.

Cette visualisation est une fonctionnalité prévue pour améliorer l'interprétabilité des réponses du système.

# 17. Structure du projet

La structure de référence comprend les principaux dossiers suivants. Elle doit être synchronisée avec l'arborescence réelle du dépôt au fur et à mesure des intégrations.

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
│       ├── hybrid_rag.py
│       ├── graph_retriever.py
│       ├── graph_indexer.py
│       ├── graph_rag_retriever.py
│       ├── validate_graph_mapping.py
│       └── evaluate_graph_rag.py
│
├── data/
│   ├── corpus_A/
│   │   └── fake_job_postings_without_label.csv
│   │
│   ├── corpus_B/
│   │   ├── software_skill.json
│   │   ├── meta_data_software_skill.json
│   │   ├── onet_chunks.json
│   │   ├── software_occupation_ground_truth.json
│   │   │
│   │   └── graph_data_software_skill/
│   │       ├── Software_Skills_Competencies.json
│   │       └── ctdlasn_context.json
│   │
│   └── processed/
│       ├── onet_software_skills_graph.json
│       │
│       └── graph_validation/
│           ├── summary.json
│           ├── unmatched_records.json
│           ├── unmatched_software_names.json
│           └── multiple_rdf_matches.json
│
├── notebooks/
│   ├── 00_Project_Overview.ipynb
│   ├── Integration/
│   ├── Member_A_Issam/
│   └── Member_B/
│
├── tester/
│   └── test_graph_rag.py
│
├── results/
│   └── graph_rag_evaluation/
│       └── graph_rag_quantitative_evaluation.json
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

# 18. Technologies utilisées

| Technologie | Utilisation |
|---|---|
| Python 3.11 | Développement principal |
| Poetry | Gestion des dépendances |
| Pandas | Manipulation des données |
| NumPy | Calcul numérique |
| Scikit-learn | Machine Learning et métriques |
| PyTorch | Deep Learning |
| TensorFlow / Keras | Modèles séquentiels, selon les notebooks |
| Hugging Face Transformers | Modèles BERT et Transformers |
| OpenAI API | Embeddings et génération de réponses |
| `text-embedding-3-small` | Génération des embeddings |
| Qdrant | Stockage et recherche vectorielle |
| Cosine Similarity | Mesure de similarité vectorielle |
| RDF / JSON-LD | Représentation des connaissances |
| PyLD | Conversion JSON-LD vers RDF |
| RDFLib | Chargement et exploitation du graphe |
| FastAPI | API REST |
| Uvicorn | Serveur ASGI |
| Pydantic | Validation des requêtes |
| Docker | Conteneurisation |
| React Flow | Visualisation graphique envisagée |

# 19. Installation et exécution

## 19.1. Prérequis

- Python 3.11.
- Poetry.
- Docker Desktop.
- Clé API OpenAI valide.
- Git.

## 19.2. Cloner le dépôt

```powershell
git clone <GITHUB_REPOSITORY_URL>
cd JobScope-AI
```

## 19.3. Installer les dépendances

```powershell
poetry install
```

## 19.4. Configurer les variables d'environnement

Créer un fichier `.env` :

```env
OPENAI_API_KEY=your_openai_api_key

OPENAI_CHAT_MODEL=your_available_model
OPENAI_EMBEDDING_MODEL=text-embedding-3-small

QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=onet_software_skills
```

Ne jamais publier la clé API sur GitHub.

## 19.5. Démarrer Qdrant

```powershell
docker compose up -d
```

Vérifier le service :

```powershell
Invoke-RestMethod http://localhost:6333/
```

Vérifier les collections :

```powershell
Invoke-RestMethod http://localhost:6333/collections
```

## 19.6. Tester le chargement du Knowledge Graph

```powershell
poetry run python -c "from app.rag.graph_retriever import GraphRetriever; g = GraphRetriever(); print('Total triples:', len(g.graph))"
```

Résultat attendu :

```text
[Graph] Loading JSON-LD file...
[Graph] Using local CTDL-ASN context...
[Graph] Loading completed.
[Graph] RDF triples: 64,076
Total triples: 64076
```

## 19.7. Lancer l'API

```powershell
poetry run uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

API :

```text
http://127.0.0.1:8000
```

Documentation :

```text
http://127.0.0.1:8000/docs
```

## 19.8. Exemple de requête Hybrid RAG

Selon le schéma de requête actuel :

```json
{
  "question": "Which software skills are associated with Chief Executives?",
  "top_k": 4,
  "graph_top_k": 5
}
```

Exemple PowerShell :

```powershell
$body = @{
    question = "Which software skills are associated with Chief Executives?"
    top_k = 4
    graph_top_k = 5
} | ConvertTo-Json

$response = Invoke-RestMethod `
    -Uri "http://127.0.0.1:8000/chat" `
    -Method POST `
    -ContentType "application/json" `
    -Body $body

$response | ConvertTo-Json -Depth 20
```

Enregistrer la réponse :

```powershell
$response |
    ConvertTo-Json -Depth 20 |
    Out-File "results/hybrid_rag_api_response.json" -Encoding utf8
```

Le chemin de l'endpoint doit correspondre à celui effectivement exposé par le routeur FastAPI.

# 20. État d'avancement

Cette section distingue les fonctionnalités développées et testées, les résultats déjà mesurés et les travaux qui nécessitent encore une validation.

## 20.1. Semantic Search & Vector RAG

- [x] Identification du dataset O*NET Software Skills.
- [x] Chargement de 31 821 enregistrements.
- [x] Transformation des données structurées en texte.
- [x] Génération de 31 821 chunks.
- [x] Génération des embeddings avec `text-embedding-3-small`.
- [x] Configuration de Qdrant.
- [x] Création et exploitation de la collection `onet_software_skills`.
- [x] Stockage des vecteurs et métadonnées.
- [x] Recherche vectorielle par similarité cosinus.
- [x] Récupération Top-K.
- [x] Construction du contexte documentaire.
- [x] Intégration de la génération de réponses avec OpenAI.

## 20.2. Metadata Filtering

- [x] Conservation des métadonnées O*NET.
- [x] Filtrage par profession (`title`).
- [x] Filtrage par code O*NET (`onetsoc_code`).
- [x] Filtrage par `hot_technology`.
- [x] Filtrage par `in_demand`.
- [x] Intégration des filtres dans la recherche Qdrant.
- [x] Validation des paramètres de recherche dans l'API.

## 20.3. Knowledge Graph

- [x] Exploration du fichier JSON-LD.
- [x] Identification du contexte CTDL-ASN.
- [x] Copie locale du contexte JSON-LD.
- [x] Résolution du problème de chargement du contexte distant.
- [x] Conversion JSON-LD vers N-Quads.
- [x] Chargement du graphe avec RDFLib.
- [x] Exploration des 64 076 triples.
- [x] Extraction des labels et catégories.
- [x] Extraction des relations parentes et enfants.
- [x] Construction des index RDF.
- [x] Recherche lexicale de compétences.
- [x] Test du chargement du graphe avec succès.

## 20.4. Software Mapping

- [x] Extraction des logiciels depuis O*NET.
- [x] Normalisation des noms.
- [x] Recherche de correspondances avec les labels RDF.
- [x] Génération du fichier enrichi.
- [x] Correspondance de 31 179 enregistrements.
- [x] Identification de 642 enregistrements sans correspondance.
- [x] Calcul de la couverture du mapping : 97.98 %.
- [x] Identification des correspondances multiples.
- [x] Génération des rapports de validation.

## 20.5. GraphRAG

- [x] Chargement des associations O*NET/RDF.
- [x] Regroupement des données par profession.
- [x] Recherche lexicale des professions.
- [x] Extraction des logiciels associés.
- [x] Déduplication des ressources RDF.
- [x] Enrichissement avec les relations du graphe.
- [x] Construction du contexte GraphRAG.
- [x] Recherche directe de compétences RDF en fallback.
- [x] Développement d'un script de test du GraphRAG.
- [x] Évaluation quantitative sur 90 questions.

## 20.6. Hybrid Search & Hybrid RAG

- [x] Définition de l'architecture hybride.
- [x] Développement séparé des composants Semantic RAG et GraphRAG.
- [x] Définition de l'orchestration des deux branches.
- [x] Intégration prévue du Metadata Filtering dans la branche sémantique.
- [x] Définition du principe de combinaison des contextes.
- [ ] Validation complète du pipeline Hybrid RAG de bout en bout.
- [ ] Vérification de la pertinence des résultats combinés.
- [ ] Vérification de la structure JSON complète retournée par l'API.
- [ ] Évaluation comparative Semantic Search, Semantic Search avec filtres, GraphRAG et Hybrid RAG.
- [ ] Mesure des latences et des performances.

## 20.7. API et application

- [x] Développement de l'API avec FastAPI.
- [x] Documentation interactive Swagger.
- [x] Validation des paramètres avec Pydantic.
- [x] Configuration Docker de Qdrant.
- [ ] Validation complète de toutes les routes après intégration hybride.
- [ ] Finalisation de la visualisation interactive du Knowledge Graph avec React Flow.
- [ ] Intégration complète du frontend avec l'API.

## 20.8. Text Mining et modèles ML/DL

Les travaux de Text Mining suivent la répartition définie entre les membres du groupe.

| Domaine | Travaux prévus |
|---|---|
| Prétraitement | Exploration, nettoyage et comparaison avant/après |
| Représentations statistiques | BoW, TF-IDF |
| Représentations distribuées | Word2Vec, GloVe, FastText, Doc2Vec |
| Représentations contextuelles | BERT, SBERT, ELMo |
| Modèles classiques | Naive Bayes, Logistic Regression, SVM, Random Forest |
| Modèles séquentiels | RNN, LSTM, GRU |
| Transformers | BERT fine-tuné |
| Évaluation | Accuracy, Precision, Recall, F1, matrices de confusion et analyse d'erreurs |

Les résultats de ces expérimentations doivent être intégrés au rapport à partir des notebooks finaux. Les métriques ne sont pas renseignées ici tant que les résultats correspondants ne sont pas consolidés.

# 21. Limites et perspectives

## 21.1. Amélioration de la recherche des professions

La recherche des professions du GraphRAG repose actuellement principalement sur une correspondance lexicale.

Les améliorations envisagées sont :

- Extraction plus précise des professions depuis les questions.
- Recherche sémantique des occupations.
- Amélioration du classement des professions candidates.
- Réduction des résultats non pertinents.
- Prise en charge des formulations alternatives.

## 21.2. Amélioration du Hybrid RAG

Plusieurs améliorations sont envisageables :

- Amélioration de la stratégie de combinaison des contextes.
- Déduplication des informations entre les deux branches.
- Pondération des sources selon leur pertinence.
- Gestion des résultats contradictoires.
- Reranking des documents récupérés.
- Contrôle de la provenance des informations.
- Optimisation de la latence.

## 21.3. Reranking

L'intégration d'un mécanisme de reranking permettrait de réordonner les résultats récupérés selon leur pertinence réelle par rapport à la question.

Un reranker pourrait notamment améliorer la sélection des occupations candidates et des logiciels associés.

## 21.4. Évaluation complémentaire

Les prochaines expérimentations pourront inclure :

- Comparaison de plusieurs valeurs de K.
- Évaluation séparée des différentes branches.
- Comparaison des résultats avec et sans Metadata Filtering.
- Comparaison GraphRAG et Hybrid RAG.
- Analyse des erreurs de récupération.
- Évaluation de la qualité des réponses générées.
- Mesure de la latence et du coût.
- Utilisation de métriques RAGAS.

## 21.5. Visualisation du Knowledge Graph

L'intégration de React Flow permettra de présenter les relations réellement explorées pendant chaque requête.

L'utilisateur pourra notamment :

- Identifier les professions retrouvées.
- Explorer les logiciels associés.
- Consulter les compétences RDF correspondantes.
- Visualiser les relations parentes et enfants.
- Consulter les détails des entités.

## 21.6. Intégration des travaux de Text Mining

Le projet global doit également intégrer les expérimentations sur les représentations numériques et les modèles de Machine Learning et Deep Learning.

Le meilleur modèle retenu après comparaison sur le corpus de référence devra être appliqué au Corpus A, conformément à la démarche demandée dans le mini-projet.

# 22. Conclusion

JobScope AI met en place une architecture d'intelligence des compétences professionnelles combinant Text Mining, recherche sémantique, bases vectorielles, graphes de connaissances et modèles de langage.

La première approche exploite les embeddings et Qdrant afin de retrouver les informations O*NET selon leur proximité sémantique. Le Metadata Filtering permet de compléter cette recherche par des critères structurés.

La deuxième approche exploite un graphe RDF de 64 076 triples et les associations entre professions et logiciels issues d'O*NET. Le mapping réalisé présente une couverture de correspondance exacte de 97.98 % au niveau des enregistrements.

Le GraphRAG a été évalué sur 90 questions, avec un rappel micro de 94.26 %, une précision micro à 10 de 12.78 % et une couverture de 100 %. Ces résultats montrent une bonne capacité à retrouver les éléments attendus, mais aussi la nécessité d'améliorer la sélection et le classement des résultats.

L'évolution vers le **Hybrid Search et le Hybrid RAG** constitue une étape importante du projet. Elle vise à combiner la recherche vectorielle, le filtrage par métadonnées et l'exploitation des relations du Knowledge Graph afin de fournir des réponses plus complètes, structurées et traçables.

Le projet poursuit ainsi deux objectifs complémentaires : réaliser les expérimentations académiques de Text Mining demandées dans le cadre du Master IAC et développer une application intelligente capable d'exploiter les données professionnelles et les relations entre compétences.

---

**Project:** JobScope AI  
**Module:** Text Mining & Social Media Analysis  
**Domain:** Text Mining, Machine Learning, Semantic Search, RAG, Knowledge Graph & GraphRAG  
**Formation:** Master Intelligence Artificielle et Cybersécurité — S3  
**University:** Université Sultan Moulay Slimane — FSA Béni Mellal  
**Academic Year:** 2026–2027