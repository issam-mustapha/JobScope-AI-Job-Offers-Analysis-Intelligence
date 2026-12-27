# JobScope AI
## Intelligent Job Offers Analysis & Skills Intelligence

**Mini-projet — Text Mining & Social Media Analysis**  
Master Intelligence Artificielle et Cybersécurité (IAC), Semestre 3  
Université Sultan Moulay Slimane — Faculté des Sciences Appliquées, Béni Mellal  
Année universitaire 2026–2027

**Réalisé par :** Mouad KHANNAFOUR et Issam ADOCH  
**Encadré par :** Pr. Y. MADANI

[Code source GitHub](https://github.com/issam-mustapha/JobScope-AI-Job-Offers-Analysis-Intelligence) · [Vidéo de démonstration](https://www.loom.com/share/4cb38f40e0af4abfb1c30376e0f32be9)

---

## Table des matières

- [1. Présentation](#1-présentation)
- [2. Volet RAG — Intelligence des compétences](#2-volet-rag--intelligence-des-compétences)
  - [2.1. Pourquoi combiner RAG et Knowledge Graph ?](#21-pourquoi-combiner-rag-et-knowledge-graph-)
  - [2.2. Données O*NET](#22-données-onet)
  - [2.3. Préparation et chunking](#23-préparation-et-chunking)
  - [2.4. Embeddings et recherche sémantique](#24-embeddings-et-recherche-sémantique)
  - [2.5. Qdrant et recherche vectorielle](#25-qdrant-et-recherche-vectorielle)
  - [2.6. Metadata Filtering et Top-K](#26-metadata-filtering-et-top-k)
  - [2.7. Vector RAG : de la recherche à la génération](#27-vector-rag--de-la-recherche-à-la-génération)
  - [2.8. Knowledge Graph, JSON-LD et RDF](#28-knowledge-graph-json-ld-et-rdf)
  - [2.9. Mapping O*NET vers RDF](#29-mapping-onet-vers-rdf)
  - [2.10. GraphRAG : récupération par relations](#210-graphrag--récupération-par-relations)
  - [2.11. Hybrid Search et Hybrid RAG](#211-hybrid-search-et-hybrid-rag)
  - [2.12. Évaluation de la récupération](#212-évaluation-de-la-récupération)
  - [2.13. Visualisation du graphe](#213-visualisation-du-graphe)
- [3. Volet Text Mining](#3-volet-text-mining)
  - [3.1. Jeux de données](#31-jeux-de-données)
  - [3.2. Prétraitement et représentations](#32-prétraitement-et-représentations)
  - [3.3. Détection des offres frauduleuses](#33-détection-des-offres-frauduleuses)
  - [3.4. Classification sectorielle avec RoBERTa](#34-classification-sectorielle-avec-roberta)
- [4. Architecture globale](#4-architecture-globale)
- [5. Interface et API](#5-interface-et-api)
- [6. Technologies](#6-technologies)
- [7. Installation et lancement](#7-installation-et-lancement)
- [8. Exemples d'utilisation](#8-exemples-dutilisation)
- [9. Structure du dépôt](#9-structure-du-dépôt)
- [10. Résultats principaux](#10-résultats-principaux)
- [11. Limites et perspectives](#11-limites-et-perspectives)
- [12. Références](#12-références)

---

# 1. Présentation

**JobScope AI (Job Offers Analysis Intelligence)** est une plateforme expérimentale d'analyse d'offres d'emploi et d'intelligence des compétences professionnelles. Le projet associe des méthodes de **Text Mining**, des modèles **Machine Learning / Deep Learning**, des **Transformers**, la recherche sémantique et les graphes de connaissances.

Le système répond à trois besoins complémentaires :

1. **Explorer les compétences professionnelles :** interroger en langage naturel les logiciels associés aux professions et comprendre leurs relations avec les compétences d'une taxonomie.
2. **Classifier les offres :** prédire le secteur d'activité d'une offre lorsque le champ `industry` est absent.
3. **Repérer les offres suspectes :** étudier la classification binaire des annonces légitimes et frauduleuses à partir de leur contenu textuel.

Le volet central présenté dans ce README est le moteur d'intelligence des compétences : une architecture qui associe **Vector RAG**, **Knowledge Graph**, **GraphRAG** et **Hybrid RAG**. Les deux tâches de classification constituent le second volet du mini-projet.

> **Périmètre important :** le RAG décrit ici porte sur les compétences logicielles O*NET. L'extension RAG destinée à expliquer ou détecter les fraudes est une perspective de travail ; elle n'a pas été implémentée ni évaluée dans le projet.

# 2. Volet RAG — Intelligence des compétences

## 2.1. Pourquoi combiner RAG et Knowledge Graph ?

Une recherche par mots-clés dépend fortement de la formulation exacte de la requête. Elle peut manquer une information lorsque l'utilisateur emploie un synonyme ou décrit un besoin avec des termes différents de ceux de la base.

La recherche vectorielle améliore ce point : elle représente les textes sous forme de vecteurs et recherche les éléments proches en termes de sens. Cependant, un score de similarité ne décrit pas à lui seul les relations entre les éléments retrouvés.

Un **Knowledge Graph** apporte une autre forme d'information : il représente des entités et les relations explicites qui les relient. Il permet par exemple de parcourir une hiérarchie de compétences, de retrouver une catégorie ou d'identifier une compétence parente.

JobScope AI combine donc trois mécanismes :

| Mécanisme | Question à laquelle il répond | Rôle |
|---|---|---|
| Semantic Search / Vector Retrieval | Quels enregistrements sont proches du sens de la question ? | Retrouver des enregistrements O*NET à partir d'embeddings |
| Metadata Filtering | Quels résultats respectent les contraintes structurées ? | Restreindre la recherche par profession, code ou indicateur |
| GraphRAG | Quelles entités sont reliées et quelles relations les unissent ? | Exploiter les associations O*NET et la hiérarchie RDF |

Le **RAG (Retrieval-Augmented Generation)** consiste à récupérer des informations depuis une source externe, puis à fournir ces informations au modèle de langage avec la question. Le modèle génère ainsi une réponse contextualisée plutôt que de répondre uniquement à partir de ses connaissances pré-entraînées.

Dans ce projet, les résultats sémantiques et les résultats issus du graphe sont réunis au niveau du **contexte transmis au LLM**. Il ne s'agit pas simplement d'additionner deux scores de recherche.

## 2.2. Données O*NET

La branche de recherche des compétences s'appuie sur le jeu **O*NET Software Skills**, publié par le U.S. Department of Labor.

Fichier utilisé :

```text
data/corpus_B/software_skill.json
```

Le dataset contient **31 821 enregistrements**. Chaque ligne associe une profession à un logiciel utilisé dans son environnement professionnel.

| Champ | Signification | Utilisation dans JobScope AI |
|---|---|---|
| `onetsoc_code` | Code O*NET de la profession | Identification structurée de l'occupation |
| `title` | Intitulé de la profession | Recherche et filtrage par profession |
| `workplace_example` | Exemple de logiciel utilisé | Nom du logiciel associé |
| `element_id` | Identifiant de l'élément O*NET | Traçabilité de l'élément |
| `element_name` | Catégorie ou description du logiciel | Contexte descriptif |
| `hot_technology` | Indicateur Hot Technology | Filtrage et information complémentaire |
| `in_demand` | Indicateur In Demand | Filtrage et information complémentaire |

Exemple d'enregistrement :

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

Les indicateurs sont interprétés sans extrapolation :

- `Y` : indicateur positif ;
- `N` : indicateur négatif ;
- valeur vide : information non renseignée.

Une valeur vide ne doit donc être interprétée ni comme `Y`, ni comme `N`.

## 2.3. Préparation et chunking

Avant l'indexation vectorielle, les enregistrements JSON sont transformés en unités textuelles descriptives.

Le pipeline de préparation est le suivant :

1. Charger le fichier `software_skill.json`.
2. Extraire les champs utiles de chaque enregistrement.
3. Construire une représentation textuelle homogène.
4. Conserver les métadonnées originales dans le payload.
5. Générer un chunk par association profession–logiciel.

Exemple de chunk :

```text
Occupation: Chief Executives.
Software: Adobe Acrobat.
Software category: Document management software.
Hot technology: Y.
In demand: N.
```

Dans ce cas, le chunk ne représente pas un long paragraphe arbitraire : il correspond à une unité métier cohérente, c'est-à-dire une association entre une profession et un logiciel.

**Résultat de préparation :**

| Indicateur | Volume |
|---|---:|
| Enregistrements O*NET | 31 821 |
| Chunks générés | 31 821 |

Fichier intermédiaire :

```text
data/corpus_B/onet_chunks.json
```

Les métadonnées sont conservées afin que les résultats puissent être reliés à leur enregistrement d'origine et filtrés sans devoir analyser à nouveau le texte.

## 2.4. Embeddings et recherche sémantique

### Qu'est-ce qu'un embedding ?

Un embedding est une représentation numérique d'un texte sous forme d'un vecteur. Un modèle d'embedding encode les textes dans un espace vectoriel où les contenus sémantiquement proches ont tendance à être représentés par des vecteurs proches.

JobScope AI utilise :

```text
text-embedding-3-small
```

Le même modèle encode :

- les chunks O*NET lors de la préparation et de l'indexation ;
- la question utilisateur au moment de la recherche.

Cette cohérence place les questions et les documents dans le même espace vectoriel.

### Similarité cosinus

La proximité entre le vecteur de la question \(A\) et celui d'un document \(B\) est mesurée avec la similarité cosinus :

\[
\operatorname{cosine}(A,B)=
\frac{A\cdot B}{\|A\|\times\|B\|}
\]

Une valeur élevée indique une proximité entre les représentations vectorielles. **Ce score n'est pas une probabilité de vérité** : il mesure une proximité dans l'espace des embeddings.

### Exemple

Question :

```text
Which software skills are associated with Labor Relations Specialists?
```

La question est encodée en vecteur, puis comparée aux vecteurs des chunks O*NET. Les documents les plus proches sont candidats à être récupérés.

La recherche sémantique est particulièrement utile lorsque la question est formulée différemment du contenu stocké, mais elle ne remplace pas les filtres structurés ni les relations du graphe.

## 2.5. Qdrant et recherche vectorielle

**Qdrant** est la base vectorielle utilisée pour stocker les embeddings et effectuer la recherche de similarité.

Configuration principale :

```env
QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=onet_software_skills
```

Collection :

```text
onet_software_skills
```

La collection utilise la distance `COSINE`. Chaque point Qdrant contient :

- un identifiant ;
- un vecteur d'embedding ;
- un `payload` avec le contenu textuel et les métadonnées O*NET.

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

Qdrant est exécuté localement à l'aide de Docker. Il joue le rôle de moteur de stockage et de récupération vectorielle ; il ne génère pas les réponses en langage naturel.

## 2.6. Metadata Filtering et Top-K

### Pourquoi filtrer les métadonnées ?

La similarité vectorielle classe les enregistrements selon leur proximité sémantique. Toutefois, une question peut contenir une contrainte précise qui doit être respectée indépendamment de la similarité.

Le **Metadata Filtering** ajoute des conditions structurées à la recherche vectorielle. Il permet par exemple de limiter la recherche à une profession ou à une valeur d'indicateur.

| Champ | Exemple d'utilisation |
|---|---|
| `title` | Restreindre aux `Chief Executives` |
| `onetsoc_code` | Filtrer par code O*NET |
| `hot_technology` | Filtrer les éléments marqués `Y` |
| `in_demand` | Filtrer les éléments marqués `Y` |

Exemple de filtre Qdrant :

```python
models.Filter(
    must=[
        models.FieldCondition(
            key="title",
            match=models.MatchValue(value="Chief Executives")
        )
    ]
)
```

Le filtre est transmis à la requête vectorielle :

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

### Qu'est-ce que Top-K ?

`Top-K` désigne le nombre maximal de résultats récupérés par une recherche. Avec `top_k = 4`, le système demande les quatre meilleurs résultats correspondant à la requête et aux filtres.

Dans la configuration documentée du projet, la branche sémantique de l'API impose `top_k ≤ 4`. Cette limite est une validation applicative ; elle ne représente pas une limite intrinsèque de Qdrant.

Le paramètre `graph_top_k` est distinct et contrôle le nombre de résultats demandé à la branche GraphRAG.

## 2.7. Vector RAG : de la recherche à la génération

Le **Vector RAG** est la branche qui s'appuie sur les embeddings et Qdrant pour construire un contexte documentaire.

Pipeline :

```text
Question utilisateur
        |
        v
Génération de l'embedding de la question
        |
        v
Construction éventuelle des filtres
        |
        v
Recherche vectorielle dans Qdrant
        |
        v
Récupération des chunks Top-K
        |
        v
Construction du contexte documentaire
        |
        v
Question + contexte + instructions
        |
        v
LLM (API OpenAI)
        |
        v
Réponse contextualisée
```

Le **context building** transforme les enregistrements récupérés en informations lisibles par le modèle. Par exemple :

```text
Occupation: Chief Executives
Software: Adobe Acrobat
Software category: Document management software
Hot technology: Y
In demand: N
```

Le LLM reçoit la question et ce contexte avec des instructions visant à :

- utiliser les informations fournies comme éléments de preuve ;
- ne pas inventer de professions, de logiciels ou de relations ;
- distinguer les résultats de recherche sémantique des relations RDF ;
- respecter les valeurs `Y`, `N` et les valeurs non renseignées ;
- signaler lorsqu'une information n'est pas présente dans le contexte.

Le RAG améliore ainsi l'ancrage documentaire de la réponse. Il ne garantit toutefois pas à lui seul l'absence totale d'erreurs du modèle.

## 2.8. Knowledge Graph, JSON-LD et RDF

### Qu'est-ce qu'un Knowledge Graph ?

Un **Knowledge Graph** (graphe de connaissances) représente des informations sous forme :

- de **nœuds**, qui représentent des ressources ou entités ;
- de **relations**, qui décrivent les liens entre ces ressources ;
- de **propriétés**, qui portent des informations descriptives sur les ressources.

Contrairement à une collection de textes indépendants, un graphe permet de parcourir les liens entre les éléments. Dans JobScope AI, cette structure sert notamment à explorer les relations hiérarchiques entre compétences logicielles.

### Source JSON-LD

Le graphe est construit à partir de la taxonomie O*NET Software Skills Competencies au format JSON-LD :

```text
data/corpus_B/graph_data_software_skill/
    Software_Skills_Competencies.json
```

Le document contient notamment :

- `@context` : définit le contexte et l'interprétation des termes ;
- `@id` : identifie une ressource ;
- `@graph` : regroupe les ressources décrites.

Le tableau `@graph` contient **9 069 ressources**.

### JSON-LD et RDF : quelle différence ?

- **JSON-LD** est une syntaxe JSON permettant de représenter des données liées.
- **RDF (Resource Description Framework)** est un modèle de représentation des connaissances fondé sur des déclarations sous forme de triplets.
- Un triplet RDF se compose d'un sujet, d'un prédicat et d'un objet.

Exemple conceptuel :

```text
[Competency A] --isChildOf--> [Competency B]
```

Ici, `Competency A` est le sujet, `isChildOf` le prédicat et `Competency B` l'objet.

### Conversion et chargement

Le pipeline implémenté est :

```text
JSON-LD
   |
   v
PyLD
   |
   v
N-Quads
   |
   v
RDFLib
   |
   v
RDF Graph + indexes
```

- **PyLD** réalise le traitement et la conversion du JSON-LD en N-Quads.
- **RDFLib** charge et exploite le graphe RDF en Python.
- Le module `app/rag/graph_retriever.py` construit les index nécessaires à la recherche des labels, catégories, parents et enfants.

### Statistiques du graphe chargé

| Élément | Nombre |
|---|---:|
| Ressources dans `@graph` | 9 069 |
| Triples RDF | 64 076 |
| Labels `competencyText` | 9 068 |
| Ressources avec catégories | 9 051 |
| Ressources avec parents | 9 051 |
| Ressources avec enfants | 151 |

### Relations RDF exploitées

| Propriété | Signification |
|---|---|
| `competencyText` | Libellé de la compétence |
| `competencyCategory` | Catégorie de compétence |
| `isChildOf` | Relation avec une compétence parente |
| `hasChild` | Relation avec une compétence enfant |
| `isPartOf` | Relation d'appartenance |
| `isTopChildOf` | Relation avec un élément supérieur |
| `hasTopChild` | Relation avec les descendants supérieurs |

### Gestion du contexte JSON-LD

Le contexte JSON-LD référence une URL distante. Le chargement distant ayant échoué dans l'environnement de développement, une copie locale a été utilisée :

```text
data/corpus_B/graph_data_software_skill/ctdlasn_context.json
```

Un `documentLoader` personnalisé dans `graph_retriever.py` permet de charger ce contexte localement et évite de dépendre du téléchargement réseau à chaque exécution.

## 2.9. Mapping O*NET vers RDF

### Pourquoi un mapping est-il nécessaire ?

Les deux sources utilisées ne décrivent pas exactement la même structure :

- `software_skill.json` associe directement une **profession à un logiciel** ;
- la taxonomie RDF décrit des **compétences et leurs relations hiérarchiques**.

Il n'existe donc pas nécessairement de relation RDF native reliant directement chaque profession O*NET à une ressource de la taxonomie.

Le projet construit un **mapping** entre les noms de logiciels O*NET et les labels des ressources RDF. Ce mapping sert de pont entre les deux sources et rend possible l'enrichissement d'une profession par les informations de la taxonomie.

### Étapes du mapping

1. Charger les 31 821 enregistrements O*NET.
2. Extraire le nom du logiciel depuis `workplace_example`.
3. Normaliser les noms de logiciels.
4. Rechercher les correspondances parmi les labels RDF.
5. Associer les ressources RDF correspondantes aux enregistrements O*NET.
6. Enregistrer les enregistrements enrichis.

Fichier généré :

```text
data/processed/onet_software_skills_graph.json
```

### Résultats

| Indicateur | Résultat |
|---|---:|
| Enregistrements O*NET | 31 821 |
| Enregistrements avec correspondance | 31 179 |
| Enregistrements sans correspondance | 642 |
| Noms de logiciels uniques recherchés | 8 751 |
| Noms manquants dans la liste de recherche | 0 |
| Taux de correspondance | **97,98 %** |

\[
\text{Mapping Rate} =
\frac{31\,179}{31\,821}\times 100
\approx 97,98\%
\]

Ce taux mesure la couverture du mapping au niveau des enregistrements. Il ne constitue pas, à lui seul, une mesure indépendante de la précision sémantique de chaque correspondance.

### Validation du mapping

Le script :

```text
app/rag/validate_graph_mapping.py
```

produit des rapports dans :

```text
data/processed/graph_validation/
├── summary.json
├── unmatched_records.json
├── unmatched_software_names.json
└── multiple_rdf_matches.json
```

Les correspondances multiples sont conservées pour ne pas supprimer des relations potentiellement pertinentes.

### Origine des relations : distinction essentielle

Il est important de ne pas présenter toutes les arêtes du graphe comme des relations RDF natives.

| Relation | Source réelle |
|---|---|
| Profession → logiciel | Association présente dans O*NET |
| Logiciel → ressource RDF | Mapping construit entre O*NET et RDF |
| Compétence → compétence parente | Relation RDF |
| Compétence → compétence enfant | Relation RDF |
| Compétence → catégorie | Propriété RDF |

Cette distinction est conservée dans la récupération et dans la visualisation afin de rendre les résultats traçables.

## 2.10. GraphRAG : récupération par relations

### Qu'est-ce que GraphRAG dans ce projet ?

Le **GraphRAG** exploite les entités et les relations du graphe de connaissances pour récupérer et enrichir le contexte d'une réponse.

Il se distingue du Vector RAG :

- le Vector RAG classe des chunks selon leur proximité vectorielle avec la question ;
- le GraphRAG identifie des professions et suit les associations structurées vers les logiciels et les ressources de la taxonomie RDF.

Dans JobScope AI, le GraphRAG n'est pas une simple recherche de mots dans un fichier RDF. Il combine les associations O*NET, le mapping vers les ressources RDF et l'exploration des relations de la taxonomie.

Module principal :

```text
app/rag/graph_rag_retriever.py
```

### Pipeline GraphRAG

```text
Question utilisateur
        |
        v
Recherche lexicale des professions
        |
        v
Enregistrements O*NET de la profession
        |
        v
Extraction des logiciels associés
        |
        v
Mapping logiciel -> ressource RDF
        |
        v
Récupération des ressources dans le graphe
        |
        v
Exploration des relations :
parents, enfants, catégories
        |
        v
Construction du contexte GraphRAG
```

### Étapes de récupération

1. Charger le mapping O*NET/RDF.
2. Regrouper les enregistrements par profession.
3. Rechercher lexicalement les professions mentionnées dans la question.
4. Extraire les logiciels associés depuis O*NET.
5. Dédupliquer les ressources RDF à partir de leur URI.
6. Récupérer les détails des ressources dans le graphe RDF.
7. Extraire les relations parentes, enfants et catégories disponibles.
8. Construire le contexte final.

Si aucune profession n'est identifiée, le système peut effectuer une recherche directe dans les compétences RDF comme mécanisme de repli (*fallback*).

### Exemple de question

```text
Which software skills are associated with Chief Executives?
```

Le système cherche la profession `Chief Executives`, récupère les logiciels qui lui sont associés dans O*NET, puis utilise le mapping pour retrouver les ressources RDF correspondantes. Il peut ensuite enrichir les résultats avec les labels, catégories et relations hiérarchiques disponibles.

Un résultat GraphRAG peut contenir :

- le nom de la profession et son code O*NET ;
- les logiciels associés ;
- les labels et URI des ressources RDF ;
- les compétences parentes et enfants ;
- les catégories disponibles.

### Limite actuelle

La recherche des professions repose principalement sur une **correspondance lexicale**, et non sur des embeddings d'occupations. Une profession formulée différemment de son intitulé O*NET peut donc être moins bien identifiée. L'amélioration du classement des professions candidates constitue un axe de travail important.

## 2.11. Hybrid Search et Hybrid RAG

### Principe

Le **Hybrid RAG** orchestre les deux branches de récupération :

**Branche sémantique**
- modèle `text-embedding-3-small` ;
- recherche dans Qdrant ;
- filtrage par métadonnées ;
- récupération des chunks les plus proches.

**Branche graphe**
- associations profession–logiciel d'O*NET ;
- mapping logiciel–ressource RDF ;
- recherche dans le graphe ;
- exploration des relations parentes, enfants et catégories.

Les deux branches construisent des contextes complémentaires. Ces contextes sont ensuite réunis et transmis au LLM.

### Architecture de fusion

```text
                         Question
                            |
                 +----------+----------+
                 |                     |
                 v                     v
          Semantic Retrieval       Graph Retrieval
                 |                     |
          Query Embedding         Occupation Search
                 |                     |
              Qdrant              O*NET Associations
                 |                     |
        Metadata Filtering          RDF Mapping
                 |                     |
          Semantic Chunks          RDF Relationships
                 |                     |
          Semantic Context          Graph Context
                 |                     |
                 +----------+----------+
                            |
                            v
                    Context Building
                            |
                            v
                       OpenAI LLM
                            |
                            v
                  Grounded Answer + Sources
```

L'orchestration est réalisée dans :

```text
app/rag/hybrid_rag.py
```

### Structure de la réponse

La réponse API expose notamment :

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

Cette structure sépare la réponse générée, les informations de récupération, les sources, les contextes et les données nécessaires à la visualisation du graphe.

> **Précision sur l'évaluation :** le protocole quantitatif présenté dans le rapport évalue le retriever GraphRAG sur 90 questions. Il ne constitue pas une évaluation comparative complète du Hybrid RAG et ne mesure pas la qualité des réponses finales du LLM.

## 2.12. Évaluation de la récupération

### Protocole

Le GraphRAG est évalué sur **90 questions portant sur des professions**, avec `Top-K = 10`.

Référence :

```text
data/corpus_B/software_occupation_ground_truth.json
```

Script :

```text
app/rag/evaluate_graph_rag.py
```

Résultats :

```text
results/graph_rag_evaluation/
    graph_rag_quantitative_evaluation.json
```

### Métriques

| Métrique | Définition |
|---|---|
| Precision@K | Part des résultats récupérés qui sont pertinents |
| Recall@K | Part des éléments pertinents attendus qui ont été retrouvés |
| F1@K | Moyenne harmonique de la précision et du rappel |
| MRR | Moyenne de l'inverse du rang du premier résultat pertinent |
| Coverage | Proportion des questions ayant obtenu au moins un résultat |

Formules :

\[
Precision@K =
\frac{\text{résultats pertinents dans le Top-K}}{K}
\]

\[
Recall@K =
\frac{\text{résultats pertinents retrouvés}}{\text{résultats pertinents attendus}}
\]

\[
F1@K =
2\times\frac{Precision@K\times Recall@K}
{Precision@K+Recall@K}
\]

\[
MRR =
\frac{1}{N}\sum_{i=1}^{N}\frac{1}{rank_i}
\]

### Résultats mesurés

| Métrique | Résultat |
|---|---:|
| Macro Precision@10 | 0,127778 |
| Macro Recall@10 | 0,957407 |
| Macro F1@10 | 0,220888 |
| Micro Precision@10 | 0,127778 |
| Micro Recall@10 | **0,942623** |
| Micro F1@10 | 0,225049 |
| MRR | 0,426086 |
| Coverage | **1,000000** |
| Questions évaluées | 90 |
| Logiciels attendus | 122 |
| Logiciels pertinents retrouvés | 115 |
| Questions avec au moins un résultat | 90 |

### Interprétation

- Le système retourne au moins un résultat pour les 90 questions : la couverture est de 100 %.
- Il retrouve 115 des 122 associations attendues, soit un rappel micro d'environ 94,26 %.
- La précision micro à 10 est de 12,78 %. Elle doit être interprétée en tenant compte du protocole : 90 questions × 10 positions donnent 900 positions possibles, alors que la référence contient 122 logiciels attendus. Le maximum théorique de précision dans cette configuration est donc \(122/900 \approx 13,56\%\).
- Le MRR de 0,426 indique que le premier résultat pertinent n'est pas systématiquement classé en tête. Le classement des professions candidates et des logiciels reste donc un axe d'amélioration.

Ces métriques évaluent la récupération par rapport au jeu de référence. Elles ne mesurent pas la fidélité, la pertinence ou la qualité rédactionnelle des réponses générées par le LLM.

## 2.13. Visualisation du graphe

L'interface affiche un **sous-graphe lié à la recherche**, et non l'intégralité des 64 076 triples RDF.

La visualisation distingue les types de nœuds suivants :

| Nœud | Signification | Source |
|---|---|---|
| Occupation | Profession | O*NET |
| Software Skill | Logiciel associé à une profession | O*NET |
| RDF Competency | Compétence de la taxonomie | RDF |
| Competency Category | Catégorie de compétence | RDF |

Relations représentées :

| Relation | Signification | Source |
|---|---|---|
| `HAS_SOFTWARE_SKILL` | Profession associée à un logiciel | O*NET |
| `MATCHES_COMPETENCY` | Correspondance logiciel–ressource RDF | Mapping |
| `IS_CHILD_OF` | Compétence reliée à un parent | RDF |
| `HAS_CHILD` | Compétence possédant un enfant | RDF |
| `HAS_CATEGORY` | Compétence associée à une catégorie | RDF |

Une relation n'est affichée que lorsqu'elle est établie par les données récupérées. La visualisation permet de zoomer, déplacer les nœuds, sélectionner une entité et consulter ses détails. React Flow est utilisé pour l'affichage interactif.

### Captures de l'application

Ajoutez les captures d'écran dans le dossier `docs/images/`, puis adaptez les chemins ci-dessous si les noms de fichiers diffèrent.

**Vue principale — Intelligent Skills Explorer**

```md
![JobScope AI - Intelligent Skills Explorer](docs/images/jobscope-overview.png)
```

**Exploration du Knowledge Graph**

```md
![JobScope AI - Knowledge Graph](docs/images/jobscope-knowledge-graph.png)
```

---

# 3. Volet Text Mining

Le second volet du projet exploite le jeu public **Fake Job Postings (EMSCAD)** pour étudier les représentations numériques du texte, la détection des offres frauduleuses et la classification sectorielle.

## 3.1. Jeux de données

| Jeu de données | Rôle | Volume |
|---|---|---:|
| Fake Job Postings (EMSCAD) | Corpus étiqueté pour l'apprentissage et l'évaluation | 17 880 offres |
| Offres sans secteur, extraites d'EMSCAD | Corpus d'application du classifieur sectoriel | 4 844 offres |
| O*NET Software Skills | Base du moteur RAG | 31 821 enregistrements |
| Software Skills Competencies (JSON-LD/RDF) | Taxonomie de compétences | 9 069 ressources, 64 076 triples |

Le corpus EMSCAD contient 17 014 offres légitimes et 866 offres frauduleuses dans les données brutes. Les textes `title`, `company_profile`, `description` et `requirements` sont combinés pour former l'entrée textuelle des tâches de classification.

Le corpus A contient les 4 844 offres dont le champ `industry` n'est pas renseigné. Les 12 891 offres restantes, après le filtrage documenté, servent à l'apprentissage de la classification sectorielle.

## 3.2. Prétraitement et représentations

Le travail de Text Mining comprend l'exploration, le nettoyage, la gestion des valeurs manquantes, l'analyse des doublons, la normalisation et la préparation des textes pour les modèles.

Les représentations étudiées couvrent plusieurs familles :

| Famille | Méthodes |
|---|---|
| Représentations lexicales | Bag of Words (BoW), TF-IDF |
| Plongements statiques | Word2Vec, GloVe, FastText, Doc2Vec |
| Représentations contextuelles | ELMo, BERT, Sentence-BERT |
| Architectures séquentielles | RNN, LSTM, GRU |
| Transformers de classification | BERT fine-tuné, RoBERTa fine-tuné |

Les représentations lexicales reposent sur les occurrences et les poids des termes. Les plongements statiques représentent les mots ou documents par des vecteurs appris. Les représentations contextuelles exploitent le contexte de la phrase : la représentation d'un mot peut varier selon les mots qui l'entourent.

## 3.3. Détection des offres frauduleuses

La détection de fraude est une classification binaire :

- `fraudulent = 0` : offre légitime ;
- `fraudulent = 1` : offre frauduleuse.

La classe frauduleuse est minoritaire. L'accuracy seule serait donc trompeuse : un classifieur prédisant toujours la classe majoritaire obtiendrait une accuracy élevée sans détecter les fraudes.

L'analyse privilégie la précision, le rappel et le F1 de la classe frauduleuse, ainsi que les matrices de confusion et les courbes ROC / précision-rappel.

Résultats de test rapportés :

| Modèle | F1 sur le test |
|---|---:|
| TF-IDF + Régression logistique | 0,810 |
| BERT fine-tuné | 0,816 |
| LSTM | 0,705 |

BERT fine-tuné obtient un F1 légèrement supérieur à celui de TF-IDF + régression logistique. L'écart est faible et ne suffit pas à conclure à une supériorité robuste de BERT. Le modèle TF-IDF + régression logistique est retenu selon le protocole de validation décrit dans le rapport.

## 3.4. Classification sectorielle avec RoBERTa

Le volet sectoriel vise à prédire le champ `industry` d'une offre d'emploi. RoBERTa est affiné pour effectuer une classification multiclasse parmi **43 secteurs**.

Chaîne générale :

```text
Offre d'emploi
      |
      v
Préparation des champs textuels
      |
      v
Tokenisation RoBERTa
      |
      v
RoBERTa fine-tuné
      |
      v
Scores des 43 secteurs
      |
      v
Secteur prédit + confiance
```

Sur le jeu de test, le modèle obtient :

| Métrique | Résultat |
|---|---:|
| Accuracy | 70,4 % |
| F1 macro | 67,1 % |

Le modèle a ensuite produit une prédiction pour chacune des **4 844 offres** du corpus A dont le secteur n'était pas renseigné. Ces prédictions constituent des propositions de classification et non des labels vérifiés. Les cas de confiance faible peuvent nécessiter une vérification humaine.

---

# 4. Architecture globale

Les deux volets partagent le thème de l'analyse du domaine de l'emploi, mais utilisent des sources et des pipelines distincts.

```text
                         JOBSCOPE AI
                              |
             +----------------+----------------+
             |                                 |
             v                                 v
     SKILLS INTELLIGENCE                 JOB OFFERS MINING
             |                                 |
             v                                 v
       O*NET Software Skills              EMSCAD Dataset
             |                                 |
       +-----+------+                    +-----+------+
       |            |                    |            |
       v            v                    v            v
  Text Chunks   JSON-LD/RDF         Fraud Detection  Industry
       |            |                ML / DL       Classification
       v            v                    |            |
  Embeddings   Knowledge Graph           v            v
       |            |                Fraud Label   RoBERTa
       v            v
    Qdrant      O*NET-RDF Mapping
       |            |
       v            v
  Vector RAG     GraphRAG
       |            |
       +-----+------+
             |
             v
         Hybrid RAG
             |
             v
         OpenAI LLM
             |
             v
       FastAPI Backend
             |
             v
       Next.js Frontend
```

# 5. Interface et API

## 5.1. Interface web

L'application web est développée avec **Next.js**, **React** et **Tailwind CSS**. Elle propose une interface d'exploration des compétences logicielles et de leurs relations.

Fonctionnalités principales :

- saisie d'une question en langage naturel ;
- configuration des paramètres Top-K ;
- affichage de la réponse générée ;
- consultation des résultats de recherche sémantique et GraphRAG ;
- exploration du sous-graphe associé à la recherche ;
- visualisation des entités et des relations récupérées.

## 5.2. API REST

Le backend utilise **FastAPI**. Il relie le client, les retrievers, la construction du contexte et le modèle de langage.

Principaux endpoints documentés :

| Méthode | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Présentation de l'API |
| `GET` | `/health` | Vérification de l'état de l'API |
| `POST` | `/chat` | Interrogation du moteur Hybrid RAG |

Documentation interactive :

```text
http://127.0.0.1:8000/docs
```

Exemple de corps de requête :

```json
{
  "question": "Which software skills are associated with Chief Executives?",
  "top_k": 4,
  "graph_top_k": 5
}
```

`top_k` contrôle la récupération sémantique et `graph_top_k` contrôle la branche GraphRAG. Les paramètres sont validés avec Pydantic. Une valeur hors limites peut produire une réponse HTTP `422`.

# 6. Technologies

| Technologie | Rôle dans le projet |
|---|---|
| Python 3.11 | Langage principal du backend et des expérimentations |
| Poetry | Gestion des dépendances Python |
| Pandas, NumPy | Manipulation des données et calcul |
| Scikit-learn | Modèles ML et métriques |
| PyTorch, TensorFlow / Keras | Deep Learning et modèles séquentiels |
| Hugging Face Transformers | BERT et RoBERTa |
| OpenAI API | Embeddings `text-embedding-3-small` et génération |
| Qdrant | Stockage et recherche vectorielle |
| RDF / JSON-LD | Représentation des données liées |
| PyLD | Traitement et conversion JSON-LD |
| RDFLib | Chargement et interrogation du graphe RDF |
| FastAPI, Uvicorn, Pydantic | API REST, serveur et validation |
| Docker | Exécution locale de Qdrant et conteneurisation |
| Next.js, React | Interface web |
| Tailwind CSS | Styles de l'interface |
| React Flow | Visualisation interactive du graphe |

# 7. Installation et lancement

## 7.1. Prérequis

- Python 3.11
- Poetry
- Docker Desktop
- Git
- Une clé API OpenAI valide
- Node.js / npm pour exécuter le frontend

## 7.2. Cloner le dépôt

```bash
git clone https://github.com/issam-mustapha/JobScope-AI-Job-Offers-Analysis-Intelligence
cd JobScope-AI-Job-Offers-Analysis-Intelligence
```

## 7.3. Installer les dépendances Python

```bash
poetry install
```

Activer l'environnement virtuel si nécessaire :

```bash
poetry env info
poetry shell
```

Selon la version de Poetry installée, `poetry run <commande>` permet également d'exécuter une commande dans l'environnement du projet sans activer le shell.

## 7.4. Configurer les variables d'environnement

Créer un fichier `.env` à partir de `.env.example` si ce dernier est présent :

```env
OPENAI_API_KEY=your_openai_api_key
OPENAI_CHAT_MODEL=your_available_model
OPENAI_EMBEDDING_MODEL=text-embedding-3-small

QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=onet_software_skills
```

Remplacer `your_openai_api_key` et `your_available_model` par les valeurs correspondant à votre environnement.

**Sécurité :** ne jamais publier le fichier `.env`, une clé API ou un secret dans le dépôt Git. Utiliser `.env.example` avec des valeurs fictives pour documenter la configuration.

## 7.5. Démarrer Qdrant

Depuis la racine du projet :

```bash
docker compose up -d
```

Vérifier que le service répond :

```bash
curl http://localhost:6333/
curl http://localhost:6333/collections
```

Sous Windows PowerShell, les mêmes vérifications peuvent être effectuées avec :

```powershell
Invoke-RestMethod http://localhost:6333/
Invoke-RestMethod http://localhost:6333/collections
```

La collection `onet_software_skills` doit être initialisée et alimentée par le pipeline d'indexation du projet avant d'effectuer des recherches vectorielles. Vérifier les scripts et données disponibles dans le dépôt pour lancer cette étape si la collection est vide.

## 7.6. Vérifier le graphe RDF

Depuis la racine du projet :

```bash
poetry run python -c "from app.rag.graph_retriever import GraphRetriever; g = GraphRetriever(); print('Total triples:', len(g.graph))"
```

Résultat attendu avec les données du rapport :

```text
Total triples: 64076
```

Cette vérification confirme que le fichier JSON-LD, son contexte local et le chargement RDF sont accessibles.

## 7.7. Démarrer le backend

```bash
poetry run uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

L'API est alors disponible à :

```text
http://127.0.0.1:8000
```

Documentation Swagger :

```text
http://127.0.0.1:8000/docs
```

## 7.8. Démarrer le frontend

Le frontend est un projet Next.js. Depuis son dossier :

```bash
cd frontend
npm install
npm run dev
```

L'interface de développement Next.js est généralement accessible sur :

```text
http://localhost:3000
```

Si le port ou les scripts du projet diffèrent, vérifier `frontend/package.json`.

---

# 8. Exemples d'utilisation

## 8.1. Interroger les compétences d'une profession

Question :

```text
Which software skills are associated with Chief Executives?
```

Cette question est adaptée pour tester les deux branches : la recherche sémantique peut retrouver les enregistrements O*NET, tandis que GraphRAG peut identifier la profession, ses logiciels associés et les ressources RDF correspondantes.

## 8.2. Tester la recherche d'une profession précise

```text
Which software skills are used by Labor Relations Specialists?
```

Cette requête permet de vérifier la récupération des logiciels associés à une profession O*NET.

## 8.3. Tester un filtre métier

```text
Which hot technologies are associated with Chief Executives?
```

Cette formulation permet de tester la recherche autour de la profession et de l'indicateur `hot_technology`. L'interprétation doit rester fondée sur les valeurs présentes dans les enregistrements récupérés.

## 8.4. Appeler l'API avec cURL

```bash
curl -X POST "http://127.0.0.1:8000/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Which software skills are associated with Chief Executives?",
    "top_k": 4,
    "graph_top_k": 5
  }'
```

## 8.5. Appeler l'API avec PowerShell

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

---

# 9. Structure du dépôt

La structure ci-dessous reprend les principaux modules et fichiers décrits dans le rapport. Certains sous-dossiers peuvent contenir des fichiers supplémentaires.

```text
JobScope-AI/
├── app/
│   ├── main.py
│   ├── api/
│   │   └── router.py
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
│   ├── corpus_B/
│   │   ├── software_skill.json
│   │   ├── meta_data_software_skill.json
│   │   ├── onet_chunks.json
│   │   ├── software_occupation_ground_truth.json
│   │   └── graph_data_software_skill/
│   │       ├── Software_Skills_Competencies.json
│   │       └── ctdlasn_context.json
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
├── tester/
│   └── test_graph_rag.py
├── results/
│   └── graph_rag_evaluation/
├── tests/
├── frontend/
├── .env.example
├── docker-compose.yml
├── Dockerfile
├── pyproject.toml
├── poetry.lock
└── README.md
```

---

# 10. Résultats principaux

## Intelligence des compétences et RAG

| Réalisation | Résultat |
|---|---:|
| Enregistrements O*NET préparés | 31 821 |
| Chunks générés | 31 821 |
| Ressources dans le graphe JSON-LD | 9 069 |
| Triples RDF chargés | 64 076 |
| Enregistrements O*NET associés à une ressource RDF | 31 179 |
| Couverture du mapping | 97,98 % |
| Questions utilisées pour l'évaluation GraphRAG | 90 |
| Rappel micro@10 GraphRAG | 94,26 % |
| MRR GraphRAG | 0,426 |
| Coverage GraphRAG | 100 % |

## Text Mining

| Tâche | Résultat principal |
|---|---|
| Détection des offres frauduleuses | TF-IDF + régression logistique : F1 test = 0,810 |
| Détection des offres frauduleuses | BERT fine-tuné : F1 test = 0,816 |
| Classification sectorielle | RoBERTa : accuracy = 70,4 %, F1 macro = 67,1 % |
| Application sectorielle | 4 844 offres sans secteur ont reçu une prédiction |

Ces résultats doivent être interprétés dans le cadre des protocoles et limites décrits dans le rapport. En particulier, les métriques GraphRAG évaluent la récupération et non la qualité des réponses finales du LLM.

# 11. Limites et perspectives

## Limites identifiées

- La recherche des professions dans GraphRAG repose principalement sur une correspondance lexicale et non sur des embeddings d'occupations.
- Le MRR GraphRAG (0,426) montre que le classement des premiers résultats peut être amélioré.
- L'évaluation présentée porte sur GraphRAG ; une comparaison expérimentale complète entre Semantic Search seul, Metadata Filtering, GraphRAG et Hybrid RAG reste à réaliser.
- La qualité des réponses finales générées par le LLM n'a pas été mesurée par le protocole d'évaluation présenté.
- Le mapping à 97,98 % mesure une couverture au niveau des enregistrements, pas une précision sémantique indépendante de chaque correspondance.
- Les prédictions sectorielles des 4 844 offres sans label ne disposent pas de labels réels permettant une vérification directe dans ce protocole.

## Perspectives

- Ajouter une recherche sémantique des professions et améliorer le classement des professions candidates.
- Réordonner les résultats récupérés afin d'améliorer le MRR.
- Comparer expérimentalement les stratégies Semantic Search, Metadata Filtering, GraphRAG et Hybrid RAG.
- Évaluer la génération avec des métriques adaptées, par exemple RAGAS, et mesurer les latences.
- Améliorer la validation des correspondances O*NET–RDF, notamment pour les correspondances multiples.
- Améliorer la sélection et la lisibilité des sous-graphes affichés.
- Étudier une extension RAG pour la détection de fraude. Cette extension reste une proposition non implémentée et non évaluée dans le projet actuel.

# 12. Références

## Jeux de données et ressources

1. Vidros, S., Kolias, C., Kambourakis, L. & Akoglu, L. *Automatic Detection of Online Recruitment Frauds: Characteristics, Methods, and a Public Dataset*. Future Internet, 9(1), 6, 2017. https://doi.org/10.3390/fi9010006
2. Kaggle — *Real or Fake: Fake Job Posting Prediction*. https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction
3. U.S. Department of Labor, Employment and Training Administration — O*NET Database, Software Skills. https://www.onetcenter.org/database.html
4. Credential Engine — CTDL-ASN JSON-LD context. https://credreg.net/ctdlasn/schema/context/json

## RAG, graphes et outils

5. Lewis, P. et al. *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. NeurIPS, 2020.
6. Edge, D. et al. *From Local to Global: A Graph RAG Approach to Query-Focused Summarization*. arXiv:2404.16130, 2024.
7. Qdrant — Vector Database. https://qdrant.tech
8. PyLD — JSON-LD Processor. https://github.com/digitalbazaar/pyld
9. RDFLib — RDF Library for Python. https://rdflib.readthedocs.io
10. Es, S. et al. *RAGAS: Automated Evaluation of Retrieval Augmented Generation*. arXiv:2309.15217, 2023.
11. FastAPI. https://fastapi.tiangolo.com
12. React Flow. https://reactflow.dev

## Modèles et représentations du texte

13. Liu, Y. et al. *RoBERTa: A Robustly Optimized BERT Pretraining Approach*. arXiv:1907.11692, 2019.
14. Salton, G. & Buckley, C. *Term-weighting approaches in automatic text retrieval*. Information Processing & Management, 1988.
15. Mikolov, T. et al. *Efficient Estimation of Word Representations in Vector Space*. arXiv:1301.3781, 2013.
16. Pennington, J., Socher, R. & Manning, C. *GloVe: Global Vectors for Word Representation*. EMNLP, 2014.
17. Bojanowski, P. et al. *Enriching Word Vectors with Subword Information*. TACL, 2017.
18. Le, Q. & Mikolov, T. *Distributed Representations of Sentences and Documents*. ICML, 2014.
19. Peters, M. et al. *Deep Contextualized Word Representations*. NAACL, 2018.
20. Vaswani, A. et al. *Attention Is All You Need*. NeurIPS, 2017.
21. Devlin, J. et al. *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL, 2019.
22. Reimers, N. & Gurevych, I. *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*. EMNLP, 2019.

---

**JobScope AI — Text Mining, Hybrid RAG & Knowledge Graph for Professional Skills Intelligence.**
