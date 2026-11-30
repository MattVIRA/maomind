# RAG Production Musicale (MAO) — Cahier de projet

> Résumé des décisions prises avant de démarrer le développement.
> À donner en contexte au début d'une nouvelle session.

---

## 1. Objectif

Construire **soi-même** (pour apprendre et comprendre) un système RAG (Retrieval-Augmented Generation) qui répond à des questions de production musicale — mix, mastering, production, sound design — à partir de sources réelles, en **citant ses sources**.

- **Source n°1** : la newsletter quotidienne de *Strob Studio School* (expéditeur `info@strobstudio.com`), un mail par jour, sujets très variés autour de la MAO.
- **Sources futures** : Reddit (r/mixingmastering, r/edmproduction), notes de formations en ligne, manuels de plugins/DAW (Serum, Ableton…).
- **Contraintes** : gratuit ou quasi gratuit, développement local d'abord, compatible avec une future API FastAPI.
- **Philosophie** : pas de LangChain au départ. Tout coder à la main (chunking, embeddings, similarité cosinus, prompt) pour comprendre chaque étape ; éventuellement comparer avec LangChain plus tard.

---

## 2. Rappel : c'est quoi un RAG ?

```
Question ─► embedding ─► recherche des chunks les plus proches dans l'index
                                   │
                                   ▼
            prompt = consignes + chunks retrouvés + question
                                   │
                                   ▼
                    LLM ─► réponse + sources citées
```

Composants : **loader** (lire les sources) → **nettoyage** → **chunking** (découpage) → **embeddings** (texte → vecteur) → **index vectoriel** → **retriever** (top-k par similarité) → **prompt** → **LLM** → **réponse tracée**.

---

## 3. Choix des modèles et fournisseurs

### Embeddings → toujours en local, gratuit
- `sentence-transformers` avec **`BAAI/bge-m3`** (très bon en français), ou
- **`nomic-embed-text`** via Ollama.
- ⚠️ Un seul modèle d'embeddings pour tout le corpus. En changer = **tout réindexer**.

### LLM → Ollama en dev, OpenRouter (GLM) pour la qualité
| Option | Coût | Usage |
|---|---|---|
| **Ollama** (local) — `qwen2.5:7b` ou `llama3.1:8b` | gratuit, illimité, privé | développement, extraction de métadonnées |
| **OpenRouter** — modèles `:free` | gratuit avec limites de débit | solution de repli |
| **OpenRouter** — `z-ai/glm-5.3-flash` | ~0,075 $ in / ~0,25 $ out par M tokens (à vérifier) | réponses finales, **choix recommandé** |
| **OpenRouter** — `z-ai/glm-5.2` | ~1,40 $ in / ~4,40 $ out par M tokens (prix Z.ai, à vérifier) | si Flash est trop superficiel |
| **Z.ai en direct** | prix officiel, sans les ~5,5 % de frais OpenRouter | alternative à OpenRouter |

**Ordre de grandeur** : une question ≈ 3 000 tokens in + 500 out → ~0,0004 $ avec GLM-5.3-Flash.

### Ollama, en bref
Logiciel gratuit qui fait tourner des LLM open source **sur le Mac**. Installation : `brew install ollama` puis `ollama pull qwen2.5:7b` et `ollama pull nomic-embed-text`. Serveur local sur `http://localhost:11434`, **compatible API OpenAI** (`http://localhost:11434/v1`). Moins bon que GLM-5.2/Claude, mais parfait pour développer.

### Point clé : un seul client pour tout
Ollama, OpenRouter et Z.ai exposent une API **compatible OpenAI**. Changer de fournisseur = changer `base_url`, `api_key` et `model` dans `.env`, sans toucher au code.

```python
from openai import OpenAI
client = OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key)
resp = client.chat.completions.create(
    model=settings.llm_model,
    messages=[{"role": "system", "content": SYSTEM_PROMPT},
              {"role": "user", "content": prompt}],
)
```

### Clés API
- À créer **soi-même** sur OpenRouter (ou Z.ai). Pas nécessaire pour Ollama.
- Stockées dans `.env`, `.env` dans `.gitignore`, jamais dans le code ni dans une conversation.
- **Fixer une limite de dépense** (ex. 5 $) dans la console du fournisseur.

---

## 4. Stack technique

| Étape | Outil |
|---|---|
| Gestion du projet | **uv** (ou `venv` + pip), `pyproject.toml` |
| Configuration | **pydantic-settings** + `.env` |
| Modèles de données | **pydantic** (`Document`, `Chunk`, `Source`, `Answer`) |
| Lecture des mails | `email` / `mailbox` (librairie standard) pour `.eml` / `.mbox` |
| HTML → texte | **BeautifulSoup** ou `html2text` |
| PDF (plus tard) | **pypdf** ou `pymupdf` |
| Reddit (plus tard) | **praw** ou export JSON |
| Nettoyage / chunking | **regex** écrites à la main |
| Embeddings | **sentence-transformers** (`bge-m3`) ou Ollama (`nomic-embed-text`) |
| Index vectoriel | **numpy** d'abord (pour comprendre), puis **Chroma** (persistance + filtres par métadonnées) |
| Recherche mots-clés (phase 8) | **rank-bm25** (recherche hybride) |
| Reranking (phase 8) | `bge-reranker` via sentence-transformers |
| LLM | SDK **openai** pointé vers Ollama / OpenRouter |
| CLI | **typer** (ou argparse) |
| Logs / traçabilité | fichier **JSONL** |
| API | **FastAPI** + uvicorn |
| Interface (option) | Streamlit ou Gradio |

---

## 5. Architecture

### Principe
**La logique est une librairie, les points d'entrée (CLI, API) sont de simples façades** qui appellent les mêmes fonctions.

### Format commun multi-sources
Chaque source a son **loader** qui produit un `Document` commun. Tout le reste du pipeline ne connaît que `Document`, donc ajouter une source = écrire un loader + ses règles de nettoyage/chunking.

```
.eml / .mbox ─┐
Reddit JSON ──┼─► loader ─► Document ─► nettoyage ─► chunking ─► embeddings ─► index
PDF / notes ──┘
```

```python
class Document(BaseModel):
    id: str              # Message-ID, id du post Reddit, chemin du fichier…
    source: str          # "newsletter_strob", "reddit", "formation"…
    title: str
    date: date | None
    url: str | None
    text: str
    metadata: dict = {}  # champs spécifiques (série, épisode, subreddit, score…)
```

Points d'attention multi-sources :
- **Stratégie de chunking par source** (sections majuscules pour la newsletter, post + top commentaires pour Reddit, titres pour un manuel).
- **Socle de métadonnées commun** + champs spécifiques dans `metadata`.
- **Fiabilité variable** selon la source → le signaler dans le prompt, permettre le filtrage par `source`.

### Arborescence
```
strob-rag/
├── pyproject.toml
├── .env                 # LLM_BASE_URL, LLM_API_KEY, LLM_MODEL, EMBED_MODEL…
├── .gitignore           # .env, data/, index/, logs/
├── data/
│   ├── raw/             # mails bruts (.eml / .mbox)
│   └── clean/           # mails nettoyés + métadonnées JSON
├── index/               # vecteurs sauvegardés
├── logs/queries.jsonl   # traçabilité des requêtes
├── src/rag/
│   ├── config.py        # Settings (pydantic-settings)
│   ├── models.py        # Document, Chunk, Source, Answer
│   ├── loaders/         # eml.py, mbox.py, (reddit.py, pdf.py)
│   ├── cleaning/        # strob.py, (reddit.py…)
│   ├── chunking.py
│   ├── embeddings.py
│   ├── store.py         # save / load de l'index
│   ├── retriever.py
│   ├── llm.py           # client OpenAI-compatible
│   └── pipeline.py      # ingest() + classe RAG.ask()
├── cli.py               # point d'entrée n°1
├── api.py               # point d'entrée n°2 (plus tard)
└── eval/
    ├── questions.json
    └── eval.py
```

### Le cœur (`pipeline.py`)
```python
class RAG:
    def __init__(self, settings: Settings):
        self.store = VectorStore.load(settings.index_path)   # chargé UNE fois
        self.llm = LLMClient(settings)

    def ask(self, question: str, k: int = 5) -> Answer:
        chunks = self.store.search(question, k)
        text = self.llm.answer(question, chunks)
        log_query(question, chunks, text)
        return Answer(answer=text, sources=[c.to_source() for c in chunks])
```

### CLI (`cli.py`)
```bash
python cli.py ingest data/raw/
python cli.py ask "reverb avant ou après le pan ?"
python cli.py eval
python cli.py reindex       # après un changement de modèle d'embeddings
```

### API future (`api.py`)
```python
@asynccontextmanager
async def lifespan(app):
    app.state.rag = RAG(Settings())        # index chargé au démarrage
    yield

api = FastAPI(lifespan=lifespan)

@api.post("/ask", response_model=Answer)   # le modèle pydantic = schéma JSON / Swagger
def ask(req: AskRequest):                  # `def` (pas async) → exécuté dans un thread
    return api.state.rag.ask(req.question)
```

---

## 6. Analyse de la source « newsletter Strob »

Analyse faite sur le mail du 14/10/2026 « Une vérité brutale pour sonner large ! ».

### Structure type d'un mail
| Partie | Contenu | Action |
|---|---|---|
| En-tête | destinataire, expéditeur, date | ❌ jeter, mais **garder date + objet en métadonnées** |
| Corps | de `Hello,` jusqu'à la fin du contenu technique | ✅ **indexer** |
| Promo + footer | « OFFRE DE LANCEMENT », prix en €, code promo, `PS :`, « Ascension Pro », signature `Igor`, adresse, « Se désabonner » | ❌ jeter |

→ ~30 % du mail est du bruit. Si on l'indexe, les pubs remontent dans les recherches.

### Règles de nettoyage (à valider sur 10-20 mails)
- **Début** : après la ligne `Hello,`.
- **Fin** : au premier titre majuscules contenant `OFFRE`, ou première ligne contenant `€`, `code`, `Clique ici`, ou `Igor` seul sur sa ligne.

### Chunking
- Les intertitres **EN MAJUSCULES terminés par ` :`** sont des séparateurs naturels → regex du type `^[A-ZÀ-Ü0-9 ,'!?\-]+ :$`.
- Une section = un chunk, **préfixé de son contexte** : `[Mail : <objet> | Section : <intertitre>]` (certaines sections n'ont pas de sens seules, ex. « DU COUP, ON JOUE SUR LES TROIS »).
- **Small-to-big** : on cherche sur les sections, on envoie le **mail nettoyé entier** au LLM (~600 mots, ça tient largement).

### Métadonnées à extraire
```json
{
  "source": "newsletter_strob",
  "titre": "Une vérité brutale pour sonner large !",
  "date": "2026-10-14",
  "serie": "5 vérités brutales pour sonner large",
  "episode": 1,
  "categorie": "mixage",
  "themes": ["stéréo", "panning", "mono vs centré", "psychoacoustique", "reverb"],
  "techniques": [
    "panning par différence de temps (retard de quelques ms)",
    "panning par niveau (pan pot modéré)",
    "panning par timbre (EQ qui baisse les aigus côté opposé)",
    "paner avant d'envoyer dans la reverb"
  ],
  "avertissements": ["vérifier la compatibilité mono avec les retards"]
}
```
- `titre`, `date`, `serie`, `episode` → **regex**.
- `categorie`, `themes`, `techniques` → **LLM (Ollama)** à l'ingestion, sortie JSON.
- Les mails fonctionnent souvent en **séries** (ici 5 épisodes) → relier les épisodes.

### Spécificité : de l'opinion d'expert, pas de la doc
Le prompt doit faire répondre « Selon le mail du 14/10 (*série Sonner large, ép. 1*)… » plutôt que d'affirmer une vérité absolue.

---

## 7. Plan de développement

### Phase 0 — Mise en place
- Dossier, `uv`/`venv`, `git init`, `.env`, `.gitignore`, arborescence ci-dessus.
- ✅ *Terminé quand* : le projet démarre, `.env` est ignoré par git.

### Phase 1 — LLM et embeddings en local
- Installer Ollama + modèles (`qwen2.5:7b`, `nomic-embed-text`) ou `sentence-transformers` (`bge-m3`).
- Script de test : « Bonjour » au LLM via le client OpenAI + taille d'un vecteur d'embedding.
- Repli : modèle `:free` sur OpenRouter (limite de dépense à 0 $).
- ✅ *Terminé quand* : changer `base_url` dans `.env` suffit pour basculer Ollama ↔ OpenRouter.

### Phase 2 — 10 à 20 mails pour le dev
- Gmail : créer un **filtre** `from:info@strobstudio.com` → libellé `Strob` (servira aussi en phase 6).
- Exporter quelques mails via « ⋮ » → **Télécharger le message** (`.eml`, bien mieux que PDF).
- Choisir des mails variés (mix, mastering, sound design, épisode de série, mail surtout promo).
- ✅ *Terminé quand* : les fichiers sont dans `data/raw/`.

### Phase 3 — Jeu d'évaluation (tôt !)
- 15-20 questions + le mail attendu pour chacune. Exemples (mail du 14/10) :
  - « Comment rendre un panning plus réaliste qu'avec le simple potard ? »
  - « Quelle différence entre mono et centré ? »
  - « Pourquoi mon son large paraît flou ? »
  - « Je dois mettre la reverb avant ou après le pan ? »
- 2-3 questions **hors sujet** → réponse attendue « je ne sais pas ».
- ✅ *Terminé quand* : `eval/questions.json` existe.

### Phase 4 — Le RAG fait main
- **4a Ingestion** : parser `.eml` (objet, date, corps texte), nettoyer, chunker, extraire les métadonnées.
- **4b Indexation** : embeddings des chunks → `index/`. Construit **une fois**, rechargé au démarrage.
- **4c Retrieval** : embedding de la question → similarité cosinus → top-k (4-6), filtre optionnel par catégorie, small-to-big.
- **4d Prompt** : répondre **uniquement** à partir des extraits, **citer titre + date**, dire « je ne sais pas » si insuffisant, présenter les conseils comme ceux de l'auteur.
- **4e Traçabilité** : chaque réponse renvoie réponse + sources (titre, date, section, score) + chunks utilisés ; log de chaque requête dans `logs/queries.jsonl` (question, chunks, réponse, modèle, durée).
- ✅ *Terminé quand* : `python cli.py ask "…"` affiche une réponse et ses sources.

### Phase 5 — Évaluation et itérations
- `eval.py` : taux de questions dont le bon mail est dans le top-k + relecture manuelle des réponses.
- Faire varier : taille/méthode de chunking, k, modèle d'embeddings, prompt.
- ✅ *Terminé quand* : ≥ 80 % des questions retrouvent le bon mail.

### Phase 6 — Export complet Gmail
- **Google Takeout** : Gmail, libellé `Strob` uniquement → `.mbox`.
- Ou **API Gmail** (OAuth créé soi-même dans Google Cloud), requête `label:Strob` → automatisable pour les nouveaux mails.
- ✅ *Terminé quand* : tous les mails sont dans `data/raw/`.

### Phase 7 — Ingestion complète
- Loader `.mbox` (module `mailbox`).
- **Ingestion incrémentale** par `Message-ID` (pas de doublons, seuls les nouveaux mails sont indexés).
- Contrôle qualité du nettoyage à grande échelle (textes vides / trop longs → ajuster les règles).
- Relier les épisodes de séries.
- ✅ *Terminé quand* : tout est indexé et l'évaluation tient toujours.

### Phase 8 — Affiner (par ordre d'impact probable)
- **Recherche hybride** embeddings + BM25 (termes exacts : « LUFS », « M/S », noms de plugins).
- **Reranking** top-20 → top-5 (`bge-reranker`).
- **Réécriture de la question** par le LLM avant recherche.
- **Questions hypothétiques** générées à l'ingestion pour chaque mail, indexées aussi.
- Relancer `eval.py` après chaque changement.

### Phase 9 — OpenRouter / GLM pour les réponses
- Créer la clé, limite de dépense 5 $.
- `.env` : `LLM_BASE_URL=https://openrouter.ai/api/v1`, `LLM_MODEL=z-ai/glm-5.3-flash`.
- Comparer Ollama vs GLM sur le jeu d'évaluation.
- Option : Ollama pour l'ingestion (métadonnées), GLM pour les réponses.

### Phase 10 — Interface
- **FastAPI** : `POST /ask` → `Answer` (réponse + sources), Swagger pour tester.
- Option : **Streamlit / Gradio** pour un chat avec sources cliquables.

### Plus tard — Autres sources
- Reddit, notes de formation, manuels de plugins : nouveau loader + règles de nettoyage/chunking, champ `source`.
- Formations payantes : usage perso uniquement (notes / transcriptions), pas de redistribution.

---

## 8. Pièges à éviter (repérés dans le tuto DataCamp LangChain + FastAPI)

- ❌ Reconstruire l'index **à chaque requête** (`setup_rag_system()` appelé dans `get_rag_response`) → construire une fois, sauvegarder, recharger.
- ❌ Appel LLM **synchrone dans une fonction `async`** → bloque le serveur. Utiliser un endpoint `def` ou un client async.
- ❌ `RetrievalQA`, `get_relevant_documents` : **dépréciés** dans les versions récentes de LangChain.
- ❌ Ne pas renvoyer les **sources** → toujours tracer d'où vient l'info.
- ❌ Indexer les mails **sans nettoyage** → la promo pollue les résultats.
- ❌ Chunks fixes de 500 caractères qui coupent une idée en deux → découper selon la structure du document.
- ❌ Pas de jeu d'évaluation → impossible de savoir si un changement améliore ou dégrade.

---

## 9. Prochaine étape

**Phase 0** : créer le squelette (dossiers, `pyproject.toml`, `config.py`, `models.py`, `cli.py` vide) et le script de test Ollama.
Ensuite, écrire **soi-même** le loader `.eml` et le nettoyage de la newsletter (objectif d'apprentissage), avec relecture de code.
