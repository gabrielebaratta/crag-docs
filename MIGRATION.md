# Migrazione di CRAG-DOCS a Ollama

La revisione precedente alla migrazione è il commit `8dc2fea`. Questa guida descrive l'architettura, la configurazione di Ollama e gli interventi di robustezza.

## Architettura originale

CRAG-DOCS è un'applicazione Python a riga di comando. `main.py` seleziona il template OpenRegulatory e avvia il percorso appropriato in base al tipo di dati.

- **Bug Fixes.** Il fetcher scarica issue GitHub e commenti in un JSON locale. Il compilatore diretto produce una tabella `Field | Value` per issue e il ricompositore la trasforma nella tabella finale.
- **Software Requirements e Software List.** L'ingestion indicizza i documenti Markdown e RST in ChromaDB usando embedding locali `BAAI/bge-m3` su CUDA. Il grafo LangGraph recupera i chunk, li classifica, applica il refinement dove previsto e può riscrivere la query per un recupero correttivo sullo stesso indice. Il generatore compila la tabella dal contesto selezionato.

Il client applicativo e il giudice usavano due istanze `ChatAnthropic` configurate per Claude Haiku. La CLI pubblicava report Markdown e gli script in `evaluation/` eseguivano i benchmark.

## Integrazione Ollama

L'adattatore in `app/llm.py` usa `ChatOllama` e l'API nativa `/api/chat`. Il compilatore diretto, i nodi CRAG e i due giudici continuano a condividere la stessa interfaccia. Le impostazioni `LLM_JUDGE_*` consentono di scegliere un modello o un server separato. [Adattatore](app/llm.py) · [Configurazione](app/config.py)

Ollama riceve il budget tramite `num_predict` e la finestra di contesto opzionale tramite `num_ctx`. L'adattatore legge `done_reason` e i conteggi token e li espone ai chiamanti nel formato diagnostico esistente. Il grader e i giudici usano `format="json"` in modalità `json_mode`, con validazione Pydantic. La modalità `prompt_json` richiede il formato nel prompt e applica la stessa validazione.

Il manifest usa `langchain-ollama==1.0.1`, compatibile con il pin di `langchain-core==1.2.20`, e dichiara `ollama` e `httpx` per la gestione degli errori e del trasporto. [Dipendenze](requirements.txt)

Lo stato del grafo consente di selezionare un prompt di generazione dedicato per Software List. [Stato del grafo](app/crag/state.py)

### Configurazione delle API

Impostare `LLM_BASE_URL` con l'origine HTTP(S) di Ollama e `LLM_MODEL` con il nome e il tag installati sul server. I budget per ruolo, il tetto dei retry e le impostazioni del giudice sono descritti nella configurazione. [Esempio di ambiente](.env.example) · [Configurazione nel README](README.md#configure-the-llm)

### Gestione delle risposte incomplete

- Il client applica un budget per ruolo e registra il motivo di terminazione e i conteggi dei token disponibili. Se la risposta termina con `finish_reason=length`, il client può ripetere la generazione una volta con un budget maggiore, usando gli stessi messaggi.
- Lo schema del grader ammette un solo campo `score` con `correct`, `ambiguous` o `incorrect`. La correzione di una risposta invalida e il recupero dal troncamento condividono un solo tentativo aggiuntivo per chunk. Se anche il secondo tentativo fallisce, la compilazione si interrompe.

## Miglioramenti aggiuntivi

- **Validazione e pubblicazione.** Il validatore controlla intestazioni, ordine delle colonne e larghezza delle righe, rispettando le pipe con escape. La CLI distingue successo, astensione, output incompleto ed errore tecnico. Una compilazione incompleta non pubblica un report. Le compilazioni valide con lo stesso nome usano un suffisso progressivo, preservando i report precedenti.
- **Bug Fixes.** Il compilatore verifica tutti i 13 campi, gestisce le varianti di presentazione delle etichette note e riordina le righe dopo aver verificato che ciascun campo compaia una sola volta. I diagnostici distinguono campi mancanti, duplicati e inattesi. La rigenerazione per una tabella invalida è limitata al singolo bug e condivide il tentativo aggiuntivo con il recupero dal troncamento. Il prompt richiede `N/A` quando il contesto non supporta un valore.
- **Software List.** Query iniziale, riscrittura correttiva e prompt di generazione riguardano gli strumenti usati nello sviluppo o nel sistema qualità. Il prompt distingue tali strumenti dai requisiti, dalle funzionalità e dalle librerie distribuite col prodotto.
- **GitHub.** Il fetcher applica timeout e backoff, gestisce i rate limit e la paginazione di issue e commenti, scrive il JSON in modo atomico e verifica i certificati TLS.
- **Cache Docker.** Il volume nominato `hf-cache` conserva le cache Hugging Face Hub e Xet tra container temporanei.

[Validazione Markdown](app/markdown_table.py) · [CLI](main.py) · [Fetcher GitHub](app/retriever/github_fetcher.py) · [Docker Compose](docker-compose.yml)

## Git e artefatti locali

`.env`, le sue varianti locali, i file di credenziali, le cache e gli artefatti generati sono esclusi dal contesto di build. Durante l'esecuzione, Docker Compose legge `.env` tramite `env_file`, rende disponibili il corpus, l'indice Chroma e il JSON dei bug con `./data:/app/data` e conserva la cache dei modelli nel volume `hf-cache:/hf-cache`. I report in `reports/` e i CSV di valutazione restano nel worktree montato in `/app`. [.dockerignore](.dockerignore) · [Docker Compose](docker-compose.yml) · [.gitignore](.gitignore)

Il campo `GITHUB_TOKEN` in `.env.example` è vuoto. Se serve un token per il fetcher, inserirlo solo nel file `.env` locale.
