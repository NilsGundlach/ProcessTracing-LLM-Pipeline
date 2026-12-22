# Quellenordner (`sources/`)

Dieser Ordner enthält die auszuwertenden Quelltext-Dokumente (`.md`, `.markdown` oder durchsuchbare `.pdf`) sowie das maschinenlesbare Quellenregister [`sources_manifest.json`](sources_manifest.json).

## Konvention für Dokument-IDs (`--source-id`)

Jedes Dokument erhält eine kurze, stabile `source_id` (z. B. `TSCH23`, `POLL21`, `BENJ19`, `IOCC24`), die idealerweise als Präfix des Dateinamens steht (`<SOURCE_ID>_Autor_Jahr_Kurztitel.md`) und beim Aufruf von `extract` über `--source-id` erzwungen wird:

```powershell
python cli.py --config config\mein_projekt.json extract `
  --input sources\TSCH23_Tschoerner_2023_Tillaberi.md `
  --output runs\TSCH23_candidates.json `
  --source-id TSCH23
```

Die `source_id` steuert direkt das **Within-Study-Pooling** ($\gamma$) in `pipeline/bayes_3h.py`, sodass mehrere Belege aus demselben Dokument korrekt als eine einzige Studie gepoolt werden.

## Dubletten-Vorprüfung (`dedup-docs`)

Vor größeren Extraktionsläufen empfiehlt sich eine Read-only-Prüfung des Quellenordners (Standard: KI:connect `inferenz-qwen3-embedding-8b`; offline mit `--embed-provider ollama` / `embeddinggemma-2:440m`), um Mehrfachausgaben und mehrsprachige Übersetzungen (z. B. FR↔EN) zu erkennen:

```powershell
python cli.py --config config\mein_projekt.json dedup-docs --inputs sources --output-dir runs\dedup_docs --threshold 0.90 --max-words 450
```

## Hinweis für GitHub-Veröffentlichungen (Urheberrecht)

Wenn Sie dieses Repository öffentlich auf GitHub bereitstellen und urheberrechtlich geschützte Fachartikel auswerten, sollten Sie die Volltext-Dateien (`sources/*.md`, `sources/*.pdf`) vor dem Push über `.gitignore` ausschließen und im Repository nur `sources/README.md`, `sources/sources_manifest.json` sowie das [`CODEBOOK.md`](../CODEBOOK.md) veröffentlichen.
