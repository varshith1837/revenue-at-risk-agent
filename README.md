# Revenue at Risk Agent with Verified RAG

A local AI assistant that connects customer complaints to the value of the orders behind them.

## Project description

An e-commerce operations team might know that late delivery is a common complaint. What is harder to see is which product categories account for the most money tied to those complaints, whether shipments actually missed their estimated dates, and what customers experienced.

Revenue at Risk Agent brings those records together. Qwen2.5-3B reads customer reviews and identifies issues such as late delivery, damaged items, and missing products. When a user asks a question in English, the agent selects an analysis tool, SQLite calculates the relevant order or item value, and a Streamlit dashboard displays the answer alongside customer reviews. Here, **revenue at risk** means the historical value associated with complaints. Measuring actual financial loss would require refund or loss records.

## Example investigation

> Which product categories have the most money tied to late-delivery complaints?

The agent finds orders with a negative delivery-delay mention, groups their items by category, and ranks the categories by item price plus freight. A manager can open a cited review to read the customer's words, then inspect the recorded delivery dates to see whether the order arrived after its estimate.

## Key features

- **Local review analysis.** Qwen2.5-3B runs through Ollama and extracts complaint types, sentiment, translations, and quotes from Portuguese reviews.
- **Verified retrieval-augmented generation (RAG).** The agent retrieves order records and review evidence for each supported financial question. It checks the primary amount against the SQL result and validates cited review IDs against the selected group.
- **Delivery investigation.** Compare reported delays with actual delivery outcomes and explore links between complaints, orders, sellers, and categories.
- **Resumable processing.** Validated batches are saved to SQLite. A later run picks up pending reviews.
- **Evaluation.** A 30-question suite checks agent behavior, and a separate human-labeling workflow measures complaint extraction precision and recall.

**Technology stack:** Python · Ollama · Qwen2.5-3B · Pydantic · SQLite · Streamlit · NetworkX

[Quick start](#quick-start) · [Dataset](#dataset-and-coverage) · [Architecture](#how-it-works) · [Evaluation](#evaluation) · [Troubleshooting](#troubleshooting)

## What you can investigate

| Question | What to inspect |
|---|---|
| Which product categories have the most late-delivery exposure? | A ranking by complaint-linked item value, affected order counts, and cited reviews |
| Of the orders with delivery complaints, how many arrived after the estimate? | Counts by recorded delivery outcome, including orders with missing dates |
| What are customers saying about damaged items? | Original review text, translation where available, and review identifiers |
| How did packaging complaints change over 2017? | Exposure grouped by purchase month. Apply a date filter for precise comparisons. |

## Quick start

These commands use Windows PowerShell and a normal Python installation. Install Git, Python 3.11, and [Ollama](https://ollama.com/download), then start Ollama on your machine.

### 1. Clone and install

```powershell
git clone https://github.com/varshith1837/revenue-at-risk-agent.git
cd revenue-at-risk-agent
python -m pip install -r requirements.txt
ollama pull qwen2.5:3b
```

### 2. Add the dataset and prepare a fresh database

Download the [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce). Extract the CSV files directly into `data/brazil/` so that, for example, `data/brazil/olist_orders_dataset.csv` exists. Git ignores the raw dataset and generated database.

**Run preparation once for a fresh checkout.** It rebuilds the target database and clears previous extraction progress. If you already have a working database with labeled reviews, skip preparation and run `status`.

```powershell
python -m revenue_risk.cli prepare --data data/brazil
python -m revenue_risk.cli status
```

### 3. Label a small batch and open the dashboard

```powershell
python -m revenue_risk.cli extract --model qwen2.5:3b --limit 10 --batch-size 1
python -m streamlit run app/streamlit_app.py
```

Open the local URL printed by Streamlit. Start with **“Show examples of customer complaints.”** Open a citation to compare the extracted issue with the original text. With only a few completed labels, some categories will have no results.

### 4. Continue from the last saved batch

From a second terminal in the project directory:

```powershell
python -m revenue_risk.cli extract --limit 100 --batch-size 1
python -m revenue_risk.cli status
```

Omit `--limit 100` to attempt all pending reviews. Successful batches are committed to SQLite. After an interruption, rerun the extraction command. Start with batch size 1 on a laptop and measure throughput before committing to a full run. To query directly:

```powershell
python -m revenue_risk.cli ask "Which categories have the most delivery delay exposure?" --state SP --start-date 2017-01-01 --end-date 2017-12-31
```

## Dataset and coverage

The supplied Olist snapshot covers 2016–2018. Preparation produced **99,441 orders**, **112,650 order items**, and **42,687 retained written reviews**. The last number is the pool available for labeling. Use `status` to report the actual number processed in your own run.

| Source CSVs | Contribution |
|---|---|
| Orders and payments | Purchase dates, delivery estimates and outcomes, and payments summed per order |
| Order items, products, category translation | Item prices, freight, sellers, and readable product categories |
| Customers and sellers | Links purchases to customer states and seller records |
| Reviews | Stars, titles, comments, and review dates. Empty comments with no title are skipped. |
| Geolocation | Included in the public dataset and unused by the current pipeline |

Preparation joins records by ID. A review is identified by its review ID and order ID together. If the pair repeats, the longer written comment is retained. All written reviews are eligible by default. For a smaller reproducible experiment, create a **separate database**:

```powershell
python -m revenue_risk.cli --db runtime/experiment.sqlite prepare --data data/brazil --sample-size 4000 --seed 42
python -m revenue_risk.cli --db runtime/experiment.sqlite extract --limit 10 --batch-size 1
```

## How it works

1. **Prepare the records.** SQLite stores orders, items, written reviews, sample membership, and review IDs for citations. Keeping payments separate from items prevents a multi-item join from multiplying the order payment.
2. **Extract review evidence.** Qwen translates the comment and identifies sentiment, issue type, severity, and supporting Portuguese text. A single review can describe both a broken product and a late delivery. The extractor checks the schema, review IDs, and exact evidence before saving a batch.
3. **Plan the question.** Ollama selects from a bounded set of tools for rankings, examples, trends, period comparisons, delivery outcomes, or semantic search. Financial tools run predefined SQL with parameters. Explicit state, seller, category, and date filters narrow an investigation.
4. **Verify and display.** The app checks the primary financial claim against the returned SQL row and checks the eligibility of cited examples for standard financial answers. Streamlit displays the results and supporting records. A NetworkX graph lets you follow an issue through reviews, orders, sellers, and categories.

**Semantic search is optional.** Run `ollama pull bge-m3` to enable meaning-based review retrieval. The first search computes embeddings for analyzed reviews in scope and caches them. Financial rankings work without the embedding model.

## Reading the numbers

Suppose an order contains R$150 of electronics and R$50 of books, including freight, and its review mentions a late delivery. Assuming the customer paid R$200, the delay is associated with **R$200 in order-level exposure**. The category breakdown assigns **R$150 to electronics** and **R$50 to books**. A confirmed refund or actual loss would require additional evidence.

| Dashboard measure | Interpretation |
|---|---|
| Affected orders | Distinct orders linked to an eligible negative mention in the selected group |
| Sample exposure | Observed value associated with those orders. Overall, state, and month views use order payments unless restricted to items. Category and seller views use item price plus freight. |
| Exposure percentage | Observed complaint-linked value divided by the total eligible value for the group |
| Estimated exposure | Uses score-and-purchase-month weights when preparing a smaller stratified sample. Full review coverage has unit weights. The calculation does not compensate for unfinished extraction. |

An order can contribute to both delivery and damage totals. Adding those two rows can count the same payment twice. A complaint associated with a multi-seller order also does not establish which seller caused the problem. Use the cited text and delivery records to investigate.

## Evaluation

```powershell
python -m pytest -q
python -m revenue_risk.cli evaluate --out results/evaluation.json
python -m revenue_risk.cli score-labels
```

- **Automated tests** exercise accounting, deduplication, filters, citation checks, schema validation, and Ollama protocol behavior with mocked responses.
- **Agent evaluation** runs 30 predefined questions against your current database and model. It checks tool selection, unsupported questions, citation existence, and supported numerical results against an independent Python calculation. Run it after extracting enough reviews to cover the questions.
- **Extraction quality** requires human labels. In `eval/hand_label_60.csv`, enter the expected negative aspect names separated by semicolons and add reviewer initials. An initialed row with an empty aspect field means the reviewer found no negative issue. The scorer reports micro precision and recall for reviewed examples with completed Ollama labels.

A successful schema check establishes that a response has valid fields and evidence copied from the source. Human review establishes whether the selected complaint label fits the text.

## Configuration and repository layout

Copy `.env.example` to `.env` to persist local settings. The default model is `qwen2.5:3b`, and the default Ollama endpoint is `http://localhost:11434`. Use `OLLAMA_MODEL`, `OLLAMA_URL`, or `RISK_DB` to override them.

| Path | Purpose |
|---|---|
| `revenue_risk/prep.py` | CSV ingestion, financial joins, sampling |
| `revenue_risk/extract.py`, `schemas.py`, `llm.py` | Review extraction, validation, Ollama requests, caching, and retries |
| `revenue_risk/agent.py`, `tools.py`, `verify.py` | Question planning, SQL and retrieval tools, evidence checks |
| `app/streamlit_app.py`, `revenue_risk/graph.py` | Interactive dashboard and feedback graph |
| `eval/`, `tests/` | Evaluation questions, human-label template, automated tests |
| `data/brazil/`, `runtime/`, `results/` | Local CSVs, database, and run outputs excluded from Git |

## Troubleshooting

| Symptom | What to do |
|---|---|
| Ollama reports model not found | Run `ollama pull qwen2.5:3b` and check `ollama list`. Set `OLLAMA_MODEL=qwen2.5:3b` in your project’s .env file. |
| Ollama returns HTTP 500 | Try `ollama run qwen2.5:3b "Reply with OK"` to isolate model startup. Retry one review with `--limit 1 --batch-size 1` and inspect the server error text if it fails. |
| Processed is higher than llm_valid | Processed counts attempted reviews. Invalid quotes or review IDs leave the affected batch pending. Rerun extraction with batch size 1. |
| Dashboard opens but shows no complaints | Run `status`, check extraction coverage, and clear restrictive filters. Some written reviews contain only positive feedback. |
| Preparation cannot find the CSV files | Check that the CSVs sit directly inside the folder passed to `--data`. |

**Data attribution:** Olist, Brazilian E-Commerce Public Dataset by Olist. See the [dataset page](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) for source details and usage terms.
