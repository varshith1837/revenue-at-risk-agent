# Revenue at Risk with Ollama

Identify complaint-linked order value in historical Olist purchases. Ollama labels Portuguese feedback with translations and quoted evidence and plans questions. SQLite calculates totals. Place the extracted Olist CSVs in data/brazil and run python -m revenue_risk.cli prepare once. This loads 42,687 written reviews from 99,441 orders.

## Start on Windows
Install Ollama and start its service. In the project folder run:

    ollama pull qwen2.5:3b
    python -m pip install -r requirements.txt
    python -m revenue_risk.cli extract --limit 100 --batch-size 2
    python -m streamlit run app/streamlit_app.py

In a second terminal continue labeling:

    python -m revenue_risk.cli extract --batch-size 2
    python -m revenue_risk.cli status

Rerun extract after interruptions. Validated batches are saved. Failed batches can be retried with batch size 1. Early results cover only completed reviews. Full processing time depends on hardware. Copy .env.example to .env to configure the model and server.

## Data and evaluation
A freshly prepared database has zero model annotations. For a fresh database use:

    python -m revenue_risk.cli --db runtime/fresh.sqlite prepare --data data/brazil

Prepare resets its target. All written reviews are selected by default. For a smaller stratified dataset add --sample-size 10000. To use another database set RISK_DB for all subsequent commands and the UI.

Ask “Which categories have the most late delivery exposure?” and open the cited comments. The delivery panel shows promised, actual and review dates. Historical complaint-linked payments indicate exposure. Actual loss requires separate refund evidence. Category and seller amounts use item price plus freight.

Independently fill in the negative aspect names (semicolon separated) and reviewer initials in eval/hand_label_60.csv. An initialed blank aspect field means no negative issue. Run python -m revenue_risk.cli score-labels for micro precision and recall across completed annotations. Run python -m revenue_risk.cli evaluate for separate question-routing and arithmetic checks.
Optional meaning-based search uses Ollama embeddings. Run ollama pull bge-m3 before using this tool. The first search builds cached vectors for the selected reviews.
