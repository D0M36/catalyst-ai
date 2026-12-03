# Catalyst AI
A Streamlit MVP for event-driven equity research. Starts with a clearly labelled synthetic demo.

## Run locally
Python 3.10–3.12 recommended.

```bash
pip install -r requirements.txt
streamlit run app.py
```
Enter an OpenAI API key in the sidebar or set `OPENAI_API_KEY` as an environment variable. API usage is billed separately from ChatGPT. Select a model available to your API account. Do not commit your key.

## Deploy on Streamlit Community Cloud
Create a GitHub repository with app.py and requirements.txt at its root. In Streamlit Community Cloud create an app, select that repository and app.py. Enter the key in the sidebar. For a private deployment, configure appropriate access controls. No database is required. The app retains the last result in session state only.

## What it does
Fetches Google News RSS by broad themes, deduplicates exact titles/links, samples themes round-robin, calls the OpenAI Responses API using a strict JSON schema, checks up to 25 candidate ticker/direction pairs using Yahoo Finance hourly history, ranks hypotheses with transparent heuristic penalties, and exports visible ideas to CSV. The earliest cited headline is used as a proxy for event time; it may not be the actual first disclosure. A price move does not establish causality or whether news is fully priced in. The demo is synthetic. Neither comprehensive news coverage nor real-time prices are guaranteed. Public feeds may throttle or fail. No automated scans, notifications, backtest, trade execution or persistent watchlist in this version. Verify companies and sources independently. This is not financial advice.

## Testing
Python syntax checked in the build environment; live RSS, OpenAI and market-data integrations require an internet-enabled deployment and valid API credentials and were not end-to-end tested here.

## V2 — My portfolio
Enter long positions using Yahoo Finance listing tickers, shares, average entry price, currency, thesis and horizon. Configure loss, gain and drawdown review thresholds. Review all holdings to retrieve recent daily quotes and targeted news; AI assesses thesis changes and deterministic rules produce review labels. Save/restore holdings via CSV; session state is not permanent. News and quotes may be incomplete/delayed. The peak is the last three months of observed closes, not necessarily since entry. No background alerts or automatic trading. Thesis text is shared with news and AI providers; avoid private details. Defaults are illustrative. Verify quotes, listing currency and news before decisions.
