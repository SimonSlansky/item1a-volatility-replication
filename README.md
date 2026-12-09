# Risk-factor disclosures and post-filing volatility

Replication code for Šimon Slánský’s bachelor’s thesis. To reproduce the reported estimates, start from the three frozen regression inputs in `data/`. The main panel contains the financial controls, word counts, dictionary shares and return volatility by filing. The other files provide peer-omission measures and identify filings excluded because the text comes from a different accession.

## Reproduce the estimates (Python 3.11)

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/regressions.py
python scripts/omission.py
python scripts/omission_robustness.py
```

Revision 1.1 matches texts by accession before TF-IDF training and peer selection. Each peer is classified using the SIC of its latest eligible filing. All count models use valid sections. A retrospective scale check treats market capitalisation and book-to-market as missing if shares outstanding are below 0.01 or above 100 times the firm's panel median. The original share counts remain in the input CSV for inspection.

The scripts write numerical results to `data/results/`. For just the main H1/H2 estimates, use `python scripts/regressions.py --only main`. In `main_30d.csv`, column (4) uses 5,775 filings from 512 firms. The log-length coefficient rounds to 0.053 and its two-way clustered test statistic to 4.52. In `h3_main.csv`, the corresponding 30-day omission model uses 4,660 filings. The complete H1/H2 run also performs the 9,999-draw wild bootstrap.

## Rebuild the data from source

Use a separate checkout for this route. Several steps write directly to the same CSV filenames as the frozen regression inputs. From the repository root, activate the virtual environment above, install the collection dependencies and identify yourself to SEC EDGAR.

```sh
python -m pip install -r requirements-data.txt
export SEC_USER_AGENT="Your Name your.email@example.org"
```

Download the 1993–2025 Loughran–McDonald Master Dictionary CSV and save it as `data/lm_master.csv`. The thesis file has SHA-256 `e2d1328682bab7d2187684fb9f5420bb730401c9eefc00daf835edd203f4859d`. [Dictionary download](https://sraf.nd.edu/loughranmcdonald-master-dictionary/)

Run these commands in order:

```sh
python scripts/build_annual_panel.py --skip-text
python scripts/fetch_market_data.py
python scripts/fetch_earnings_dates.py
python scripts/build_volatility_horizons.py
python scripts/backfill_filing_metadata.py
python scripts/text_parser.py
python scripts/build_text_features.py
python scripts/check_accessions.py
python scripts/build_silence.py
```

| Data | How the scripts obtain them |
| --- | --- |
| Companies and financial statements | The annual panel starts with the 548 tickers in the saved universe. It retrieves SEC submissions and annual XBRL facts, selects filings, calculates financial ratios and downloads adjusted stock closes. |
| Stock and market prices | Yahoo Finance supplies share prices, split histories and SPY prices. The horizon script combines prices with filing and earnings dates to calculate returns, volatility and market controls. The price window ends on 30 October 2026. |
| Earnings dates and industry codes | Earnings dates come from SEC Form 8-K Item 2.02 filings. The metadata script retrieves historical SIC codes from the filing headers or index pages. |
| Risk Factors and MD&A | The parser downloads the annual filings identified in `data/text_accessions.csv` and extracts Item 1A and Item 7. The feature script matches the original text labels to the panel years and calculates word counts, dictionary shares and year-to-year similarity. The accession check identifies mismatches between the text and financial filings. |
| Peer omissions | The omission script builds peer groups from filing dates and industry codes and calculates the omission measures from the extracted Item 1A text. |

The accession manifest preserves which filings were read. It matters when a company filed an amendment or when the original text extraction used a different fiscal-year label. SEC metadata, historical Yahoo prices and ticker availability can change. Use the frozen regression inputs to check a published coefficient exactly.

## Other source data and checks

- `python scripts/universe_attrition.py` retraces the selection from the first 1,000 entries of the saved SEC ticker list. It compares the survivors with the 548 companies in the original sample.
- `python scripts/diagnose_annual_vs_quarterly.py` repeats the preliminary comparison of 10-K and 10-Q coverage using recent filings. The four CSVs in `data/diagnostics/` preserve the original pilot results. A new run overwrites them.
- `python scripts/validate_extraction.py --original-sample` downloads the exact 200 sections in the extraction audit. Use `--build-sample` to repeat the stratified sampling procedure on a rebuilt panel. The repository includes the original ratings. Run `python scripts/audit_summary.py`, `python scripts/validation_second_llm.py` and `python scripts/validation_agreement.py` to summarise them offline. Re-rating with Gemini requires the optional `openai` package and a Gemini API key. The human ratings and second-reviewer batch ratings are recorded inputs.
- `python scripts/silence_placebo.py` generates the simulated peer-group data after rebuilding the filing text and omission measures.
- `data/external/Siccodes48.txt` preserves the historical SIC-to-industry mapping downloaded from the [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_48_ind_port.html).
