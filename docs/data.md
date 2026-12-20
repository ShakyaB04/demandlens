# Dataset acquisition and preparation

## Source

- Dataset: UCI Online Retail II
- Author: Daqing Chen
- UCI ID: 502
- DOI: https://doi.org/10.24432/C5CG6D
- Licence: CC BY 4.0
- Workbook: online_retail_II.xlsx (43.5 MB; two yearly sheets)

Official page: https://archive.ics.uci.edu/dataset/502/online+retail+ii

## Download and prepare

1. Run python scripts/download_data.py.
2. The script downloads the UCI ZIP to data/raw/.
3. Run python scripts/prepare_data.py --top-products 20.
4. Inspect reports/cleaning_summary.json before modelling.

The raw workbook is not committed to Git. The source dataset has 1,067,371 transaction rows and spans December 2009 to December 2011.

## Cleaning decisions

The current MVP treats positive quantities on non-cancelled invoices as sales demand. It excludes invoice numbers beginning with C, negative or zero quantities, invalid prices, missing product identifiers, and invalid dates. These are modelling decisions, not universal truths; exclusion counts are recorded.

A no-transaction day is filled with zero from each selected product's first recorded sale through the common final date in the dataset. This keeps forecast cutoffs aligned across products, including trailing periods with no recorded sales. Such zeros may reflect no demand, a stock-out, discontinuation, or incomplete recording. The data does not include inventory availability, so zero sales must not be interpreted as confirmed zero unmet demand.
