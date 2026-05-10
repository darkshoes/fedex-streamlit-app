
# FedEx Lost Package Streamlit App

## Overview
This project is a Streamlit dashboard for analyzing and predicting package loss risk.

## Features
- Executive summary dashboard
- Analyst dashboard with model metrics
- Logistic regression model scoring
- Upload CSV files for prediction
- Download scored results

## Project Structure
fedex_streamlit_app/
- app.py
- requirements.txt
- README.md
- data/
  - package_loss_synthetic.csv

## Installation
1. Open Anaconda Prompt
2. Create and activate the environment
3. Install the required packages

```bash
conda create -n fedex_streamlit python=3.11
conda activate fedex_streamlit
conda install pandas numpy scikit-learn matplotlib openpyxl
pip install streamlit
