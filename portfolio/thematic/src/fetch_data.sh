#!/usr/bin/env bash
# Download Yahoo Finance daily bars (dividend-adjusted close) for the thematic universe into ../data.
# Requires network access to query1.finance.yahoo.com.
set -euo pipefail
mkdir -p "$(dirname "$0")/../data"
cd "$(dirname "$0")/../data"
UA='Mozilla/5.0'
for t in VTI VT QQQ SMH BRK-B NVDA GOOGL AMZN MSFT PANW CRWD NET ZS FTNT CIBR BUG IHAK HACK \
         MTSI PWR ANT IBM ARKK VRT ETN; do
  curl -sSf -A "$UA" -o "$t.json" \
    "https://query1.finance.yahoo.com/v8/finance/chart/$t?period1=0&period2=1900000000&interval=1d&events=div,split"
done
