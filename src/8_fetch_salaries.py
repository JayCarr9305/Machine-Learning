"""Step 8. Historical DraftKings salaries from RotoGuru (it has DraftKings data for 2014-2021 only).
Writes data/dk_salaries.csv, used by 9_backtest_real.py. Takes about a minute."""
import re, time
from io import StringIO
from pathlib import Path
import pandas as pd
import requests
from paths import DATA

URL = "http://rotoguru1.com/cgi-bin/fyday.pl?game=dk&scsv=1&week={wk}&year={yr}"
rows = []
for yr in range(2018, 2022):
    for wk in range(1, 19):
        try:
            txt = requests.get(URL.format(wk=wk, yr=yr), timeout=30, headers={"User-Agent": "Mozilla/5.0"}).text
        except Exception as e:
            print(yr, wk, "failed:", e)
            continue
        m = re.search(r"<pre>(.*?)</pre>", txt, re.S)
        if not m or m.group(1).strip().count("\n") < 1:
            continue                       # no such week (2018-2020 had 17)
        rows.append(pd.read_csv(StringIO(m.group(1).strip()), sep=";"))
        print(yr, "week", wk, len(rows[-1]), "players")
        time.sleep(0.5)
out = pd.concat(rows, ignore_index=True)
out.to_csv(DATA / "dk_salaries.csv", index=False)
print("Saved data/dk_salaries.csv", out.shape)
