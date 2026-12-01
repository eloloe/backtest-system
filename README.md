# 回測

把一段股價跑成一張圖：淨值、回撤，和一份可以打開的報告。

## 三步看到圖

1. 安裝

```bash
pip install -e .
```

2. 跑一次

```bash
backtest run trend_stop --report
```

預設用 SPY，從今天往前五年，結束日不含今天。費用用美股的預設：手續費 0.1%、滑價 0.05%。

3. 打開報告

用瀏覽器打開終端機印出的 `report.html`。同一層還有淨值圖和回撤圖。

換標的或策略：

```bash
backtest run ma_cross --tickers AAPL,MSFT --report
backtest run buy_and_hold --start 2016-01-01 --end 2024-01-01 --report
```

策略名稱：`buy_and_hold`、`ma_cross`、`rsi`、`bollinger`、`macd`、`trend_stop`、`cross_section`、`core_satellite`。

第一次跑要能連到 Yahoo。沒有金鑰。

## 圖上是什麼

| 你看到的 | 意思 |
| --- | --- |
| 淨值 | 扣掉費用之後的帳戶價值 |
| 回撤 | 從這一段的高點掉下來多少 |
| 滾動夏普 | 過去約一年，報酬相對波動 |
| 月報酬 | 每個月賺或賠 |
| 年報酬 | 每個日曆年的變化 |
| 三角 | 實際成交。向上買，向下賣 |
| 虛線 | 同一段時間抱著基準不動，不含費用 |
| 點線 | 把進出打亂之後的結果，用來對照看是不是運氣 |

基準沒寫的時候，台股用 `0050.TW`，其他用 `SPY`。

## 其他入口

畫面：

```bash
streamlit run app.py
```

用設定檔（和上面同一條計算）：

```bash
backtest --config examples/trend_stop.yaml --report
python cli.py --config examples/trend_stop.yaml
```

`examples/` 裡有三份，沒有金鑰。金鑰只放環境變數，寫進 YAML 會被拒絕。

---

## 附錄

下面是計算規則。平常跑報告不必讀。

### 安裝

`pip install -e .` 會裝上套件，並多一個 `backtest` 命令，跟 `python cli.py` 是同一支程式。沒有做可編輯安裝時，根目錄的腳本會自己把 `src/` 加進匯入路徑。

```bash
pip install -e ".[dev]"
pytest
```

研究核心不 import Streamlit。`nautilus_trader` 不在預設依賴。要拿它對帳才裝 `pip install -e ".[nautilus]"`。沒裝時主回測照跑。

### 檔案

| 路徑 | 說明 |
| --- | --- |
| `app.py` | 畫面 |
| `cli.py` | `backtest` / `python cli.py` |
| `src/backtest_system/engine/` | 成交與帳戶 |
| `src/backtest_system/strategies/` | 訊號 |
| `src/backtest_system/research/` | 分段檢驗、對照、報告、圖的樣式 |
| `src/backtest_system/research/theme.py` | 所有圖共用的顏色和字 |
| `src/backtest_system/providers/` | Yahoo / Tiingo / Polygon / Shioaji |

### 價格從哪來

用環境變數 `BACKTEST_DATA_PROVIDER`，預設 `yahoo`。

| 名稱 | 金鑰 | 範圍 |
| --- | --- | --- |
| `yahoo` | 無 | 美股、ETF、指數、台股（`.TW`）、加密貨幣 |
| `tiingo` | `TIINGO_API_KEY` | 美股、ETF 日線 |
| `polygon` | `POLYGON_API_KEY` | 美股、ETF 日線。只還原拆股，不含股息 |
| `shioaji` | `SHIOAJI_API_KEY`、`SHIOAJI_SECRET_KEY` | 台股、台股 ETF、台指期。成交價，不還原除權息 |

選了要金鑰的來源卻沒設，會直接報錯，不會退回 Yahoo。專案裡不放金鑰。

成功取回的日線寫進 `data_cache/`（已列入 `.gitignore`）。關掉：`BACKTEST_DATA_CACHE=0`。`end` 不含當日。

Shioaji 只讀行情，不下單。預設模擬環境。`AAPL`、`BTC-USD` 不要走這條。一次執行只有一個資料來源。

```bash
pip install -r requirements-shioaji.txt
export BACKTEST_DATA_PROVIDER=shioaji
export SHIOAJI_API_KEY=你的 API Key
export SHIOAJI_SECRET_KEY=你的 Secret Key
```

| 你傳的代碼 | 向 Shioaji 查 |
| --- | --- |
| `2330.TW`、`2330` | `2330` |
| `0050.TW` | `0050` |
| `TXF` | `TXFR1`（近月連續） |
| `TXFR1`、`TXFH6` | 原樣 |

日線由一分鐘線合成。股票成交量是張，期貨是口。要連正式環境再設 `SHIOAJI_SIMULATION=0`。

### 費用

訊號在收盤決定，下一根開盤成交。最後一根沒有下一根開盤，不平倉。

滑價從開盤價往不利方向偏移，預設 5 bps。

代碼以 `.TW` 或 `.TWO` 結尾當台股，其餘當美股。`run(..., market="US"|"TW"|"FUTURES")` 可以覆寫。

美股：手續費是成交金額的比例，預設 10 bps，另可加每筆固定費用。沒有模擬股息。`dividend_withholding` 預設 0.30，現在改它不會改變淨值。

台股：券商手續費預設 0.1425%，單筆最低 20。賣出另收證交稅，一般股票 0.3%，代碼去掉後綴後以 `00` 開頭的用 0.1%。沒有做當沖減半。股數可以是碎股。

`market="FUTURES"` 仍用美股那套費用，而且是全額付現，不是保證金。

單一名稱是每檔等分資金、各自全進全出。橫截面是一個現金帳戶按目標權重調倉。核心衛星只在一開始把資金切開。不換匯。

### 基本面用哪一天的數字

歷史篩選只用回測起始日以前看得到的財報，再搭配當天或之前最後一個交易日的收盤價。不會把後來的漲跌算進選股。

Yahoo 免費的季報大約五季、年報大約四年。對不上的欄位是空值，硬門檻會把缺資料的標的拿掉，不補一個數。抓不到法說日或申報日時，假設報表在會計期間結束後 60 天才公開。要改設 `BACKTEST_FUNDAMENTALS_LAG_DAYS`。

設了 `FMP_API_KEY` 時改向 Financial Modeling Prep 拿季報。沒有金鑰或請求失敗，回到 Yahoo。

畫面上可以改勾「Yahoo 今天的快照」。那是現在的數字，有前視，不能當成歷史結果。

這不是 Compustat 或 TEJ，沒有完整的修正史。

### 報告裡有哪些檔

跑完寫在 `output_dir`（`backtest run` 預設是 `output/<策略>`）：

- `report.html`：一頁報告。淨值、回撤、滾動夏普、月報酬。顏色跟著系統的淺色或深色。
- `equity.html`、`drawdown.html`、`rolling_sharpe.html`：同一套圖，分開的檔。
- 有月報酬時多 `monthly.html`
- `equity.csv`、`metrics.csv`、`metrics.json`、`baselines.csv`
- 有成交時多 `trades.csv`。橫截面再多 `holdings.csv`
- 開了分段檢驗再多 `folds.csv`。有搜尋時多 `trials.csv`

`output/` 已在 `.gitignore`。

### 分段檢驗

整段回測用同一組參數跑完，數字容易好看過頭。打開之後，只留後面沒拿來選參數的結果。

每一段是：訓練（預設 24 個月）、中間空開（預設 21 個日曆日）、測試（預設 6 個月）。測試段彼此不重疊。排不進完整測試段的尾巴丟掉。

有參數的策略在一小格參數表裡選，不是畫面上那一個滑桿。買進持有不搜尋。

末端可以留一段不參與選參數，預設 12 個月、預設不打開。要看它才加 `--open-holdout`。打開之後用最後一段已經定下的參數，不再搜尋，也不併進上面的曲線。不要拿這段的好壞回頭改參數。

```bash
backtest --config examples/trend_stop.yaml --walk-forward
pytest tests/test_walk_forward.py
```

參數表多於一組時，報告會附上 Deflated Sharpe，訓練段的 p 值做 Holm。只跑一次、沒有搜尋時，N=1，表上寫「多重檢定：不適用」。

### 三種組合

都是下一根開盤成交。沒有盤中觸價。

趨勢停損：收盤在慢均線之上才持有，再用 ATR 或百分比從高點往下設停損。跌破之後要先收到均線下、再站上，才算下一段。

橫截面：再平衡日用當天已公開的財報和當天以前的收盤排名，等權或波動倒數持有前 N 名。缺了所需的資料，這期不排這檔，不拿中位數去補。

核心衛星：一開始按比例切資金（例如 70/30），之後各算各的，不拉回。核心是買進持有或趨勢停損，衛星可以是技術策略或橫截面。

`backtest run cross_section` 預設四檔美股。`backtest run core_satellite` 預設核心抱著 SPY，衛星在四檔美股上做趨勢停損。

### 第二套帳

主回測寫完之後，可以把同一份成交再送進第二套帳。它不重新產生訊號。

```bash
python cli.py --config examples/trend_stop.yaml --cross-check reference
python cli.py --config examples/trend_stop.yaml --cross-check nautilus
```

`--cross-check reference` 只用成交明細把淨值重算一次。`nautilus` 要另外安裝。對得上結束碼是 0，淨值對不上是 2，沒裝 Nautilus 卻指定它是 1。淨值和回撤仍會寫出。

### 免責

本專案只供教育和研究。歷史結果不是投資建議，也不代表以後的表現。
