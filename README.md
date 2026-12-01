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

策略名稱：`buy_and_hold`、`ma_cross`（也叫 `dual_ma`）、`ema_cross`、`donchian`、`turtle`、`keltner`、`bollinger_breakout`、`tsmom`、`supertrend`、`adx`、`rsi`、`bollinger`、`macd`、`trend_stop`、`cross_section`、`etf_rotation`、`dual_momentum`、`risk_parity`、`core_satellite`。

多檔策略沒寫代碼時，會自己帶一小組預設標的。第一次跑美股要能連到 Yahoo。沒有金鑰。

換資料來源：

```bash
backtest run trend_stop --tickers 2330.TW --source finmind --report
backtest run donchian --tickers BTC-USD --source binance --report
```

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
| `src/backtest_system/providers/` | Yahoo、FinMind、Shioaji、ccxt、Tiingo、Polygon |

### 價格從哪來

命令列用 `--source`。沒寫時：美股用 `yahoo`，整組都是台股且設了永豐金鑰用 `shioaji`，否則台股用 `finmind`，整組都是加密貨幣用 `binance`。環境變數 `BACKTEST_DATA_PROVIDER` 會蓋過這個自動選擇。

| 名稱 | 金鑰 | 範圍 |
| --- | --- | --- |
| `yahoo` | 無 | 美股、ETF、指數、台股（`.TW`）、加密貨幣 |
| `finmind` | 無。有 `FINMIND_TOKEN` 可提高額度 | 台股、台股 ETF、台指期。成交價，不還原除權息 |
| `shioaji` | `SHIOAJI_API_KEY`、`SHIOAJI_SECRET_KEY` | 台股、台股 ETF、台指期、選擇權。只讀 kbars，沒有 K 線時選擇權改讀 ticks |
| `binance`、`okx` | 無。要先 `pip install -e ".[crypto]"` | 加密貨幣日線，公開行情 |
| `tiingo` | `TIINGO_API_KEY` | 美股、ETF 日線 |
| `polygon` | `POLYGON_API_KEY` | 美股、ETF 日線。只還原拆股，不含股息 |

選了要金鑰的來源卻沒設，會直接報錯，不會退回 Yahoo。專案裡不放金鑰。

成功取回的日線寫進 `data_cache/`（已列入 `.gitignore`），檔名帶著來源。關掉：`BACKTEST_DATA_CACHE=0`。`end` 不含當日。報告頁和 `metrics.json` 都會記下這次用的來源。

Shioaji 只讀行情，不下單。預設模擬環境。`AAPL`、`BTC-USD` 不要走這條。一次執行只有一個資料來源。Interactive Brokers 和 Alpaca 還沒接。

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
| `TXO18000A4` | 原樣（選擇權要完整代碼） |

日線由一分鐘線合成。股票成交量是張，期貨是口。要連正式環境再設 `SHIOAJI_SIMULATION=0`。

### 費用

訊號在收盤決定，下一根開盤成交。最後一根沒有下一根開盤，不平倉。

滑價從開盤價往不利方向偏移，預設 5 bps。

代碼以 `.TW` 或 `.TWO` 結尾當台股，其餘當美股。`run(..., market="US"|"TW"|"FUTURES")` 可以覆寫。

美股：手續費是成交金額的比例，預設 10 bps，另可加每筆固定費用。沒有模擬股息。`dividend_withholding` 預設 0.30，現在改它不會改變淨值。

台股：券商手續費預設 0.1425%，單筆最低 20。賣出另收證交稅，一般股票 0.3%，代碼去掉後綴後以 `00` 開頭的用 0.1%。沒有做當沖減半。股數可以是碎股。

`market="FUTURES"` 仍用美股那套費用，而且是全額付現，不是保證金。

單一名稱是每檔等分資金、各自全進全出。橫截面是一個現金帳戶按目標權重調倉。核心衛星只在一開始把資金切開。不換匯。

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

### 策略在做什麼

都是收盤決定、下一根開盤成交。沒有盤中觸價。

| 名稱 | 一句話 |
| --- | --- |
| `ma_cross` / `dual_ma` | 短均線在長均線上面就持有 |
| `ema_cross` | 快的指數均線在慢的上面就持有 |
| `donchian` | 收盤創一段新高就持有，跌破一段新低就出場 |
| `turtle` | 突破進場，用波動決定買多少，並從進場價設停損 |
| `keltner` | 收盤站上通道上緣就持有，跌回中線就出場 |
| `bollinger_breakout` | 收盤站上布林上軌就持有，跌回中線就出場 |
| `supertrend` | 收盤在趨勢線上面就持有 |
| `adx` | 趨勢夠明顯、而且多方較強才持有 |
| `tsmom` | 過去一年上漲才持有，波動大就少買 |
| `trend_stop` | 順著均線持有，從高點回落就停損 |
| `rsi` | 跌深了就買，漲多了就賣 |
| `bollinger` | 跌破下軌就買，站上上軌就賣 |
| `cross_section` | 定期換成最近比較強的幾檔 |
| `etf_rotation` | 每月換成過去一年較強的 ETF |
| `dual_momentum` | 先挑最強的；它自己也在漲才持有，否則現金 |
| `risk_parity` | 波動大的少拿，波動小的多拿 |
| `core_satellite` | 一開始把資金切開，之後各算各的 |

`backtest run cross_section` 預設四檔美股。`backtest run etf_rotation` 預設五檔 ETF。`backtest run core_satellite` 預設核心抱著 SPY，衛星在四檔美股上做趨勢停損。

### 第二套帳

主回測寫完之後，可以把同一份成交再送進第二套帳。它不重新產生訊號。

```bash
python cli.py --config examples/trend_stop.yaml --cross-check reference
python cli.py --config examples/trend_stop.yaml --cross-check nautilus
```

`--cross-check reference` 只用成交明細把淨值重算一次。`nautilus` 要另外安裝。對得上結束碼是 0，淨值對不上是 2，沒裝 Nautilus 卻指定它是 1。淨值和回撤仍會寫出。

### 免責

本專案只供教育和研究。歷史結果不是投資建議，也不代表以後的表現。
