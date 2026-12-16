import argparse
from dataclasses import asdict, dataclass, field
from datetime import datetime, time, timedelta, timezone
from enum import Enum
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional
import pandas as pd
import requests
import yfinance as yf

TW_TZ = timezone(timedelta(hours=8))
STATE_PATH = "state.json"
PAPER_TRADES_PATH = "paper_trades.json"

# ==========================================
# 0. 細分族群字典 (可依需求擴充，或改由外部 JSON 載入全市場當沖股)
# ==========================================
TW_SECTOR_MAP: Dict[str, List[str]] = {
    "PCB": ["2313.TW", "2367.TW", "2368.TW", "3044.TW", "4958.TW", "5469.TW", "6191.TW", "6269.TW"],
    "ABF載板": ["3037.TW", "3189.TW", "8046.TW"],
    "散熱": ["3017.TW", "3324.TW", "3483.TW", "3653.TW", "2421.TW", "6230.TW"],
    "矽光子": ["3081.TWO", "3163.TWO", "3363.TWO", "3450.TW", "4908.TWO", "4979.TWO", "6442.TW", "6451.TW"],
    "重電": ["1503.TW", "1504.TW", "1513.TW", "1514.TW", "1519.TW"],
    "貨櫃航運": ["2603.TW", "2609.TW", "2615.TW"],
}

US_SECTOR_MAP: Dict[str, List[str]] = {
    "美股AI與半導體": ["NVDA", "AMD", "AVGO", "TSM", "MU", "SMCI", "ARM"],
    "美股光通訊與散熱": ["COHR", "LITE", "VRT", "ANET"],
    "美股大型科技": ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "TSLA"],
}


# ==========================================
# 1. 資料結構與狀態機定義 (V2 盤後風控)
# ==========================================
class BotState(str, Enum):
  NORMAL = "NORMAL"
  DEFENSE_RED = "DEFENSE_RED"
  BUY_STAGE_1 = "BUY_STAGE_1"
  BUY_STAGE_2 = "BUY_STAGE_2"


@dataclass
class PersistentState:
  mode: str = BotState.NORMAL.value
  swing_low: Optional[float] = None
  low_risk_streak: int = 0
  saw_extreme_panic: bool = False
  pct_below_history: List[float] = field(default_factory=list)
  last_margin_ratio: Optional[float] = None
  last_foreign_futures_net_oi: Optional[int] = None
  last_risk_score: Optional[int] = None
  last_run_date: Optional[str] = None

  @classmethod
  def load(cls, path: str = STATE_PATH) -> "PersistentState":
    if Path(path).exists():
      data = json.loads(Path(path).read_text(encoding="utf-8"))
      valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
      return cls(**{k: v for k, v in data.items() if k in valid_keys})
    return cls()

  def save(self, path: str = STATE_PATH) -> None:
    atomic_write_json(path, asdict(self))


@dataclass
class MarketSnapshot:
  trade_date: str
  taiex_close: float
  taiex_low: float
  taiex_ma5: float
  taiex_ma10: float
  taiex_ma20: float
  taiex_ma20_prev: float
  taiex_ma60: float
  taiex_daily_pct: float
  taiex_5d_return: float
  days_below_ma20: int
  days_above_ma10: int
  days_above_ma20: int
  pct_stocks_below_monthly_avg: Optional[float]
  pct_below_monthly_falling_2d: bool
  breadth_divergence: bool
  margin_maintenance_ratio: Optional[float]
  margin_ratio_rising: bool
  foreign_futures_net_oi: Optional[int]
  foreign_futures_oi_change: Optional[int]
  foreign_turning_bullish: bool
  vix_close: float
  vix_daily_pct: float
  sox_below_ma60: bool
  twd_depreciating_3d: bool
  missing_fields: List[str] = field(default_factory=list)


@dataclass
class BotDecision:
  mode: BotState
  risk_score: int
  max_available_score: int
  risk_trend: str
  level: str
  target_cash_ratio: float
  action_alert: str
  is_oversold_extreme: bool
  data_quality: str
  missing_fields: List[str]
  triggered_signals: List[str]


def atomic_write_json(path: str, payload: Any) -> None:
  target = Path(path)
  tmp = target.with_suffix(".tmp")
  tmp.write_text(
      json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
  )
  os.replace(tmp, target)


def push_message(text: str, html_mode: bool = False) -> None:
  """統一推播介面 (Telegram + LINE Messaging API)。"""
  tg_token = os.getenv("TG_BOT_TOKEN")
  tg_chat_id = os.getenv("TG_CHAT_ID")
  if tg_token and tg_chat_id:
    payload: Dict[str, Any] = {"chat_id": tg_chat_id, "text": text}
    if html_mode:
      payload["parse_mode"] = "HTML"
    requests.post(
        f"https://api.telegram.org/bot{tg_token}/sendMessage",
        json=payload,
        timeout=10,
    ).raise_for_status()

  line_token = os.getenv("LINE_CHANNEL_ACCESS_TOKEN")
  line_user_id = os.getenv("LINE_USER_ID")
  if line_token and line_user_id:
    clean_text = text.replace("<b>", "").replace("</b>", "")
    requests.post(
        "https://api.line.me/v2/bot/message/push",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {line_token}",
        },
        json={
            "to": line_user_id,
            "messages": [{"type": "text", "text": clean_text}],
        },
        timeout=10,
    ).raise_for_status()


# ==========================================
# 2. 盤後風控模組 (--mode daily)
# ==========================================
def count_streak(series_bool: pd.Series) -> int:
  streak = 0
  for val in reversed(series_bool.tolist()):
    if val:
      streak += 1
    else:
      break
  return streak


def fetch_yfinance_data() -> Dict[str, Any]:
  twii = yf.Ticker("^TWII").history(period="6mo")
  twii["MA5"] = twii["Close"].rolling(5).mean()
  twii["MA10"] = twii["Close"].rolling(10).mean()
  twii["MA20"] = twii["Close"].rolling(20).mean()
  twii["MA60"] = twii["Close"].rolling(60).mean()

  latest = twii.iloc[-1]
  prev = twii.iloc[-2]
  close_5d_ago = twii.iloc[-6]["Close"] if len(twii) >= 6 else prev["Close"]

  vix = yf.Ticker("^VIX").history(period="1mo")
  vix_close = float(vix["Close"].iloc[-1])
  vix_prev = float(vix["Close"].iloc[-2])

  sox = yf.Ticker("^SOX").history(period="6mo")
  sox["MA60"] = sox["Close"].rolling(60).mean()

  twd = yf.Ticker("TWD=X").history(period="1mo")
  twd_depreciating_3d = count_streak(twd["Close"].diff() > 0) >= 3

  return {
      "trade_date": twii.index[-1].strftime("%Y-%m-%d"),
      "taiex_close": float(latest["Close"]),
      "taiex_low": float(latest["Low"]),
      "taiex_ma5": float(latest["MA5"]),
      "taiex_ma10": float(latest["MA10"]),
      "taiex_ma20": float(latest["MA20"]),
      "taiex_ma20_prev": float(prev["MA20"]),
      "taiex_ma60": float(latest["MA60"]),
      "taiex_daily_pct": float((latest["Close"] - prev["Close"]) / prev["Close"]),
      "taiex_5d_return": float((latest["Close"] - close_5d_ago) / close_5d_ago),
      "days_below_ma20": count_streak(twii["Close"] < twii["MA20"]),
      "days_above_ma10": count_streak(twii["Close"] >= twii["MA10"]),
      "days_above_ma20": count_streak(twii["Close"] >= twii["MA20"]),
      "vix_close": vix_close,
      "vix_daily_pct": float((vix_close - vix_prev) / vix_prev),
      "sox_below_ma60": bool(sox["Close"].iloc[-1] < sox["MA60"].iloc[-1]),
      "twd_depreciating_3d": twd_depreciating_3d,
  }


def fetch_pct_stocks_below_monthly_avg() -> Optional[float]:
  url = "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_AVG_ALL"
  try:
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    valid_count, below_count = 0, 0
    for row in resp.json():
      try:
        close = float(row["ClosingPrice"])
        monthly_avg = float(row["MonthlyAveragePrice"])
      except (ValueError, KeyError):
        continue
      if monthly_avg > 0:
        valid_count += 1
        if close < monthly_avg:
          below_count += 1
    return (below_count / valid_count) if valid_count > 0 else None
  except Exception as e:
    print(f"⚠️ 證交所 STOCK_DAY_AVG_ALL 抓取失敗：{e}")
    return None


def fetch_foreign_futures_net_oi() -> Optional[int]:
  url = "https://openapi.taifex.com.tw/v1/MarketDataOfMajorInstitutionalTradersDetailsOfFuturesContractsBytheDate"
  try:
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    for row in resp.json():
      if "臺股期貨" in row.get("ContractName", "") and "外資" in row.get("Identity", ""):
        for key in ("OpenInterestNetLots", "NetOpenInterestLots"):
          if key in row:
            return int(str(row[key]).replace(",", ""))
  except Exception as e:
    print(f"⚠️ 期交所外資未平倉抓取失敗：{e}")
  return None


def fetch_margin_maintenance(token: Optional[str]) -> Optional[float]:
  if not token:
    return None
  url = "https://api.finmindtrade.com/api/v4/data"
  start_date = (datetime.now(TW_TZ) - timedelta(days=14)).strftime("%Y-%m-%d")
  try:
    resp = requests.get(
        url,
        params={"dataset": "TaiwanTotalExchangeMarginMaintenance", "start_date": start_date},
        headers={"Authorization": f"Bearer {token}"},
        timeout=15,
    )
    body = resp.json()
    if resp.status_code == 200 and body.get("data"):
      return float(body["data"][-1]["TotalExchangeMarginMaintenance"])
  except Exception as e:
    print(f"⚠️ FinMind 融資維持率讀取略過：{e}")
  return None


def evaluate_risk_and_state(
    data: MarketSnapshot, state: PersistentState, is_new_trade_day: bool
) -> BotDecision:
  score = 0
  max_available = 100
  signals: List[str] = []

  if data.taiex_close < data.taiex_ma20:
    score += 10
    signals.append("大盤跌破月線 (+10)")
    if data.days_below_ma20 >= 3 or data.taiex_daily_pct <= -0.015:
      score += 5
      signals.append("大盤有效跌破月線確認 (+5)")
  if data.taiex_ma20 < data.taiex_ma20_prev:
    score += 5
    signals.append("月線斜率下彎 (+5)")
  if data.taiex_close < data.taiex_ma60:
    score += 10
    signals.append("大盤跌破季線 (+10)")

  if data.pct_stocks_below_monthly_avg is None:
    max_available -= 25
  else:
    pct = data.pct_stocks_below_monthly_avg
    if pct >= 0.90:
      score += 20
      signals.append(f"低於月平均價家數 {pct:.1%} 逾9成 (+20)")
    elif pct >= 0.75:
      score += 15
      signals.append(f"低於月平均價家數 {pct:.1%} (+15)")
    elif pct >= 0.60:
      score += 8
      signals.append(f"低於月平均價家數 {pct:.1%} (+8)")
    if data.breadth_divergence:
      score += 5
      signals.append("市場寬度出現負背離 (+5)")

  if data.margin_maintenance_ratio is None:
    max_available -= 15
  else:
    if data.margin_maintenance_ratio < 145.0:
      score += 15
      signals.append(f"融資維持率 {data.margin_maintenance_ratio:.1f}% 斷頭警戒 (+15)")
    elif data.margin_maintenance_ratio < 150.0:
      score += 10
      signals.append(f"融資維持率 {data.margin_maintenance_ratio:.1f}% (+10)")
    elif data.margin_maintenance_ratio < 155.0:
      score += 5
      signals.append(f"融資維持率 {data.margin_maintenance_ratio:.1f}% (+5)")

  if data.foreign_futures_net_oi is None:
    max_available -= 10
  else:
    if data.foreign_futures_net_oi <= -35000:
      score += 5
      signals.append(f"外資台指期淨空單 {data.foreign_futures_net_oi:,} 口 (+5)")
    if data.foreign_futures_oi_change is not None and data.foreign_futures_oi_change <= -5000:
      score += 5
      signals.append(f"外資單日淨空單大增 {abs(data.foreign_futures_oi_change):,} 口 (+5)")

  if data.vix_close >= 25.0 or data.vix_daily_pct >= 0.20:
    score += 10
    signals.append(f"VIX {data.vix_close:.1f} 高恐慌或暴漲 (+10)")
  elif data.vix_close >= 20.0:
    score += 5
    signals.append(f"VIX {data.vix_close:.1f} 進入警戒 (+5)")

  if data.sox_below_ma60:
    score += 5
    signals.append("費半跌破季線 (+5)")
  if data.twd_depreciating_3d:
    score += 5
    signals.append("台幣連3日貶值 (+5)")

  if state.last_risk_score is None:
    risk_trend = "首次基準"
  else:
    delta = score - state.last_risk_score
    if delta >= 15:
      risk_trend = f"快速惡化 (+{delta})"
    elif delta > 0:
      risk_trend = f"升溫 (+{delta})"
    elif delta <= -10:
      risk_trend = f"明顯改善 ({delta})"
    elif delta < 0:
      risk_trend = f"微幅降溫 ({delta})"
    else:
      risk_trend = "持平 (0)"

  level = (
      "紅燈 (極端風險)" if score >= 75 else
      "橘燈 (中度空頭)" if score >= 50 else
      "黃燈 (早期預警)" if score >= 25 else
      "綠燈 (多頭正常)"
  )

  mode = BotState(state.mode)
  action_alert = "維持目前現金水位"
  if is_new_trade_day:
    state.low_risk_streak = state.low_risk_streak + 1 if score < 25 else 0

  short_trend_up = data.taiex_close > data.taiex_ma5 and data.taiex_ma5 > data.taiex_ma10

  if mode == BotState.NORMAL:
    if score >= 75:
      mode = BotState.DEFENSE_RED
      state.swing_low = data.taiex_low
      state.saw_extreme_panic = (
          data.pct_stocks_below_monthly_avg is not None
          and data.pct_stocks_below_monthly_avg >= 0.90
      )
      target_cash = 0.85
      action_alert = "🚨 進入紅燈防禦模式！拉高現金至 85%，開始追蹤波段低點。"
    elif score >= 50:
      target_cash = 0.75
      action_alert = "🟠 橘燈轉空，建議現金水位 75%"
    elif score >= 25:
      target_cash = 0.45
      action_alert = "🟡 黃燈預警，建議現金水位 45%"
    else:
      target_cash = 0.15

  elif mode == BotState.DEFENSE_RED:
    if state.swing_low is None or data.taiex_low < state.swing_low:
      state.swing_low = data.taiex_low
    if data.pct_stocks_below_monthly_avg is not None and data.pct_stocks_below_monthly_avg >= 0.90:
      state.saw_extreme_panic = True

    not_making_new_low = data.taiex_low > state.swing_low
    breadth_ready = (
        data.pct_stocks_below_monthly_avg is not None
        and data.pct_stocks_below_monthly_avg < 0.80
        and data.pct_below_monthly_falling_2d
    )
    margin_or_trend_ok = (
        data.margin_ratio_rising
        if data.margin_maintenance_ratio is not None
        else short_trend_up
    )
    if state.saw_extreme_panic and breadth_ready and margin_or_trend_ok and not_making_new_low:
      mode = BotState.BUY_STAGE_1
      target_cash = 0.65
      action_alert = "🟢 【第一批買回】極端超賣修復，左側試單釋放現金至 65%！"
    elif state.low_risk_streak >= 3 and not data.missing_fields:
      mode = BotState.NORMAL
      state.swing_low = None
      state.saw_extreme_panic = False
      target_cash = 0.15
      action_alert = "✅ 風險連續 3 日回落綠燈，回歸正常持股水位 (15%)"
    else:
      target_cash = 0.85

  elif mode == BotState.BUY_STAGE_1:
    if state.swing_low is not None and data.taiex_close < state.swing_low:
      mode = BotState.DEFENSE_RED
      state.swing_low = data.taiex_low
      target_cash = 0.85
      action_alert = "⛔ 【二次探底停損鎖】大盤跌破前低！收回試單部位，現金拉回 85%。"
    elif (
        data.days_above_ma10 >= 3
        and short_trend_up
        and data.pct_stocks_below_monthly_avg is not None
        and data.pct_stocks_below_monthly_avg <= 0.60
        and data.foreign_turning_bullish
    ):
      mode = BotState.BUY_STAGE_2
      target_cash = 0.40
      action_alert = "🚀 【第二批買回】MA5/MA10 與市場寬度雙確認，現金降至 40%！"
    else:
      target_cash = 0.65

  elif mode == BotState.BUY_STAGE_2:
    if (state.swing_low is not None and data.taiex_close < state.swing_low) or score >= 75:
      mode = BotState.DEFENSE_RED
      state.swing_low = min(state.swing_low or data.taiex_low, data.taiex_low)
      target_cash = 0.85
      action_alert = "🚨 【重新進入防禦】跌破波段低點或風險飆升，現金拉回 85%！"
    elif data.days_above_ma20 >= 3 and short_trend_up and state.low_risk_streak >= 3:
      mode = BotState.NORMAL
      state.swing_low = None
      state.saw_extreme_panic = False
      target_cash = 0.15
      action_alert = "🎉 【第三批買回】大盤站穩月線且風險解除，回歸正常水位 (15%)！"
    else:
      target_cash = 0.40

  state.mode = mode.value
  if is_new_trade_day:
    state.last_risk_score = score

  is_oversold_extreme = (
      data.pct_stocks_below_monthly_avg is not None
      and data.pct_stocks_below_monthly_avg >= 0.90
      and data.margin_maintenance_ratio is not None
      and data.margin_maintenance_ratio < 145.0
  )
  data_quality = "完整" if not data.missing_fields else "部分缺失"

  return BotDecision(
      mode=mode,
      risk_score=score,
      max_available_score=max_available,
      risk_trend=risk_trend,
      level=level,
      target_cash_ratio=target_cash,
      action_alert=action_alert,
      is_oversold_extreme=is_oversold_extreme,
      data_quality=data_quality,
      missing_fields=data.missing_fields,
      triggered_signals=signals,
  )


def run_daily_macro_mode() -> None:
  today_tw = datetime.now(TW_TZ).strftime("%Y-%m-%d")
  force_run = os.getenv("FORCE_RUN", "").lower() == "true"

  yf_data = fetch_yfinance_data()
  if not force_run and yf_data["trade_date"] != today_tw:
    print(f"今日 ({today_tw}) 非台股交易日（最新資料為 {yf_data['trade_date']}），自動略過。")
    sys.exit(0)

  state = PersistentState.load()
  is_new_trade_day = state.last_run_date != yf_data["trade_date"]

  pct_below = fetch_pct_stocks_below_monthly_avg()
  foreign_net_oi = fetch_foreign_futures_net_oi()
  margin_ratio = fetch_margin_maintenance(os.getenv("FINMIND_TOKEN"))

  missing_fields: List[str] = []
  if pct_below is None:
    missing_fields.append("證交所低於月平均價比例")
  if foreign_net_oi is None:
    missing_fields.append("期交所外資未平倉")
  if margin_ratio is None:
    missing_fields.append("FinMind大盤融資維持率")

  if is_new_trade_day and pct_below is not None:
    state.pct_below_history = (state.pct_below_history + [pct_below])[-5:]

  hist = state.pct_below_history
  falling_2d = len(hist) >= 3 and hist[-1] < hist[-2] < hist[-3]
  rising_2d = len(hist) >= 3 and hist[-1] > hist[-2] > hist[-3]
  breadth_divergence = (
      pct_below is not None and yf_data["taiex_5d_return"] > 0 and rising_2d and pct_below > 0.50
  )

  margin_rising = (
      margin_ratio is not None
      and state.last_margin_ratio is not None
      and margin_ratio > state.last_margin_ratio
  )
  oi_change = (
      foreign_net_oi - state.last_foreign_futures_net_oi
      if foreign_net_oi is not None and state.last_foreign_futures_net_oi is not None
      else None
  )
  foreign_turning_bullish = foreign_net_oi is not None and (
      foreign_net_oi > -25000 or (oi_change is not None and oi_change >= 3000)
  )

  snapshot = MarketSnapshot(
      **yf_data,
      pct_stocks_below_monthly_avg=pct_below,
      pct_below_monthly_falling_2d=falling_2d,
      breadth_divergence=breadth_divergence,
      margin_maintenance_ratio=margin_ratio,
      margin_ratio_rising=margin_rising,
      foreign_futures_net_oi=foreign_net_oi,
      foreign_futures_oi_change=oi_change,
      foreign_turning_bullish=foreign_turning_bullish,
      missing_fields=missing_fields,
  )

  decision = evaluate_risk_and_state(snapshot, state, is_new_trade_day)

  if is_new_trade_day:
    state.last_run_date = yf_data["trade_date"]
    if margin_ratio is not None:
      state.last_margin_ratio = margin_ratio
    if foreign_net_oi is not None:
      state.last_foreign_futures_net_oi = foreign_net_oi

  state.save()
  atomic_write_json(
      "latest.json",
      {
          "tradeDate": snapshot.trade_date,
          "taiexClose": round(snapshot.taiex_close, 2),
          "belowMa20": snapshot.taiex_close < snapshot.taiex_ma20,
          "belowMa20Confirm": snapshot.taiex_close < snapshot.taiex_ma20 and (snapshot.days_below_ma20 >= 3 or snapshot.taiex_daily_pct <= -0.015),
          "ma20Down": snapshot.taiex_ma20 < snapshot.taiex_ma20_prev,
          "belowMa60": snapshot.taiex_close < snapshot.taiex_ma60,
          "pctBelowMa20": round(snapshot.pct_stocks_below_monthly_avg * 100) if snapshot.pct_stocks_below_monthly_avg is not None else None,
          "breadthDiv": snapshot.breadth_divergence,
          "marginRatio": round(snapshot.margin_maintenance_ratio, 1) if snapshot.margin_maintenance_ratio is not None else None,
          "futuresShort": abs(snapshot.foreign_futures_net_oi) if snapshot.foreign_futures_net_oi is not None and snapshot.foreign_futures_net_oi < 0 else 0,
          "foreignSell3d": not snapshot.foreign_turning_bullish,
          "vixInput": round(snapshot.vix_close, 1),
          "vixSpike": snapshot.vix_daily_pct >= 0.20,
          "soxBelowMa60": snapshot.sox_below_ma60,
          "twdDep3d": snapshot.twd_depreciating_3d,
          "mode": decision.mode.value,
          "riskScore": decision.risk_score,
          "riskTrend": decision.risk_trend,
          "dataQuality": decision.data_quality,
          "missingFields": decision.missing_fields,
          "triggeredSignals": decision.triggered_signals,
      },
  )

  signals_text = "\n".join(f"  • {s}" for s in decision.triggered_signals) or "  • 無風險訊號觸發"
  pct_str = f"{snapshot.pct_stocks_below_monthly_avg:.1%}" if snapshot.pct_stocks_below_monthly_avg is not None else "資料缺失"
  missing_warn = f"\n\n⚠️ 【資料缺失警告】{', '.join(decision.missing_fields)}" if decision.missing_fields else ""
  oversold = "\n\n🛑 【極端超賣提醒】勿殺在最低點，準備觀察止跌買回訊號。" if decision.is_oversold_extreme else ""

  report = (
      f"<b>📊 台股風險日報 ({snapshot.trade_date})</b>\n"
      f"狀態機模式：<b>{decision.mode.value}</b>\n"
      f"風險燈號：<b>{decision.level}</b>（{decision.risk_score} / {decision.max_available_score}）\n"
      f"風險趨勢：<b>{decision.risk_trend}</b>\n"
      f"建議現金比例：<b>{decision.target_cash_ratio:.0%}</b>\n"
      f"操作指令：{decision.action_alert}\n\n"
      f"<b>📌 今日數據摘要：</b>\n"
      f"  • 加權指數：{snapshot.taiex_close:,.2f} (MA5 {snapshot.taiex_ma5:,.0f} / MA20 {snapshot.taiex_ma20:,.0f})\n"
      f"  • 低於月平均價比例 (MTD代理)：{pct_str}\n\n"
      f"<b>🔍 觸發條件：</b>\n{signals_text}{missing_warn}{oversold}"
  )
  print(report.replace("<b>", "").replace("</b>", ""))
  push_message(report, html_mode=True)


# ==========================================
# 3. 盤中 15 分鐘監測與 A/B/C 紙上交易 (--mode intraday / report)
# ==========================================
def load_paper_ledger(path: str = PAPER_TRADES_PATH) -> Dict[str, Any]:
  if Path(path).exists():
    return json.loads(Path(path).read_text(encoding="utf-8"))
  return {"open_positions": [], "closed_trades": [], "watchlist": {}}


def fetch_intraday_15m_quotes(symbols: List[str]) -> Dict[str, pd.DataFrame]:
  """
  抓取 15 分鐘 K 線。
  註：免費 yfinance 適合追蹤精選族群標的；若要掃描全市場 1500+ 檔上市櫃當沖股，
  建議於本機/VPS 替換為永豐 Shioaji 或富果 Fugle API 取得即時行情。
  """
  if not symbols:
    return {}
  data = yf.download(
      tickers=symbols,
      period="2d",
      interval="15m",
      group_by="ticker",
      progress=False,
      threads=True,
  )
  quotes: Dict[str, pd.DataFrame] = {}
  for sym in symbols:
    try:
      df = data[sym].dropna() if len(symbols) > 1 else data.dropna()
      if len(df) >= 3:
        quotes[sym] = df
    except KeyError:
      continue
  return quotes


def run_intraday_scanner(market: str = "TW") -> None:
  now_tw = datetime.now(TW_TZ)
  today_str = now_tw.strftime("%Y-%m-%d")
  sector_map = TW_SECTOR_MAP if market == "TW" else US_SECTOR_MAP
  all_symbols = sorted({s for syms in sector_map.values() for s in syms})
  quotes = fetch_intraday_15m_quotes(all_symbols)

  ledger = load_paper_ledger()
  open_pos: List[Dict[str, Any]] = ledger["open_positions"]
  closed: List[Dict[str, Any]] = ledger["closed_trades"]
  watchlist: Dict[str, Dict[str, Any]] = ledger["watchlist"]
  notifications: List[str] = []

  # --- Step 1: 檢查既有紙上部位停利(+2%) / 停損(-2%) / 12:30 強制平倉 ---
  force_eod_close = market == "TW" and now_tw.time() >= time(12, 30)
  remaining_pos = []
  for pos in open_pos:
    df = quotes.get(pos["symbol"])
    if df is None:
      remaining_pos.append(pos)
      continue
    curr_price = float(df["Close"].iloc[-1])
    ret = (curr_price - pos["entry_price"]) / pos["entry_price"]
    reason = None
    if ret >= 0.02:
      reason = "🎯 停利出場 (+2%)"
    elif ret <= -0.02:
      reason = "🛑 停損出場 (-2%)"
    elif force_eod_close:
      reason = "⏰ 12:30 強制結清"

    if reason:
      pos["exit_price"] = round(curr_price, 2)
      pos["exit_time"] = now_tw.strftime("%H:%M")
      pos["pnl_pct"] = round(ret * 100, 2)
      pos["exit_reason"] = reason
      closed.append(pos)
      notifications.append(
          f"[{pos['version']}版平倉] {pos['symbol']} ({pos['sector']})\n"
          f"進場 {pos['entry_price']} → 出場 {pos['exit_price']} | 損益 {pos['pnl_pct']:+.2f}% ({reason})"
      )
    else:
      remaining_pos.append(pos)
  open_pos = remaining_pos

  # --- Step 2: 掃描 15 分鐘漲跌 >= 4% 且當日累計成交量 >= 1000 張 ---
  sector_alerts: Dict[str, List[Dict[str, Any]]] = {}
  sector_drops: Dict[str, List[Dict[str, Any]]] = {}

  for sector, syms in sector_map.items():
    for sym in syms:
      df = quotes.get(sym)
      if df is None or len(df) < 3:
        continue
      latest = df.iloc[-1]
      prev = df.iloc[-2]
      chg_15m = (float(latest["Close"]) - float(prev["Close"])) / float(prev["Close"])
      # 台股 1 張 = 1000 股；計算今日累計張數
      today_df = df[df.index.strftime("%Y-%m-%d") == today_str]
      cum_lots = float(today_df["Volume"].sum()) / 1000.0 if not today_df.empty else float(df["Volume"].iloc[-5:].sum()) / 1000.0

      if market == "TW" and cum_lots < 1000:
        continue

      item = {
          "symbol": sym,
          "sector": sector,
          "price": round(float(latest["Close"]), 2),
          "open": round(float(latest["Open"]), 2),
          "low": round(float(latest["Low"]), 2),
          "chg_15m": chg_15m,
          "cum_lots": int(cum_lots),
          "vol": float(latest["Volume"]),
          "prev_vol": float(prev["Volume"]),
      }
      if abs(chg_15m) >= 0.04:
        sector_alerts.setdefault(sector, []).append(item)
      if chg_15m <= -0.04:
        sector_drops.setdefault(sector, []).append(item)

  # --- Step 3: 族群異動推播與金流判讀 ---
  if sector_alerts:
    lines = [f"⚡ <b>[{market}] 15分鐘盤中族群異動 ({now_tw.strftime('%H:%M')})</b>"]
    for sec, items in sector_alerts.items():
      up_cnt = sum(1 for x in items if x["chg_15m"] > 0)
      dn_cnt = len(items) - up_cnt
      flow_note = "資金集中強攻" if up_cnt > dn_cnt else "族群同步殺盤撤出" if dn_cnt > up_cnt else "多空劇烈換手"
      lines.append(f"\n<b>【{sec}】</b>({flow_note})")
      for x in items:
        lines.append(f"  • {x['symbol']}：{x['price']} ({x['chg_15m']:+.2%}) | 累量 {x['cum_lots']:,} 張")
    push_message("\n".join(lines), html_mode=True)

  # 若已過 12:30 (台股) 則不再開新倉
  if market == "TW" and now_tw.time() >= time(12, 30):
    ledger["open_positions"] = open_pos
    ledger["closed_trades"] = closed
    ledger["watchlist"] = {}
    atomic_write_json(PAPER_TRADES_PATH, ledger)
    return

  def has_open(ver: str, sym: str) -> bool:
    return any(p["version"] == ver and p["symbol"] == sym for p in open_pos)

  # --- Step 4: A / B / C 三版紙上交易開倉邏輯 ---
  # A 版：同一族群 3 檔以上同時急跌 > 4% 立即買進
  for sec, drops in sector_drops.items():
    if len(drops) >= 3:
      for x in drops:
        if not has_open("A", x["symbol"]):
          pos = {
              "version": "A",
              "date": today_str,
              "symbol": x["symbol"],
              "sector": sec,
              "entry_price": x["price"],
              "entry_time": now_tw.strftime("%H:%M"),
          }
          open_pos.append(pos)
          notifications.append(f"[A版開倉] {x['symbol']} ({sec}) @ {x['price']} (族群 {len(drops)} 檔共振急跌)")

  # 記錄急跌標的進觀察名單，供 B / C 版追蹤「爆量陽線 + 不破低確認」
  for sec, drops in sector_drops.items():
    for x in drops:
      watchlist[x["symbol"]] = {
          "sector": sec,
          "drop_low": x["low"],
          "stage": "WAIT_BULL_VOL",  # WAIT_BULL_VOL -> WAIT_HOLD_LOW
          "group_resonance": len(drops) >= 3,
      }

  for sym, w in list(watchlist.items()):
    df = quotes.get(sym)
    if df is None:
      continue
    latest = df.iloc[-1]
    prev = df.iloc[-2]
    # 陽線 (Close > Open，美股稱綠K / 台股稱紅K) 且量能大於前一根 1.5 倍
    is_bull_vol = float(latest["Close"]) > float(latest["Open"]) and float(latest["Volume"]) >= float(prev["Volume"]) * 1.5

    if w["stage"] == "WAIT_BULL_VOL" and is_bull_vol:
      w["stage"] = "WAIT_HOLD_LOW"
      w["drop_low"] = min(w["drop_low"], float(latest["Low"]))
    elif w["stage"] == "WAIT_HOLD_LOW":
      if float(latest["Low"]) >= w["drop_low"]:
        price = round(float(latest["Close"]), 2)
        if not has_open("B", sym):
          open_pos.append({"version": "B", "date": today_str, "symbol": sym, "sector": w["sector"], "entry_price": price, "entry_time": now_tw.strftime("%H:%M")})
          notifications.append(f"[B版開倉] {sym} ({w['sector']}) @ {price} (爆量止跌+不破低確認)")
        if w["group_resonance"] and not has_open("C", sym):
          open_pos.append({"version": "C", "date": today_str, "symbol": sym, "sector": w["sector"], "entry_price": price, "entry_time": now_tw.strftime("%H:%M")})
          notifications.append(f"[C版開倉] {sym} ({w['sector']}) @ {price} (B版條件+族群共振)")
        watchlist.pop(sym, None)
      else:
        watchlist.pop(sym, None)  # 跌破前低，觀察作廢

  if notifications:
    push_message("📝 <b>紙上交易即時通知</b>\n" + "\n".join(notifications), html_mode=True)

  ledger["open_positions"] = open_pos
  ledger["closed_trades"] = closed
  ledger["watchlist"] = watchlist
  atomic_write_json(PAPER_TRADES_PATH, ledger)


def send_paper_trading_scorecard() -> None:
  """每日下午統計 A/B/C 三版勝率與平均損益成績單。"""
  ledger = load_paper_ledger()
  closed = ledger.get("closed_trades", [])
  if not closed:
    print("今日無已結算紙上交易。")
    return

  lines = [f"🏆 <b>紙上交易累計成績單 ({datetime.now(TW_TZ).strftime('%Y-%m-%d')})</b>"]
  for ver in ("A", "B", "C"):
    trades = [t for t in closed if t["version"] == ver]
    if not trades:
      lines.append(f"\n<b>【{ver} 版】</b>尚無交易紀錄")
      continue
    wins = sum(1 for t in trades if t["pnl_pct"] > 0)
    win_rate = wins / len(trades)
    avg_pnl = sum(t["pnl_pct"] for t in trades) / len(trades)
    lines.append(
        f"\n<b>【{ver} 版】</b> 總筆數：{len(trades)} | 勝率：{win_rate:.1%} | 平均損益：{avg_pnl:+.2f}%"
    )
  msg = "\n".join(lines)
  print(msg.replace("<b>", "").replace("</b>", ""))
  push_message(msg, html_mode=True)


# ==========================================
# 4. 主流程入口
# ==========================================
def main() -> None:
  parser = argparse.ArgumentParser(description="台股風險風控與盤中監測機器人")
  parser.add_argument(
      "--mode",
      choices=["daily", "intraday_tw", "intraday_us", "paper_report"],
      default="daily",
      help="執行模式：daily(盤後風控) / intraday_tw(台股盤中) / intraday_us(美股盤中) / paper_report(紙上交易成績單)",
  )
  args = parser.parse_args()

  if args.mode == "daily":
    run_daily_macro_mode()
  elif args.mode == "intraday_tw":
    run_intraday_scanner("TW")
  elif args.mode == "intraday_us":
    run_intraday_scanner("US")
  elif args.mode == "paper_report":
    send_paper_trading_scorecard()


if __name__ == "__main__":
  main()