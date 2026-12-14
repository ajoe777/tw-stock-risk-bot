from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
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


# ==========================================
# 1. 資料結構與狀態機定義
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
  last_run_date: Optional[str] = None

  @classmethod
  def load(cls, path: str = STATE_PATH) -> "PersistentState":
    if Path(path).exists():
      data = json.loads(Path(path).read_text(encoding="utf-8"))
      return cls(**data)
    return cls()

  def save(self, path: str = STATE_PATH) -> None:
    Path(path).write_text(
        json.dumps(asdict(self), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


@dataclass
class MarketSnapshot:
  trade_date: str
  taiex_close: float
  taiex_low: float
  taiex_ma10: float
  taiex_ma20: float
  taiex_ma20_prev: float
  taiex_ma60: float
  taiex_daily_pct: float
  taiex_5d_return: float
  days_below_ma20: int
  days_above_ma10: int
  days_above_ma20: int
  pct_stocks_below_ma20: float
  pct_below_ma20_falling_2d: bool
  breadth_divergence: bool
  margin_maintenance_ratio: Optional[float]
  margin_ratio_rising: bool
  foreign_futures_net_oi: int
  foreign_turning_bullish: bool
  vix_close: float
  vix_daily_pct: float
  sox_below_ma60: bool
  twd_depreciating_3d: bool


@dataclass
class BotDecision:
  mode: BotState
  risk_score: int
  level: str
  target_cash_ratio: float
  action_alert: str
  is_oversold_extreme: bool
  triggered_signals: List[str]


# ==========================================
# 2. 資料抓取模組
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


def fetch_pct_stocks_below_ma20() -> float:
  """從證交所 OpenAPI 抓取上市個股跌破月均價比例。"""
  url = "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_AVG_ALL"
  rows = requests.get(url, timeout=15).json()
  valid_count, below_count = 0, 0
  for row in rows:
    try:
      close = float(row["ClosingPrice"])
      monthly_avg = float(row["MonthlyAveragePrice"])
    except (ValueError, KeyError):
      continue
    if monthly_avg > 0:
      valid_count += 1
      if close < monthly_avg:
        below_count += 1
  return below_count / valid_count if valid_count > 0 else 0.0


def fetch_foreign_futures_net_oi() -> int:
  """從期交所 OpenAPI 抓取外資臺股期貨未平倉淨口數。"""
  url = "https://openapi.taifex.com.tw/v1/MarketDataOfMajorInstitutionalTradersDetailsOfFuturesContractsBytheDate"
  try:
    rows = requests.get(url, timeout=15).json()
    for row in rows:
      name = row.get("ContractName", "")
      identity = row.get("Identity", "")
      if "臺股期貨" in name and "外資" in identity:
        for key in ("OpenInterestNetLots", "NetOpenInterestLots"):
          if key in row:
            return int(str(row[key]).replace(",", ""))
  except Exception as e:
    print(f"⚠️ 抓取期交所外資未平倉失敗，暫以 0 計算：{e}")
  return 0


def fetch_margin_maintenance(token: Optional[str]) -> Optional[float]:
  """從 FinMind 抓取大盤融資維持率（需 Backer 以上權限，免費版自動跳過）。"""
  if not token:
    return None
  url = "https://api.finmindtrade.com/api/v4/data"
  start_date = (datetime.now(TW_TZ) - timedelta(days=14)).strftime("%Y-%m-%d")
  params = {
      "dataset": "TaiwanTotalExchangeMarginMaintenance",
      "start_date": start_date,
  }
  headers = {"Authorization": f"Bearer {token}"}
  try:
    resp = requests.get(url, params=params, headers=headers, timeout=15)
    body = resp.json()
    if resp.status_code == 200 and body.get("data"):
      return float(body["data"][-1]["TotalExchangeMarginMaintenance"])
  except Exception as e:
    print(f"⚠️ FinMind 融資維持率讀取略過：{e}")
  return None


# ==========================================
# 3. 風險計分與狀態機決策
# ==========================================
def evaluate_risk_and_state(
    data: MarketSnapshot, state: PersistentState
) -> BotDecision:
  score = 0
  signals: List[str] = []

  # --- A. 風險計分 (0~100) ---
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

  if data.pct_stocks_below_ma20 >= 0.90:
    score += 20
    signals.append(f"破月線家數 {data.pct_stocks_below_ma20:.1%} 逾9成 (+20)")
  elif data.pct_stocks_below_ma20 >= 0.75:
    score += 15
    signals.append(f"破月線家數 {data.pct_stocks_below_ma20:.1%} (+15)")
  elif data.pct_stocks_below_ma20 >= 0.60:
    score += 8
    signals.append(f"破月線家數 {data.pct_stocks_below_ma20:.1%} (+8)")

  if data.breadth_divergence:
    score += 5
    signals.append("市場寬度出現負背離 (+5)")

  if data.margin_maintenance_ratio is not None:
    if data.margin_maintenance_ratio < 145.0:
      score += 15
      signals.append(
          f"融資維持率 {data.margin_maintenance_ratio:.1f}% 斷頭警戒 (+15)"
      )
    elif data.margin_maintenance_ratio < 150.0:
      score += 10
      signals.append(f"融資維持率 {data.margin_maintenance_ratio:.1f}% (+10)")
    elif data.margin_maintenance_ratio < 155.0:
      score += 5
      signals.append(f"融資維持率 {data.margin_maintenance_ratio:.1f}% (+5)")

  if data.foreign_futures_net_oi <= -35000:
    score += 5
    signals.append(f"外資台指期淨空單 {data.foreign_futures_net_oi:,} 口 (+5)")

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

  if score >= 75:
    level = "紅燈 (極端風險)"
  elif score >= 50:
    level = "橘燈 (中度空頭)"
  elif score >= 25:
    level = "黃燈 (早期預警)"
  else:
    level = "綠燈 (多頭正常)"

  # --- B. 狀態機決策 ---
  mode = BotState(state.mode)
  action_alert = "維持目前現金水位"
  state.low_risk_streak = state.low_risk_streak + 1 if score < 25 else 0

  if mode == BotState.NORMAL:
    if score >= 75:
      mode = BotState.DEFENSE_RED
      state.swing_low = data.taiex_low
      state.saw_extreme_panic = data.pct_stocks_below_ma20 >= 0.90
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
    if data.pct_stocks_below_ma20 >= 0.90:
      state.saw_extreme_panic = True

    not_making_new_low = data.taiex_low > state.swing_low
    margin_ok = (
        data.margin_ratio_rising
        if data.margin_maintenance_ratio is not None
        else True
    )
    if (
        state.saw_extreme_panic
        and data.pct_stocks_below_ma20 < 0.80
        and data.pct_below_ma20_falling_2d
        and margin_ok
        and not_making_new_low
    ):
      mode = BotState.BUY_STAGE_1
      target_cash = 0.65
      action_alert = "🟢 【第一批買回】極端超賣修復，左側試單釋放現金至 65%！"
    elif state.low_risk_streak >= 3:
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
      action_alert = (
          "⛔ 【二次探底停損鎖】大盤跌破前低！收回試單部位，現金拉回 85%。"
      )
    elif (
        data.days_above_ma10 >= 3
        and data.pct_stocks_below_ma20 <= 0.60
        and data.foreign_turning_bullish
    ):
      mode = BotState.BUY_STAGE_2
      target_cash = 0.40
      action_alert = "🚀 【第二批買回】趨勢與寬度雙確認，現金降至 40%！"
    else:
      target_cash = 0.65

  elif mode == BotState.BUY_STAGE_2:
    if score >= 75:
      mode = BotState.DEFENSE_RED
      state.swing_low = data.taiex_low
      target_cash = 0.85
      action_alert = "🚨 風險分數再度飆破 75 分，退回紅燈防禦 (現金 85%)！"
    elif data.days_above_ma20 >= 3 and state.low_risk_streak >= 3:
      mode = BotState.NORMAL
      state.swing_low = None
      state.saw_extreme_panic = False
      target_cash = 0.15
      action_alert = "🎉 【第三批買回】大盤站穩月線且風險解除，回歸正常水位 (15%)！"
    else:
      target_cash = 0.40

  state.mode = mode.value
  is_oversold_extreme = data.pct_stocks_below_ma20 >= 0.90 and (
      data.margin_maintenance_ratio is not None
      and data.margin_maintenance_ratio < 145.0
  )

  return BotDecision(
      mode=mode,
      risk_score=score,
      level=level,
      target_cash_ratio=target_cash,
      action_alert=action_alert,
      is_oversold_extreme=is_oversold_extreme,
      triggered_signals=signals,
  )


# ==========================================
# 4. 報告格式化、儀表板 JSON 與推播模組
# ==========================================
def save_latest_json(
    snap: MarketSnapshot, decision: BotDecision, path: str = "latest.json"
) -> None:
  """輸出給 GitHub Pages 儀表板自動讀取的當日數據。"""
  payload = {
      "tradeDate": snap.trade_date,
      "taiexClose": round(snap.taiex_close, 2),
      "belowMa20": snap.taiex_close < snap.taiex_ma20,
      "belowMa20Confirm": (
          snap.taiex_close < snap.taiex_ma20
          and (snap.days_below_ma20 >= 3 or snap.taiex_daily_pct <= -0.015)
      ),
      "ma20Down": snap.taiex_ma20 < snap.taiex_ma20_prev,
      "belowMa60": snap.taiex_close < snap.taiex_ma60,
      "pctBelowMa20": round(snap.pct_stocks_below_ma20 * 100),
      "breadthDiv": snap.breadth_divergence,
      "marginRatio": (
          round(snap.margin_maintenance_ratio, 1)
          if snap.margin_maintenance_ratio is not None
          else 165.0
      ),
      "futuresShort": (
          abs(snap.foreign_futures_net_oi)
          if snap.foreign_futures_net_oi < 0
          else 0
      ),
      "foreignSell3d": not snap.foreign_turning_bullish,
      "vixInput": round(snap.vix_close, 1),
      "vixSpike": snap.vix_daily_pct >= 0.20,
      "soxBelowMa60": snap.sox_below_ma60,
      "twdDep3d": snap.twd_depreciating_3d,
      "mode": decision.mode.value,
  }
  Path(path).write_text(
      json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
  )


def format_report(
    decision: BotDecision, snap: MarketSnapshot, use_html: bool = False
) -> str:
  signals_text = (
      "\n".join(f"  • {s}" for s in decision.triggered_signals)
      if decision.triggered_signals
      else "  • 無風險訊號觸發"
  )
  oversold = (
      "\n\n⚠️ 【極端超賣提醒】勿殺在最低點，準備觀察止跌買回訊號。"
      if decision.is_oversold_extreme
      else ""
  )

  if use_html:
    return (
        f"<b>📊 台股風險日報 ({snap.trade_date})</b>\n"
        f"狀態機模式：<b>{decision.mode.value}</b>\n"
        f"風險燈號：<b>{decision.level}</b>（{decision.risk_score} / 100）\n"
        f"建議現金比例：<b>{decision.target_cash_ratio:.0%}</b>\n"
        f"操作指令：{decision.action_alert}\n\n"
        f"<b>📌 今日數據摘要：</b>\n"
        f"  • 加權指數：{snap.taiex_close:,.2f} (月線 {snap.taiex_ma20:,.2f})\n"
        f"  • 破月線家數比例：{snap.pct_stocks_below_ma20:.1%}\n\n"
        f"<b>🔍 觸發條件：</b>\n{signals_text}{oversold}"
    )

  return (
      f"📊 台股風險日報 ({snap.trade_date})\n"
      f"狀態機模式：{decision.mode.value}\n"
      f"風險燈號：{decision.level}（{decision.risk_score} / 100）\n"
      f"建議現金比例：{decision.target_cash_ratio:.0%}\n"
      f"操作指令：{decision.action_alert}\n\n"
      f"📌 今日數據摘要：\n"
      f"  • 加權指數：{snap.taiex_close:,.2f} (月線 {snap.taiex_ma20:,.2f})\n"
      f"  • 破月線家數比例：{snap.pct_stocks_below_ma20:.1%}\n\n"
      f"🔍 觸發條件：\n{signals_text}{oversold}"
  )


def send_notifications(decision: BotDecision, snap: MarketSnapshot) -> None:
  tg_token = os.getenv("TG_BOT_TOKEN")
  tg_chat_id = os.getenv("TG_CHAT_ID")
  if tg_token and tg_chat_id:
    requests.post(
        f"https://api.telegram.org/bot{tg_token}/sendMessage",
        json={
            "chat_id": tg_chat_id,
            "text": format_report(decision, snap, use_html=True),
            "parse_mode": "HTML",
        },
        timeout=10,
    ).raise_for_status()
    print("✅ Telegram 推播成功")

  line_token = os.getenv("LINE_CHANNEL_ACCESS_TOKEN")
  line_user_id = os.getenv("LINE_USER_ID")
  if line_token and line_user_id:
    requests.post(
        "https://api.line.me/v2/bot/message/push",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {line_token}",
        },
        json={
            "to": line_user_id,
            "messages": [
                {"type": "text", "text": format_report(decision, snap, False)}
            ],
        },
        timeout=10,
    ).raise_for_status()
    print("✅ LINE 推播成功")


# ==========================================
# 5. 主流程入口
# ==========================================
def main() -> None:
  today_tw = datetime.now(TW_TZ).strftime("%Y-%m-%d")
  force_run = os.getenv("FORCE_RUN", "").lower() == "true"

  yf_data = fetch_yfinance_data()
  if not force_run and yf_data["trade_date"] != today_tw:
    print(
        f"今日 ({today_tw}) 非台股交易日（最新資料為"
        f" {yf_data['trade_date']}），自動略過。"
    )
    sys.exit(0)

  state = PersistentState.load()
  pct_below = fetch_pct_stocks_below_ma20()
  foreign_net_oi = fetch_foreign_futures_net_oi()
  margin_ratio = fetch_margin_maintenance(os.getenv("FINMIND_TOKEN"))

  if state.last_run_date != yf_data["trade_date"]:
    state.pct_below_history = (state.pct_below_history + [pct_below])[-5:]
    state.last_run_date = yf_data["trade_date"]

  hist = state.pct_below_history
  falling_2d = len(hist) >= 3 and hist[-1] < hist[-2] < hist[-3]
  rising_2d = len(hist) >= 3 and hist[-1] > hist[-2] > hist[-3]
  breadth_divergence = (
      yf_data["taiex_5d_return"] > 0 and rising_2d and pct_below > 0.50
  )

  margin_rising = (
      margin_ratio is not None
      and state.last_margin_ratio is not None
      and margin_ratio > state.last_margin_ratio
  )
  if margin_ratio is not None:
    state.last_margin_ratio = margin_ratio

  snapshot = MarketSnapshot(
      **yf_data,
      pct_stocks_below_ma20=pct_below,
      pct_below_ma20_falling_2d=falling_2d,
      breadth_divergence=breadth_divergence,
      margin_maintenance_ratio=margin_ratio,
      margin_ratio_rising=margin_rising,
      foreign_futures_net_oi=foreign_net_oi,
      foreign_turning_bullish=foreign_net_oi > -25000,
  )

  decision = evaluate_risk_and_state(snapshot, state)
  state.save()
  save_latest_json(snapshot, decision)

  print(format_report(decision, snapshot, use_html=False))
  send_notifications(decision, snapshot)


if __name__ == "__main__":
  main()