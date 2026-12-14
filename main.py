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
# 1. 資料結構與狀態機定義 (V2)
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
      # 相容 V1 state.json，缺欄位自動帶入預設值
      valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
      filtered = {k: v for k, v in data.items() if k in valid_keys}
      return cls(**filtered)
    return cls()

  def save(self, path: str = STATE_PATH) -> None:
    """使用暫存檔寫入後原子替換，降低寫檔中斷損毀風險。"""
    target = Path(path)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(asdict(self), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(tmp, target)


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
  # 註：來自 TWSE MonthlyAveragePrice (當月成交月平均價代理指標，非嚴格 20MA)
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


# ==========================================
# 2. 資料抓取模組 (缺值回傳 None，不偽裝安全)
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
  """從證交所 OpenAPI 抓取上市個股「低於當月平均價(MonthlyAveragePrice)」比例。"""
  url = "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_AVG_ALL"
  try:
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    rows = resp.json()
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
    return (below_count / valid_count) if valid_count > 0 else None
  except Exception as e:
    print(f"⚠️ 證交所 STOCK_DAY_AVG_ALL 抓取失敗：{e}")
    return None


def fetch_foreign_futures_net_oi() -> Optional[int]:
  """從期交所 OpenAPI 抓取外資臺股期貨未平倉淨口數，失敗回傳 None。"""
  url = "https://openapi.taifex.com.tw/v1/MarketDataOfMajorInstitutionalTradersDetailsOfFuturesContractsBytheDate"
  try:
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    rows = resp.json()
    for row in rows:
      name = row.get("ContractName", "")
      identity = row.get("Identity", "")
      if "臺股期貨" in name and "外資" in identity:
        for key in ("OpenInterestNetLots", "NetOpenInterestLots"):
          if key in row:
            return int(str(row[key]).replace(",", ""))
  except Exception as e:
    print(f"⚠️ 期交所外資未平倉抓取失敗：{e}")
  return None


def fetch_margin_maintenance(token: Optional[str]) -> Optional[float]:
  """從 FinMind 抓取大盤融資維持率（缺值回傳 None，不視為安全）。"""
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
# 3. 風險計分與狀態機決策 (V2)
# ==========================================
def evaluate_risk_and_state(
    data: MarketSnapshot, state: PersistentState, is_new_trade_day: bool
) -> BotDecision:
  score = 0
  max_available = 100
  signals: List[str] = []

  # --- A. 風險計分 ---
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

  # 市場寬度（代理指標：TWSE 月平均價）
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

  # 融資維持率（缺值不當作安全，扣除可用滿分並於缺失清單標示）
  if data.margin_maintenance_ratio is None:
    max_available -= 15
  else:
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

  # 外資期貨（含前日變化判斷）
  if data.foreign_futures_net_oi is None:
    max_available -= 10
  else:
    if data.foreign_futures_net_oi <= -35000:
      score += 5
      signals.append(
          f"外資台指期淨空單 {data.foreign_futures_net_oi:,} 口 (+5)"
      )
    if (
        data.foreign_futures_oi_change is not None
        and data.foreign_futures_oi_change <= -5000
    ):
      score += 5
      signals.append(
          f"外資單日淨空單大增 {abs(data.foreign_futures_oi_change):,} 口 (+5)"
      )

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

  # 風險趨勢判斷（與前一交易日比較）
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

  if score >= 75:
    level = "紅燈 (極端風險)"
  elif score >= 50:
    level = "橘燈 (中度空頭)"
  elif score >= 25:
    level = "黃燈 (早期預警)"
  else:
    level = "綠燈 (多頭正常)"

  # --- B. 狀態機決策（同一交易日重複執行不重複累計天數） ---
  mode = BotState(state.mode)
  action_alert = "維持目前現金水位"
  if is_new_trade_day:
    state.low_risk_streak = state.low_risk_streak + 1 if score < 25 else 0

  short_trend_up = (
      data.taiex_close > data.taiex_ma5 and data.taiex_ma5 > data.taiex_ma10
  )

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
    if (
        data.pct_stocks_below_monthly_avg is not None
        and data.pct_stocks_below_monthly_avg >= 0.90
    ):
      state.saw_extreme_panic = True

    not_making_new_low = data.taiex_low > state.swing_low
    breadth_ready = (
        data.pct_stocks_below_monthly_avg is not None
        and data.pct_stocks_below_monthly_avg < 0.80
        and data.pct_below_monthly_falling_2d
    )
    # 缺融資維持率時不視為安全，必須加上 MA5 > MA10 短線止跌確認
    margin_or_trend_ok = (
        data.margin_ratio_rising
        if data.margin_maintenance_ratio is not None
        else short_trend_up
    )

    if (
        state.saw_extreme_panic
        and breadth_ready
        and margin_or_trend_ok
        and not_making_new_low
    ):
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
      action_alert = (
          "⛔ 【二次探底停損鎖】大盤跌破前低！收回試單部位，現金拉回 85%。"
      )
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
    # V2 防禦強化：即使在第二批買回，若跌破波段低點或分數破75，立即重返防禦
    if (
        state.swing_low is not None and data.taiex_close < state.swing_low
    ) or score >= 75:
      mode = BotState.DEFENSE_RED
      state.swing_low = min(state.swing_low or data.taiex_low, data.taiex_low)
      target_cash = 0.85
      action_alert = (
          "🚨 【重新進入防禦】跌破波段低點或風險飆升，現金拉回 85%！"
      )
    elif (
        data.days_above_ma20 >= 3
        and short_trend_up
        and state.low_risk_streak >= 3
    ):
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


# ==========================================
# 4. 報告格式化、儀表板 JSON 與推播模組
# ==========================================
def save_latest_json(
    snap: MarketSnapshot, decision: BotDecision, path: str = "latest.json"
) -> None:
  """原子寫入 latest.json（含風險趨勢、資料品質與觸發原因）。"""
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
      "pctBelowMa20": (
          round(snap.pct_stocks_below_monthly_avg * 100)
          if snap.pct_stocks_below_monthly_avg is not None
          else None
      ),
      "breadthDiv": snap.breadth_divergence,
      "marginRatio": (
          round(snap.margin_maintenance_ratio, 1)
          if snap.margin_maintenance_ratio is not None
          else None
      ),
      "futuresShort": (
          abs(snap.foreign_futures_net_oi)
          if snap.foreign_futures_net_oi is not None
          and snap.foreign_futures_net_oi < 0
          else 0
      ),
      "foreignSell3d": not snap.foreign_turning_bullish,
      "vixInput": round(snap.vix_close, 1),
      "vixSpike": snap.vix_daily_pct >= 0.20,
      "soxBelowMa60": snap.sox_below_ma60,
      "twdDep3d": snap.twd_depreciating_3d,
      "mode": decision.mode.value,
      "riskScore": decision.risk_score,
      "riskTrend": decision.risk_trend,
      "dataQuality": decision.data_quality,
      "missingFields": decision.missing_fields,
      "triggeredSignals": decision.triggered_signals,
  }
  target = Path(path)
  tmp = target.with_suffix(".tmp")
  tmp.write_text(
      json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
  )
  os.replace(tmp, target)


def format_report(
    decision: BotDecision, snap: MarketSnapshot, use_html: bool = False
) -> str:
  signals_text = (
      "\n".join(f"  • {s}" for s in decision.triggered_signals)
      if decision.triggered_signals
      else "  • 無風險訊號觸發"
  )
  pct_str = (
      f"{snap.pct_stocks_below_monthly_avg:.1%}"
      if snap.pct_stocks_below_monthly_avg is not None
      else "資料缺失"
  )
  missing_warn = (
      f"\n\n⚠️ 【資料缺失警告】以下欄位本次未取得（不視為安全）：{', '.join(decision.missing_fields)}"
      if decision.missing_fields
      else ""
  )
  oversold = (
      "\n\n🛑 【極端超賣提醒】勿殺在最低點，準備觀察止跌買回訊號。"
      if decision.is_oversold_extreme
      else ""
  )

  if use_html:
    return (
        f"<b>📊 台股風險日報 ({snap.trade_date})</b>\n"
        f"狀態機模式：<b>{decision.mode.value}</b>\n"
        f"風險燈號：<b>{decision.level}</b>（{decision.risk_score} / {decision.max_available_score}）\n"
        f"風險趨勢：<b>{decision.risk_trend}</b>\n"
        f"建議現金比例：<b>{decision.target_cash_ratio:.0%}</b>\n"
        f"操作指令：{decision.action_alert}\n\n"
        f"<b>📌 今日數據摘要：</b>\n"
        f"  • 加權指數：{snap.taiex_close:,.2f} (MA5 {snap.taiex_ma5:,.0f} / MA20 {snap.taiex_ma20:,.0f})\n"
        f"  • 低於月平均價比例 (MTD代理)：{pct_str}\n\n"
        f"<b>🔍 觸發條件：</b>\n{signals_text}{missing_warn}{oversold}"
    )

  return (
      f"📊 台股風險日報 ({snap.trade_date})\n"
      f"狀態機模式：{decision.mode.value}\n"
      f"風險燈號：{decision.level}（{decision.risk_score} / {decision.max_available_score}）\n"
      f"風險趨勢：{decision.risk_trend}\n"
      f"建議現金比例：{decision.target_cash_ratio:.0%}\n"
      f"操作指令：{decision.action_alert}\n\n"
      f"📌 今日數據摘要：\n"
      f"  • 加權指數：{snap.taiex_close:,.2f} (MA5 {snap.taiex_ma5:,.0f} / MA20 {snap.taiex_ma20:,.0f})\n"
      f"  • 低於月平均價比例 (MTD代理)：{pct_str}\n\n"
      f"🔍 觸發條件：\n{signals_text}{missing_warn}{oversold}"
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
      pct_below is not None
      and yf_data["taiex_5d_return"] > 0
      and rising_2d
      and pct_below > 0.50
  )

  margin_rising = (
      margin_ratio is not None
      and state.last_margin_ratio is not None
      and margin_ratio > state.last_margin_ratio
  )

  oi_change = (
      foreign_net_oi - state.last_foreign_futures_net_oi
      if foreign_net_oi is not None
      and state.last_foreign_futures_net_oi is not None
      else None
  )
  # 缺外資期貨資料時不視為轉多；若有前日變化則需「回補 >= 3000 口」或「淨空單 < 25000」
  foreign_turning_bullish = (
      foreign_net_oi is not None
      and (
          foreign_net_oi > -25000
          or (oi_change is not None and oi_change >= 3000)
      )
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
  save_latest_json(snapshot, decision)

  print(format_report(decision, snapshot, use_html=False))
  send_notifications(decision, snapshot)


if __name__ == "__main__":
  main()