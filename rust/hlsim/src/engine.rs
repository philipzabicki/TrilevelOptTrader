//! Single-episode Hyperliquid BTC-PERP simulator.
//!
//! Book model ("l2_trades_v1"): the historical L2 snapshot (top 20 levels per side) is the book state; between
//! snapshots each historical trade removes its volume from the level it printed at and every better level on
//! the same side. Agent liquidity taking removes displayed volume and records it in a per-price depletion
//! ledger, so the same volume is never used twice: later snapshots are shown net of the ledger and historical
//! trades at a depleted price first consume the ledger. Agent resting orders are invisible to history (no
//! market reaction); they fill from historical aggressor volume after the volume ahead in the queue.
//! Units: price ticks of 0.1 USD, size lots of 1e-5 BTC, time ns, money USD.

use std::sync::Arc;

pub const PX_SCALE: f64 = 10.0;
pub const SZ_SCALE: f64 = 100_000.0;

#[inline]
pub fn usd(px: i64) -> f64 {
    px as f64 / PX_SCALE
}
#[inline]
pub fn btc(sz: i64) -> f64 {
    sz as f64 / SZ_SCALE
}

/// Hyperliquid perp price rule: at most 5 significant figures and at most MAX_DECIMALS - szDecimals = 1
/// decimal; integer prices are always valid.
pub fn is_valid_price(px: i64) -> bool {
    if px <= 0 {
        return false;
    }
    if px % 10 == 0 {
        return true;
    }
    let mut digits = 0;
    let mut x = px;
    while x > 0 {
        digits += 1;
        x /= 10;
    }
    digits <= 5
}

/// Smallest valid price increment (ticks) near `px`.
pub fn price_step(px: i64) -> i64 {
    if px >= 100_000 {
        10 // >= 10 000 USD: whole dollars
    } else if px >= 10_000 {
        1 // 1 000 .. 9 999.9 USD: 0.1 USD
    } else {
        1
    }
}

#[derive(Clone)]
pub struct Market {
    pub levels: usize,
    pub snap_t: Vec<i64>,
    pub bid_px: Vec<i64>,
    pub bid_sz: Vec<i64>,
    pub ask_px: Vec<i64>,
    pub ask_sz: Vec<i64>,
    pub tr_t: Vec<i64>,
    pub tr_px: Vec<i64>,
    pub tr_sz: Vec<i64>,
    pub tr_side: Vec<i8>,
    pub tr_tid: Vec<i64>,
    pub mk_t: Vec<i64>,
    pub mark_px: Vec<f64>,
    pub oracle_px: Vec<f64>,
    pub ctx_funding: Vec<f64>,
    pub fund_t: Vec<i64>,
    pub fund_rate: Vec<f64>,
    pub fund_ref_px: Vec<f64>,
    pub taker_rate: f64,
    pub maker_rate: f64,
    pub mmr: f64,
    pub max_leverage: u32,
    pub min_notional: f64,
    /// nominal end of the fragment (ns; 0 = not given). Given only by the continuous evaluation fragments, whose
    /// segment may end after the last snapshot (trades and marks up to the end are in the arrays).
    pub end_ns: i64,
}

impl Market {
    pub fn t_start(&self) -> i64 {
        self.snap_t[0].max(self.mk_t[0])
    }
    pub fn t_end(&self) -> i64 {
        (*self.snap_t.last().unwrap()).max(self.end_ns)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CancelModel {
    /// Displayed-size decreases at the agent's price are cancellations ahead of the agent.
    Front,
    /// Decreases are spread uniformly over the queue (ahead shrinks proportionally).
    Proportional,
    /// Decreases are cancellations behind the agent (ahead shrinks only when above the displayed size).
    Back,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Op {
    Noop = 0,
    CancelAll = 1,
    Close = 2,
    Gtc = 3,
    Alo = 4,
    Ioc = 5,
}

#[derive(Clone, Copy, Debug)]
pub struct ActionDef {
    pub op: Op,
    pub side: i8,
    pub step: i64,
    pub size_frac: f64,
}

/// Calibrated best-level execution (`exec_model = "cal"`): a dense lookup table over
/// (snapshot age bin, distance of the replay's best from the last trade bin, trades since the snapshot bin),
/// built in Python from Tardis BBO calibration days (`trilevel_v1.rl.execmodel`). For a taker order the best
/// opposite level is estimated as replay best + dp steps (or last trade + dp if the replay side is empty), with
/// size floor(shown * ratio) when dp == 0 and the replay shows size there, else `size`. Only that level is
/// calibrated: a part needing deeper levels, a snapshot older than `max_age_ns`, a missing cell or no trade yet
/// is a data limitation (`data_limited`), not an exchange reject.
#[derive(Clone, Debug)]
pub struct ExecCal {
    pub age_edges_ns: Vec<i64>,
    pub d_edges: Vec<i64>,
    pub act_edges: Vec<i64>,
    pub step: i64,
    /// [n_age * n_d * n_act], i32::MIN = no estimate
    pub dp: Vec<i32>,
    /// NaN = no ratio
    pub ratio: Vec<f64>,
    /// -1 = no size
    pub size: Vec<i64>,
    pub max_age_ns: i64,
    /// snapshot age from which the trade-based table is used instead (i64::MAX = never)
    pub switch_age_ns: i64,
    /// trade-based table: best = last trade +/- dp steps, keyed by (did the last trade take this side, age of the
    /// last trade bin); index (took_this_side as usize) * (len(tr_age_edges)+1) + age bin
    pub tr_age_edges_ns: Vec<i64>,
    pub tr_dp: Vec<i32>,
    pub tr_size: Vec<i64>,
    /// calibration group level of each cell (0 = most specific; > 0 = wider group, too few observations)
    pub level: Vec<i32>,
    pub tr_level: Vec<i32>,
    /// part of an order beyond the calibrated best level: false = data limit (episode truncated); true = walk
    /// the replay's levels beyond the estimated best (depth checked on 2026-07-01 only), counted as unverified
    pub beyond_replay_depth: bool,
    /// replay levels beyond the best are used only from a snapshot at most this old at execution (the age range of
    /// the 2026-07-01 depth check); older = archive gap: levels from before the gap never fill missing depth
    pub depth_max_age_ns: i64,
    /// (beyond_best "curve") depth curve per side [buy, sell]: (cumulative notional USD from the best level, marginal
    /// distance in bp from the best) ascending; the missing depth (beyond the usable replay levels, or everything
    /// beyond the estimated best during an archive gap) is filled from it, anchored at the estimated best. Empty =
    /// no curve (replay_depth behaviour: the rest is cancelled as DEPTH_NO_DATA).
    pub depth_curve: [Vec<(f64, f64)>; 2],
}

impl ExecModel {
    /// the best opposite level is an estimate (cal, simple), not the replay book
    pub fn estimated(&self) -> bool {
        !matches!(self, ExecModel::S3)
    }
}

/// Round a price (ticks) to a valid price away from the trader (buy: up, sell: down).
fn round_px_against(raw: f64, side: i8) -> i64 {
    let r = raw.round() as i64;
    let st = price_step(r.max(1));
    if side > 0 { (r + st - 1).div_euclid(st) * st } else { r.div_euclid(st) * st }
}

/// Round a limit price (ticks) to a valid price toward the mark: never more permissive than asked
/// (buy: down, sell: up).
fn round_px_toward(raw: f64, side: i8) -> i64 {
    round_px_against(raw, -side)
}

impl ExecCal {
    pub fn n_age(&self) -> usize {
        self.age_edges_ns.len() + 1
    }
    pub fn n_d(&self) -> usize {
        self.d_edges.len() + 2
    }
    pub fn n_act(&self) -> usize {
        self.act_edges.len() + 1
    }
}

#[derive(Clone, Debug)]
pub enum ExecModel {
    /// Replay book (last S3 snapshot net of historical trades since), all visible levels.
    S3,
    Cal(ExecCal),
    /// Simple IOC baseline: best = last trade +/- half spread; a crossing taker order fills in full (no depth model)
    /// at best +/- slippage, never beyond its limit. Resting orders keep the replay queue model.
    Simple { half_spread_bps: f64, slip_bps: f64 },
    /// Fill-price curve without an order book (`exec_model = "curve"`, user decision 2026-12-12): a crossing taker
    /// order fills in full at last trade * (1 + side * c / 1e4), never beyond its limit, where c (bps) is the
    /// average-price cost of a real development minute drawn per order (deterministic stream from the episode seed)
    /// at the order's notional, interpolated in log10 size on that minute's curve (linear extrapolation beyond the
    /// grid's largest size, the smallest size's value below it). No snapshot is replayed in this mode.
    Curve(Arc<ExecCurve>),
}

/// Real development minutes of `trilevel_v1.rl.fillcurve` (cost in bps vs the last trade, static walk of the S3
/// l2Book snapshot): table[(row * 2 + side) * k + j], side 0 buy / 1 sell, j over `log_sizes` (log10 USD, ascending).
#[derive(Debug)]
pub struct ExecCurve {
    pub log_sizes: Vec<f64>,
    pub rows: usize,
    pub table: Vec<f32>,
}

impl ExecCurve {
    /// Cost (bps, adverse positive) of minute `row` for an order of `side` and `notional` USD.
    pub fn cost(&self, row: usize, side: i8, notional: f64) -> f64 {
        let k = self.log_sizes.len();
        let base = (row * 2 + if side > 0 { 0 } else { 1 }) * k;
        let c = &self.table[base..base + k];
        let x = notional.max(1e-12).log10();
        let ls = &self.log_sizes;
        if x <= ls[0] {
            return c[0] as f64;
        }
        let j = ls.partition_point(|&v| v <= x).clamp(1, k - 1);
        let (x0, x1) = (ls[j - 1], ls[j]);
        let (y0, y1) = (c[j - 1] as f64, c[j] as f64);
        y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    }
}

/// What the policy observes (`policy_input`): the engine's market observation (`Engine`, default) or only the
/// observable state of the own account, position and orders (`Account`), valued at the exchange mark price (market
/// data, identical across execution variants); the action mask then uses the mark too. Simulated bid / ask, S3
/// snapshot age, estimate source and calibration flags stay in the engine and the step diagnostics.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PolicyInput {
    Engine,
    Account,
}

/// Liquidation model (`liquidation_model`).
/// `MarkV1` (default, `mark_v1`): the old simplified rule - the whole position is closed at the mark with a taker
/// fee; the loss is booked through the ordinary booking (it can consume the free balance, equity can go below 0).
/// `TakerBackstopV1` (`taker_backstop_v1`, approximation of Hyperliquid isolated liquidation from local data):
///  1. trigger: account value of the position (isolated margin + uPnL at the mark) below maintenance
///     (|pos| * mark * mmr); open orders are cancelled and SL / TP removed;
///  2. a reduce-only IOC for the whole position goes through the execution model (limit = mark -/+ tpsl_protection);
///     price, size and taker fee of every simulated fill are booked against the isolated collateral only;
///  3. after a partial fill: value and maintenance of the rest are recomputed; value < 2/3 maintenance -> the vault
///     takes the position and its collateral over (`liq_vault`); still below maintenance but above that backstop
///     threshold -> a new market attempt at the next market event that can change the result (a mark update, an S3
///     snapshot or a historical trade; never twice at the same event, so the same displayed depth is not consumed
///     again); back above maintenance -> no further action;
///  4. negative isolated collateral when the position is gone (gap through zero) is settled by a simplified backstop:
///     position and isolated collateral vanish, the free balance outside the position stays, the shortfall is recorded
///     in `bad_debt` (`liq_gap`: approximation of ADL on the agent account's side). Every result enters the account
///     state once, so equity_after - equity_before contains it exactly once.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum LiqModel {
    #[default]
    MarkV1,
    TakerBackstopV1,
}

/// Size of the `Account` policy observation (names in trilevel_v1.rl.env.OBS_NAMES_ACCOUNT).
pub const OBS_ACCOUNT: usize = 19;

/// Source of the calibrated best-level estimate (observation one-hot, StepOut::est_source).
pub mod est_source {
    pub const NONE: u8 = 0;
    pub const SNAPSHOT: u8 = 1;
    pub const TRADE: u8 = 2;
    /// simple IOC baseline (last trade +/- half spread)
    pub const SIMPLE: u8 = 3;
    /// fill-price curve (last trade, no book)
    pub const CURVE: u8 = 4;
}

/// Extra observation block when `exec_model = "cal"`: estimated bid / ask (bps vs the last trade, log1p BTC size),
/// estimate available, source one-hot (snapshot table / trade table), wider calibration group, per side.
pub const OBS_EXEC: usize = 2 * 6;

/// Why an order could not be executed reliably from the data (StepOut::data_limit_reason).
pub mod data_limit {
    pub const NONE: i32 = 0;
    /// last S3 snapshot older than the verified age: long archive gap
    pub const S3_GAP: i32 = 1;
    /// no calibrated estimate for this situation
    pub const UNCALIBRATED: i32 = 2;
    /// the order needs liquidity beyond the calibrated best level
    pub const BEYOND_BEST: i32 = 3;
    /// no historical trade yet
    pub const NO_TRADE: i32 = 4;
}

/// Action set of the order element (`action_set`).
///   * `Limit` (default): noop, cancel all, close, GTC / ALO / IOC x side x price step x size.
///   * `TakerTpsl`: every trade is an aggressive IOC (taker): noop, close, buy / sell x size; the limit (price
///     protection) is set by the execution layer at `ioc_protection` beyond the mark. Two more action elements set,
///     change or cancel a position-bound Market stop loss and take profit (`sl_bps` / `tp_bps`: distance of the trigger
///     from the mark at arrival). No GTC / ALO, no price-step choice.
///   * `TakerTarget`: as `TakerTpsl` (same catalog size, IOC taker execution, leverage and SL / TP elements), but the
///     sized elements choose a signed TARGET position instead of an order: noop = KEEP (hold the current position),
///     close = target 0, buy / sell x size = long / short target of `size_frac` of the largest position reachable on
///     that side now (`target_lots`). The engine sends one IOC for the difference target - current position:
///     reduce-only when it only reduces (partial reduction / close), otherwise a normal order (increase, or a
///     reversal under the same margin rule as `TakerTpsl`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ActionSet {
    Limit,
    TakerTpsl,
    TakerTarget,
}

impl ActionSet {
    /// Taker execution with position-bound SL / TP elements (`TakerTpsl` or `TakerTarget`).
    pub fn is_taker(self) -> bool {
        matches!(self, ActionSet::TakerTpsl | ActionSet::TakerTarget)
    }
}

/// Option of a stop-loss / take-profit action element: 0 = keep, 1 = cancel, 2 + k = set at distance k.
pub mod tpsl_opt {
    pub const KEEP: usize = 0;
    pub const CANCEL: usize = 1;
    pub const SET0: usize = 2;
}

/// How the taker action elements are given (`action_mode`).
///   * `Discrete` (default): indices into the order catalog, `leverages`, and the SL / TP options (keep, cancel,
///     set at `sl_bps[k]` / `tp_bps[k]`).
///   * `Continuous`: order kind (cont_order: noop, close, buy, sell) with a size fraction in [size_frac_min, 1] for
///     buy / sell, an integer target leverage 1 ..= lev_max, and per SL / TP a kind (keep, cancel, set) with a
///     distance in bps from the mark for a set ([sl_bps_min, sl_bps_max] / [tp_bps_min, tp_bps_max]). Both modes run
///     the same execution (`execute_act`); a continuous set is additionally refused (TPSL_PRICE) when the trigger,
///     rounded to the tick away from the mark, is not a positive valid price strictly on the protective side of
///     the mark for the position held after the order element.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ActionMode {
    Discrete,
    Continuous,
}

/// Order kinds of the continuous action mode.
pub mod cont_order {
    pub const NOOP: usize = 0;
    pub const CLOSE: usize = 1;
    pub const BUY: usize = 2;
    pub const SELL: usize = 3;
    pub const N: usize = 4;
}

/// Domain of the continuous action elements (validated per action; inactive values are ignored).
#[derive(Clone, Debug, Default)]
pub struct ContSpec {
    pub lev_max: u32,
    pub size_frac_min: f64,
    pub sl_bps_min: f64,
    pub sl_bps_max: f64,
    pub tp_bps_min: f64,
    pub tp_bps_max: f64,
}

/// Stop-loss / take-profit element of one resolved action.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Tpsl {
    Keep,
    Cancel,
    Set(f64),
}

/// One resolved action (both modes): order element, target leverage, SL, TP.
#[derive(Clone, Copy, Debug)]
pub struct Act {
    pub order: ActionDef,
    pub lev: u32,
    pub sl: Tpsl,
    pub tp: Tpsl,
}

/// Raw continuous action as sent by the caller (kinds + values; values of inactive elements are ignored).
#[derive(Clone, Copy, Debug, Default)]
pub struct ContAction {
    pub kind: usize,
    pub frac: f64,
    pub lev: u32,
    pub sl_kind: usize,
    pub sl_bps: f64,
    pub tp_kind: usize,
    pub tp_bps: f64,
}

/// Extra fields of the `Account` observation in `TakerTpsl` (names in trilevel_v1.rl.env.OBS_NAMES_TPSL).
pub const OBS_TPSL: usize = 6;

/// Position-bound Market trigger (stop loss or take profit). `side` = sign of the position it was set for; the trigger
/// fires on the mark price (long SL: mark <= px, long TP: mark >= px; short: reversed) and then sends a reduce-only
/// IOC for the whole position at that moment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Trigger {
    pub px: i64,
    pub side: i8,
    pub set_t: i64,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub action_set: ActionSet,
    pub action_mode: ActionMode,
    /// (Continuous) domain of the action elements
    pub cont: ContSpec,
    /// (TakerTpsl) price protection of ordinary aggressive IOCs and of the close action: limit = mark * (1 +/- x)
    pub ioc_protection: f64,
    /// (TakerTpsl) price protection of a triggered Market SL / TP (Hyperliquid docs: 10 % slippage tolerance)
    pub tpsl_protection: f64,
    /// (TakerTpsl) trigger distances from the mark at arrival, bps (stop loss: against the position, take profit: with it)
    pub sl_bps: Vec<f64>,
    pub tp_bps: Vec<f64>,
    pub decision_interval_ns: i64,
    pub obs_delay_ns: i64,
    pub action_latency_ns: i64,
    pub episode_len_ns: i64,
    pub warmup_ns: i64,
    pub equity0: f64,
    pub cancel_model: CancelModel,
    pub max_open_orders: usize,
    pub min_equity_terminate: f64,
    pub close_slippage: f64,
    pub obs_levels: usize,
    pub price_steps: Vec<i64>,
    pub size_fracs: Vec<f64>,
    pub leverages: Vec<u32>,
    pub exec: ExecModel,
    pub policy_input: PolicyInput,
    /// false (default, training): an order that hits a data limit truncates the episode at the end of the step.
    /// true (continuous evaluation account): the unexecuted part is reported (`data_limited`, reason, lots) and the
    /// account goes on; the caller counts these action-dependent non-executions.
    pub data_limit_continue: bool,
    /// liquidation model (see `LiqModel`); default the old `MarkV1`
    pub liquidation: LiqModel,
}

impl Config {
    pub fn validate(&self, m: &Market) -> Result<(), String> {
        if self.decision_interval_ns <= 0 || self.episode_len_ns < self.decision_interval_ns {
            return Err("decision interval / episode length".into());
        }
        if self.obs_delay_ns < 0 || self.obs_delay_ns >= self.decision_interval_ns {
            return Err("obs_delay must be in [0, decision_interval)".into());
        }
        if self.action_latency_ns < 0 || self.action_latency_ns >= self.decision_interval_ns {
            return Err("action_latency must be in [0, decision_interval)".into());
        }
        if self.action_mode == ActionMode::Continuous {
            if !self.action_set.is_taker() {
                return Err("action_mode continuous needs action_set taker_tpsl | taker_target".into());
            }
            let c = &self.cont;
            if c.lev_max == 0 || c.lev_max > m.max_leverage {
                return Err(format!("lev_max must be in 1..={}", m.max_leverage));
            }
            if !(c.size_frac_min > 0.0 && c.size_frac_min <= 1.0) {
                return Err("size_frac_min must be in (0, 1]".into());
            }
            for (lo, hi) in [(c.sl_bps_min, c.sl_bps_max), (c.tp_bps_min, c.tp_bps_max)] {
                if !(lo > 0.0 && lo <= hi && hi.is_finite()) {
                    return Err("sl / tp bps range: 0 < min <= max < inf".into());
                }
            }
        } else {
            if self.leverages.is_empty() || self.leverages.iter().any(|&l| l == 0 || l > m.max_leverage) {
                return Err(format!("leverages must be in 1..={}", m.max_leverage));
            }
            if self.size_fracs.iter().any(|&f| !(f > 0.0 && f <= 1.0)) {
                return Err("size_fracs must be in (0, 1]".into());
            }
        }
        if self.obs_levels == 0 || self.obs_levels > m.levels {
            return Err("obs_levels".into());
        }
        if let ExecModel::Cal(c) = &self.exec {
            let n = c.n_age() * c.n_d() * c.n_act();
            if c.dp.len() != n || c.ratio.len() != n || c.size.len() != n || c.step <= 0 {
                return Err("exec_model cal: table size".into());
            }
            let nt = 2 * (c.tr_age_edges_ns.len() + 1);
            if c.switch_age_ns != i64::MAX && (c.tr_dp.len() != nt || c.tr_size.len() != nt) {
                return Err("exec_model cal: trade table size".into());
            }
        }
        if let ExecModel::Curve(c) = &self.exec {
            let k = c.log_sizes.len();
            if k < 2 || c.rows == 0 || c.table.len() != c.rows * 2 * k
                || c.log_sizes.windows(2).any(|w| !(w[1] > w[0])) || c.table.iter().any(|v| !v.is_finite()) {
                return Err("exec_model curve: log_sizes ascending (>= 2), table rows * 2 * k finite values".into());
            }
        }
        if let ExecModel::Simple { half_spread_bps, slip_bps } = self.exec {
            if !(half_spread_bps >= 0.0 && slip_bps >= 0.0) {
                return Err("exec_model simple: half_spread_bps and slip_bps must be >= 0".into());
            }
        }
        if self.action_set.is_taker() {
            if self.policy_input != PolicyInput::Account {
                return Err("action_set taker_tpsl needs policy_input account".into());
            }
            if !(self.ioc_protection > 0.0 && self.ioc_protection < 1.0)
                || !(self.tpsl_protection > 0.0 && self.tpsl_protection < 1.0) {
                return Err("ioc_protection / tpsl_protection must be in (0, 1)".into());
            }
            // the (0, 5000) bps grid limit belongs to the discrete mode only (continuous: ContSpec ranges)
            if self.action_mode == ActionMode::Discrete && (self.sl_bps.is_empty() || self.tp_bps.is_empty()
                || self.sl_bps.iter().chain(self.tp_bps.iter()).any(|&d| !(d > 0.0 && d < 5000.0))) {
                return Err("sl_bps / tp_bps: non-empty, each in (0, 5000)".into());
            }
        }
        let span = m.t_end() - m.t_start();
        if self.warmup_ns + self.episode_len_ns >= span {
            return Err("fragment shorter than warmup + episode".into());
        }
        Ok(())
    }

    /// Order element of the action. The leverage element is separate: an index into `leverages` (target
    /// leverage, applied with Hyperliquid `updateLeverage` semantics before the order; see `update_leverage`).
    /// Size of the stop-loss / take-profit action elements (0 when the action set has none).
    pub fn n_sl(&self) -> usize {
        if !self.action_set.is_taker() { 0 } else if self.action_mode == ActionMode::Continuous { tpsl_opt::SET0 + 1 }
        else { tpsl_opt::SET0 + self.sl_bps.len() }
    }
    pub fn n_tp(&self) -> usize {
        if !self.action_set.is_taker() { 0 } else if self.action_mode == ActionMode::Continuous { tpsl_opt::SET0 + 1 }
        else { tpsl_opt::SET0 + self.tp_bps.len() }
    }
    /// Size of the leverage element (discrete: `leverages`; continuous: 1 ..= lev_max).
    pub fn n_lev(&self) -> usize {
        if self.action_mode == ActionMode::Continuous { self.cont.lev_max as usize } else { self.leverages.len() }
    }
    /// Domain check of one continuous action: kind, leverage, and the values of the active elements only (a size for
    /// buy / sell, a distance for a set). Values outside the domain are a caller error, not an exchange reject.
    pub fn check_cont(&self, a: &ContAction) -> Result<(), String> {
        let c = &self.cont;
        if a.kind >= cont_order::N || a.sl_kind > tpsl_opt::SET0 || a.tp_kind > tpsl_opt::SET0 {
            return Err("continuous action kind out of range".into());
        }
        if a.lev == 0 || a.lev > c.lev_max {
            return Err(format!("leverage {} outside 1..={}", a.lev, c.lev_max));
        }
        if (a.kind == cont_order::BUY || a.kind == cont_order::SELL) && !(a.frac >= c.size_frac_min && a.frac <= 1.0) {
            return Err(format!("size fraction {} outside [{}, 1]", a.frac, c.size_frac_min));
        }
        if a.sl_kind == tpsl_opt::SET0 && !(a.sl_bps >= c.sl_bps_min && a.sl_bps <= c.sl_bps_max) {
            return Err(format!("stop-loss distance {} bps outside [{}, {}]", a.sl_bps, c.sl_bps_min, c.sl_bps_max));
        }
        if a.tp_kind == tpsl_opt::SET0 && !(a.tp_bps >= c.tp_bps_min && a.tp_bps <= c.tp_bps_max) {
            return Err(format!("take-profit distance {} bps outside [{}, {}]", a.tp_bps, c.tp_bps_min, c.tp_bps_max));
        }
        Ok(())
    }

    /// Leverage of option `j` of the leverage element; option 0 is the leverage after reset.
    pub fn lev_of(&self, j: usize) -> u32 {
        if self.action_mode == ActionMode::Continuous { j as u32 + 1 } else { self.leverages[j] }
    }

    pub fn catalog(&self) -> Vec<ActionDef> {
        if self.action_mode == ActionMode::Continuous {
            // cont_order kinds; the size fraction of buy / sell comes with each action
            return vec![
                ActionDef { op: Op::Noop, side: 0, step: 0, size_frac: 0.0 },
                ActionDef { op: Op::Close, side: 0, step: 0, size_frac: 0.0 },
                ActionDef { op: Op::Ioc, side: 1, step: 0, size_frac: 0.0 },
                ActionDef { op: Op::Ioc, side: -1, step: 0, size_frac: 0.0 },
            ];
        }
        if self.action_set.is_taker() {
            let mut v = vec![
                ActionDef { op: Op::Noop, side: 0, step: 0, size_frac: 0.0 },
                ActionDef { op: Op::Close, side: 0, step: 0, size_frac: 0.0 },
            ];
            for side in [1i8, -1i8] {
                for &size_frac in &self.size_fracs {
                    v.push(ActionDef { op: Op::Ioc, side, step: 0, size_frac });
                }
            }
            return v;
        }
        let mut v = vec![
            ActionDef { op: Op::Noop, side: 0, step: 0, size_frac: 0.0 },
            ActionDef { op: Op::CancelAll, side: 0, step: 0, size_frac: 0.0 },
            ActionDef { op: Op::Close, side: 0, step: 0, size_frac: 0.0 },
        ];
        for op in [Op::Gtc, Op::Alo, Op::Ioc] {
            for side in [1i8, -1i8] {
                for &step in &self.price_steps {
                    for &size_frac in &self.size_fracs {
                        v.push(ActionDef { op, side, step, size_frac });
                    }
                }
            }
        }
        v
    }
}

pub mod reject {
    pub const NONE: i32 = 0;
    pub const PRICE_TICK: i32 = 1;
    pub const SIZE_ZERO: i32 = 2;
    pub const MIN_NOTIONAL: i32 = 3;
    pub const MARGIN: i32 = 4;
    pub const ALO_CROSS: i32 = 5;
    pub const NO_BOOK: i32 = 6;
    pub const MAX_ORDERS: i32 = 7;
    pub const LEVERAGE_LOCKED: i32 = 8; // legacy (engine before 2026-11-24); no longer produced
    pub const NO_POSITION: i32 = 9;
    pub const IOC_NO_FILL: i32 = 10;
    /// Leverage decrease with an open position / resting orders needs more margin than the free balance.
    pub const LEVERAGE_MARGIN: i32 = 11;
    /// (continuous SL / TP set) the trigger rounded to the tick is not a positive valid price strictly on the
    /// protective side of the mark for the position held after the order element
    pub const TPSL_PRICE: i32 = 12;
}

/// Outcome of the order element of one action (StepOut::act_status).
pub mod act_status {
    pub const NONE: i32 = 0; // no order (noop / cancel)
    pub const FULL: i32 = 1; // immediate part filled completely
    pub const PARTIAL: i32 = 2; // IOC: part filled, the rest expired
    pub const NO_FILL: i32 = 3; // IOC: nothing filled
    pub const REJECT: i32 = 4; // refused before reaching the book (code in last_reject)
    pub const RESTED: i32 = 5; // GTC / ALO: (remaining part) resting on the book
}

/// Why an IOC was not filled completely (StepOut::act_reason).
pub mod short_reason {
    pub const NONE: i32 = 0;
    /// (cal) the rest could not be executed reliably from the data: see StepOut::data_limit_reason
    pub const DATA_LIMIT: i32 = 3;
    /// (cal, replay_depth) the rest beyond the best level was cancelled: no depth data within the limit
    pub const DEPTH_NO_DATA: i32 = 4;
    /// A visible level beyond the limit price exists: the book genuinely does not allow more at this limit.
    pub const BOOK_LIMIT: i32 = 1;
    /// The visible levels ran out before the limit price (or the side was empty): liquidity there is unknown
    /// to the replay (outside the recorded depth or eaten by trades since the snapshot), not known to be absent.
    pub const NO_DATA: i32 = 2;
}

pub mod ev {
    pub const PLACE: i32 = 0;
    pub const REJECT: i32 = 1;
    pub const CANCEL: i32 = 2;
    pub const FILL: i32 = 3;
    pub const FUNDING: i32 = 4;
    pub const LIQUIDATION: i32 = 5;
    pub const IOC_EXPIRE: i32 = 6; // code = short_reason
    pub const LEVERAGE: i32 = 7; // sz = old leverage, code = new leverage
    /// stop loss / take profit triggered: px = trigger price, sz = position lots, code = 0 SL / 1 TP,
    /// fee field = mark at the trigger (USD)
    pub const TRIGGER: i32 = 8;
    /// SL / TP set or changed: px = trigger price, code = 0 SL / 1 TP
    pub const TPSL_SET: i32 = 9;
    /// SL / TP cancelled: code = 10 * (0 SL / 1 TP) + reason (tpsl_cancel)
    pub const TPSL_CANCEL: i32 = 10;
    /// (TakerBackstopV1) liquidation outcome without a book fill: code = liq_outcome, px = mark (ticks),
    /// sz = position lots, fee field = value (vault) / shortfall (gap) in USD
    pub const LIQ_SETTLE: i32 = 11;
}

/// (TakerBackstopV1) liquidation outcomes in the trace (`ev::LIQ_SETTLE` code; book fills are FILL events with
/// fill_kind::LIQUIDATION).
pub mod liq_outcome {
    /// liquidation started (market attempt sent), sz = position lots
    pub const ATTEMPT: i32 = 1;
    /// vault took the rest of the position and its collateral over
    pub const VAULT: i32 = 2;
    /// gap through zero settled by the simplified backstop (ADL approximation on the agent account's side)
    pub const GAP_ADL_APPROX: i32 = 3;
    /// position back above maintenance while a retry was pending: liquidation stopped
    pub const RECOVERED: i32 = 4;
}

/// Why a stop loss / take profit was removed without firing.
pub mod tpsl_cancel {
    /// agent cancel action
    pub const AGENT: i32 = 1;
    /// position closed (fully reduced) or reversed: position-bound triggers lapse (ASSUMED Hyperliquid behaviour)
    pub const POSITION_GONE: i32 = 2;
    /// liquidation
    pub const LIQUIDATION: i32 = 3;
}

/// Why a book state was recorded in the trace.
pub mod frame {
    pub const SNAPSHOT: u8 = 0;
    pub const DECISION: u8 = 1;
    pub const TRADE: u8 = 2;
    pub const ACTION: u8 = 3;
}

pub mod fill_kind {
    pub const TAKER: i32 = 0;
    pub const MAKER_QUEUE: i32 = 1;
    pub const MAKER_TRADE_THROUGH: i32 = 2;
    pub const MAKER_SNAPSHOT_CROSS: i32 = 3;
    pub const LIQUIDATION: i32 = 4;
}

#[derive(Clone, Debug)]
pub struct Order {
    pub oid: u64,
    pub side: i8,
    pub px: i64,
    pub orig: i64,
    pub remaining: i64,
    pub queue_ahead: i64,
    pub last_level_sz: i64,
    pub reserved: f64,
    pub lev: u32,
    pub reduce_only: bool,
    pub placed_t: i64,
}

#[derive(Clone, Debug, Default)]
pub struct Account {
    pub balance: f64,
    pub reserved: f64,
    pub pos: i64,
    pub entry: f64,
    pub margin: f64,
    pub lev: u32,
}

impl Account {
    pub fn upnl(&self, mark: f64) -> f64 {
        if self.pos == 0 {
            0.0
        } else {
            btc(self.pos) * (mark - self.entry)
        }
    }
    pub fn equity(&self, mark: f64) -> f64 {
        self.balance + self.margin + self.upnl(mark)
    }
    pub fn free(&self) -> f64 {
        self.balance - self.reserved
    }
}

/// Per-step accumulators returned to Python; `*_before` captured at the decision, `*_after` at the next one.
#[derive(Clone, Debug, Default)]
pub struct StepOut {
    pub t_before: i64,
    pub t_after: i64,
    pub equity_before: f64,
    pub equity_after: f64,
    pub balance_before: f64,
    pub balance_after: f64,
    pub margin_before: f64,
    pub margin_after: f64,
    pub upnl_before: f64,
    pub upnl_after: f64,
    pub mark_before: f64,
    pub mark_after: f64,
    pub pos_before: i64,
    pub pos_after: i64,
    pub realized: f64,
    pub fees: f64,
    pub funding: f64,
    pub turnover: f64,
    pub n_fills: i32,
    pub n_maker_fills: i32,
    pub n_taker_fills: i32,
    pub n_rejects: i32,
    pub last_reject: i32,
    pub liquidated: bool,
    pub bad_debt: f64,
    pub terminated: bool,
    pub truncated: bool,
    pub snapshot_age_s: f64,
    /// leverage element: target differed from the current leverage and was applied / refused (reject code)
    pub lev_changed: bool,
    pub lev_reject: i32,
    /// order element: requested lots (after the reduce-only clip), immediately filled lots and notional (USD)
    pub act_req_lots: i64,
    pub act_fill_lots: i64,
    pub act_fill_notional: f64,
    pub act_status: i32,
    pub act_reason: i32,
    /// (cal) the order hit a data limitation; the episode is truncated at the end of this step
    pub data_limited: bool,
    pub data_limit_reason: i32,
    pub data_limit_lots: i64,
    /// (cal) estimated best opposite level used by the taker part (0 = none)
    pub est_px: i64,
    pub est_sz: i64,
    /// (cal) the estimate came from a wider calibration group (too few observations in the specific cell)
    pub est_wide: bool,
    /// (cal, beyond_replay_depth) lots filled from replay levels beyond the calibrated best (unverified depth)
    pub unverified_lots: i64,
    /// (cal, beyond_best "curve") lots filled from the estimated depth curve
    pub curve_lots: i64,
    /// (cal, beyond_replay_depth) IOC part cancelled because no deeper level was known within the limit
    /// (no depth data): not executed, the episode continues
    pub depth_missing_lots: i64,
    /// (cal) source of the estimate used by the taker part (est_source)
    pub est_source: i32,
    /// (cal) age of the last S3 snapshot when the order arrived
    pub arrival_snapshot_age_s: f64,
    /// (cal, replay_depth) the replay levels were too old to be used as depth (archive gap)
    pub depth_stale: bool,
    /// PnL decomposition (USD): sum over fills of signed qty * (mark at the fill - fill price) (execution price
    /// vs mark), its maker part, maker fees, and the mark move of the held position (sum pos * dmark at every
    /// mark update). equity_after - equity_before = pnl_move + exec_vs_mark - fees + funding + bad_debt.
    pub exec_vs_mark: f64,
    pub exec_vs_mark_maker: f64,
    pub fees_maker: f64,
    pub pnl_move: f64,
    /// order element: requested notional (USD at the limit) and whether it was a non-reduce-only order against the
    /// position larger than it (reversal; margin checked by the assumed rule: new side vs free before the close)
    pub act_req_notional: f64,
    pub act_reversal: bool,
    /// (TakerTpsl) SL / TP action elements: set (or changed), cancelled, refused (reject code: NO_POSITION)
    pub sl_set: bool,
    pub sl_cancel: bool,
    pub sl_reject: i32,
    pub tp_set: bool,
    pub tp_cancel: bool,
    pub tp_reject: i32,
    /// triggers fired in this step, trigger price (ticks), mark that crossed it (USD), position lots at the trigger,
    /// filled lots and notional (USD) of the reduce-only IOC, outcome (act_status) of the last trigger of that kind
    pub sl_n: i32,
    pub sl_trig_px: i64,
    pub sl_trig_mark: f64,
    /// time (ns) of the last trigger of that kind in the step (the mark update that crossed it)
    pub sl_trig_t: i64,
    pub tp_trig_t: i64,
    pub sl_req_lots: i64,
    pub sl_fill_lots: i64,
    pub sl_fill_notional: f64,
    pub sl_status: i32,
    pub tp_n: i32,
    pub tp_trig_px: i64,
    pub tp_trig_mark: f64,
    pub tp_req_lots: i64,
    pub tp_fill_lots: i64,
    pub tp_fill_notional: f64,
    pub tp_status: i32,
    /// triggers removed because the position was closed / reversed / liquidated
    pub tpsl_auto_cancel: i32,
    /// sign of the position each fired trigger was protecting (last trigger of that kind in the step)
    pub sl_pos_side: i32,
    pub tp_pos_side: i32,
    /// active triggers at the end of the step
    pub sl_active: bool,
    pub tp_active: bool,
    /// fees and turnover (USD) by source: fills of SL / TP reduce-only IOCs and liquidations (the rest of
    /// `fees` / `turnover` comes from the agent's order element); leverage of the account at the end of the step
    pub fees_tpsl: f64,
    pub turnover_tpsl: f64,
    pub fees_liq: f64,
    pub turnover_liq: f64,
    pub lev_after: u32,
    /// position (lots) just before and just after the order element executed (after the action latency; SL / TP
    /// triggers between the decision and the arrival are already in `pos_act_before`)
    pub pos_act_before: i64,
    pub pos_act_after: i64,
    /// stop-loss trigger price (USD, 0 = none) just before and just after the SL element was applied at arrival,
    /// and at the end of the step; `sl_block`: 0, or the SL element was refused under `sl_tighten_only`
    /// (1 = a set that would move the stop away from the mark, 2 = a cancel)
    pub sl_px_pre: f64,
    pub sl_px_post: f64,
    pub sl_px_end: f64,
    pub sl_block: i32,
    /// take-profit trigger price (USD, 0 = none) at the end of the step; SL / TP trigger prices (USD) set by this
    /// step's elements (0 = no set)
    pub tp_px_end: f64,
    pub sl_px_set: f64,
    pub tp_px_set: f64,
    /// (TakerBackstopV1) liquidation outcomes in the step: market attempts, simulated book fills of the liquidation
    /// IOCs (count, lots, notional USD), vault takeovers (count, collateral surrendered = max(0, value) USD, with
    /// value = isolated margin + uPnL at the takeover) and gap settlements (count; the shortfall is in `bad_debt`;
    /// approximation of ADL on the agent account's side). `liq_transfer` = equity effect of the vault takeovers
    /// (= -collateral surrendered); equity_after - equity_before = pnl_move + exec_vs_mark - fees + funding + bad_debt
    /// + liq_transfer. `liq_pending`: still below maintenance and waiting for a new market event at the end of the step.
    pub liq_attempts: i32,
    pub liq_market_fills: i32,
    pub liq_market_lots: i64,
    pub liq_market_notional: f64,
    pub liq_vault: i32,
    pub liq_vault_collateral: f64,
    pub liq_gap: i32,
    pub liq_transfer: f64,
    pub liq_pending: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Trace {
    // events
    pub e_t: Vec<i64>,
    pub e_kind: Vec<i32>,
    pub e_oid: Vec<i64>,
    pub e_side: Vec<i8>,
    pub e_px: Vec<i64>,
    pub e_sz: Vec<i64>,
    pub e_queue_ahead: Vec<i64>,
    pub e_fee: Vec<f64>,
    pub e_fill_kind: Vec<i32>,
    pub e_code: Vec<i32>,
    pub e_hist_tid: Vec<i64>,
    pub e_step: Vec<i32>,
    // book states: after every processed snapshot, historical trade and agent action, and at every decision
    pub b_t: Vec<i64>,
    pub b_is_decision: Vec<bool>,
    pub b_kind: Vec<u8>, // frame::SNAPSHOT / DECISION / TRADE / ACTION
    pub b_mark: Vec<f64>,
    pub b_pos: Vec<i64>,
    pub b_entry: Vec<f64>,
    pub b_equity: Vec<f64>,
    pub b_balance: Vec<f64>,
    pub b_margin: Vec<f64>,
    pub b_lev: Vec<u32>,
    // resting agent orders at every book state (row index into the book states)
    pub o_row: Vec<u32>,
    pub o_oid: Vec<i64>,
    pub o_side: Vec<i8>,
    pub o_px: Vec<i64>,
    pub o_remaining: Vec<i64>,
    pub o_queue_ahead: Vec<i64>,
    pub b_bid_px: Vec<i64>,
    pub b_bid_sz: Vec<i64>,
    pub b_ask_px: Vec<i64>,
    pub b_ask_sz: Vec<i64>,
    // decisions
    pub d_t: Vec<i64>,
    pub d_action: Vec<i64>,
    pub d_lev: Vec<u32>,
    pub d_obs_t: Vec<i64>,
}

#[derive(Clone)]
pub struct Episode {
    pub m: Arc<Market>,
    pub cfg: Arc<Config>,
    pub catalog: Arc<Vec<ActionDef>>,
    pub seed: u64,
    /// (curve) per-order draw stream, set from `seed` at every `seek`
    exec_rng: u64,
    pub t: i64,
    pub t0: i64,
    pub t_end: i64,
    pub t_decision: i64,
    pub step_idx: i32,
    i_snap: usize,
    i_tr: usize,
    i_mk: usize,
    i_fund: usize,
    pub bids: Vec<(i64, i64)>,
    pub asks: Vec<(i64, i64)>,
    pub last_snap_t: i64,
    pub n_tr_snap: i64,
    pub dep_bid: Vec<(i64, i64)>,
    pub dep_ask: Vec<(i64, i64)>,
    pub orders: Vec<Order>,
    next_oid: u64,
    pub acct: Account,
    /// (TakerTpsl) active position-bound triggers
    pub sl: Option<Trigger>,
    pub tp: Option<Trigger>,
    /// triggers fired since the last observation (SL, TP)
    pub fired_since_obs: [u32; 2],
    /// diagnostic switch (default off, kept by reset / seek): an existing stop loss may not be moved away from the
    /// mark nor cancelled by the SL element (long: the trigger may only rise, short: only fall); a set without an
    /// existing stop and the TP element work as usual
    pub sl_tighten_only: bool,
    /// a trigger's reduce-only IOC is being executed (fees / turnover attributed to SL / TP)
    pub in_trigger: bool,
    /// (TakerBackstopV1) state: a liquidation IOC is executing; an order walk / historical event is being processed
    /// (a liquidation check is deferred to its end); a deferred check is due; still below maintenance after an
    /// attempt; event counters (mark, snapshot, trade) at the last market attempt
    pub in_liq: bool,
    in_walk: bool,
    in_event: bool,
    liq_needed: bool,
    pub liq_pending: bool,
    liq_ev: (usize, usize, usize),
    pub mark: f64,
    pub oracle: f64,
    pub ctx_funding: f64,
    flow_buy: i64,
    flow_sell: i64,
    flow_n: i64,
    flow_notional: f64,
    pub ref_mid: f64,
    pub done: bool,
    pub out: StepOut,
    pub trace: Option<Trace>,
    /// [from, to) ns: book states are recorded only inside this window (default: everything; kept by reset / seek)
    pub trace_book_window: (i64, i64),
    /// Lazy book inside `process_until` (the same states as loading every snapshot): with no resting order, no
    /// trace and no liquidation flag the book is needed only at ctx / funding events and at the end of the call,
    /// so a snapshot only updates the depletion ledger and is remembered; the book is rebuilt from the last such
    /// snapshot, the ledger as it was right after it, and the book effects of the trades since (index, ledger
    /// amount `d`). Always empty outside `process_until`.
    pend_snap: Option<usize>,
    pend_dep_bid: Vec<(i64, i64)>,
    pend_dep_ask: Vec<(i64, i64)>,
    pend_tr: Vec<(usize, i64)>,
}

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn upper_bound(v: &[i64], x: i64) -> usize {
    v.partition_point(|&a| a <= x)
}

pub const OBS_FIXED: usize = 32;

impl Episode {
    pub fn new(m: Arc<Market>, cfg: Arc<Config>, catalog: Arc<Vec<ActionDef>>, trace: bool) -> Self {
        Episode {
            m,
            cfg,
            catalog,
            seed: 0,
            exec_rng: 0,
            t: 0,
            t0: 0,
            t_end: 0,
            t_decision: 0,
            step_idx: 0,
            i_snap: 0,
            i_tr: 0,
            i_mk: 0,
            i_fund: 0,
            bids: Vec::with_capacity(32),
            asks: Vec::with_capacity(32),
            last_snap_t: 0,
            n_tr_snap: 0,
            dep_bid: Vec::new(),
            dep_ask: Vec::new(),
            orders: Vec::new(),
            next_oid: 1,
            acct: Account::default(),
            sl: None,
            tp: None,
            fired_since_obs: [0, 0],
            sl_tighten_only: false,
            in_trigger: false,
            in_liq: false,
            in_walk: false,
            in_event: false,
            liq_needed: false,
            liq_pending: false,
            liq_ev: (0, 0, 0),
            mark: 0.0,
            oracle: 0.0,
            ctx_funding: 0.0,
            flow_buy: 0,
            flow_sell: 0,
            flow_n: 0,
            flow_notional: 0.0,
            ref_mid: 0.0,
            done: false,
            out: StepOut::default(),
            trace: if trace { Some(Trace::default()) } else { None },
            trace_book_window: (i64::MIN, i64::MAX),
            pend_snap: None,
            pend_dep_bid: Vec::new(),
            pend_dep_ask: Vec::new(),
            pend_tr: Vec::new(),
        }
    }

    /// Borrow the shared market without touching the Arc refcount. Cloning the Arc in hot paths made every
    /// worker thread write the same atomic counter (cache-line contention: more threads were slower).
    /// Sound because `self.m` is set only in `new` and outlives every method call.
    #[inline]
    fn market(&self) -> &'static Market {
        unsafe { &*Arc::as_ptr(&self.m) }
    }
    #[inline]
    fn config(&self) -> &'static Config {
        unsafe { &*Arc::as_ptr(&self.cfg) }
    }
    fn obs_dim_base(cfg: &Config) -> usize {
        if cfg.policy_input == PolicyInput::Account {
            return OBS_ACCOUNT;
        }
        OBS_FIXED + 4 * cfg.obs_levels + if cfg.exec.estimated() { OBS_EXEC } else { 0 }
    }
    pub fn obs_dim(cfg: &Config) -> usize {
        Self::obs_dim_base(cfg) + if cfg.action_set.is_taker() { OBS_TPSL } else { 0 }
    }

    /// Deterministic start from the seed: decision grid aligned to the decision interval.
    pub fn reset(&mut self, seed: u64) {
        let m = self.market();
        let c = self.config();
        self.seed = seed;
        let mut st = seed;
        let lo = m.t_start() + c.warmup_ns;
        let hi = m.t_end() - c.episode_len_ns;
        let iv = c.decision_interval_ns;
        let first = (lo + iv - 1).div_euclid(iv);
        let last = hi.div_euclid(iv);
        let n = (last - first + 1).max(1) as u64;
        let k = (splitmix(&mut st) % n) as i64;
        self.seek((first + k) * iv);
    }

    /// Start an episode with its first decision at `t0` (used by `reset` and by tests).
    pub fn seek(&mut self, t0: i64) {
        let m = self.market();
        let c = self.config();
        self.t0 = t0;
        self.t_end = self.t0 + c.episode_len_ns;
        self.t_decision = self.t0;
        self.step_idx = 0;
        self.pend_snap = None;
        self.pend_tr.clear();
        self.orders.clear();
        self.dep_bid.clear();
        self.dep_ask.clear();
        self.next_oid = 1;
        self.acct = Account { balance: c.equity0, lev: c.lev_of(0), ..Default::default() };
        self.sl = None;
        self.tp = None;
        self.fired_since_obs = [0, 0];
        self.done = false;
        self.in_liq = false;
        self.in_walk = false;
        self.in_event = false;
        self.liq_needed = false;
        self.liq_pending = false;
        self.liq_ev = (0, 0, 0);
        self.out = StepOut::default();
        if let Some(tr) = self.trace.as_mut() {
            *tr = Trace::default();
        }
        let mut st = self.seed ^ 0xD1B5_4A32_D192_ED03;
        self.exec_rng = splitmix(&mut st);
        let t_obs = self.t0 - c.obs_delay_ns;
        if self.no_book() {
            // no order book: state as of t0 - obs_delay from the last mark / funding / trades at or before it
            self.bids.clear();
            self.asks.clear();
            self.i_snap = m.snap_t.len();
            self.last_snap_t = t_obs;
            self.i_tr = upper_bound(&m.tr_t, t_obs);
            let k = upper_bound(&m.mk_t, t_obs);
            assert!(k > 0, "no mark before episode start");
            self.i_mk = k - 1;
            self.apply_ctx(self.i_mk);
            self.i_mk += 1;
            self.i_fund = upper_bound(&m.fund_t, t_obs);
            self.t = t_obs;
            self.ref_mid = self.mid();
            self.reset_flow();
            return;
        }
        // seek: state as of t0 - obs_delay (last snapshot / ctx at or before it)
        let s = upper_bound(&m.snap_t, t_obs);
        assert!(s > 0, "no snapshot before episode start");
        self.i_snap = s - 1;
        self.i_tr = upper_bound(&m.tr_t, m.snap_t[self.i_snap]);
        let k = upper_bound(&m.mk_t, m.snap_t[self.i_snap]);
        assert!(k > 0, "no mark before episode start");
        self.i_mk = k - 1;
        self.apply_ctx(self.i_mk);
        self.i_mk += 1;
        self.i_fund = upper_bound(&m.fund_t, m.snap_t[self.i_snap]);
        self.t = m.snap_t[self.i_snap];
        self.load_snapshot(self.i_snap);
        self.i_snap += 1;
        self.process_until(t_obs);
        self.ref_mid = self.mid();
        self.reset_flow();
    }

    /// Validation helper: book = snapshot k exactly (no ledger, no orders).
    pub fn seek_snapshot(&mut self, k: usize) {
        self.pend_snap = None;
        self.pend_tr.clear();
        self.orders.clear();
        self.dep_bid.clear();
        self.dep_ask.clear();
        self.load_snapshot(k);
        self.t = self.m.snap_t[k];
    }

    /// Validation helper: apply one historical trade to the book with the engine rule.
    pub fn apply_trade_for_validation(&mut self, k: usize) {
        self.on_trade(k);
    }
    /// Diagnostics: (liquidation check deferred, still below maintenance after an attempt).
    pub fn liq_flags(&self) -> (bool, bool) {
        (self.liq_needed, self.liq_pending)
    }

    fn reset_flow(&mut self) {
        self.flow_buy = 0;
        self.flow_sell = 0;
        self.flow_n = 0;
        self.flow_notional = 0.0;
    }

    /// No order book is replayed (exec_model curve).
    #[inline]
    pub fn no_book(&self) -> bool {
        matches!(self.config().exec, ExecModel::Curve(_))
    }

    pub fn best_bid(&self) -> Option<i64> {
        self.bids.first().map(|x| x.0)
    }
    pub fn best_ask(&self) -> Option<i64> {
        self.asks.first().map(|x| x.0)
    }
    pub fn mid(&self) -> f64 {
        match (self.best_bid(), self.best_ask()) {
            (Some(b), Some(a)) => 0.5 * (usd(a) + usd(b)),
            (Some(b), None) => usd(b),
            (None, Some(a)) => usd(a),
            _ => self.mark,
        }
    }

    /// (cal) Estimated best opposite level (price, size) for an order of `side` (+1 buy: asks), from the replay
    /// state and the calibration table; Err(data_limit reason) when the data do not support an estimate.
    pub fn est_top(&self, side: i8) -> Result<(i64, i64), i32> {
        self.est_top_ext(side).map(|x| (x.0, x.1))
    }

    /// As `est_top`, plus whether the estimate comes from a wider calibration group (few observations) and its
    /// source (est_source::SNAPSHOT: calibrated replay best; est_source::TRADE: last-trade table).
    pub fn est_top_ext(&self, side: i8) -> Result<(i64, i64, bool, u8), i32> {
        if let ExecModel::Curve(_) = self.config().exec {
            if self.i_tr == 0 {
                return Err(data_limit::NO_TRADE);
            }
            return Ok((self.market().tr_px[self.i_tr - 1], 0, false, est_source::CURVE));
        }
        if let ExecModel::Simple { half_spread_bps, .. } = self.config().exec {
            if self.i_tr == 0 {
                return Err(data_limit::NO_TRADE);
            }
            let lt = self.market().tr_px[self.i_tr - 1] as f64;
            let px = round_px_against(lt * (1.0 + side as f64 * half_spread_bps * 1e-4), side);
            // no size model: the replay's visible size at its best (engine observation only)
            let sz = if side > 0 { self.asks.first() } else { self.bids.first() }.map(|x| x.1).unwrap_or(0);
            return Ok((px, sz, false, est_source::SIMPLE));
        }
        let ExecModel::Cal(c) = &self.config().exec else {
            let b = if side > 0 { self.asks.first() } else { self.bids.first() };
            return b.map(|x| (x.0, x.1, false, est_source::SNAPSHOT)).ok_or(data_limit::UNCALIBRATED);
        };
        let m = self.market();
        let age = self.t - self.last_snap_t;
        if age > c.max_age_ns {
            return Err(data_limit::S3_GAP);
        }
        if self.i_tr == 0 {
            return Err(data_limit::NO_TRADE);
        }
        let lt = m.tr_px[self.i_tr - 1];
        if age >= c.switch_age_ns {
            // trade-based estimate: the snapshot is not used
            let took = (m.tr_side[self.i_tr - 1] > 0) == (side > 0);
            let lta = self.t - m.tr_t[self.i_tr - 1];
            let idx = (took as usize) * (c.tr_age_edges_ns.len() + 1) + c.tr_age_edges_ns.partition_point(|&e| e <= lta);
            let dp = c.tr_dp[idx];
            if dp == i32::MIN || c.tr_size[idx] < 0 {
                return Err(data_limit::UNCALIBRATED);
            }
            let px = if side > 0 { lt + dp as i64 * c.step } else { lt - dp as i64 * c.step };
            if px <= 0 {
                return Err(data_limit::UNCALIBRATED);
            }
            let wide = c.tr_level.get(idx).map(|&l| l > 0).unwrap_or(false);
            return Ok((px, c.tr_size[idx], wide, est_source::TRADE));
        }
        let lvl = if side > 0 { self.asks.first() } else { self.bids.first() };
        let (p0, s0, d_b) = match lvl {
            None => (lt, 0i64, c.d_edges.len() + 1),
            Some(&(p, sz)) => {
                let d = if side > 0 { (p - lt).div_euclid(c.step) } else { (lt - p).div_euclid(c.step) };
                let db = if d < 0 { 0 } else { c.d_edges.partition_point(|&e| e <= d) };
                (p, sz, db)
            }
        };
        let age_b = c.age_edges_ns.partition_point(|&e| e <= age);
        let act_b = c.act_edges.partition_point(|&e| e <= self.n_tr_snap);
        let idx = (age_b * c.n_d() + d_b) * c.n_act() + act_b;
        let dp = c.dp[idx];
        if dp == i32::MIN {
            return Err(data_limit::UNCALIBRATED);
        }
        let px = if side > 0 { p0 + dp as i64 * c.step } else { p0 - dp as i64 * c.step };
        let r = c.ratio[idx];
        let sz = if dp == 0 && s0 > 0 && !r.is_nan() {
            (s0 as f64 * r).floor() as i64
        } else if c.size[idx] >= 0 {
            c.size[idx]
        } else {
            return Err(data_limit::UNCALIBRATED);
        };
        if px <= 0 {
            return Err(data_limit::UNCALIBRATED);
        }
        let wide = c.level.get(idx).map(|&l| l > 0).unwrap_or(false);
        Ok((px, sz.max(0), wide, est_source::SNAPSHOT))
    }

    /// Best opposite price an order of `side` would meet (replay best, or the calibrated estimate).
    fn top_px(&self, side: i8) -> Option<i64> {
        match self.config().exec {
            ExecModel::S3 => if side > 0 { self.best_ask() } else { self.best_bid() },
            ExecModel::Cal(_) | ExecModel::Simple { .. } | ExecModel::Curve(_) => self.est_top(side).ok().map(|x| x.0),
        }
    }

    fn data_limit(&mut self, reason: i32, side: i8, px: i64, lots: i64) {
        self.out.data_limited = true;
        self.out.data_limit_reason = reason;
        self.out.data_limit_lots += lots;
        self.out.act_reason = short_reason::DATA_LIMIT;
        self.trace_event(ev::IOC_EXPIRE, -1, side, px, lots, 0, 0.0, 0, short_reason::DATA_LIMIT, -1);
    }

    fn apply_ctx(&mut self, i: usize) {
        let new = self.m.mark_px[i];
        if self.acct.pos != 0 && self.mark > 0.0 {
            self.out.pnl_move += btc(self.acct.pos) * (new - self.mark);
        }
        self.mark = new;
        self.oracle = self.m.oracle_px[i];
        self.ctx_funding = self.m.ctx_funding[i];
    }

    // ------------------------------------------------------------------------------------- event loop
    /// Process every market event with time <= t. Same-timestamp order: ctx, funding, snapshot, trade.
    pub fn process_until(&mut self, t: i64) {
        let m = self.market();
        loop {
            let tm = m.mk_t.get(self.i_mk).copied().unwrap_or(i64::MAX);
            let tf = m.fund_t.get(self.i_fund).copied().unwrap_or(i64::MAX);
            let ts = if self.no_book() { i64::MAX } else { m.snap_t.get(self.i_snap).copied().unwrap_or(i64::MAX) };
            let tt = m.tr_t.get(self.i_tr).copied().unwrap_or(i64::MAX);
            let next = tm.min(tf).min(ts).min(tt);
            if next > t || next == i64::MAX {
                break;
            }
            self.t = next;
            if tm == next {
                self.materialize();
                self.apply_ctx(self.i_mk);
                self.i_mk += 1;
                // position-bound triggers on the new mark first, then the liquidation check (ASSUMED order)
                if self.sl.is_some() || self.tp.is_some() {
                    self.check_triggers();
                }
                self.check_liquidation();
            } else if tf == next {
                self.materialize();
                self.settle_funding(self.i_fund);
                self.i_fund += 1;
            } else if ts == next {
                self.in_event = true;
                if self.orders.is_empty() && self.trace.is_none() && !self.liq_needed && !self.liq_pending {
                    self.skip_snapshot(self.i_snap);
                } else {
                    self.materialize();
                    self.load_snapshot(self.i_snap);
                }
                self.i_snap += 1;
                self.in_event = false;
                self.after_event();
            } else if self.no_book() && self.orders.is_empty() && self.trace.is_none() && !self.liq_needed
                && !self.liq_pending && self.cfg.policy_input == PolicyInput::Account {
                // no book, no resting order, no pending liquidation and no flow observation: a historical trade
                // changes nothing but the last-trade index, so every trade before the next mark / funding event
                // (ties: the event first, as above) or up to `t` is passed at once
                let lim = tm.min(tf);
                let j = if lim <= t { m.tr_t.partition_point(|&x| x < lim) } else { upper_bound(&m.tr_t, t) };
                let j = j.max(self.i_tr + 1);
                self.i_tr = j;
                self.t = m.tr_t[j - 1];
            } else {
                self.in_event = true;
                self.on_trade(self.i_tr);
                self.i_tr += 1;
                self.in_event = false;
                self.after_event();
            }
        }
        self.materialize();
        if t > self.t {
            self.t = t;
        }
    }

    /// Snapshot `s` without building the book (see `pend_snap`): the ledger rule of `load_snapshot` (an entry is
    /// kept where its level is shown, and outside the shown range), which needs only the shown levels.
    fn skip_snapshot(&mut self, s: usize) {
        let m = self.market();
        let l = m.levels;
        let row = s * l;
        self.last_snap_t = m.snap_t[s];
        self.n_tr_snap = 0;
        if !self.dep_bid.is_empty() {
            let (px, sz) = (&m.bid_px[row..row + l], &m.bid_sz[row..row + l]);
            let worst = (0..l).rev().find(|&j| px[j] > 0 && sz[j] > 0).map(|j| px[j]).unwrap_or(i64::MAX);
            self.dep_bid.retain(|d| (0..l).any(|j| px[j] == d.0 && px[j] > 0 && sz[j] > 0) || d.0 < worst);
        }
        if !self.dep_ask.is_empty() {
            let (px, sz) = (&m.ask_px[row..row + l], &m.ask_sz[row..row + l]);
            let worst = (0..l).rev().find(|&j| px[j] > 0 && sz[j] > 0).map(|j| px[j]).unwrap_or(i64::MIN);
            self.dep_ask.retain(|d| (0..l).any(|j| px[j] == d.0 && px[j] > 0 && sz[j] > 0) || d.0 > worst);
        }
        self.pend_snap = Some(s);
        self.pend_dep_bid.clear();
        self.pend_dep_bid.extend_from_slice(&self.dep_bid);
        self.pend_dep_ask.clear();
        self.pend_dep_ask.extend_from_slice(&self.dep_ask);
        self.pend_tr.clear();
    }

    /// Build the book of the remembered snapshot (as `load_snapshot` would have, with no resting order) and apply
    /// the book effects of the trades since.
    fn materialize(&mut self) {
        let Some(s) = self.pend_snap.take() else { return };
        let m = self.market();
        let l = m.levels;
        self.bids.clear();
        self.asks.clear();
        for j in 0..l {
            let (bp, bs) = (m.bid_px[s * l + j], m.bid_sz[s * l + j]);
            if bp > 0 && bs > 0 {
                self.bids.push((bp, bs));
            }
            let (ap, az) = (m.ask_px[s * l + j], m.ask_sz[s * l + j]);
            if ap > 0 && az > 0 {
                self.asks.push((ap, az));
            }
        }
        for d in self.pend_dep_bid.iter() {
            if let Some(lv) = self.bids.iter_mut().find(|x| x.0 == d.0) {
                let take = d.1.min(lv.1);
                lv.1 -= take;
            }
        }
        for d in self.pend_dep_ask.iter() {
            if let Some(lv) = self.asks.iter_mut().find(|x| x.0 == d.0) {
                let take = d.1.min(lv.1);
                lv.1 -= take;
            }
        }
        self.bids.retain(|x| x.1 > 0);
        self.asks.retain(|x| x.1 > 0);
        for i in 0..self.pend_tr.len() {
            let (k, d) = self.pend_tr[i];
            self.book_trade(k, d);
        }
        self.pend_tr.clear();
    }

    fn dep_get(dep: &[(i64, i64)], px: i64) -> i64 {
        dep.iter().find(|x| x.0 == px).map(|x| x.1).unwrap_or(0)
    }
    fn dep_add(dep: &mut Vec<(i64, i64)>, px: i64, sz: i64) {
        if let Some(x) = dep.iter_mut().find(|x| x.0 == px) {
            x.1 += sz;
        } else {
            dep.push((px, sz));
        }
    }

    fn load_snapshot(&mut self, s: usize) {
        let m = self.market();
        let l = m.levels;
        self.bids.clear();
        self.asks.clear();
        for j in 0..l {
            let (bp, bs) = (m.bid_px[s * l + j], m.bid_sz[s * l + j]);
            if bp > 0 && bs > 0 {
                self.bids.push((bp, bs));
            }
            let (ap, az) = (m.ask_px[s * l + j], m.ask_sz[s * l + j]);
            if ap > 0 && az > 0 {
                self.asks.push((ap, az));
            }
        }
        self.last_snap_t = m.snap_t[s];
        self.n_tr_snap = 0;
        // depletion ledger: subtract where the level is still shown, drop where history no longer has it
        let worst_bid = self.bids.last().map(|x| x.0).unwrap_or(i64::MAX);
        let worst_ask = self.asks.last().map(|x| x.0).unwrap_or(i64::MIN);
        let bids = &mut self.bids;
        self.dep_bid.retain_mut(|d| {
            if let Some(lv) = bids.iter_mut().find(|x| x.0 == d.0) {
                let take = d.1.min(lv.1);
                lv.1 -= take;
                true
            } else {
                d.0 < worst_bid // outside the shown range: keep
            }
        });
        let asks = &mut self.asks;
        self.dep_ask.retain_mut(|d| {
            if let Some(lv) = asks.iter_mut().find(|x| x.0 == d.0) {
                let take = d.1.min(lv.1);
                lv.1 -= take;
                true
            } else {
                d.0 > worst_ask
            }
        });
        self.bids.retain(|x| x.1 > 0);
        self.asks.retain(|x| x.1 > 0);
        // queue positions of resting orders
        let cm = self.cfg.cancel_model;
        for i in 0..self.orders.len() {
            let (side, px) = (self.orders[i].side, self.orders[i].px);
            let shown = if side > 0 {
                self.bids.iter().find(|x| x.0 == px).map(|x| x.1).unwrap_or(0)
            } else {
                self.asks.iter().find(|x| x.0 == px).map(|x| x.1).unwrap_or(0)
            };
            let o = &mut self.orders[i];
            let old = o.last_level_sz;
            if shown < old {
                o.queue_ahead = match cm {
                    CancelModel::Front => (o.queue_ahead - (old - shown)).max(0),
                    CancelModel::Proportional => {
                        if old > 0 {
                            ((o.queue_ahead as i128 * shown as i128) / old as i128) as i64
                        } else {
                            0
                        }
                    }
                    CancelModel::Back => o.queue_ahead,
                };
            }
            o.queue_ahead = o.queue_ahead.min(shown);
            o.last_level_sz = shown;
        }
        self.snapshot_cross();
        self.record_book(frame::SNAPSHOT);
    }

    /// A snapshot whose opposite side has moved through a resting agent order: the historical liquidity at or
    /// better than the agent's price would have traded against it. Fill at the agent price from that liquidity.
    fn snapshot_cross(&mut self) {
        let mut i = 0;
        while i < self.orders.len() {
            let (side, px) = (self.orders[i].side, self.orders[i].px);
            let mut avail: i64 = 0;
            if side > 0 {
                for lv in self.asks.iter() {
                    if lv.0 <= px {
                        avail += lv.1;
                    }
                }
            } else {
                for lv in self.bids.iter() {
                    if lv.0 >= px {
                        avail += lv.1;
                    }
                }
            }
            if avail > 0 {
                let q = self.orders[i].remaining.min(avail);
                // consume that liquidity (best first) into the depletion ledger
                let mut left = q;
                if side > 0 {
                    for lv in self.asks.iter_mut() {
                        if left == 0 || lv.0 > px {
                            break;
                        }
                        let take = left.min(lv.1);
                        lv.1 -= take;
                        left -= take;
                        Self::dep_add(&mut self.dep_ask, lv.0, take);
                    }
                    self.asks.retain(|x| x.1 > 0);
                } else {
                    for lv in self.bids.iter_mut() {
                        if left == 0 || lv.0 < px {
                            break;
                        }
                        let take = left.min(lv.1);
                        lv.1 -= take;
                        left -= take;
                        Self::dep_add(&mut self.dep_bid, lv.0, take);
                    }
                    self.bids.retain(|x| x.1 > 0);
                }
                if self.fill_resting(i, q, fill_kind::MAKER_SNAPSHOT_CROSS, -1) {
                    continue; // order removed, same index now holds the next order
                }
            }
            i += 1;
        }
    }

    #[inline]
    fn on_trade(&mut self, k: usize) {
        self.apply_trade(k);
        if self.trace.is_some() {
            self.record_book(frame::TRADE);
        }
    }

    #[inline]
    fn apply_trade(&mut self, k: usize) {
        let m = self.market();
        let (tp, v, side, tid) = (m.tr_px[k], m.tr_sz[k], m.tr_side[k], m.tr_tid[k]);
        if side > 0 {
            self.flow_buy += v;
        } else {
            self.flow_sell += v;
        }
        self.flow_n += 1;
        self.n_tr_snap += 1;
        self.flow_notional += btc(v) * usd(tp);
        // 1) historical book: the aggressor consumed every better level and `v` at tp (net of the ledger)
        let d = if side > 0 {
            self.dep_ask.retain(|d| d.0 >= tp);
            let d = Self::dep_get(&self.dep_ask, tp).min(v);
            if d > 0 {
                Self::dep_add(&mut self.dep_ask, tp, -d);
                self.dep_ask.retain(|x| x.1 > 0);
            }
            d
        } else {
            self.dep_bid.retain(|d| d.0 <= tp);
            let d = Self::dep_get(&self.dep_bid, tp).min(v);
            if d > 0 {
                Self::dep_add(&mut self.dep_bid, tp, -d);
                self.dep_bid.retain(|x| x.1 > 0);
            }
            d
        };
        if self.pend_snap.is_some() {
            self.pend_tr.push((k, d));
        } else {
            self.book_trade(k, d);
        }
        // 2) agent resting orders on the passive side, best price first, then time priority
        let mut idx: Vec<usize> = (0..self.orders.len())
            .filter(|&i| {
                let o = &self.orders[i];
                if side > 0 {
                    o.side < 0 && o.px <= tp
                } else {
                    o.side > 0 && o.px >= tp
                }
            })
            .collect();
        if idx.is_empty() {
            return;
        }
        idx.sort_by(|&a, &b| {
            let (oa, ob) = (&self.orders[a], &self.orders[b]);
            let pa = if side > 0 { oa.px } else { -oa.px };
            let pb = if side > 0 { ob.px } else { -ob.px };
            pa.cmp(&pb).then(oa.placed_t.cmp(&ob.placed_t)).then(oa.oid.cmp(&ob.oid))
        });
        let mut avail = v;
        let oids: Vec<u64> = idx.iter().map(|&i| self.orders[i].oid).collect();
        for oid in oids {
            if avail == 0 {
                break;
            }
            let Some(i) = self.orders.iter().position(|o| o.oid == oid) else { continue };
            let through = self.orders[i].px != tp;
            if through {
                self.orders[i].queue_ahead = 0;
            } else {
                let a = self.orders[i].queue_ahead.min(avail);
                self.orders[i].queue_ahead -= a;
                avail -= a;
                if avail == 0 {
                    continue;
                }
            }
            let q = self.orders[i].remaining.min(avail);
            avail -= q;
            let kind = if through { fill_kind::MAKER_TRADE_THROUGH } else { fill_kind::MAKER_QUEUE };
            self.fill_resting(i, q, kind, tid);
        }
    }

    /// Book effect of historical trade `k` with ledger amount `d` (part of `apply_trade`).
    #[inline]
    fn book_trade(&mut self, k: usize, d: i64) {
        let m = self.market();
        let (tp, v, side) = (m.tr_px[k], m.tr_sz[k], m.tr_side[k]);
        if side > 0 {
            self.asks.retain(|x| x.0 >= tp);
            if let Some(lv) = self.asks.iter_mut().find(|x| x.0 == tp) {
                lv.1 = (lv.1 - (v - d)).max(0);
            }
            self.asks.retain(|x| x.1 > 0);
        } else {
            self.bids.retain(|x| x.0 <= tp);
            if let Some(lv) = self.bids.iter_mut().find(|x| x.0 == tp) {
                lv.1 = (lv.1 - (v - d)).max(0);
            }
            self.bids.retain(|x| x.1 > 0);
        }
    }

    /// Returns true if the order was removed.
    fn fill_resting(&mut self, i: usize, q: i64, kind: i32, tid: i64) -> bool {
        if q <= 0 {
            return false;
        }
        let (side, px, lev, rem, res, qa) = {
            let o = &self.orders[i];
            (o.side, o.px, o.lev, o.remaining, o.reserved, o.queue_ahead)
        };
        let release = res * (q as f64) / (rem as f64);
        self.orders[i].reserved -= release;
        self.acct.reserved -= release;
        self.orders[i].remaining -= q;
        let oid = self.orders[i].oid;
        let removed = self.orders[i].remaining == 0;
        if removed {
            let o = self.orders.remove(i);
            self.acct.reserved -= o.reserved;
        }
        // may liquidate and cancel the remaining orders
        self.apply_fill(side, q, px, lev, false, kind, oid as i64, qa, tid);
        removed || self.orders.get(i).map(|o| o.oid != oid).unwrap_or(true)
    }

    fn apply_fill(&mut self, side: i8, q: i64, px: i64, lev: u32, taker: bool, kind: i32, oid: i64,
                  queue_ahead: i64, tid: i64) {
        let p = usd(px);
        let notional = btc(q) * p;
        let rate = if taker { self.m.taker_rate } else { self.m.maker_rate };
        let fee = notional * rate;
        let ex = side as f64 * btc(q) * (self.mark - p);
        self.out.exec_vs_mark += ex;
        if !taker {
            self.out.exec_vs_mark_maker += ex;
            self.out.fees_maker += fee;
        }
        if self.in_liq {
            // liquidation IOC fill: P&L of the closed part and the fee stay in the isolated collateral
            self.book_liq(side as i64 * q, p);
            self.acct.margin -= fee;
            self.out.fees_liq += fee;
            self.out.turnover_liq += notional;
            self.out.liq_market_fills += 1;
            self.out.liq_market_lots += q;
            self.out.liq_market_notional += notional;
        } else {
            self.book_position(side as i64 * q, p, lev);
            self.tpsl_sync(tpsl_cancel::POSITION_GONE);
            self.charge(fee);
        }
        self.out.fees += fee;
        self.out.turnover += notional;
        if self.in_trigger {
            self.out.fees_tpsl += fee;
            self.out.turnover_tpsl += notional;
        }
        self.out.n_fills += 1;
        if taker {
            self.out.n_taker_fills += 1;
        } else {
            self.out.n_maker_fills += 1;
        }
        self.trace_event(ev::FILL, oid, side, px, q, queue_ahead, fee, kind, 0, tid);
        if !self.in_liq {
            self.check_liquidation();
        }
    }

    /// (TakerBackstopV1) reduce-only booking of a liquidation fill: realised P&L of the closed part goes to the
    /// isolated margin (collateral); the free balance is untouched.
    fn book_liq(&mut self, dq: i64, p: f64) {
        let a = &mut self.acct;
        let q = a.pos;
        debug_assert!(q != 0 && q.signum() != dq.signum());
        let c = dq.abs().min(q.abs());
        let realized = btc(c) * (p - a.entry) * q.signum() as f64;
        a.margin += realized;
        a.pos += dq.signum() * c;
        self.out.realized += realized;
        if a.pos == 0 {
            a.entry = 0.0;
        }
    }

    /// One-way isolated position booking. Cash changes only by realised PnL; margin moves between
    /// balance and the position.
    fn book_position(&mut self, dq: i64, p: f64, lev: u32) {
        let a = &mut self.acct;
        let q = a.pos;
        if q == 0 || q.signum() == dq.signum() {
            let nq = q + dq;
            a.entry = (btc(q.abs()) * a.entry + btc(dq.abs()) * p) / btc(nq.abs());
            let mreq = btc(dq.abs()) * p / lev as f64;
            a.margin += mreq;
            a.balance -= mreq;
            a.pos = nq;
            a.lev = lev;
        } else {
            let c = dq.abs().min(q.abs());
            let realized = btc(c) * (p - a.entry) * q.signum() as f64;
            let rel = a.margin * (c as f64) / (q.abs() as f64);
            a.margin -= rel;
            a.balance += rel + realized;
            a.pos += dq.signum() * c;
            self.out.realized += realized;
            if a.pos == 0 {
                a.balance += a.margin; // rounding residue
                a.margin = 0.0;
                a.entry = 0.0;
            }
            let rest = dq.abs() - c;
            if rest > 0 {
                let a = &mut self.acct;
                a.entry = p;
                let mreq = btc(rest) * p / lev as f64;
                a.margin = mreq;
                a.balance -= mreq;
                a.pos = dq.signum() * rest;
                a.lev = lev;
            }
        }
    }

    /// Fees are paid from the free balance; any shortfall comes out of the isolated margin.
    fn charge(&mut self, fee: f64) {
        let a = &mut self.acct;
        a.balance -= fee;
        if a.balance < 0.0 {
            a.margin += a.balance;
            a.balance = 0.0;
        }
    }

    fn settle_funding(&mut self, i: usize) {
        if self.acct.pos == 0 {
            return;
        }
        let pay = -btc(self.acct.pos) * self.m.fund_ref_px[i] * self.m.fund_rate[i];
        self.acct.margin += pay; // isolated: funding is applied to the position margin
        self.out.funding += pay;
        let t = self.m.fund_t[i];
        let _ = t;
        self.trace_event(ev::FUNDING, -1, self.acct.pos.signum() as i8, 0, self.acct.pos.abs(), 0, -pay, 0, 0, -1);
        self.check_liquidation();
    }

    fn check_liquidation(&mut self) {
        if self.config().liquidation == LiqModel::TakerBackstopV1 {
            self.liq_v1();
            return;
        }
        let a = &self.acct;
        if a.pos == 0 {
            return;
        }
        let av = a.margin + a.upnl(self.mark);
        let maint = btc(a.pos.abs()) * self.mark * self.m.mmr;
        if av >= maint {
            return;
        }
        // liquidation at the mark price (simplified: no book walk, taker fee charged)
        let q = a.pos;
        let px_ticks = (self.mark * PX_SCALE).round() as i64;
        let lev = a.lev;
        self.cancel_all();
        let p = self.mark;
        let notional = btc(q.abs()) * p;
        let fee = notional * self.m.taker_rate;
        self.book_position(-q, p, lev);
        self.tpsl_sync(tpsl_cancel::LIQUIDATION);
        self.charge(fee);
        if self.acct.balance < 0.0 {
            self.out.bad_debt += -self.acct.balance;
            self.acct.balance = 0.0;
        }
        self.out.fees += fee;
        self.out.turnover += notional;
        self.out.fees_liq += fee;
        self.out.turnover_liq += notional;
        self.out.n_fills += 1;
        self.out.n_taker_fills += 1;
        self.out.liquidated = true;
        self.trace_event(ev::LIQUIDATION, -1, (-q.signum()) as i8, px_ticks, q.abs(), 0, fee, fill_kind::LIQUIDATION, 0, -1);
    }

    /// Deferred liquidation check / pending retry after a historical trade or snapshot (TakerBackstopV1).
    fn after_event(&mut self) {
        if self.liq_needed || self.liq_pending {
            self.liq_needed = false;
            self.check_liquidation();
        }
    }

    fn iso_value(&self) -> (f64, f64) {
        let a = &self.acct;
        (a.margin + a.upnl(self.mark), btc(a.pos.abs()) * self.mark * self.m.mmr)
    }

    /// TakerBackstopV1 liquidation (see `LiqModel`).
    fn liq_v1(&mut self) {
        if self.in_liq || self.in_walk || self.in_event {
            self.liq_needed = true;
            return;
        }
        self.liq_needed = false;
        if self.acct.pos == 0 {
            self.liq_pending = false;
            return;
        }
        let (value, maint) = self.iso_value();
        if value >= maint {
            if self.liq_pending {
                self.liq_pending = false;
                self.trace_event(ev::LIQ_SETTLE, -1, 0, (self.mark * PX_SCALE).round() as i64, self.acct.pos.abs(),
                                 0, value, 0, liq_outcome::RECOVERED, -1);
            }
            return;
        }
        let ev_now = (self.i_mk, self.i_snap, self.i_tr);
        if self.liq_pending && ev_now == self.liq_ev {
            // no new market event since the last attempt: only the backstop threshold can act
            if value < maint * (2.0 / 3.0) {
                self.liq_vault();
            }
            return;
        }
        // market attempt: reduce-only IOC for the whole position through the execution model
        if !self.liq_pending {
            self.cancel_all();
            self.drop_trigger(0, tpsl_cancel::LIQUIDATION);
            self.drop_trigger(1, tpsl_cancel::LIQUIDATION);
        }
        self.liq_ev = ev_now;
        self.liq_pending = true;
        self.out.liq_attempts += 1;
        let pos = self.acct.pos;
        let side: i8 = if pos > 0 { -1 } else { 1 };
        self.trace_event(ev::LIQ_SETTLE, -1, side, (self.mark * PX_SCALE).round() as i64, pos.abs(), 0, value, 0,
                         liq_outcome::ATTEMPT, -1);
        let raw = self.mark * (1.0 + side as f64 * self.cfg.tpsl_protection) * PX_SCALE;
        let px = round_px_toward(raw, side);
        let o = &self.out;
        let saved = (o.act_req_lots, o.act_fill_lots, o.act_fill_notional, o.act_status, o.act_reason,
                     o.act_req_notional, o.act_reversal, o.est_px, o.est_sz, o.est_wide, o.est_source,
                     o.arrival_snapshot_age_s, o.last_reject, o.n_rejects);
        let lev = self.acct.lev;
        self.in_liq = true;
        self.submit(Op::Ioc, side, px, pos.abs(), lev, true);
        self.in_liq = false;
        let o = &mut self.out;
        (o.act_req_lots, o.act_fill_lots, o.act_fill_notional, o.act_status, o.act_reason, o.act_req_notional,
         o.act_reversal, o.est_px, o.est_sz, o.est_wide, o.est_source, o.arrival_snapshot_age_s, o.last_reject,
         o.n_rejects) = saved;
        if self.acct.pos == 0 {
            self.liq_settle_closed();
            return;
        }
        let (value, maint) = self.iso_value();
        if value < maint * (2.0 / 3.0) {
            self.liq_vault();
        } else if value >= maint {
            self.liq_pending = false;
            self.trace_event(ev::LIQ_SETTLE, -1, 0, (self.mark * PX_SCALE).round() as i64, self.acct.pos.abs(), 0,
                             value, 0, liq_outcome::RECOVERED, -1);
        }
        // otherwise: still pending, retried at the next market event
    }

    /// Position fully closed by liquidation fills: positive collateral returns to the free balance; a negative one
    /// (gap through zero) is settled by the simplified backstop (shortfall -> bad_debt, ADL approximation).
    fn liq_settle_closed(&mut self) {
        let m = self.acct.margin;
        self.acct.margin = 0.0;
        self.acct.entry = 0.0;
        if m >= 0.0 {
            self.acct.balance += m;
        } else {
            self.out.bad_debt += -m;
            self.out.liq_gap += 1;
            self.trace_event(ev::LIQ_SETTLE, -1, 0, (self.mark * PX_SCALE).round() as i64, 0, 0, -m, 0,
                             liq_outcome::GAP_ADL_APPROX, -1);
        }
        self.liq_pending = false;
        self.out.liquidated = true;
        self.tpsl_sync(tpsl_cancel::LIQUIDATION);
    }

    /// Vault takeover of the remaining position and its isolated collateral; the free balance stays.
    fn liq_vault(&mut self) {
        let (value, _) = self.iso_value();
        let lots = self.acct.pos.abs();
        let a = &mut self.acct;
        a.pos = 0;
        a.margin = 0.0;
        a.entry = 0.0;
        self.out.liq_vault += 1;
        self.out.liq_vault_collateral += value.max(0.0);
        self.out.liq_transfer -= value.max(0.0);
        self.trace_event(ev::LIQ_SETTLE, -1, 0, (self.mark * PX_SCALE).round() as i64, lots, 0, value, 0,
                         liq_outcome::VAULT, -1);
        if value < 0.0 {
            self.out.bad_debt += -value;
            self.out.liq_gap += 1;
            self.trace_event(ev::LIQ_SETTLE, -1, 0, (self.mark * PX_SCALE).round() as i64, 0, 0, -value, 0,
                             liq_outcome::GAP_ADL_APPROX, -1);
        }
        self.liq_pending = false;
        self.out.liquidated = true;
        self.tpsl_sync(tpsl_cancel::LIQUIDATION);
    }

    // ------------------------------------------------------------------------------------- stop loss / take profit
    /// Position-bound triggers lapse when the position is fully reduced or reversed (sign differs from the one they
    /// were set for). ASSUMED Hyperliquid behaviour for position TP/SL (not stated in the docs; testnet check open).
    fn tpsl_sync(&mut self, reason: i32) {
        let pos = self.acct.pos.signum() as i8;
        for kind in 0..2 {
            let leg = if kind == 0 { self.sl } else { self.tp };
            if let Some(g) = leg {
                if pos == 0 || pos != g.side {
                    self.drop_trigger(kind, reason);
                }
            }
        }
    }

    fn drop_trigger(&mut self, kind: usize, reason: i32) {
        let g = if kind == 0 { self.sl.take() } else { self.tp.take() };
        if let Some(g) = g {
            if reason != tpsl_cancel::AGENT {
                self.out.tpsl_auto_cancel += 1;
            }
            self.trace_event(ev::TPSL_CANCEL, -1, g.side, g.px, 0, 0, 0.0, 0, 10 * kind as i32 + reason, -1);
        }
    }

    /// Does the current mark cross the trigger (long SL: mark <= px, long TP: mark >= px; short reversed)?
    fn crossed(&self, kind: usize, g: &Trigger) -> bool {
        let px = usd(g.px);
        let down = (kind == 0) == (g.side > 0); // long SL / short TP fire on a move down
        if down { self.mark <= px } else { self.mark >= px }
    }

    /// Called on every mark update (the historical mark snapshots, in time order): stop loss first, then take profit.
    fn check_triggers(&mut self) {
        for kind in 0..2 {
            let leg = if kind == 0 { self.sl } else { self.tp };
            if let Some(g) = leg {
                if self.acct.pos != 0 && self.crossed(kind, &g) {
                    self.fire(kind, g);
                }
            }
        }
    }

    /// A triggered Market SL / TP: removed, then a reduce-only IOC for the whole position at this moment, limit
    /// `tpsl_protection` beyond the mark (Hyperliquid: market TP/SL slippage tolerance 10 %), executed by the execution
    /// model like any taker order. A part not filled expires (the trigger is consumed); the other trigger stays while
    /// the position keeps its sign (ASSUMED). The order element's own outcome fields are kept apart.
    fn fire(&mut self, kind: usize, g: Trigger) {
        if kind == 0 { self.sl = None } else { self.tp = None }
        self.fired_since_obs[kind] += 1;
        let pos = self.acct.pos;
        let side: i8 = if pos > 0 { -1 } else { 1 };
        let prot = self.cfg.tpsl_protection;
        let raw = self.mark * (1.0 + side as f64 * prot) * PX_SCALE;
        let px = round_px_toward(raw, side);
        self.trace_event(ev::TRIGGER, -1, side, g.px, pos.abs(), 0, self.mark, 0, kind as i32, -1);
        let o = &self.out;
        let saved = (o.act_req_lots, o.act_fill_lots, o.act_fill_notional, o.act_status, o.act_reason,
                     o.act_req_notional, o.act_reversal, o.est_px, o.est_sz, o.est_wide, o.est_source,
                     o.arrival_snapshot_age_s, o.last_reject, o.n_rejects);
        self.out.act_fill_lots = 0;
        self.out.act_fill_notional = 0.0;
        let lev = self.acct.lev;
        self.in_trigger = true;
        self.submit(Op::Ioc, side, px, pos.abs(), lev, true);
        self.in_trigger = false;
        let (fl, fnot, st) = (self.out.act_fill_lots, self.out.act_fill_notional, self.out.act_status);
        let o = &mut self.out;
        if kind == 0 {
            o.sl_n += 1;
            o.sl_trig_px = g.px;
            o.sl_trig_mark = self.mark;
            o.sl_trig_t = self.t;
            o.sl_req_lots += pos.abs();
            o.sl_fill_lots += fl;
            o.sl_fill_notional += fnot;
            o.sl_status = st;
            o.sl_pos_side = pos.signum() as i32;
        } else {
            o.tp_n += 1;
            o.tp_trig_px = g.px;
            o.tp_trig_mark = self.mark;
            o.tp_trig_t = self.t;
            o.tp_req_lots += pos.abs();
            o.tp_fill_lots += fl;
            o.tp_fill_notional += fnot;
            o.tp_status = st;
            o.tp_pos_side = pos.signum() as i32;
        }
        (o.act_req_lots, o.act_fill_lots, o.act_fill_notional, o.act_status, o.act_reason, o.act_req_notional,
         o.act_reversal, o.est_px, o.est_sz, o.est_wide, o.est_source, o.arrival_snapshot_age_s, o.last_reject,
         o.n_rejects) = saved;
    }

    /// SL / TP action element at arrival, after the order element: keep, cancel, or set / replace the trigger at
    /// `bps` from the current mark for the position held now (SL against it, TP with it). Without a position the set
    /// is refused (NO_POSITION); cancel without a trigger does nothing.
    fn apply_tpsl(&mut self, kind: usize, el: Tpsl) {
        match el {
            Tpsl::Keep => {}
            Tpsl::Cancel => {
                let had = if kind == 0 { self.sl.is_some() } else { self.tp.is_some() };
                if had && kind == 0 && self.sl_tighten_only {
                    self.out.sl_block = 2;
                    return;
                }
                if had {
                    self.drop_trigger(kind, tpsl_cancel::AGENT);
                    if kind == 0 { self.out.sl_cancel = true } else { self.out.tp_cancel = true }
                }
            }
            Tpsl::Set(d) => {
                let pos = self.acct.pos;
                if pos == 0 {
                    if kind == 0 { self.out.sl_reject = reject::NO_POSITION } else { self.out.tp_reject = reject::NO_POSITION }
                    self.trace_event(ev::REJECT, -1, 0, 0, 0, 0, 0.0, 0, reject::NO_POSITION, -1);
                    return;
                }
                let s = pos.signum() as i8;
                // direction of the trigger from the mark: long SL / short TP below, long TP / short SL above
                let dir: i8 = if (kind == 0) == (s > 0) { -1 } else { 1 };
                let raw = self.mark * (1.0 + dir as f64 * d * 1e-4) * PX_SCALE;
                let px = round_px_against(raw, dir); // away from the mark: never closer than asked
                // positive valid price strictly on the protective side of the mark (always true on the discrete grid,
                // whose distances are in (0, 5000) bps)
                let side_ok = if dir < 0 { usd(px) < self.mark } else { usd(px) > self.mark };
                if !(is_valid_price(px) && side_ok) {
                    if kind == 0 { self.out.sl_reject = reject::TPSL_PRICE } else { self.out.tp_reject = reject::TPSL_PRICE }
                    self.trace_event(ev::REJECT, -1, s, px, 0, 0, 0.0, 0, reject::TPSL_PRICE, -1);
                    return;
                }
                if kind == 0 && self.sl_tighten_only {
                    if let Some(old) = self.sl {
                        if old.side == s && ((s > 0 && px < old.px) || (s < 0 && px > old.px)) {
                            self.out.sl_block = 1;
                            return;
                        }
                    }
                }
                let g = Trigger { px, side: s, set_t: self.t };
                if kind == 0 {
                    self.sl = Some(g);
                    self.out.sl_set = true;
                    self.out.sl_px_set = usd(px);
                } else {
                    self.tp = Some(g);
                    self.out.tp_set = true;
                    self.out.tp_px_set = usd(px);
                }
                self.trace_event(ev::TPSL_SET, -1, s, px, pos.abs(), 0, 0.0, 0, kind as i32, -1);
            }
        }
    }

    pub fn cancel_all(&mut self) {
        let orders = std::mem::take(&mut self.orders);
        for o in orders {
            self.acct.reserved -= o.reserved;
            self.trace_event(ev::CANCEL, o.oid as i64, o.side, o.px, o.remaining, o.queue_ahead, 0.0, 0, 0, -1);
        }
        self.acct.reserved = self.acct.reserved.max(0.0);
        if self.acct.reserved.abs() < 1e-9 {
            self.acct.reserved = 0.0;
        }
    }

    fn reject(&mut self, code: i32, side: i8, px: i64, sz: i64) {
        self.out.n_rejects += 1;
        self.out.last_reject = code;
        self.trace_event(ev::REJECT, -1, side, px, sz, 0, 0.0, 0, code, -1);
    }

    // ------------------------------------------------------------------------------------- orders
    /// Raw order entry at the current exchange time (used by actions and tests).
    pub fn submit(&mut self, op: Op, side: i8, px: i64, lots: i64, lev: u32, reduce_only: bool) -> i32 {
        self.out.act_req_lots = lots.max(0);
        self.out.act_status = act_status::REJECT;
        if !is_valid_price(px) {
            self.reject(reject::PRICE_TICK, side, px, lots);
            return reject::PRICE_TICK;
        }
        if lots <= 0 {
            self.reject(reject::SIZE_ZERO, side, px, lots);
            return reject::SIZE_ZERO;
        }
        let p = usd(px);
        let pos = self.acct.pos;
        let lots = if reduce_only {
            if pos == 0 || pos.signum() == side as i64 {
                self.reject(reject::NO_POSITION, side, px, lots);
                return reject::NO_POSITION;
            }
            lots.min(pos.abs())
        } else {
            lots
        };
        self.out.act_req_lots = lots;
        if !reduce_only && btc(lots) * p < self.m.min_notional {
            self.reject(reject::MIN_NOTIONAL, side, px, lots);
            return reject::MIN_NOTIONAL;
        }
        let opposite = pos != 0 && pos.signum() != side as i64;
        self.out.act_req_notional = btc(lots) * p;
        self.out.act_reversal = opposite && !reduce_only && lots > pos.abs();
        let increase = if opposite { (lots - pos.abs()).max(0) } else { lots };
        let need = btc(increase) * p / lev as f64;
        if need > self.acct.free() + 1e-9 {
            self.reject(reject::MARGIN, side, px, lots);
            return reject::MARGIN;
        }
        let cal = self.config().exec.estimated();
        let simple = matches!(self.config().exec, ExecModel::Simple { .. });
        let curve = matches!(self.config().exec, ExecModel::Curve(_));
        let mut est = (0i64, 0i64);
        if cal {
            match self.est_top_ext(side) {
                Ok(x) => {
                    est = (x.0, x.1);
                    self.out.est_wide = x.2;
                    self.out.est_source = x.3 as i32;
                    self.out.arrival_snapshot_age_s = (self.t - self.last_snap_t) as f64 * 1e-9;
                }
                Err(r) => {
                    self.out.act_status = act_status::NO_FILL;
                    self.data_limit(r, side, px, lots);
                    return reject::NONE;
                }
            }
            self.out.est_px = est.0;
            self.out.est_sz = est.1;
        }
        let crosses = if cal {
            if side > 0 { px >= est.0 } else { px <= est.0 }
        } else if side > 0 {
            self.best_ask().map(|a| px >= a).unwrap_or(false)
        } else {
            self.best_bid().map(|b| px <= b).unwrap_or(false)
        };
        if op == Op::Alo && crosses {
            self.reject(reject::ALO_CROSS, side, px, lots);
            return reject::ALO_CROSS;
        }
        if op != Op::Ioc && self.orders.len() >= self.cfg.max_open_orders {
            self.reject(reject::MAX_ORDERS, side, px, lots);
            return reject::MAX_ORDERS;
        }
        let oid = self.next_oid;
        self.next_oid += 1;
        self.trace_event(ev::PLACE, oid as i64, side, px, lots, 0, 0.0, op as i32, 0, -1);
        // taker part: walk the opposite side
        let mut rem = lots;
        let mut walked = Vec::new();
        // (cal) the rest beyond the calibrated best level, when the limit leaves room for an unseen price
        let mut beyond_best = 0i64;
        let mut depth_missing = 0i64;
        if crosses && curve {
            // fill-price curve: the whole order at the drawn minute's average price, bounded by the limit
            let ExecModel::Curve(cv) = &self.config().exec else { unreachable!() };
            let lt = self.market().tr_px[self.i_tr - 1] as f64;
            let row = (splitmix(&mut self.exec_rng) % cv.rows as u64) as usize;
            let c = cv.cost(row, side, btc(rem) * usd(self.market().tr_px[self.i_tr - 1]));
            let raw = round_px_against(lt * (1.0 + side as f64 * c * 1e-4), side);
            let fpx = if side > 0 { raw.min(px) } else { raw.max(px) };
            walked.push((fpx, rem));
            rem = 0;
        } else if crosses && simple {
            // simple baseline: the whole order at best +/- slippage, bounded by the limit; the book is not touched
            let ExecModel::Simple { half_spread_bps, slip_bps } = self.config().exec else { unreachable!() };
            let lt = self.market().tr_px[self.i_tr - 1] as f64;
            let raw = round_px_against(lt * (1.0 + side as f64 * (half_spread_bps + slip_bps) * 1e-4), side);
            let fpx = if side > 0 { raw.min(px) } else { raw.max(px) };
            walked.push((fpx, rem));
            rem = 0;
        } else if crosses && cal {
            let take = rem.min(est.1);
            if take > 0 {
                let (book, dep) = if side > 0 { (&mut self.asks, &mut self.dep_ask) } else { (&mut self.bids, &mut self.dep_bid) };
                if let Some(lv) = book.iter_mut().find(|x| x.0 == est.0) {
                    lv.1 = (lv.1 - take).max(0);
                }
                book.retain(|x| x.1 > 0);
                Self::dep_add(dep, est.0, take);
                rem -= take;
                walked.push((est.0, take));
            }
            let (step, deep, depth_age) = if let ExecModel::Cal(c) = &self.config().exec {
                (c.step, c.beyond_replay_depth, c.depth_max_age_ns)
            } else {
                (1, false, i64::MAX)
            };
            let depth_fresh = self.t - self.last_snap_t <= depth_age;
            if rem > 0 && (side as i64) * (px - est.0) >= step {
                if deep {
                    // replay levels strictly beyond the estimated best, up to the limit (unverified depth)
                    let (book, dep) = if side > 0 { (&mut self.asks, &mut self.dep_ask) } else { (&mut self.bids, &mut self.dep_bid) };
                    let mut last_known_beyond_limit = false;
                    for lv in book.iter_mut().filter(|_| depth_fresh) {
                        if rem == 0 {
                            break;
                        }
                        if (side as i64) * (lv.0 - est.0) <= 0 {
                            continue;
                        }
                        if (side as i64) * (lv.0 - px) > 0 {
                            last_known_beyond_limit = true;
                            break;
                        }
                        let take = rem.min(lv.1);
                        lv.1 -= take;
                        rem -= take;
                        walked.push((lv.0, take));
                        self.out.unverified_lots += take;
                        Self::dep_add(dep, lv.0, take);
                    }
                    book.retain(|x| x.1 > 0);
                    if !depth_fresh {
                        self.out.depth_stale = true;
                    }
                    let curve = if let ExecModel::Cal(c) = &self.config().exec {
                        &c.depth_curve[if side > 0 { 0 } else { 1 }]
                    } else {
                        unreachable!()
                    };
                    if rem > 0 && !last_known_beyond_limit && !curve.is_empty() {
                        // fill the missing depth from the curve, anchored at the estimated best; a level is never
                        // better than the last price walked; stop at the IOC limit (the rest expires, BOOK_LIMIT)
                        let mut q_done: f64 = walked.iter().map(|&(p, l)| btc(l) * usd(p)).sum();
                        let mut last = walked.last().map(|x| x.0).unwrap_or(est.0);
                        let anchor = est.0 as f64;
                        let n = curve.len();
                        for i in 0..n {
                            if rem == 0 {
                                break;
                            }
                            let (qi, bp) = curve[i];
                            let open_end = i == n - 1;
                            if qi <= q_done && !open_end {
                                continue;
                            }
                            let mut p = round_px_against(anchor * (1.0 + side as f64 * bp * 1e-4), side);
                            p = if side > 0 { p.max(last) } else { p.min(last) };
                            if (side as i64) * (p - px) > 0 {
                                break;
                            }
                            let take = if open_end && qi <= q_done {
                                rem
                            } else {
                                let cap = ((qi - q_done) / usd(p) * SZ_SCALE).floor() as i64;
                                if open_end { rem } else { rem.min(cap.max(1)) }
                            };
                            walked.push((p, take));
                            rem -= take;
                            q_done += btc(take) * usd(p);
                            last = p;
                            self.out.curve_lots += take;
                        }
                    } else if rem > 0 && !last_known_beyond_limit {
                        let last = walked.last().map(|x| x.0).unwrap_or(est.0);
                        if (side as i64) * (px - last) >= step {
                            depth_missing = rem;
                        }
                    }
                } else {
                    beyond_best = rem;
                }
            }
        } else if crosses {
            let book = if side > 0 { &mut self.asks } else { &mut self.bids };
            for lv in book.iter_mut() {
                if rem == 0 {
                    break;
                }
                let ok = if side > 0 { lv.0 <= px } else { lv.0 >= px };
                if !ok {
                    break;
                }
                let take = rem.min(lv.1);
                lv.1 -= take;
                rem -= take;
                walked.push((lv.0, take));
            }
            book.retain(|x| x.1 > 0);
            for &(lpx, take) in &walked {
                if side > 0 {
                    Self::dep_add(&mut self.dep_ask, lpx, take);
                } else {
                    Self::dep_add(&mut self.dep_bid, lpx, take);
                }
            }
        }
        // what stopped the walk: a visible level beyond the limit (book limit) or no visible level (no data)
        let beyond_limit_visible = if side > 0 { !self.asks.is_empty() } else { !self.bids.is_empty() };
        let liq_v1 = self.config().liquidation == LiqModel::TakerBackstopV1;
        let in_walk_outer = self.in_walk;
        self.in_walk = true;
        for (n, &(lpx, take)) in walked.iter().enumerate() {
            self.out.act_fill_lots += take;
            self.out.act_fill_notional += btc(take) * usd(lpx);
            let kind = if self.in_liq { fill_kind::LIQUIDATION } else { fill_kind::TAKER };
            self.apply_fill(side, take, lpx, lev, true, kind, oid as i64, 0, -1);
            let stop = if liq_v1 { self.liq_needed && !self.in_liq } else { self.out.liquidated };
            if stop {
                // the remaining walked volume is not executed; give it back to the book ledger view
                for &(p2, t2) in &walked[n + 1..] {
                    let (book, dep) = if side > 0 { (&mut self.asks, &mut self.dep_ask) } else { (&mut self.bids, &mut self.dep_bid) };
                    Self::dep_add(dep, p2, -t2);
                    if let Some(lv) = book.iter_mut().find(|x| x.0 == p2) {
                        lv.1 += t2;
                    } else {
                        let pos = book.partition_point(|x| if side > 0 { x.0 < p2 } else { x.0 > p2 });
                        book.insert(pos, (p2, t2));
                    }
                }
                self.dep_ask.retain(|x| x.1 > 0);
                self.dep_bid.retain(|x| x.1 > 0);
                self.out.act_status = act_status::PARTIAL;
                self.in_walk = in_walk_outer;
                if liq_v1 && !self.in_walk && !self.in_event {
                    self.liq_needed = false;
                    self.check_liquidation();
                }
                return reject::NONE;
            }
        }
        self.in_walk = in_walk_outer;
        if rem == 0 {
            self.out.act_status = act_status::FULL;
            return reject::NONE;
        }
        if beyond_best > 0 {
            self.out.act_status = if walked.is_empty() { act_status::NO_FILL } else { act_status::PARTIAL };
            self.data_limit(data_limit::BEYOND_BEST, side, px, beyond_best);
            return reject::NONE;
        }
        if depth_missing > 0 {
            // the covered part is executed above; the rest is cancelled (no depth data), whatever the order type
            self.out.act_status = if walked.is_empty() { act_status::NO_FILL } else { act_status::PARTIAL };
            self.out.act_reason = short_reason::DEPTH_NO_DATA;
            self.out.depth_missing_lots += depth_missing;
            self.trace_event(ev::IOC_EXPIRE, oid as i64, side, px, depth_missing, 0, 0.0, 0, short_reason::DEPTH_NO_DATA, -1);
            return reject::NONE;
        }
        let beyond_limit_visible = beyond_limit_visible || cal;
        if op == Op::Ioc {
            let reason = if beyond_limit_visible { short_reason::BOOK_LIMIT } else { short_reason::NO_DATA };
            self.out.act_reason = reason;
            self.out.act_status = if walked.is_empty() { act_status::NO_FILL } else { act_status::PARTIAL };
            self.trace_event(ev::IOC_EXPIRE, oid as i64, side, px, rem, 0, 0.0, 0, reason, -1);
            if walked.is_empty() {
                self.out.last_reject = reject::IOC_NO_FILL;
                return reject::IOC_NO_FILL;
            }
            return reject::NONE;
        }
        self.out.act_status = act_status::RESTED;
        // rest the remainder: queue ahead = displayed size at that price on our side
        let pos = self.acct.pos;
        let opposite = pos != 0 && pos.signum() != side as i64;
        let inc = if opposite { (rem - pos.abs()).max(0) } else { rem };
        let reserved = btc(inc) * p / lev as f64;
        if reserved > self.acct.free() + 1e-9 {
            self.trace_event(ev::CANCEL, oid as i64, side, px, rem, 0, 0.0, 0, reject::MARGIN, -1);
            return reject::NONE;
        }
        let shown = if side > 0 {
            self.bids.iter().find(|x| x.0 == px).map(|x| x.1).unwrap_or(0)
        } else {
            self.asks.iter().find(|x| x.0 == px).map(|x| x.1).unwrap_or(0)
        };
        self.acct.reserved += reserved;
        self.orders.push(Order {
            oid,
            side,
            px,
            orig: lots,
            remaining: rem,
            queue_ahead: shown,
            last_level_sz: shown,
            reserved,
            lev,
            reduce_only,
            placed_t: self.t,
        });
        reject::NONE
    }

    /// (TakerTarget) signed target position (lots) of a sized element: `frac` of the largest position reachable on
    /// `side` now = the current position if it is on that side + what the free balance opens at leverage `lev` and
    /// price `px` (as `order_lots`; on the other side only the free balance counts, the reversal margin rule).
    pub fn target_lots(&self, side: i8, px: i64, frac: f64, lev: u32) -> i64 {
        let p = usd(px);
        let pos = self.acct.pos;
        let same = if pos != 0 && pos.signum() == side as i64 { pos.abs() } else { 0 };
        let open = (self.acct.free().max(0.0) * lev as f64 / p * SZ_SCALE).floor() as i64;
        side as i64 * (((same + open) as f64) * frac).floor() as i64
    }

    /// (TakerTarget) order that moves the position to `tgt`: (side, lots, reduce_only); lots = 0 when already there.
    /// Reduce-only when the order only reduces the current position (no sign change beyond flat).
    pub fn target_order(&self, tgt: i64) -> (i8, i64, bool) {
        let pos = self.acct.pos;
        let d = tgt - pos;
        if d == 0 {
            return (0, 0, false);
        }
        let side: i8 = if d > 0 { 1 } else { -1 };
        let reduce_only = pos != 0 && (side as i64) != pos.signum() && d.abs() <= pos.abs();
        (side, d.abs(), reduce_only)
    }

    fn order_lots(&self, side: i8, px: i64, frac: f64, lev: u32) -> i64 {
        let p = usd(px);
        let pos = self.acct.pos;
        let reduce = if pos != 0 && pos.signum() != side as i64 { pos.abs() } else { 0 };
        let open = (self.acct.free().max(0.0) * lev as f64 / p * SZ_SCALE).floor() as i64;
        (((reduce + open) as f64) * frac).floor() as i64
    }

    /// Limit price of an order element; needs only the side it is priced from (IOC buy: best ask, IOC sell:
    /// best bid, resting buy: best bid, resting sell: best ask). None if that side is empty.
    fn action_price(&self, a: &ActionDef) -> Option<i64> {
        self.action_price_from(a, self.top_px(1), self.top_px(-1))
    }

    /// `action_price` with the two reference prices given (ask = what a buyer meets, bid = what a seller meets).
    fn action_price_from(&self, a: &ActionDef, ask: Option<i64>, bid: Option<i64>) -> Option<i64> {
        let raw = match (a.op, a.side > 0) {
            (Op::Ioc, true) => { let ba = ask?; ba + a.step * price_step(ba) }
            (Op::Ioc, false) => { let bb = bid?; bb - a.step * price_step(bb) }
            (_, true) => { let bb = bid?; bb - a.step * price_step(bb) }
            (_, false) => { let ba = ask?; ba + a.step * price_step(ba) }
        };
        let st = price_step(raw);
        let px = if a.side > 0 { raw.div_euclid(st) * st } else { (raw + st - 1).div_euclid(st) * st };
        if px > 0 { Some(px) } else { None }
    }

    /// Extra margin (USD, may be negative) that moving to leverage `new` takes from the free balance:
    /// a decrease tops the isolated position margin up to |q| * mark / new (initial margin formula of the
    /// Hyperliquid docs); resting orders are re-reserved at the new leverage. An increase leaves the position
    /// margin in place (docs: "The leverage of an existing position can be increased without closing the
    /// position. Leverage is only checked upon opening a position."); whether Hyperliquid releases margin on an
    /// increase is not documented and is not modelled.
    fn leverage_need(&self, new: u32) -> f64 {
        let a = &self.acct;
        let mut need = 0.0;
        if a.pos != 0 && new < a.lev {
            need += (btc(a.pos.abs()) * self.mark / new as f64 - a.margin).max(0.0);
        }
        for o in self.orders.iter() {
            need += o.reserved * o.lev as f64 / new as f64 - o.reserved;
        }
        need
    }

    /// Hyperliquid `updateLeverage` (isolated). Allowed with an open position and with resting orders; a change
    /// that needs more margin than the free balance is refused (LEVERAGE_MARGIN). Applied at the exchange time.
    pub fn update_leverage(&mut self, new: u32) -> i32 {
        let old = self.acct.lev;
        if new == old {
            return reject::NONE;
        }
        self.out.lev_changed = true;
        let need = self.leverage_need(new);
        if need > self.acct.free() + 1e-9 {
            self.out.lev_reject = reject::LEVERAGE_MARGIN;
            self.out.n_rejects += 1;
            self.out.last_reject = reject::LEVERAGE_MARGIN;
            self.trace_event(ev::REJECT, -1, 0, 0, old as i64, 0, 0.0, 0, reject::LEVERAGE_MARGIN, -1);
            return reject::LEVERAGE_MARGIN;
        }
        if self.acct.pos != 0 && new < old {
            let top = (btc(self.acct.pos.abs()) * self.mark / new as f64 - self.acct.margin).max(0.0);
            self.acct.margin += top;
            self.acct.balance -= top;
        }
        let mut delta = 0.0;
        for o in self.orders.iter_mut() {
            let r = o.reserved * o.lev as f64 / new as f64;
            delta += r - o.reserved;
            o.reserved = r;
            o.lev = new;
        }
        self.acct.reserved = (self.acct.reserved + delta).max(0.0);
        self.acct.lev = new;
        self.trace_event(ev::LEVERAGE, -1, 0, 0, old as i64, 0, 0.0, 0, new as i32, -1);
        reject::NONE
    }

    /// Test helper: execute an (order, leverage) action at the current exchange time.
    pub fn execute_action_for_test(&mut self, idx: usize, lev_idx: usize) {
        self.execute_action(idx, lev_idx, tpsl_opt::KEEP, tpsl_opt::KEEP);
    }
    pub fn execute_full_action_for_test(&mut self, idx: usize, lev_idx: usize, sl: usize, tp: usize) {
        self.execute_action(idx, lev_idx, sl, tp);
    }
    pub fn execute_cont_for_test(&mut self, a: &ContAction) {
        let act = self.resolve_cont(a);
        self.execute_act(&act);
    }

    /// Discrete action (catalog index, leverage index, SL / TP option) -> resolved action.
    pub fn resolve_discrete(&self, idx: usize, lev_idx: usize, sl: usize, tp: usize) -> Act {
        let c = &self.cfg;
        let el = |opt: usize, v: &Vec<f64>| match opt {
            tpsl_opt::KEEP => Tpsl::Keep,
            tpsl_opt::CANCEL => Tpsl::Cancel,
            k => Tpsl::Set(v[k - tpsl_opt::SET0]),
        };
        let taker = c.action_set.is_taker();
        Act { order: self.catalog[idx], lev: c.lev_of(lev_idx),
              sl: if taker { el(sl, &c.sl_bps) } else { Tpsl::Keep },
              tp: if taker { el(tp, &c.tp_bps) } else { Tpsl::Keep } }
    }

    /// Continuous action -> resolved action (the caller has checked the domain: `Config::check_cont`).
    pub fn resolve_cont(&self, a: &ContAction) -> Act {
        let mut order = self.catalog[a.kind];
        if a.kind == cont_order::BUY || a.kind == cont_order::SELL {
            order.size_frac = a.frac;
        }
        let el = |k: usize, d: f64| match k {
            tpsl_opt::KEEP => Tpsl::Keep,
            tpsl_opt::CANCEL => Tpsl::Cancel,
            _ => Tpsl::Set(d),
        };
        Act { order, lev: a.lev, sl: el(a.sl_kind, a.sl_bps), tp: el(a.tp_kind, a.tp_bps) }
    }

    /// Limit of an aggressive IOC in `TakerTpsl`: `ioc_protection` beyond the mark (buy above, sell below), rounded
    /// toward the mark; depends only on the exchange mark, not on the execution variant.
    fn taker_limit(&self, side: i8) -> i64 {
        let raw = self.mark * (1.0 + side as f64 * self.cfg.ioc_protection) * PX_SCALE;
        round_px_toward(raw, side)
    }

    fn execute_action(&mut self, idx: usize, lev_idx: usize, sl: usize, tp: usize) {
        let act = self.resolve_discrete(idx, lev_idx, sl, tp);
        self.execute_act(&act);
    }

    /// Execution shared by both action modes, in the fixed order: leverage, order, SL, TP.
    fn execute_act(&mut self, act: &Act) {
        self.execute_order(act.order, act.lev);
        if self.cfg.action_set.is_taker() {
            self.out.sl_px_pre = self.sl.map_or(0.0, |g| usd(g.px));
            self.apply_tpsl(0, act.sl);
            self.out.sl_px_post = self.sl.map_or(0.0, |g| usd(g.px));
            self.apply_tpsl(1, act.tp);
        }
    }

    fn execute_order(&mut self, a: ActionDef, target: u32) {
        self.update_leverage(target);
        let taker = self.cfg.action_set.is_taker();
        match a.op {
            Op::Noop => {}
            Op::CancelAll => self.cancel_all(),
            Op::Close => {
                let pos = self.acct.pos;
                if pos == 0 {
                    self.reject(reject::NO_POSITION, 0, 0, 0);
                    return;
                }
                let side: i8 = if pos > 0 { -1 } else { 1 };
                let lev = self.acct.lev;
                if taker {
                    let px = self.taker_limit(side);
                    self.submit(Op::Ioc, side, px, pos.abs(), lev, true);
                    return;
                }
                // reduce-only IOC with a limit `close_slippage` beyond the mark (buy above, sell below)
                let raw = (self.mark * (1.0 + side as f64 * self.cfg.close_slippage) * PX_SCALE).round() as i64;
                let st = price_step(raw);
                let px = if side > 0 { (raw + st - 1).div_euclid(st) * st } else { raw.div_euclid(st) * st };
                self.submit(Op::Ioc, side, px, pos.abs(), lev, true);
            }
            Op::Ioc if self.cfg.action_set == ActionSet::TakerTarget => {
                let lev = self.acct.lev;
                let px = self.taker_limit(a.side);
                let tgt = self.target_lots(a.side, px, a.size_frac, lev);
                let (side, lots, reduce_only) = self.target_order(tgt);
                if lots == 0 {
                    // already at the target: nothing to send (recorded as SIZE_ZERO, like an empty order)
                    self.reject(reject::SIZE_ZERO, a.side, px, 0);
                    return;
                }
                let px = if side == a.side { px } else { self.taker_limit(side) };
                self.submit(Op::Ioc, side, px, lots, lev, reduce_only);
            }
            Op::Ioc if taker => {
                let lev = self.acct.lev;
                let px = self.taker_limit(a.side);
                let lots = self.order_lots(a.side, px, a.size_frac, lev);
                self.submit(Op::Ioc, a.side, px, lots, lev, false);
            }
            Op::Gtc | Op::Alo | Op::Ioc => {
                let lev = self.acct.lev;
                let Some(px) = self.action_price(&a) else {
                    if self.config().exec.estimated() {
                        // the price reference itself is not available from the data
                        let pricing_side: i8 = if (a.op == Op::Ioc) == (a.side > 0) { 1 } else { -1 };
                        let r = self.est_top(pricing_side).err().unwrap_or(data_limit::UNCALIBRATED);
                        self.out.act_status = act_status::NO_FILL;
                        self.data_limit(r, a.side, 0, 0);
                        return;
                    }
                    self.out.act_status = act_status::REJECT;
                    self.out.act_reason = short_reason::NO_DATA;
                    self.reject(reject::NO_BOOK, a.side, 0, 0);
                    return;
                };
                let lots = self.order_lots(a.side, px, a.size_frac, lev);
                self.submit(a.op, a.side, px, lots, lev, false);
            }
        }
    }

    // ------------------------------------------------------------------------------------- stepping
    fn capture_before(&mut self) {
        let o = &mut self.out;
        *o = StepOut::default();
        o.t_before = self.t_decision;
        o.equity_before = self.acct.equity(self.mark);
        o.balance_before = self.acct.balance;
        o.margin_before = self.acct.margin;
        o.upnl_before = self.acct.upnl(self.mark);
        o.mark_before = self.mark;
        o.pos_before = self.acct.pos;
    }

    /// One decision: action arrives at t_d + latency, observation for the next decision is taken at
    /// t_next - obs_delay, accounting state at t_next.
    pub fn step(&mut self, action: usize, lev_idx: usize, sl: usize, tp: usize, obs: &mut [f32], mask: &mut [bool]) {
        if self.done {
            return self.step_act(None, action as i64, obs, mask);
        }
        let act = self.resolve_discrete(action, lev_idx, sl, tp);
        self.step_act(Some(act), action as i64, obs, mask)
    }

    /// One decision of the continuous mode (domain checked by the caller: `Config::check_cont`).
    pub fn step_cont(&mut self, a: &ContAction, obs: &mut [f32], mask: &mut [bool]) {
        if self.done {
            return self.step_act(None, a.kind as i64, obs, mask);
        }
        let act = self.resolve_cont(a);
        self.step_act(Some(act), a.kind as i64, obs, mask)
    }

    fn step_act(&mut self, act: Option<Act>, trace_action: i64, obs: &mut [f32], mask: &mut [bool]) {
        let c = self.config();
        if self.done {
            self.out = StepOut { t_before: self.t_decision, t_after: self.t_decision, terminated: self.out.terminated,
                                 truncated: self.out.truncated, ..Default::default() };
            self.fill_obs(obs);
            mask.iter_mut().for_each(|x| *x = false);
            mask[0] = true;
            let na = self.catalog.len();
            mask[na..].iter_mut().for_each(|x| *x = true);
            return;
        }
        // accounting "before" state is the state at the decision time
        self.process_until(self.t_decision);
        self.capture_before();
        if let Some(tr) = self.trace.as_mut() {
            tr.d_t.push(self.t_decision);
            tr.d_action.push(trace_action);
            tr.d_lev.push(act.map_or(0, |a| a.lev));
            tr.d_obs_t.push(self.t_decision - c.obs_delay_ns);
        }
        self.record_book(frame::DECISION);
        let t_arrive = self.t_decision + c.action_latency_ns;
        self.process_until(t_arrive);
        self.out.pos_act_before = self.acct.pos;
        let act = act.expect("live episode needs an action");
        self.execute_act(&act);
        self.out.pos_act_after = self.acct.pos;
        self.record_book(frame::ACTION);
        let t_next = self.t_decision + c.decision_interval_ns;
        let t_obs = t_next - c.obs_delay_ns;
        self.process_until(t_obs);
        self.fill_obs(obs);
        self.fill_mask(mask);
        self.reset_flow();
        self.fired_since_obs = [0, 0];
        self.process_until(t_next);
        self.t_decision = t_next;
        self.step_idx += 1;
        let o = &mut self.out;
        o.t_after = t_next;
        o.equity_after = self.acct.equity(self.mark);
        o.balance_after = self.acct.balance;
        o.margin_after = self.acct.margin;
        o.upnl_after = self.acct.upnl(self.mark);
        o.mark_after = self.mark;
        o.pos_after = self.acct.pos;
        o.snapshot_age_s = (t_next - self.last_snap_t) as f64 * 1e-9;
        o.sl_active = self.sl.is_some();
        o.tp_active = self.tp.is_some();
        o.sl_px_end = self.sl.map_or(0.0, |g| usd(g.px));
        o.tp_px_end = self.tp.map_or(0.0, |g| usd(g.px));
        o.lev_after = self.acct.lev;
        o.terminated = o.equity_after < c.min_equity_terminate;
        o.truncated = !o.terminated && (t_next >= self.t_end || (o.data_limited && !c.data_limit_continue));
        if o.terminated || o.truncated {
            self.done = true;
            // mtm_v2: no forced close, the open position is valued at the mark; resting orders lapse
            let orders = std::mem::take(&mut self.orders);
            for od in orders {
                self.acct.reserved -= od.reserved;
            }
            self.acct.reserved = 0.0;
            self.sl = None;
            self.tp = None;
        }
    }

    /// Observation at reset (no action executed yet).
    pub fn initial_obs(&mut self, obs: &mut [f32], mask: &mut [bool]) {
        self.fill_obs(obs);
        self.fill_mask(mask);
        self.reset_flow();
        self.fired_since_obs = [0, 0];
    }

    /// mask[..A] = order element at the current leverage, mask[A..A + n_lev] = leverage element.
    pub fn fill_mask(&self, mask: &mut [bool]) {
        if self.cfg.policy_input == PolicyInput::Account {
            return self.fill_mask_account(mask);
        }
        let cat = &self.catalog;
        let has_orders = !self.orders.is_empty();
        let mid = self.mid();
        let lev = self.acct.lev;
        let free = self.acct.free();
        let (ask, bid) = (self.top_px(1), self.top_px(-1));
        for (j, &l) in self.cfg.leverages.iter().enumerate() {
            mask[cat.len() + j] = l == lev || self.leverage_need(l) <= free + 1e-9;
        }
        for (i, a) in cat.iter().enumerate() {
            mask[i] = match a.op {
                Op::Noop => true,
                Op::CancelAll => has_orders,
                Op::Close => self.acct.pos != 0,
                _ => {
                    if a.op != Op::Ioc && self.orders.len() >= self.cfg.max_open_orders {
                        false
                    } else if let Some(px) = self.action_price_from(a, ask, bid) {
                        let lots = self.order_lots(a.side, px, a.size_frac, lev);
                        let alo_bad = a.op == Op::Alo
                            && ((a.side > 0 && ask.map(|b| px >= b).unwrap_or(false))
                                || (a.side < 0 && bid.map(|b| px <= b).unwrap_or(false)));
                        lots > 0 && btc(lots) * mid >= self.m.min_notional && !alo_bad
                    } else {
                        false
                    }
                }
            };
        }
    }

    /// `Account` policy input: the mask follows only the own account and the exchange mark price (order size and
    /// minimum notional valued at the mark); whether an order crosses, rests or fills is decided by the execution
    /// model at arrival (e.g. ALO_CROSS reject), not revealed to the policy beforehand.
    fn fill_mask_account(&self, mask: &mut [bool]) {
        let cat = &self.catalog;
        let lev = self.acct.lev;
        let free = self.acct.free();
        for j in 0..self.cfg.n_lev() {
            let l = self.cfg.lev_of(j);
            mask[cat.len() + j] = l == lev || self.leverage_need(l) <= free + 1e-9;
        }
        let pm = (self.mark * PX_SCALE).round() as i64;
        let taker = self.cfg.action_set.is_taker();
        if self.cfg.action_mode == ActionMode::Continuous {
            // kinds only: buy / sell are offered whenever the mark is known; the size is not bounded from below by
            // the account (an order that cannot be executed at arrival is refused there with its reason)
            mask[cont_order::NOOP] = true;
            mask[cont_order::CLOSE] = self.acct.pos != 0;
            mask[cont_order::BUY] = pm > 0;
            mask[cont_order::SELL] = pm > 0;
        } else {
        for (i, a) in cat.iter().enumerate() {
            mask[i] = match a.op {
                Op::Noop => true,
                Op::CancelAll => !self.orders.is_empty(),
                Op::Close => self.acct.pos != 0,
                _ => {
                    if a.op != Op::Ioc && self.orders.len() >= self.cfg.max_open_orders {
                        false
                    } else if pm > 0 && self.cfg.action_set == ActionSet::TakerTarget {
                        // target: offered when it moves the position and the order passes the entry checks
                        // (reduce-only orders have no minimum notional, as in `submit`)
                        let px = self.taker_limit(a.side);
                        let (_, lots, ro) = self.target_order(self.target_lots(a.side, px, a.size_frac, lev));
                        lots > 0 && (ro || btc(lots) * self.mark >= self.m.min_notional)
                    } else if pm > 0 {
                        // taker: sized at the protected limit exactly as at execution (mark-based)
                        let px = if taker { self.taker_limit(a.side) } else { pm };
                        let lots = self.order_lots(a.side, px, a.size_frac, lev);
                        lots > 0 && btc(lots) * self.mark >= self.m.min_notional
                    } else {
                        false
                    }
                }
            };
        }
        }
        if taker {
            // SL / TP elements: keep always; cancel only with an active trigger; set always offered (refused at
            // arrival without a position: the order element of the same action may open one)
            let base = cat.len() + self.cfg.n_lev();
            let (ns, nt) = (self.cfg.n_sl(), self.cfg.n_tp());
            for j in 0..ns {
                mask[base + j] = j != tpsl_opt::CANCEL || self.sl.is_some();
            }
            for j in 0..nt {
                mask[base + ns + j] = j != tpsl_opt::CANCEL || self.tp.is_some();
            }
        }
    }

    /// `Account` policy observation (OBS_ACCOUNT fields): position, entry, margin, upnl, equity, leverage, free
    /// balance, liquidation price, own resting orders (price and remaining size; not the simulated queue ahead),
    /// episode progress and own events of the last step. Prices in bps vs the mark (market data).
    fn fill_obs_account(&self, o: &mut [f32]) {
        let c = &self.cfg;
        let mark = self.mark;
        let eq0 = c.equity0;
        let bps = |p: f64| ((p / mark - 1.0) * 1e4) as f32;
        let a = &self.acct;
        let mut k = 0;
        let mut put = |v: f32, k: &mut usize| {
            o[*k] = if v.is_finite() { v } else { 0.0 };
            *k += 1;
        };
        put((btc(a.pos) * mark / eq0) as f32, &mut k);
        put(if a.pos != 0 { bps(a.entry) } else { 0.0 }, &mut k);
        put((a.margin / eq0) as f32, &mut k);
        put((a.upnl(mark) / eq0) as f32, &mut k);
        put((a.equity(mark) / eq0 - 1.0) as f32, &mut k);
        put((a.lev as f64 / self.m.max_leverage as f64) as f32, &mut k);
        put((a.free() / eq0) as f32, &mut k);
        let liq = if a.pos != 0 {
            let q = btc(a.pos);
            bps((a.margin - q * a.entry) / (q.abs() * self.m.mmr - q))
        } else {
            0.0
        };
        put(liq, &mut k);
        put(self.orders.len() as f32, &mut k);
        for s in [1i8, -1i8] {
            let best = self.orders.iter().filter(|x| x.side == s).min_by_key(|x| if s > 0 { -x.px } else { x.px });
            match best {
                Some(x) => {
                    put(1.0, &mut k);
                    put(bps(usd(x.px)), &mut k);
                    put(btc(x.remaining).ln_1p() as f32, &mut k);
                }
                None => {
                    for _ in 0..3 {
                        put(0.0, &mut k);
                    }
                }
            }
        }
        put(self.step_idx as f32 / ((c.episode_len_ns / c.decision_interval_ns) as f32), &mut k);
        put(if self.out.liquidated { 1.0 } else { 0.0 }, &mut k);
        put(self.out.last_reject as f32, &mut k);
        put(self.out.n_fills as f32, &mut k);
        assert_eq!(k, OBS_ACCOUNT);
        if c.action_set.is_taker() {
            // own active triggers (bps vs the mark) and whether one fired in the last step
            for g in [self.sl, self.tp] {
                match g {
                    Some(g) => {
                        put(1.0, &mut k);
                        put(bps(usd(g.px)), &mut k);
                    }
                    None => {
                        put(0.0, &mut k);
                        put(0.0, &mut k);
                    }
                }
            }
            put(self.fired_since_obs[0] as f32, &mut k);
            put(self.fired_since_obs[1] as f32, &mut k);
            assert_eq!(k, OBS_ACCOUNT + OBS_TPSL);
        }
    }

    pub fn fill_obs(&self, o: &mut [f32]) {
        let c = &self.cfg;
        if c.policy_input == PolicyInput::Account {
            return self.fill_obs_account(o);
        }
        let mid = self.mid();
        let eq0 = c.equity0;
        let bps = |p: f64| ((p / mid - 1.0) * 1e4) as f32;
        let (bb, ba) = (self.best_bid().map(usd).unwrap_or(mid), self.best_ask().map(usd).unwrap_or(mid));
        let a = &self.acct;
        let eq = a.equity(self.mark);
        let mut k = 0;
        let mut put = |v: f32, k: &mut usize| {
            o[*k] = if v.is_finite() { v } else { 0.0 };
            *k += 1;
        };
        put(((mid / self.ref_mid).ln() * 1e2) as f32, &mut k);
        put(((ba - bb) / mid * 1e4) as f32, &mut k);
        put(((btc(self.flow_buy)).ln_1p()) as f32, &mut k);
        put(((btc(self.flow_sell)).ln_1p()) as f32, &mut k);
        put(((self.flow_n as f64).ln_1p()) as f32, &mut k);
        let vwap = if self.flow_buy + self.flow_sell > 0 {
            self.flow_notional / btc(self.flow_buy + self.flow_sell)
        } else {
            mid
        };
        put(bps(vwap), &mut k);
        put(bps(self.mark), &mut k);
        put(bps(self.oracle), &mut k);
        put((self.ctx_funding * 1e4) as f32, &mut k);
        let next_f = self.m.fund_t.get(self.i_fund).copied().unwrap_or(self.t + 3_600_000_000_000);
        put(((next_f - self.t) as f64 / 3.6e12) as f32, &mut k);
        put(((self.t - self.last_snap_t) as f64 * 1e-9) as f32, &mut k);
        // account
        put((btc(a.pos) * mid / eq0) as f32, &mut k);
        put(if a.pos != 0 { bps(a.entry) } else { 0.0 }, &mut k);
        put((a.margin / eq0) as f32, &mut k);
        put((a.upnl(self.mark) / eq0) as f32, &mut k);
        put((eq / eq0 - 1.0) as f32, &mut k);
        put((a.lev as f64 / self.m.max_leverage as f64) as f32, &mut k);
        put((a.free() / eq0) as f32, &mut k);
        let liq = if a.pos != 0 {
            // mark at which margin + upnl == maintenance
            let q = btc(a.pos);
            let px = (a.margin - q * a.entry) / (q.abs() * self.m.mmr - q);
            bps(px)
        } else {
            0.0
        };
        put(liq, &mut k);
        // open orders: count, nearest bid / ask order (price bps, queue ahead, remaining)
        put(self.orders.len() as f32, &mut k);
        for s in [1i8, -1i8] {
            let best = self
                .orders
                .iter()
                .filter(|x| x.side == s)
                .min_by_key(|x| if s > 0 { -x.px } else { x.px });
            match best {
                Some(x) => {
                    put(1.0, &mut k);
                    put(bps(usd(x.px)), &mut k);
                    put(btc(x.queue_ahead).ln_1p() as f32, &mut k);
                    put(btc(x.remaining).ln_1p() as f32, &mut k);
                }
                None => {
                    for _ in 0..4 {
                        put(0.0, &mut k);
                    }
                }
            }
        }
        put(self.step_idx as f32 / ((c.episode_len_ns / c.decision_interval_ns) as f32), &mut k);
        put(if self.out.liquidated { 1.0 } else { 0.0 }, &mut k);
        put(self.out.last_reject as f32, &mut k);
        put(self.out.n_fills as f32, &mut k);
        assert_eq!(k, OBS_FIXED);
        for j in 0..c.obs_levels {
            let (p, s) = self.bids.get(j).copied().map(|x| (bps(usd(x.0)), btc(x.1).ln_1p() as f32)).unwrap_or((0.0, 0.0));
            put(p, &mut k);
            put(s, &mut k);
        }
        for j in 0..c.obs_levels {
            let (p, s) = self.asks.get(j).copied().map(|x| (bps(usd(x.0)), btc(x.1).ln_1p() as f32)).unwrap_or((0.0, 0.0));
            put(p, &mut k);
            put(s, &mut k);
        }
        if c.exec.estimated() {
            // estimate at the observation time; prices in bps vs the last trade (robust in archive gaps)
            let lt = if self.i_tr > 0 { usd(self.m.tr_px[self.i_tr - 1]) } else { mid };
            for side in [-1i8, 1i8] {
                match self.est_top_ext(side) {
                    Ok((p, sz, wide, src)) => {
                        put(((usd(p) / lt - 1.0) * 1e4) as f32, &mut k);
                        put(btc(sz).ln_1p() as f32, &mut k);
                        put(1.0, &mut k);
                        put(if src == est_source::SNAPSHOT { 1.0 } else { 0.0 }, &mut k);
                        put(if src == est_source::TRADE { 1.0 } else { 0.0 }, &mut k);
                        put(if wide { 1.0 } else { 0.0 }, &mut k);
                    }
                    Err(_) => {
                        for _ in 0..6 {
                            put(0.0, &mut k);
                        }
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------------------- trace
    fn trace_event(&mut self, kind: i32, oid: i64, side: i8, px: i64, sz: i64, qa: i64, fee: f64, fk: i32,
                   code: i32, tid: i64) {
        let (t, step) = (self.t, self.step_idx);
        if let Some(tr) = self.trace.as_mut() {
            tr.e_t.push(t);
            tr.e_kind.push(kind);
            tr.e_oid.push(oid);
            tr.e_side.push(side);
            tr.e_px.push(px);
            tr.e_sz.push(sz);
            tr.e_queue_ahead.push(qa);
            tr.e_fee.push(fee);
            tr.e_fill_kind.push(fk);
            tr.e_code.push(code);
            tr.e_hist_tid.push(tid);
            tr.e_step.push(step);
        }
    }

    #[cold]
    #[inline(never)]
    fn record_book(&mut self, kind: u8) {
        if self.trace.is_none() {
            return;
        }
        let l = self.m.levels;
        let t = match kind {
            frame::DECISION => self.t_decision,
            frame::SNAPSHOT => self.last_snap_t,
            _ => self.t,
        };
        // book frames only inside the trace window (events and decisions are always recorded)
        if t < self.trace_book_window.0 || t >= self.trace_book_window.1 {
            return;
        }
        let (mark, acct) = (self.mark, self.acct.clone());
        if let Some(tr) = self.trace.as_mut() {
            let row = tr.b_t.len() as u32;
            tr.b_t.push(t);
            tr.b_is_decision.push(kind == frame::DECISION);
            tr.b_kind.push(kind);
            tr.b_mark.push(mark);
            tr.b_pos.push(acct.pos);
            tr.b_entry.push(acct.entry);
            tr.b_equity.push(acct.equity(mark));
            tr.b_balance.push(acct.balance);
            tr.b_margin.push(acct.margin);
            tr.b_lev.push(acct.lev);
            for o in self.orders.iter() {
                tr.o_row.push(row);
                tr.o_oid.push(o.oid as i64);
                tr.o_side.push(o.side);
                tr.o_px.push(o.px);
                tr.o_remaining.push(o.remaining);
                tr.o_queue_ahead.push(o.queue_ahead);
            }
            for j in 0..l {
                let b = self.bids.get(j).copied().unwrap_or((0, 0));
                let a = self.asks.get(j).copied().unwrap_or((0, 0));
                tr.b_bid_px.push(b.0);
                tr.b_bid_sz.push(b.1);
                tr.b_ask_px.push(a.0);
                tr.b_ask_sz.push(a.1);
            }
        }
    }
}
