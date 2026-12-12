//! Engine unit tests on small synthetic markets (no data files).
use crate::engine::*;
use std::sync::Arc;

const S: i64 = 1_000_000_000; // 1 s in ns
const L: usize = 3;

/// Book around 50 000 USD: bids 49 999 / 49 998 / 49 997, asks 50 001 / 50 002 / 50 003 (whole dollars).
fn px(usd_: i64) -> i64 {
    usd_ * 10
}

struct MB {
    m: Market,
}
impl MB {
    fn new() -> Self {
        MB {
            m: Market {
                levels: L,
                snap_t: vec![],
                bid_px: vec![],
                bid_sz: vec![],
                ask_px: vec![],
                ask_sz: vec![],
                tr_t: vec![],
                tr_px: vec![],
                tr_sz: vec![],
                tr_side: vec![],
                tr_tid: vec![],
                mk_t: vec![0, 3600 * S],
                mark_px: vec![50_000.0, 50_000.0],
                oracle_px: vec![50_000.0, 50_000.0],
                ctx_funding: vec![0.0, 0.0],
                fund_t: vec![],
                fund_rate: vec![],
                fund_ref_px: vec![],
                taker_rate: 0.00045,
                maker_rate: 0.00015,
                mmr: 0.0125,
                max_leverage: 40,
                min_notional: 10.0,
                end_ns: 0,
            },
        }
    }
    fn snap(mut self, t: i64, bids: [(i64, i64); L], asks: [(i64, i64); L]) -> Self {
        self.m.snap_t.push(t);
        for j in 0..L {
            self.m.bid_px.push(px(bids[j].0));
            self.m.bid_sz.push(bids[j].1);
            self.m.ask_px.push(px(asks[j].0));
            self.m.ask_sz.push(asks[j].1);
        }
        self
    }
    fn std_snap(self, t: i64) -> Self {
        self.snap(t, [(49_999, 500), (49_998, 500), (49_997, 500)], [(50_001, 500), (50_002, 500), (50_003, 500)])
    }
    fn trade(mut self, t: i64, p: i64, sz: i64, side: i8) -> Self {
        let tid = self.m.tr_t.len() as i64 + 100;
        self.m.tr_t.push(t);
        self.m.tr_px.push(px(p));
        self.m.tr_sz.push(sz);
        self.m.tr_side.push(side);
        self.m.tr_tid.push(tid);
        self
    }
    fn mark(mut self, t: i64, p: f64) -> Self {
        let i = self.m.mk_t.partition_point(|&x| x <= t);
        self.m.mk_t.insert(i, t);
        self.m.mark_px.insert(i, p);
        self.m.oracle_px.insert(i, p);
        self.m.ctx_funding.insert(i, 0.0);
        self
    }
    fn funding(mut self, t: i64, rate: f64, ref_px: f64) -> Self {
        self.m.fund_t.push(t);
        self.m.fund_rate.push(rate);
        self.m.fund_ref_px.push(ref_px);
        self
    }
    fn deep_snap(self, t: i64) -> Self {
        self.snap(t, [(49_999, 5_000), (49_998, 5_000), (49_997, 5_000)], [(50_001, 5_000), (50_002, 5_000), (50_003, 5_000)])
    }
    fn end(self, t: i64) -> Self {
        self.std_snap(t)
    }
}

fn cfg(cm: CancelModel) -> Config {
    Config {
        action_set: ActionSet::Limit, ioc_protection: 0.0, tpsl_protection: 0.0, sl_bps: vec![], tp_bps: vec![],
        action_mode: ActionMode::Discrete, cont: ContSpec::default(),
        decision_interval_ns: 60 * S,
        obs_delay_ns: 0,
        action_latency_ns: 0,
        episode_len_ns: 600 * S,
        warmup_ns: 0,
        equity0: 10_000.0,
        cancel_model: cm,
        max_open_orders: 4,
        min_equity_terminate: 10.0,
        close_slippage: 0.05,
        obs_levels: L,
        price_steps: vec![0, 1],
        size_fracs: vec![0.5, 1.0],
        leverages: vec![1, 5],
        exec: ExecModel::S3,
        policy_input: PolicyInput::Engine,
        data_limit_continue: false,
        liquidation: LiqModel::MarkV1,
    }
}

fn ep(mb: MB, cm: CancelModel, t0: i64) -> Episode {
    let m = Arc::new(mb.m);
    let c = Arc::new(cfg(cm));
    let cat = Arc::new(c.catalog());
    let mut e = Episode::new(m, c, cat, true);
    e.seek(t0);
    e
}

fn equity_identity(e: &Episode, eq0: f64) {
    let lhs = e.acct.equity(e.mark) - eq0;
    let rhs = e.out.realized + e.acct.upnl(e.mark) + e.out.funding - e.out.fees - e.out.bad_debt * 0.0;
    assert!((lhs - rhs).abs() < 1e-6, "equity identity {lhs} vs {rhs}");
}

#[test]
fn price_rules() {
    assert!(is_valid_price(px(50_001)));
    assert!(!is_valid_price(500_013)); // 50 001.3 has 6 significant figures
    assert!(is_valid_price(99_995)); // 9 999.5
    assert!(is_valid_price(px(123_456))); // integer prices are always valid
    assert_eq!(price_step(px(50_000)), 10);
    assert_eq!(price_step(99_995), 1);
}

#[test]
fn queue_priority_and_partial_fill() {
    // resting buy at best bid behind 500 lots; sell aggressors print 300 then 400 at that price
    let mb = MB::new().std_snap(0).trade(10 * S, 49_999, 300, -1).trade(20 * S, 49_999, 400, -1).end(1000 * S);
    let mut e = ep(mb, CancelModel::Back, 1 * S);
    e.process_until(1 * S);
    assert_eq!(e.submit(Op::Gtc, 1, px(49_999), 250, 1, false), reject::NONE);
    assert_eq!(e.orders[0].queue_ahead, 500);
    e.process_until(15 * S);
    assert_eq!(e.orders[0].queue_ahead, 200);
    assert_eq!(e.acct.pos, 0);
    e.process_until(25 * S);
    // 400 lots: 200 to the queue ahead, 200 to the agent (partial), 50 remain
    assert_eq!(e.acct.pos, 200);
    assert_eq!(e.orders[0].remaining, 50);
    let fee = btc(200) * 49_999.0 * 0.00015;
    assert!((e.out.fees - fee).abs() < 1e-9);
    equity_identity(&e, 10_000.0);
}

#[test]
fn trade_through_fills_without_queue() {
    let mb = MB::new().std_snap(0).trade(10 * S, 49_997, 1000, -1).end(1000 * S);
    let mut e = ep(mb, CancelModel::Back, 1 * S);
    e.process_until(1 * S);
    e.submit(Op::Gtc, 1, px(49_998), 300, 1, false); // 500 ahead at 49 998
    e.process_until(11 * S);
    assert_eq!(e.acct.pos, 300); // trade at a worse price swept our level
    let tr = e.trace.as_ref().unwrap();
    assert_eq!(*tr.e_fill_kind.last().unwrap(), fill_kind::MAKER_TRADE_THROUGH);
}

#[test]
fn trade_volume_is_not_used_twice() {
    // two agent bids at the same price, 150 lots of aggressor volume, nothing ahead (new price level)
    let mb = MB::new().std_snap(0).trade(10 * S, 50_000, 150, -1).end(1000 * S);
    let mut e = ep(mb, CancelModel::Back, 1 * S);
    e.process_until(1 * S);
    e.submit(Op::Gtc, 1, px(50_000), 100, 1, false);
    e.submit(Op::Gtc, 1, px(50_000), 100, 1, false);
    assert_eq!(e.orders[0].queue_ahead, 0);
    e.process_until(11 * S);
    assert_eq!(e.acct.pos, 150);
    assert_eq!(e.orders.len(), 1);
    assert_eq!(e.orders[0].remaining, 50); // time priority: first order filled completely
}

#[test]
fn cancel_models_shrink_queue() {
    let mk = |cm| {
        let mb = MB::new()
            .std_snap(0)
            .snap(5 * S, [(49_999, 300), (49_998, 500), (49_997, 500)], [(50_001, 500), (50_002, 500), (50_003, 500)])
            .end(1000 * S);
        let mut e = ep(mb, cm, 1 * S);
        e.process_until(1 * S);
        e.submit(Op::Gtc, 1, px(49_999), 100, 1, false);
        e.process_until(6 * S);
        e.orders[0].queue_ahead
    };
    assert_eq!(mk(CancelModel::Front), 300);
    assert_eq!(mk(CancelModel::Proportional), 300);
    assert_eq!(mk(CancelModel::Back), 300); // ahead can never exceed the displayed size
    // 300 lots join behind the agent (500 -> 800), then 100 lots leave (800 -> 700): the models differ
    let mk2 = |cm| {
        let a = [(50_001, 500), (50_002, 500), (50_003, 500)];
        let mb = MB::new()
            .std_snap(0)
            .snap(5 * S, [(49_999, 800), (49_998, 500), (49_997, 500)], a)
            .snap(7 * S, [(49_999, 700), (49_998, 500), (49_997, 500)], a)
            .end(1000 * S);
        let mut e = ep(mb, cm, 1 * S);
        e.process_until(1 * S);
        e.submit(Op::Gtc, 1, px(49_999), 100, 1, false);
        e.process_until(8 * S);
        e.orders[0].queue_ahead
    };
    assert_eq!(mk2(CancelModel::Front), 400);
    assert_eq!(mk2(CancelModel::Proportional), 437); // floor(500 * 700 / 800)
    assert_eq!(mk2(CancelModel::Back), 500);
}

#[test]
fn cancel_near_fill_respects_event_order() {
    // trade at 10 s would fill a resting order at the front of a new level
    let build = || MB::new().std_snap(0).trade(10 * S, 50_000, 100, -1).end(1000 * S);
    // cancel processed before the trade -> no fill
    let mut e = ep(build(), CancelModel::Back, 1 * S);
    e.process_until(1 * S);
    e.submit(Op::Gtc, 1, px(50_000), 100, 1, false);
    e.process_until(9 * S);
    e.cancel_all();
    e.process_until(11 * S);
    assert_eq!(e.acct.pos, 0);
    // cancel processed at the trade timestamp -> the trade comes first (events at t precede actions at t)
    let mut e = ep(build(), CancelModel::Back, 1 * S);
    e.process_until(1 * S);
    e.submit(Op::Gtc, 1, px(50_000), 100, 1, false);
    e.process_until(10 * S);
    e.cancel_all();
    assert_eq!(e.acct.pos, 100);
}

#[test]
fn alo_rejects_when_crossing_and_ioc_walks_book() {
    let mb = MB::new().std_snap(0).end(1000 * S);
    let mut e = ep(mb, CancelModel::Back, 1 * S);
    e.process_until(1 * S);
    assert_eq!(e.submit(Op::Alo, 1, px(50_001), 100, 1, false), reject::ALO_CROSS);
    // IOC buy 1200 lots up to 50 002: takes 500 @ 50 001 and 500 @ 50 002, rest expires
    assert_eq!(e.submit(Op::Ioc, 1, px(50_002), 1200, 1, false), reject::NONE);
    assert_eq!(e.acct.pos, 1000);
    assert!(e.orders.is_empty());
    assert_eq!(e.best_ask(), Some(px(50_003)));
    let fee = (btc(500) * 50_001.0 + btc(500) * 50_002.0) * 0.00045;
    assert!((e.out.fees - fee).abs() < 1e-9);
    equity_identity(&e, 10_000.0);
}

#[test]
fn depletion_survives_snapshot_and_is_consumed_by_history() {
    let mb = MB::new()
        .std_snap(0)
        .std_snap(5 * S)
        .trade(7 * S, 50_001, 300, 1)
        .std_snap(9 * S)
        .end(1000 * S);
    let mut e = ep(mb, CancelModel::Back, 1 * S);
    e.process_until(1 * S);
    e.submit(Op::Ioc, 1, px(50_001), 400, 1, false); // take 400 of 500 at 50 001
    assert_eq!(e.asks[0], (px(50_001), 100));
    e.process_until(6 * S); // snapshot shows 500 again in history; net view stays 100
    assert_eq!(e.asks[0], (px(50_001), 100));
    e.process_until(8 * S); // historical buyer took 300 there: it consumes our ledger first
    assert_eq!(e.asks[0], (px(50_001), 100));
    e.process_until(10 * S); // ledger now 100: history shows 500 -> 400 visible
    assert_eq!(e.asks[0], (px(50_001), 400));
}

#[test]
fn snapshot_cross_fills_resting_order() {
    let mb = MB::new()
        .std_snap(0)
        .snap(5 * S, [(49_996, 500), (49_995, 500), (49_994, 500)], [(49_998, 200), (50_000, 500), (50_002, 500)])
        .end(1000 * S);
    let mut e = ep(mb, CancelModel::Back, 1 * S);
    e.process_until(1 * S);
    e.submit(Op::Gtc, 1, px(49_999), 300, 1, false);
    e.process_until(6 * S);
    assert_eq!(e.acct.pos, 200); // only the 200 asks at or below 49 999
    assert_eq!(e.orders[0].remaining, 100);
}

#[test]
fn margin_reject_and_min_notional() {
    let mb = MB::new().std_snap(0).end(1000 * S);
    let mut e = ep(mb, CancelModel::Back, 1 * S);
    e.process_until(1 * S);
    // 10 000 USD at 1x buys at most ~0.19999 BTC at 50 000
    assert_eq!(e.submit(Op::Gtc, 1, px(49_000), 25_000, 1, false), reject::MARGIN);
    assert_eq!(e.submit(Op::Gtc, 1, px(49_000), 25_000, 5, false), reject::NONE);
    assert_eq!(e.submit(Op::Gtc, 1, px(49_000), 10, 5, false), reject::MIN_NOTIONAL); // 4.9 USD
    assert_eq!(e.submit(Op::Gtc, 1, 490_003, 100, 5, false), reject::PRICE_TICK);
}

#[test]
fn funding_paid_by_long_from_isolated_margin() {
    let mb = MB::new()
        .snap(0, [(49_999, 50_000), (49_998, 500), (49_997, 500)], [(50_001, 50_000), (50_002, 500), (50_003, 500)])
        .funding(30 * S, 0.0001, 50_000.0)
        .end(1000 * S);
    let mut e = ep(mb, CancelModel::Back, 1 * S);
    e.process_until(1 * S);
    e.submit(Op::Ioc, 1, px(50_001), 10_000, 5, false); // long 0.1 BTC
    let m0 = e.acct.margin;
    e.process_until(31 * S);
    let pay = -0.1 * 50_000.0 * 0.0001;
    assert!((e.out.funding - pay).abs() < 1e-9);
    assert!((e.acct.margin - (m0 + pay)).abs() < 1e-9);
    equity_identity(&e, 10_000.0);
}

#[test]
fn isolated_liquidation_at_mark() {
    // 40x long 1 BTC (margin ~1250); mark falls 2.5% -> account value below maintenance
    let mb = MB::new()
        .snap(0, [(49_999, 500_000), (49_998, 500), (49_997, 500)], [(50_001, 500_000), (50_002, 500), (50_003, 500)])
        .mark(60 * S, 49_200.0)
        .end(1000 * S);
    let mut m = cfg(CancelModel::Back);
    m.leverages = vec![40];
    let mm = Arc::new(mb.m);
    let c = Arc::new(m);
    let cat = Arc::new(c.catalog());
    let mut e = Episode::new(mm, c, cat, true);
    e.seek(1 * S);
    e.process_until(1 * S);
    assert_eq!(e.submit(Op::Ioc, 1, px(50_001), 100_000, 40, false), reject::NONE);
    assert_eq!(e.acct.pos, 100_000);
    e.process_until(61 * S);
    assert!(e.out.liquidated);
    assert_eq!(e.acct.pos, 0);
    assert!(e.acct.margin.abs() < 1e-9);
    // source split: the liquidation's fee / turnover are attributed to it, never to SL / TP
    assert!((e.out.turnover_liq - 49_200.0).abs() < 1e-6);
    assert!(e.out.fees_liq > 0.0 && e.out.fees_liq < e.out.fees);
    assert_eq!(e.out.fees_tpsl, 0.0);
    // loss = 1 BTC * (50 001 - 49 200) + fees; equity never negative
    let eq = e.acct.equity(e.mark);
    assert!(eq > 0.0 && eq < 10_000.0 - 801.0);
    equity_identity(&e, 10_000.0);
}

#[test]
fn reversal_realizes_and_reopens() {
    let mb = MB::new()
        .snap(0, [(49_999, 50_000), (49_998, 500), (49_997, 500)], [(50_001, 50_000), (50_002, 500), (50_003, 500)])
        .end(1000 * S);
    let mut e = ep(mb, CancelModel::Back, 1 * S);
    e.process_until(1 * S);
    e.submit(Op::Ioc, 1, px(50_001), 10_000, 5, false);
    e.submit(Op::Ioc, -1, px(49_999), 30_000, 5, false); // close 0.1 and open short 0.2
    assert_eq!(e.acct.pos, -20_000);
    assert!((e.out.realized - 0.1 * (49_999.0 - 50_001.0)).abs() < 1e-9);
    assert!((e.acct.margin - 0.2 * 49_999.0 / 5.0).abs() < 1e-6);
    equity_identity(&e, 10_000.0);
}

#[test]
fn leverage_increase_with_open_position_keeps_margin() {
    let mb = MB::new()
        .snap(0, [(49_999, 50_000), (49_998, 500), (49_997, 500)], [(50_001, 50_000), (50_002, 500), (50_003, 500)])
        .end(1000 * S);
    let mut e = ep(mb, CancelModel::Back, 1 * S);
    e.process_until(1 * S);
    e.update_leverage(2);
    assert_eq!(e.submit(Op::Ioc, 1, px(50_001), 10_000, 2, false), reject::NONE); // long 0.1 BTC at 2x
    let (m0, b0) = (e.acct.margin, e.acct.balance);
    assert!((m0 - 0.1 * 50_001.0 / 2.0).abs() < 1e-6);
    assert_eq!(e.update_leverage(10), reject::NONE);
    assert_eq!(e.acct.lev, 10);
    assert_eq!(e.acct.pos, 10_000);
    assert!((e.acct.margin - m0).abs() < 1e-12 && (e.acct.balance - b0).abs() < 1e-12);
    // adding to the position now uses the new leverage
    e.submit(Op::Ioc, 1, px(50_001), 10_000, e.acct.lev, false);
    assert!((e.acct.margin - (m0 + 0.1 * 50_001.0 / 10.0)).abs() < 1e-6);
    equity_identity(&e, 10_000.0);
}

#[test]
fn leverage_decrease_tops_up_margin_or_is_refused() {
    let mb = MB::new()
        .snap(0, [(49_999, 50_000), (49_998, 500), (49_997, 500)], [(50_001, 50_000), (50_002, 500), (50_003, 500)])
        .end(1000 * S);
    let mut e = ep(mb, CancelModel::Back, 1 * S);
    e.process_until(1 * S);
    e.update_leverage(5);
    e.submit(Op::Ioc, 1, px(50_001), 50_000, 5, false); // 0.5 BTC at 5x: margin ~5000
    let eq = e.acct.equity(e.mark);
    assert_eq!(e.update_leverage(2), reject::LEVERAGE_MARGIN); // needs 12 500 > free
    assert_eq!(e.acct.lev, 5);
    assert_eq!(e.out.lev_reject, reject::LEVERAGE_MARGIN);
    assert_eq!(e.update_leverage(4), reject::NONE); // needs 6 250 - 5 000 = 1 250 from free
    assert!((e.acct.margin - 0.5 * 50_000.0 / 4.0).abs() < 1e-6);
    assert!((e.acct.equity(e.mark) - eq).abs() < 1e-9); // margin moved, equity unchanged
    equity_identity(&e, 10_000.0);
}

#[test]
fn leverage_change_rereserves_resting_orders() {
    let mb = MB::new().std_snap(0).end(1000 * S);
    let mut e = ep(mb, CancelModel::Back, 1 * S);
    e.process_until(1 * S);
    e.update_leverage(5);
    assert_eq!(e.submit(Op::Gtc, 1, px(49_000), 10_000, 5, false), reject::NONE);
    assert!((e.acct.reserved - 0.1 * 49_000.0 / 5.0).abs() < 1e-9);
    assert_eq!(e.update_leverage(1), reject::NONE);
    assert!((e.acct.reserved - 0.1 * 49_000.0).abs() < 1e-9);
    assert_eq!(e.orders[0].lev, 1);
}

#[test]
fn reduce_close_and_flip_with_separate_leverage() {
    let mb = MB::new()
        .snap(0, [(49_999, 50_000), (49_998, 500), (49_997, 500)], [(50_001, 50_000), (50_002, 500), (50_003, 500)])
        .end(1000 * S);
    let mut e = ep(mb, CancelModel::Back, 1 * S);
    e.process_until(1 * S);
    e.update_leverage(5);
    e.submit(Op::Ioc, 1, px(50_001), 20_000, 5, false);
    e.submit(Op::Ioc, -1, px(49_999), 5_000, 5, false); // reduce
    assert_eq!(e.acct.pos, 15_000);
    assert!((e.acct.margin - 0.15 * 50_001.0 / 5.0).abs() < 1e-6);
    e.submit(Op::Ioc, -1, px(49_999), 15_000, 5, true); // close (reduce-only)
    assert_eq!(e.acct.pos, 0);
    assert!(e.acct.margin.abs() < 1e-12);
    e.submit(Op::Ioc, -1, px(49_999), 10_000, 5, false);
    e.update_leverage(2);
    e.submit(Op::Ioc, 1, px(50_001), 30_000, 2, false); // flip short 0.1 -> long 0.2 at 2x
    assert_eq!(e.acct.pos, 20_000);
    assert!((e.acct.margin - 0.2 * 50_001.0 / 2.0).abs() < 1e-6);
    equity_identity(&e, 10_000.0);
}

#[test]
fn ioc_shortfall_reason_book_limit_vs_no_data() {
    let mb = MB::new().std_snap(0).end(1000 * S);
    let mut e = ep(mb, CancelModel::Back, 1 * S);
    e.process_until(1 * S);
    e.update_leverage(5);
    // limit 50 002: two visible levels inside, 50 003 visible beyond the limit -> book limit
    e.out = StepOut::default();
    e.submit(Op::Ioc, 1, px(50_002), 1_500, 5, false);
    assert_eq!((e.out.act_req_lots, e.out.act_fill_lots), (1_500, 1_000));
    assert_eq!((e.out.act_status, e.out.act_reason), (act_status::PARTIAL, short_reason::BOOK_LIMIT));
    // limit 50 010: the remaining visible level (500) is used up below the limit -> no data beyond it
    e.out = StepOut::default();
    e.submit(Op::Ioc, 1, px(50_010), 1_500, 5, false);
    assert_eq!(e.out.act_fill_lots, 500);
    assert_eq!((e.out.act_status, e.out.act_reason), (act_status::PARTIAL, short_reason::NO_DATA));
    // sell below the spread is not crossing: nothing filled, visible bids beyond the limit
    e.out = StepOut::default();
    e.submit(Op::Ioc, -1, px(50_000), 100, 5, false);
    assert_eq!((e.out.act_status, e.out.act_reason), (act_status::NO_FILL, short_reason::BOOK_LIMIT));
}

#[test]
fn one_sided_book_prices_only_from_its_side() {
    // asks swept away by a buy beyond the visible depth: an IOC sell (priced from the bid) still works
    let mb = MB::new().std_snap(0).trade(2 * S, 50_010, 1_500, 1).end(1000 * S);
    let mut e = ep(mb, CancelModel::Back, 1 * S);
    e.process_until(3 * S);
    assert!(e.best_ask().is_none() && e.best_bid().is_some());
    let cat = e.catalog.clone();
    let sell = cat.iter().position(|a| a.op == Op::Ioc && a.side < 0 && a.step == 0 && a.size_frac == 0.5).unwrap();
    let buy = cat.iter().position(|a| a.op == Op::Ioc && a.side > 0 && a.step == 0 && a.size_frac == 0.5).unwrap();
    e.out = StepOut::default();
    e.execute_action_for_test(buy, 1);
    assert_eq!((e.out.act_status, e.out.act_reason), (act_status::REJECT, short_reason::NO_DATA));
    e.out = StepOut::default();
    e.execute_action_for_test(sell, 1);
    assert!(e.out.act_fill_lots > 0 && e.out.act_status != act_status::REJECT);
    assert!(e.acct.pos < 0);
}

/// Calibration table with uniform answers: best = replay best + `dp` steps, size `size` (no ratio), every cell.
fn cal_cfg(dp: i32, size: i64, max_age_s: i64) -> Config {
    let age = vec![10 * S, 60 * S];
    let (d_edges, act_edges) = (vec![0i64, 1, 2], vec![1i64, 10]);
    let n = (age.len() + 1) * (d_edges.len() + 2) * (act_edges.len() + 1);
    let mut c = cfg(CancelModel::Back);
    c.exec = ExecModel::Cal(ExecCal {
        age_edges_ns: age, d_edges, act_edges, step: 10, dp: vec![dp; n], ratio: vec![f64::NAN; n],
        size: vec![size; n], max_age_ns: max_age_s * S, switch_age_ns: i64::MAX, tr_age_edges_ns: vec![],
        tr_dp: vec![], tr_size: vec![], level: vec![], tr_level: vec![], beyond_replay_depth: false,
        depth_max_age_ns: i64::MAX,
        depth_curve: [vec![], vec![]],
    });
    c
}

fn ep_cfg(mb: MB, c: Config, t0: i64) -> Episode {
    let m = Arc::new(mb.m);
    let c = Arc::new(c);
    let cat = Arc::new(c.catalog());
    let mut e = Episode::new(m, c, cat, true);
    e.seek(t0);
    e
}

#[test]
fn cal_executes_at_estimated_best_and_flags_beyond_best() {
    // replay ask 50 001; calibration says the true ask is one step higher with 300 lots
    let mb = MB::new().std_snap(0).trade(S / 2, 50_000, 10, -1).end(1000 * S);
    let mut e = ep_cfg(mb, cal_cfg(1, 300, 120), 1 * S);
    e.process_until(1 * S);
    e.update_leverage(5);
    assert_eq!(e.est_top(1), Ok((px(50_002), 300)));
    // limit at the estimated best: fills 300, the rest is a book limit (no price between), not a data limit
    e.out = StepOut::default();
    e.submit(Op::Ioc, 1, px(50_002), 500, 5, false);
    assert_eq!((e.out.act_fill_lots, e.out.act_status, e.out.act_reason), (300, act_status::PARTIAL, short_reason::BOOK_LIMIT));
    assert!(!e.out.data_limited);
    assert!((e.out.act_fill_notional - 0.003 * 50_002.0).abs() < 1e-9);
    // limit below the estimated best: known no fill
    e.out = StepOut::default();
    e.submit(Op::Ioc, 1, px(50_001), 100, 5, false);
    assert_eq!((e.out.act_fill_lots, e.out.act_status, e.out.act_reason), (0, act_status::NO_FILL, short_reason::BOOK_LIMIT));
    // a limit with room beyond the best: the part above the calibrated size is a data limit
    e.out = StepOut::default();
    e.submit(Op::Ioc, 1, px(50_010), 500, 5, false);
    assert_eq!(e.out.act_fill_lots, 300);
    assert!(e.out.data_limited);
    assert_eq!((e.out.data_limit_reason, e.out.data_limit_lots), (data_limit::BEYOND_BEST, 200));
    assert_eq!(e.out.act_reason, short_reason::DATA_LIMIT);
}

#[test]
fn cal_long_snapshot_gap_is_a_data_limit_not_a_reject_and_truncates() {
    // no snapshot after t = 0: at 200 s the replay book is older than the verified 120 s
    let mb = MB::new().std_snap(0).trade(S / 2, 50_000, 10, -1).end(1000 * S);
    let mut e = ep_cfg(mb, cal_cfg(0, 300, 120), 200 * S);
    let cat = e.catalog.clone();
    let buy = cat.iter().position(|a| a.op == Op::Ioc && a.side > 0 && a.step == 0 && a.size_frac == 0.5).unwrap();
    let mut obs = vec![0f32; Episode::obs_dim(&e.cfg)];
    let mut mask = vec![false; cat.len() + e.cfg.leverages.len()];
    e.step(buy, 0, 0, 0, &mut obs, &mut mask);
    assert!(e.out.data_limited && e.out.truncated && !e.out.terminated);
    assert_eq!(e.out.data_limit_reason, data_limit::S3_GAP);
    assert_eq!(e.out.n_rejects, 0);
    assert_eq!(e.acct.pos, 0);
}

#[test]
fn cal_alo_uses_estimated_best_for_crossing() {
    let mb = MB::new().std_snap(0).trade(S / 2, 50_000, 10, -1).end(1000 * S);
    // estimated ask two steps above the replay ask: a buy at 50 002 rests instead of crossing
    let mut e = ep_cfg(mb, cal_cfg(2, 300, 120), 1 * S);
    e.process_until(1 * S);
    e.update_leverage(5);
    e.out = StepOut::default();
    e.submit(Op::Alo, 1, px(50_002), 100, 5, false);
    assert_eq!(e.out.act_status, act_status::RESTED);
    e.out = StepOut::default();
    e.submit(Op::Alo, 1, px(50_003), 100, 5, false);
    assert_eq!(e.out.last_reject, reject::ALO_CROSS);
}

#[test]
fn cal_switches_to_trade_table_on_old_snapshots() {
    // snapshot at 0, last trade a buy at 50 005 (asks below it swept) at 2 s; at 5 s the snapshot is 5 s old
    let mb = MB::new().std_snap(0).trade(2 * S, 50_005, 10, 1).end(1000 * S);
    let mut c = cal_cfg(0, 300, 120);
    if let ExecModel::Cal(x) = &mut c.exec {
        x.switch_age_ns = 1 * S;
        x.tr_age_edges_ns = vec![1 * S, 5 * S];
        // [other side: ages <1, 1-5, >=5][this side: ...]: this side -> best = last trade, other -> +1 step
        x.tr_dp = vec![1, 1, 1, 0, 0, 0];
        x.tr_size = vec![111, 111, 111, 222, 222, 222];
    }
    let mut e = ep_cfg(mb, c, 5 * S);
    e.process_until(5 * S);
    // buyer: the last trade took the asks -> ask = 50 005, size 222
    assert_eq!(e.est_top(1), Ok((px(50_005), 222)));
    // seller: the last trade took the other side -> bid = 50 005 - 1 step
    assert_eq!(e.est_top(-1), Ok((px(50_004), 111)));
}

#[test]
fn cal_beyond_best_can_walk_replay_depth_flagged_as_unverified() {
    let mb = MB::new().std_snap(0).trade(S / 2, 50_000, 10, -1).end(1000 * S);
    let mut c = cal_cfg(0, 300, 120);
    if let ExecModel::Cal(x) = &mut c.exec {
        x.beyond_replay_depth = true;
    }
    let mut e = ep_cfg(mb, c, 1 * S);
    e.process_until(1 * S);
    e.update_leverage(5);
    // estimated best = replay best 50 001 with 300 lots; then replay levels 50 002 (500) and 50 003 (500)
    e.out = StepOut::default();
    e.submit(Op::Ioc, 1, px(50_002), 1_000, 5, false);
    assert_eq!(e.out.act_fill_lots, 800);
    assert_eq!(e.out.unverified_lots, 500);
    assert!(!e.out.data_limited);
    assert_eq!(e.out.act_reason, short_reason::BOOK_LIMIT);
    // beyond every replay level with room left: the covered part fills, the rest is cancelled as missing depth
    // data, without a data limit (the episode continues)
    e.out = StepOut::default();
    e.submit(Op::Ioc, 1, px(50_010), 2_000, 5, false);
    assert!(!e.out.data_limited);
    assert_eq!(e.out.act_status, act_status::PARTIAL);
    assert_eq!(e.out.act_reason, short_reason::DEPTH_NO_DATA);
    assert_eq!(e.out.act_fill_lots + e.out.depth_missing_lots, 2_000);
    assert!(e.out.act_fill_lots > 0);
}

#[test]
fn cal_observation_has_estimate_block() {
    let mb = MB::new().std_snap(0).trade(S / 2, 50_000, 10, -1).end(1000 * S);
    let c = cal_cfg(1, 300, 120);
    let mut e = ep_cfg(mb, c, 1 * S);
    e.process_until(1 * S);
    let n = Episode::obs_dim(&e.cfg);
    assert_eq!(n, OBS_FIXED + 4 * L + OBS_EXEC);
    let mut o = vec![0f32; n];
    e.fill_obs(&mut o);
    let b = &o[OBS_FIXED + 4 * L..];
    // bid: replay best 49 999 - 1 step = 49 998 vs last trade 50 000 -> -0.4 bps; ask 50 002 -> +0.4 bps
    assert!((b[0] + 0.4).abs() < 1e-3 && (b[6] - 0.4).abs() < 1e-3, "{b:?}");
    assert_eq!((b[2], b[3], b[4]), (1.0, 1.0, 0.0));
}

#[test]
fn cal_replay_depth_from_before_an_archive_gap_never_fills_missing_depth() {
    // only snapshot at t = 0; at 40 s it is older than the 6 s depth limit: the replay levels beyond the best are
    // from before the gap and must not be used. The covered part fills, the rest is cancelled as missing depth.
    let mb = MB::new().std_snap(0).trade(39 * S, 50_000, 10, -1).end(1000 * S);
    let mut c = cal_cfg(0, 300, 120);
    if let ExecModel::Cal(x) = &mut c.exec {
        x.beyond_replay_depth = true;
        x.depth_max_age_ns = 6 * S;
    }
    let mut e = ep_cfg(mb, c, 40 * S);
    e.process_until(40 * S);
    e.update_leverage(5);
    e.out = StepOut::default();
    e.submit(Op::Ioc, 1, px(50_003), 1_000, 5, false);
    assert_eq!(e.out.act_fill_lots, 300);
    assert_eq!(e.out.unverified_lots, 0);
    assert_eq!(e.out.depth_missing_lots, 700);
    assert!(e.out.depth_stale && !e.out.data_limited);
    assert_eq!(e.out.act_reason, short_reason::DEPTH_NO_DATA);
}

fn curve_cfg(curve: Vec<(f64, f64)>) -> Config {
    let mut c = cal_cfg(0, 300, 120);
    if let ExecModel::Cal(x) = &mut c.exec {
        x.beyond_replay_depth = true;
        x.depth_max_age_ns = 6 * S;
        x.depth_curve = [curve.clone(), curve];
    }
    c
}

#[test]
fn curve_fills_missing_depth_in_an_archive_gap_without_cancelling() {
    // snapshot at 0 only, order at 40 s: replay levels are too old; best estimate 50 001 with 300 lots, then the
    // curve: 0 bp up to 1 000 USD, 2 bp up to 1 M USD (open end). 1 000 lots (~500 USD) fill completely.
    let mb = MB::new().std_snap(0).trade(39 * S, 50_000, 10, -1).end(1000 * S);
    let mut e = ep_cfg(mb, curve_cfg(vec![(1_000.0, 0.0), (1_000_000.0, 2.0)]), 40 * S);
    e.process_until(40 * S);
    e.update_leverage(5);
    e.out = StepOut::default();
    e.submit(Op::Ioc, 1, px(50_010), 1_000, 5, false);
    assert_eq!(e.out.act_fill_lots, 1_000);
    assert_eq!(e.out.act_status, act_status::FULL);
    assert_eq!(e.out.curve_lots, 700);
    assert_eq!(e.out.depth_missing_lots, 0);
    assert!(!e.out.data_limited && e.out.depth_stale);
    // all at the anchored best (0 bp segment): VWAP = 50 001
    assert!((e.out.act_fill_notional / btc(1_000) - 50_001.0).abs() < 1e-6);
    // a larger order reaches the 2 bp segment: price = 50 001 * (1 + 2e-4) rounded up to a valid price = 50 012
    e.out = StepOut::default();
    e.submit(Op::Ioc, 1, px(50_100), 10_000, 5, false);
    assert_eq!(e.out.act_status, act_status::FULL);
    assert!(e.out.act_fill_notional / btc(10_000) > 50_001.0);
}

#[test]
fn curve_stops_at_the_ioc_limit_and_executes_the_covered_part() {
    let mb = MB::new().std_snap(0).trade(39 * S, 50_000, 10, -1).end(1000 * S);
    let mut e = ep_cfg(mb, curve_cfg(vec![(200.0, 0.0), (1_000_000.0, 10.0)]), 40 * S);
    e.process_until(40 * S);
    e.update_leverage(5);
    e.out = StepOut::default();
    // limit 50 005: the 10 bp segment (50 051) is beyond it; the 0 bp part up to 200 USD fills (best 300 lots =
    // ~150 USD + curve to 200 USD), the rest expires as a book limit (no cancellation for missing data)
    e.submit(Op::Ioc, 1, px(50_005), 1_000, 5, false);
    assert_eq!(e.out.act_status, act_status::PARTIAL);
    assert_eq!(e.out.act_reason, short_reason::BOOK_LIMIT);
    assert_eq!(e.out.depth_missing_lots, 0);
    let filled_usd = e.out.act_fill_notional;
    assert!(filled_usd > 150.0 && filled_usd <= 200.5 + 50.0, "{filled_usd}");
}

#[test]
fn curve_continues_after_fresh_replay_levels() {
    // fresh snapshot: best 300 (estimate) + replay levels up to 50 003, then the curve continues; the price never
    // improves on the last replay level
    let mb = MB::new().std_snap(0).trade(S / 2, 50_000, 10, -1).end(1000 * S);
    let mut e = ep_cfg(mb, curve_cfg(vec![(1_000_000.0, 0.0)]), 1 * S);
    e.process_until(1 * S);
    e.update_leverage(5);
    e.out = StepOut::default();
    e.submit(Op::Ioc, 1, px(50_010), 5_000, 5, false);
    assert_eq!(e.out.act_status, act_status::FULL);
    assert!(e.out.unverified_lots > 0 && e.out.curve_lots > 0);
    assert_eq!(e.out.act_fill_lots, 5_000);
}

#[test]
fn reversal_needs_free_margin_for_the_new_side_assumed_rule() {
    // ASSUMED rule (not confirmed on testnet): one non-reduce-only IOC that reverses a position checks the margin of
    // the new side against the free balance BEFORE the close; the margin released by closing does not count.
    let deep = [(49_999, 5_000), (49_998, 5_000), (49_997, 5_000)];
    let mb = MB::new().snap(0, deep, [(50_001, 5_000), (50_002, 5_000), (50_003, 5_000)]).end(1000 * S);
    let mut c = cfg(CancelModel::Back);
    c.equity0 = 1_000.0;
    let mut e = ep_cfg(mb, c, 1 * S);
    e.process_until(1 * S);
    e.update_leverage(1);
    // long 0.012 BTC at 1x: margin ~600 of 1 000, free ~400 minus fees
    e.out = StepOut::default();
    e.submit(Op::Ioc, 1, px(50_003), 1_200, 1, false);
    assert_eq!(e.acct.pos, 1_200);
    // reverse to short 0.012 in one IOC: the new side needs ~600 > free ~400; after the close ~1 000 would be free
    e.out = StepOut::default();
    let code = e.submit(Op::Ioc, -1, px(49_990), 2_400, 1, false);
    assert_eq!(code, reject::MARGIN);
    assert!(e.out.act_reversal);
    assert_eq!(e.acct.pos, 1_200);
    // the same as two orders: close (reduce-only), then open short: succeeds
    e.out = StepOut::default();
    e.submit(Op::Ioc, -1, px(49_990), 1_200, 1, true);
    assert_eq!(e.acct.pos, 0);
    e.out = StepOut::default();
    e.submit(Op::Ioc, -1, px(49_990), 1_150, 1, false);
    assert_eq!(e.acct.pos, -1_150);
}

fn simple_cfg(hs: f64, slip: f64) -> Config {
    let mut c = cfg(CancelModel::Back);
    c.exec = ExecModel::Simple { half_spread_bps: hs, slip_bps: slip };
    c
}

#[test]
fn simple_ioc_fills_whole_order_at_best_plus_slippage_never_beyond_the_limit() {
    // last trade 50 000; half spread 0.2 bp -> ask 50 001; + 2 bp slippage -> 50 011
    let mb = MB::new().std_snap(0).trade(S / 2, 50_000, 10, -1).end(1000 * S);
    let mut e = ep_cfg(mb, simple_cfg(0.2, 2.0), 1 * S);
    e.process_until(1 * S);
    e.update_leverage(5);
    assert_eq!(e.est_top(1).unwrap().0, px(50_001));
    assert_eq!(e.est_top(-1).unwrap().0, px(49_999));
    // 0.5 BTC, far more than the replay shows at the best (500 lots): no depth model, filled in full
    e.out = StepOut::default();
    e.submit(Op::Ioc, 1, px(50_020), 50_000, 5, false);
    assert_eq!((e.out.act_fill_lots, e.out.act_status), (50_000, act_status::FULL));
    assert!((e.out.act_fill_notional - 0.5 * 50_011.0).abs() < 1e-6);
    assert!((e.out.exec_vs_mark - 0.5 * (50_000.0 - 50_011.0)).abs() < 1e-6);
    assert_eq!(e.out.est_source, est_source::SIMPLE as i32);
    // limit between the best and best + slippage: filled at the limit
    e.out = StepOut::default();
    e.submit(Op::Ioc, -1, px(49_995), 10_000, 5, true);
    assert_eq!(e.out.act_fill_lots, 10_000);
    assert!((e.out.act_fill_notional - 0.1 * 49_995.0).abs() < 1e-6);
    // limit below the spread-based best: no fill
    e.out = StepOut::default();
    e.submit(Op::Ioc, 1, px(50_000), 10_000, 5, false);
    assert_eq!((e.out.act_fill_lots, e.out.act_status), (0, act_status::NO_FILL));
}

#[test]
fn pnl_decomposition_adds_up_to_the_equity_change() {
    // taker buy, mark moves, funding, then a maker sell fill from a historical buy aggressor
    let mb = MB::new().std_snap(0).mark(5 * S, 50_050.0).funding(8 * S, 0.0001, 50_050.0).mark(9 * S, 49_980.0)
        .trade(12 * S, 50_010, 2_000, 1).mark(14 * S, 50_020.0).end(1000 * S);
    let mut e = ep(mb, CancelModel::Back, 1 * S);
    e.process_until(1 * S);
    e.update_leverage(5);
    let eq0 = e.acct.equity(e.mark);
    e.out = StepOut::default();
    e.submit(Op::Ioc, 1, px(50_002), 1_000, 5, false);
    e.submit(Op::Gtc, -1, px(50_010), 400, 5, true);
    e.process_until(20 * S);
    let o = &e.out;
    assert!(o.n_maker_fills == 1 && o.funding != 0.0 && o.pnl_move != 0.0);
    let lhs = e.acct.equity(e.mark) - eq0;
    let rhs = o.pnl_move + o.exec_vs_mark - o.fees + o.funding + o.bad_debt;
    assert!((lhs - rhs).abs() < 1e-9, "{lhs} vs {rhs}");
    // maker part: sold 400 lots at 50 010 while the mark was 49 980
    assert!((o.exec_vs_mark_maker - (-1.0) * 0.004 * (49_980.0 - 50_010.0)).abs() < 1e-9);
    assert!((o.fees_maker - 0.004 * 50_010.0 * 0.00015).abs() < 1e-12);
}

#[test]
fn account_policy_input_is_identical_across_execution_variants() {
    // same market, same own account / position / resting order; S3, calibrated and simple execution
    let mk = || MB::new().std_snap(0).trade(S / 2, 50_000, 10, -1).trade(20 * S, 50_003, 10, 1).mark(30 * S, 50_004.0)
        .snap(25 * S, [(50_000, 50), (49_999, 70), (49_990, 90)], [(50_006, 40), (50_007, 60), (50_009, 80)])
        .end(1000 * S);
    let mut variants = vec![cfg(CancelModel::Back), cal_cfg(1, 300, 120), simple_cfg(0.2, 2.0)];
    let mut engine_obs = vec![];
    for c in variants.iter_mut() {
        let mut c2 = c.clone();
        c2.policy_input = PolicyInput::Engine;
        let mut e = ep_cfg(mk(), c2, 40 * S);
        e.process_until(40 * S);
        let mut o = vec![0f32; Episode::obs_dim(&e.cfg)];
        e.fill_obs(&mut o);
        engine_obs.push(o);
        c.policy_input = PolicyInput::Account;
    }
    // the engine observation does differ (simulated bid / ask, estimate block): the test below is not vacuous
    assert_ne!(engine_obs[1][OBS_FIXED + 4 * L..], engine_obs[2][OBS_FIXED + 4 * L..]);
    let mut seen: Vec<(Vec<f32>, Vec<bool>)> = vec![];
    for c in variants {
        let mut e = ep_cfg(mk(), c, 40 * S);
        e.process_until(40 * S);
        e.update_leverage(5);
        e.acct.pos = 3_000;
        e.acct.entry = 49_990.0;
        e.acct.margin = 0.03 * 49_990.0 / 5.0;
        e.acct.balance = 10_000.0 - e.acct.margin;
        assert_eq!(e.submit(Op::Gtc, 1, px(49_900), 2_000, 5, false), reject::NONE);
        let mut o = vec![0f32; Episode::obs_dim(&e.cfg)];
        assert_eq!(o.len(), OBS_ACCOUNT);
        let mut m = vec![false; e.catalog.len() + e.cfg.leverages.len()];
        e.fill_obs(&mut o);
        e.fill_mask(&mut m);
        seen.push((o, m));
    }
    for v in &seen[1..] {
        assert_eq!(v.0, seen[0].0, "policy observation differs between execution variants");
        assert_eq!(v.1, seen[0].1, "action mask differs between execution variants");
    }
}

// ------------------------------------------------------------------------------------- taker + Market SL / TP
/// Taker-only action set: order element 0 noop, 1 close, 2/3 buy 0.5 / 1.0, 4/5 sell 0.5 / 1.0; SL / TP elements
/// 0 keep, 1 cancel, 2 set 10 bp, 3 set 50 bp; leverage index 1 = 5x.
fn taker_cfg() -> Config {
    let mut c = cfg(CancelModel::Back);
    c.action_set = ActionSet::TakerTpsl;
    c.policy_input = PolicyInput::Account;
    c.ioc_protection = 0.01;
    c.tpsl_protection = 0.10;
    c.sl_bps = vec![10.0, 50.0];
    c.tp_bps = vec![10.0, 50.0];
    c.equity0 = 1_000.0;
    c
}
const SET10: usize = tpsl_opt::SET0;
const SET50: usize = tpsl_opt::SET0 + 1;
const KEEP: usize = tpsl_opt::KEEP;

/// Long of `lots` opened by an IOC at 5x at t = 1 s (mark 50 000).
fn taker_long(mb: MB, lots: i64) -> Episode {
    let mut e = ep_cfg(mb, taker_cfg(), 1 * S);
    e.process_until(1 * S);
    e.update_leverage(5);
    e.out = StepOut::default();
    e.submit(Op::Ioc, 1, px(50_500), lots, 5, false);
    assert_eq!(e.acct.pos, lots);
    e
}

fn events(e: &Episode, kind: i32) -> Vec<(i64, i64, i64, i32)> {
    let tr = e.trace.as_ref().unwrap();
    (0..tr.e_t.len()).filter(|&i| tr.e_kind[i] == kind).map(|i| (tr.e_t[i], tr.e_px[i], tr.e_sz[i], tr.e_code[i])).collect()
}

const LO_B: [(i64, i64); L] = [(49_700, 5_000), (49_699, 5_000), (49_698, 5_000)];
const LO_A: [(i64, i64); L] = [(49_702, 5_000), (49_703, 5_000), (49_704, 5_000)];

#[test]
fn taker_catalog_has_no_resting_order_types_and_every_fill_is_taker() {
    let c = taker_cfg();
    let cat = c.catalog();
    assert_eq!(cat.len(), 2 + 2 * c.size_fracs.len());
    assert!(cat.iter().all(|a| matches!(a.op, Op::Noop | Op::Close | Op::Ioc) && a.step == 0));
    assert_eq!((c.n_sl(), c.n_tp()), (4, 4));
    // historical aggressors on both sides all the time: a resting order would fill as maker, an IOC never rests
    let mut mb = MB::new().deep_snap(0);
    for k in 1..700 {
        if k % 60 == 30 {
            mb = mb.deep_snap(k * S);
        }
        mb = mb.trade(k * S, if k % 2 == 0 { 50_001 } else { 49_999 }, 300, if k % 2 == 0 { 1 } else { -1 });
    }
    let mb = mb.end(1000 * S);
    let mut e = ep_cfg(mb, taker_cfg(), 60 * S);
    let mut obs = vec![0f32; Episode::obs_dim(&e.cfg)];
    assert_eq!(obs.len(), OBS_ACCOUNT + OBS_TPSL);
    let mut mask = vec![false; cat.len() + 2 + 4 + 4];
    let mut fills = 0;
    for (k, &a) in [2usize, 0, 4, 5, 3, 1, 3, 0, 1].iter().enumerate() {
        e.step(a, 1, if k % 2 == 0 { SET10 } else { KEEP }, SET50, &mut obs, &mut mask);
        assert_eq!(e.out.n_maker_fills, 0);
        assert!(e.orders.is_empty());
        fills += e.out.n_taker_fills;
    }
    assert!(fills >= 5, "{fills}");
}

#[test]
fn sl_tp_set_change_cancel_and_refusal_without_position() {
    let mb = MB::new().deep_snap(0).end(1000 * S);
    let mut e = ep_cfg(mb, taker_cfg(), 1 * S);
    e.process_until(1 * S);
    // no position: set refused, nothing stored
    e.out = StepOut::default();
    e.execute_full_action_for_test(0, 1, SET10, SET50);
    assert_eq!((e.out.sl_reject, e.out.tp_reject), (reject::NO_POSITION, reject::NO_POSITION));
    assert!(e.sl.is_none() && e.tp.is_none());
    let mut mask = vec![false; e.catalog.len() + 2 + 4 + 4];
    e.fill_mask(&mut mask);
    let base = e.catalog.len() + 2;
    assert!(!mask[base + tpsl_opt::CANCEL] && !mask[base + 4 + tpsl_opt::CANCEL]);
    // buy and set both triggers in the same action: the order element first, then SL / TP on the new position
    e.out = StepOut::default();
    e.execute_full_action_for_test(2, 1, SET10, SET50);
    assert!(e.acct.pos > 0 && e.out.sl_set && e.out.tp_set);
    // long: SL 10 bp below the mark 50 000 -> 49 950, TP 50 bp above -> 50 250
    assert_eq!(e.sl.unwrap().px, px(49_950));
    assert_eq!(e.tp.unwrap().px, px(50_250));
    e.fill_mask(&mut mask);
    assert!(mask[base + tpsl_opt::CANCEL] && mask[base + 4 + tpsl_opt::CANCEL]);
    // the observation carries the active thresholds (bps vs the mark)
    let mut o = vec![0f32; Episode::obs_dim(&e.cfg)];
    e.fill_obs(&mut o);
    assert_eq!(o[OBS_ACCOUNT], 1.0);
    assert!((o[OBS_ACCOUNT + 1] + 10.0).abs() < 1e-3);
    assert!((o[OBS_ACCOUNT + 3] - 50.0).abs() < 1e-3);
    // change the SL to 50 bp, keep the TP, then cancel the TP
    e.out = StepOut::default();
    e.execute_full_action_for_test(0, 1, SET50, KEEP);
    assert_eq!(e.sl.unwrap().px, px(49_750));
    assert_eq!(e.tp.unwrap().px, px(50_250));
    e.out = StepOut::default();
    e.execute_full_action_for_test(0, 1, KEEP, tpsl_opt::CANCEL);
    assert!(e.tp.is_none() && e.out.tp_cancel && e.sl.is_some());
    // short: SL above, TP below
    e.execute_full_action_for_test(1, 1, KEEP, KEEP);
    assert_eq!(e.acct.pos, 0);
    e.execute_full_action_for_test(4, 1, SET50, SET10);
    assert!(e.acct.pos < 0);
    assert_eq!(e.sl.unwrap().px, px(50_250));
    assert_eq!(e.tp.unwrap().px, px(49_950));
}

#[test]
fn trigger_directions_long_and_short_on_mark_between_decisions() {
    // (position side, mark at 45 s, SL fires?): long SL down, long TP up, short SL up, short TP down
    let hi_b = [(50_299, 5_000), (50_298, 5_000), (50_297, 5_000)];
    let hi_a = [(50_301, 5_000), (50_302, 5_000), (50_303, 5_000)];
    for (side, mark2, fires_sl) in [(1i8, 49_700.0, true), (1, 50_300.0, false), (-1, 50_300.0, true), (-1, 49_700.0, false)] {
        let (b, a) = if mark2 < 50_000.0 { (LO_B, LO_A) } else { (hi_b, hi_a) };
        // the first mark move (30 s) stays inside both thresholds; the second (45 s) crosses one
        let inside = if mark2 < 50_000.0 { 49_900.0 } else { 50_100.0 };
        let mb = MB::new().deep_snap(0).mark(30 * S, inside).snap(40 * S, b, a).mark(45 * S, mark2).end(1000 * S);
        let mut e = ep_cfg(mb, taker_cfg(), 1 * S);
        e.process_until(1 * S);
        e.update_leverage(5);
        e.submit(Op::Ioc, side, if side > 0 { px(50_500) } else { px(49_500) }, 1_000, 5, false);
        e.execute_full_action_for_test(0, 1, SET50, SET50); // SL / TP 50 bp: 49 750 / 50 250
        e.out = StepOut::default();
        e.process_until(44 * S);
        assert_eq!((e.out.sl_n, e.out.tp_n), (0, 0), "no trigger inside the thresholds");
        e.process_until(60 * S);
        assert_eq!((e.out.sl_n, e.out.tp_n), if fires_sl { (1, 0) } else { (0, 1) });
        assert_eq!(e.acct.pos, 0, "whole position closed");
        assert!(e.sl.is_none() && e.tp.is_none(), "the other trigger lapses with the position");
        assert_eq!(e.out.tpsl_auto_cancel, 1);
        let (trig_t, _, _, code) = events(&e, ev::TRIGGER)[0];
        assert_eq!((trig_t, code), (45 * S, if fires_sl { 0 } else { 1 }));
        // executed as a taker IOC against the book at the trigger moment
        assert_eq!((e.out.n_taker_fills, e.out.n_maker_fills), (1, 0));
    }
}

#[test]
fn gap_through_the_stop_fills_from_liquidity_not_at_the_threshold() {
    // mark jumps from 50 000 to 49 000 in one update: SL 49 750 fires at the observed mark 49 000 (no
    // interpolation); the fill price comes from the book at that moment (49 000 bid), not from the threshold
    let mb = MB::new().deep_snap(0)
        .snap(50 * S, [(49_000, 5_000), (48_999, 5_000), (48_998, 5_000)], [(49_002, 5_000), (49_003, 5_000), (49_004, 5_000)])
        .mark(60 * S, 49_000.0).end(1000 * S);
    let mut e = taker_long(mb, 1_000);
    e.execute_full_action_for_test(0, 1, SET50, KEEP);
    assert_eq!(e.sl.unwrap().px, px(49_750));
    e.out = StepOut::default();
    e.process_until(70 * S);
    assert_eq!(e.out.sl_n, 1);
    assert_eq!(e.out.sl_trig_px, px(49_750));
    assert!((e.out.sl_trig_mark - 49_000.0).abs() < 1e-9);
    assert_eq!(e.out.sl_fill_lots, 1_000);
    assert!((e.out.sl_fill_notional / 0.01 - 49_000.0).abs() < 1e-6);
    assert_eq!(e.acct.pos, 0);
    // source split: the whole fee / turnover of this window come from the stop loss
    assert!((e.out.turnover_tpsl - e.out.sl_fill_notional).abs() < 1e-9);
    assert!((e.out.turnover_tpsl - e.out.turnover).abs() < 1e-9);
    assert!((e.out.fees_tpsl - e.out.fees).abs() < 1e-12 && e.out.fees > 0.0);
    assert_eq!(e.out.fees_liq, 0.0);
}

#[test]
fn partial_trigger_fill_keeps_the_other_trigger_which_closes_the_small_rest_and_never_opens() {
    // SL fires with only 1 500 lots visible within the 10 % limit for a 1 510-lot long: 1 500 filled, the rest
    // expires (no visible liquidity: replay NO_DATA); the TP stays and later closes the remaining 10 lots (5 USD,
    // below the 10 USD minimum: reduce-only is exempt); nothing ever goes short
    let mb = MB::new().deep_snap(0)
        .snap(40 * S, [(49_700, 500), (49_699, 500), (49_698, 500)], [(49_702, 500), (49_703, 500), (49_704, 500)])
        .mark(45 * S, 49_700.0)
        .snap(100 * S, [(50_299, 500), (50_298, 500), (50_297, 500)], [(50_301, 500), (50_302, 500), (50_303, 500)])
        .mark(105 * S, 50_300.0).mark(110 * S, 49_000.0).end(1000 * S);
    let mut e = taker_long(mb, 1_510);
    e.execute_full_action_for_test(0, 1, SET50, SET50);
    e.out = StepOut::default();
    e.process_until(60 * S);
    assert_eq!((e.out.sl_n, e.out.sl_req_lots, e.out.sl_fill_lots), (1, 1_510, 1_500));
    assert_eq!(e.out.sl_status, act_status::PARTIAL);
    assert_eq!(e.acct.pos, 10);
    assert!(e.sl.is_none(), "a fired trigger is consumed");
    assert!(e.tp.is_some(), "the other trigger stays while the position keeps its sign");
    e.out = StepOut::default();
    e.process_until(120 * S);
    assert_eq!((e.out.tp_n, e.out.tp_req_lots, e.out.tp_fill_lots), (1, 10, 10));
    assert_eq!(e.acct.pos, 0);
    assert!(e.sl.is_none() && e.tp.is_none());
    // the 110 s mark crash finds no trigger and no position
    assert_eq!(e.out.sl_n, 0);
}

#[test]
fn trigger_size_follows_the_position_changed_before_it() {
    let mb = MB::new().deep_snap(0).snap(40 * S, LO_B, LO_A).mark(45 * S, 49_700.0).end(1000 * S);
    let mut e = taker_long(mb, 1_000);
    e.execute_full_action_for_test(0, 1, SET50, KEEP);
    // add 500 lots, then reduce 300 lots (reduce-only), both before the trigger
    e.submit(Op::Ioc, 1, px(50_500), 500, 5, false);
    e.submit(Op::Ioc, -1, px(49_500), 300, 5, true);
    assert_eq!(e.acct.pos, 1_200);
    assert!(e.sl.is_some(), "same sign: the trigger stays");
    e.out = StepOut::default();
    e.process_until(60 * S);
    assert_eq!((e.out.sl_req_lots, e.out.sl_fill_lots), (1_200, 1_200));
    assert_eq!(e.acct.pos, 0);
}

#[test]
fn manual_close_or_reversal_removes_the_triggers_so_they_cannot_open_a_position() {
    // manual close
    let mb = MB::new().deep_snap(0).snap(40 * S, LO_B, LO_A).mark(45 * S, 49_700.0).end(1000 * S);
    let mut e = taker_long(mb, 1_000);
    e.execute_full_action_for_test(0, 1, SET50, SET50);
    e.out = StepOut::default();
    e.execute_full_action_for_test(1, 1, KEEP, KEEP);
    assert_eq!(e.acct.pos, 0);
    assert!(e.sl.is_none() && e.tp.is_none());
    assert_eq!(e.out.tpsl_auto_cancel, 2);
    e.process_until(60 * S);
    assert_eq!((e.out.sl_n, e.acct.pos), (0, 0));
    // reversal by a sell larger than the long: the long's triggers lapse; the short has none until set
    let mb = MB::new().deep_snap(0).snap(40 * S, LO_B, LO_A).mark(45 * S, 49_700.0).end(1000 * S);
    let mut e = taker_long(mb, 1_000);
    e.execute_full_action_for_test(0, 1, SET50, SET50);
    e.out = StepOut::default();
    e.submit(Op::Ioc, -1, px(49_500), 2_000, 5, false);
    assert_eq!(e.acct.pos, -1_000);
    assert!(e.sl.is_none() && e.tp.is_none());
    // the mark crash would have fired the long SL; for the short nothing fires and nothing trades
    e.process_until(60 * S);
    assert_eq!((e.out.sl_n, e.out.tp_n, e.acct.pos), (0, 0, -1_000));
}

#[test]
fn trigger_runs_through_the_calibrated_execution_model() {
    // table: best = replay best + 1 step with size 300; the 1 000-lot stop fills 300 at the estimate and the rest
    // from the replay levels beyond it (replay_depth, unverified), all taker
    let mb = MB::new().deep_snap(0).trade(S / 2, 50_000, 10, -1).snap(40 * S, LO_B, LO_A).trade(44 * S, 49_700, 10, -1)
        .mark(45 * S, 49_700.0).end(1000 * S);
    let mut c = cal_cfg(1, 300, 120);
    if let ExecModel::Cal(x) = &mut c.exec {
        x.beyond_replay_depth = true;
    }
    let t = taker_cfg();
    c.action_set = t.action_set;
    c.policy_input = t.policy_input;
    c.ioc_protection = t.ioc_protection;
    c.tpsl_protection = t.tpsl_protection;
    c.sl_bps = t.sl_bps.clone();
    c.tp_bps = t.tp_bps.clone();
    let mut e = ep_cfg(mb, c, 1 * S);
    e.process_until(1 * S);
    e.update_leverage(5);
    e.submit(Op::Ioc, 1, px(50_500), 1_000, 5, false);
    assert_eq!(e.acct.pos, 1_000);
    e.execute_full_action_for_test(0, 1, SET50, KEEP);
    e.out = StepOut::default();
    e.process_until(60 * S);
    assert_eq!((e.out.sl_n, e.out.sl_fill_lots), (1, 1_000));
    assert!(e.out.unverified_lots > 0);
    assert_eq!(e.out.n_maker_fills, 0);
    // the order element's own outcome fields are untouched by the trigger
    assert_eq!(e.out.act_fill_lots, 0);
    assert_eq!(e.acct.pos, 0);
}

#[test]
fn taker_policy_input_and_masks_with_triggers_are_identical_across_execution_variants() {
    let mk = || MB::new().deep_snap(0).trade(S / 2, 50_000, 10, -1).trade(20 * S, 50_003, 10, 1).mark(30 * S, 50_004.0)
        .snap(25 * S, [(50_000, 50), (49_999, 70), (49_990, 90)], [(50_006, 40), (50_007, 60), (50_009, 80)])
        .end(1000 * S);
    let mut seen: Vec<(Vec<f32>, Vec<bool>)> = vec![];
    for exec in [ExecModel::S3, cal_cfg(1, 300, 120).exec, simple_cfg(0.2, 2.0).exec] {
        let mut c = taker_cfg();
        c.exec = exec;
        let mut e = ep_cfg(mk(), c, 40 * S);
        e.process_until(40 * S);
        e.update_leverage(5);
        // identical own state set directly (fills differ between variants)
        e.acct.pos = 3_000;
        e.acct.entry = 49_990.0;
        e.acct.margin = 0.03 * 49_990.0 / 5.0;
        e.acct.balance = 10_000.0 - e.acct.margin;
        e.execute_full_action_for_test(0, 1, SET10, SET50);
        let mut o = vec![0f32; Episode::obs_dim(&e.cfg)];
        let mut m = vec![false; e.catalog.len() + 2 + 4 + 4];
        e.fill_obs(&mut o);
        e.fill_mask(&mut m);
        assert_eq!(o[OBS_ACCOUNT], 1.0);
        seen.push((o, m));
    }
    for v in &seen[1..] {
        assert_eq!(v.0, seen[0].0, "policy observation differs between execution variants");
        assert_eq!(v.1, seen[0].1, "action mask differs between execution variants");
    }
}

// ------------------------------------------------------------------------------- taker target exposure (TakerTarget)
/// Same catalog as `taker_cfg` with target semantics: 0 KEEP, 1 target 0 (close), 2/3 long target 0.5 / 1.0 of the
/// reachable long, 4/5 short target 0.5 / 1.0 of the reachable short; leverage index 1 = 5x.
fn target_cfg() -> Config {
    let mut c = taker_cfg();
    c.action_set = ActionSet::TakerTarget;
    c
}

#[test]
fn target_keep_increase_partial_reduction_reversal_and_close() {
    // book deep enough for every order of the sequence (taker fills deplete the levels until the next snapshot)
    let mb = MB::new()
        .snap(0, [(49_999, 50_000), (49_998, 50_000), (49_997, 50_000)], [(50_001, 50_000), (50_002, 50_000), (50_003, 50_000)])
        .end(1000 * S);
    let c = target_cfg();
    assert_eq!(c.catalog().len(), taker_cfg().catalog().len());
    assert!(c.action_set.is_taker());
    let mut e = ep_cfg(mb, c, 1 * S);
    e.process_until(1 * S);
    let (buy_px, sell_px) = (px(50_500), px(49_500)); // mark 50 000 +/- ioc_protection 1 %
    let mut mask = vec![false; e.catalog.len() + 2 + 4 + 4];
    e.fill_mask(&mut mask);
    // flat: KEEP offered, close not, every target offered
    assert!(mask[0] && !mask[1] && mask[2..6].iter().all(|&m| m));
    // long target 1.0 at 5x from flat = the whole reachable long (as the old buy 1.0 from flat)
    let tgt = e.target_lots(1, buy_px, 1.0, 5);
    assert!(tgt > 9_000, "{tgt}");
    e.out = StepOut::default();
    e.execute_full_action_for_test(3, 1, KEEP, KEEP);
    assert_eq!(e.acct.pos, tgt);
    assert!(!e.out.act_reversal);
    // KEEP: nothing is sent, the position stays
    e.out = StepOut::default();
    e.execute_full_action_for_test(0, 1, KEEP, KEEP);
    assert_eq!((e.acct.pos, e.out.n_taker_fills), (tgt, 0));
    // long target 0.5 of (position + what the free balance opens): partial reduction, reduce-only sell of the rest
    let pos0 = e.acct.pos;
    let t2 = e.target_lots(1, buy_px, 0.5, 5);
    assert!(t2 > 0 && t2 < pos0);
    assert_eq!(e.target_order(t2), (-1, pos0 - t2, true));
    e.out = StepOut::default();
    e.execute_full_action_for_test(2, 1, KEEP, KEEP);
    assert_eq!(e.acct.pos, t2);
    assert!(!e.out.act_reversal && e.out.n_taker_fills > 0);
    // short target 0.5: one IOC for position + target (reversal, margin of the new side from the free balance)
    let t3 = e.target_lots(-1, sell_px, 0.5, 5);
    assert!(t3 < 0);
    assert_eq!(e.target_order(t3), (-1, t2 - t3, false));
    e.out = StepOut::default();
    e.execute_full_action_for_test(4, 1, KEEP, KEEP);
    assert_eq!(e.acct.pos, t3);
    assert!(e.out.act_reversal);
    // short target 1.0 from a short: increase by what the free balance opens
    let t4 = e.target_lots(-1, sell_px, 1.0, 5);
    assert!(t4 < t3);
    assert_eq!(e.target_order(t4), (-1, t3 - t4, false));
    e.out = StepOut::default();
    e.execute_full_action_for_test(5, 1, KEEP, KEEP);
    assert_eq!(e.acct.pos, t4);
    // target 0: close (reduce-only)
    e.out = StepOut::default();
    e.execute_full_action_for_test(1, 1, KEEP, KEEP);
    assert_eq!(e.acct.pos, 0);
    // only fees and the spread were paid on the way (flat mark): equity a little below the start
    let eq = e.acct.equity(e.mark);
    assert!(eq < 1_000.0 && eq > 980.0, "{eq}");
    // a target equal to the position is not offered and sends nothing
    assert_eq!(e.target_order(0), (0, 0, false));
}

#[test]
fn target_mask_hides_targets_that_do_not_move_the_position() {
    let mb = MB::new().deep_snap(0).end(1000 * S);
    let mut e = ep_cfg(mb, target_cfg(), 1 * S);
    e.process_until(1 * S);
    e.out = StepOut::default();
    e.execute_full_action_for_test(3, 1, KEEP, KEEP); // whole reachable long at 5x: almost no free balance left
    let mut mask = vec![false; e.catalog.len() + 2 + 4 + 4];
    e.fill_mask(&mut mask);
    let lev = e.acct.lev;
    for &(i, frac) in [(3usize, 1.0f64), (2, 0.5)].iter() {
        let (_, lots, ro) = e.target_order(e.target_lots(1, px(50_500), frac, lev));
        assert_eq!(mask[i], lots > 0 && (ro || lots as f64 * 1e-5 * 50_000.0 >= 10.0), "action {i}");
    }
    // long 0.5 is a reduction (offered), close offered, KEEP offered
    assert!(mask[0] && mask[1] && mask[2]);
}

/// Branching for paired counterfactual replays (HlEnv.copy_env clones the episode): a clone stepped with the same
/// actions as its source stays bit-identical (account, triggers, step records, observation); `pos_act_before` /
/// `pos_act_after` bracket the order element.
#[test]
fn cloned_episode_steps_identically_and_pos_act_brackets_the_order() {
    let mut mb = MB::new().deep_snap(0);
    for k in 1..700 {
        if k % 60 == 30 {
            mb = mb.deep_snap(k * S);
        }
        mb = mb.trade(k * S, if k % 2 == 0 { 50_001 } else { 49_999 }, 300, if k % 2 == 0 { 1 } else { -1 })
               .mark(k * S, 50_000.0 + (k % 7) as f64 * 3.0);
    }
    let mb = mb.end(1000 * S);
    let mut e = ep_cfg(mb, taker_cfg(), 60 * S);
    let n = Episode::obs_dim(&e.cfg);
    let w = e.catalog.len() + 2 + 4 + 4;
    let (mut o1, mut m1, mut o2, mut m2) = (vec![0f32; n], vec![false; w], vec![0f32; n], vec![false; w]);
    e.step(2, 1, SET50, SET50, &mut o1, &mut m1);
    assert_eq!((e.out.pos_act_before, e.out.pos_act_after > 0), (0, true));
    let mut c = e.clone();
    for (k, &a) in [0usize, 4, 0, 5, 1, 3, 0].iter().enumerate() {
        let sl = if k % 2 == 0 { SET10 } else { KEEP };
        e.step(a, 1, sl, KEEP, &mut o1, &mut m1);
        c.step(a, 1, sl, KEEP, &mut o2, &mut m2);
        assert_eq!(e.acct.pos, c.acct.pos);
        assert_eq!(e.acct.balance.to_bits(), c.acct.balance.to_bits());
        assert_eq!(e.out.equity_after.to_bits(), c.out.equity_after.to_bits());
        assert_eq!(e.out.fees.to_bits(), c.out.fees.to_bits());
        assert_eq!((e.out.pos_act_before, e.out.pos_act_after), (c.out.pos_act_before, c.out.pos_act_after));
        assert_eq!(e.sl, c.sl);
        assert_eq!(o1, o2);
        assert_eq!(m1, m2);
        if e.out.act_fill_lots == 0 {
            assert_eq!(e.out.pos_act_before, e.out.pos_act_after);
        } else {
            assert_ne!(e.out.pos_act_before, e.out.pos_act_after);
        }
    }
}

#[test]
fn sl_tighten_only_blocks_loosening_and_cancel_and_leaves_a_clone_untouched() {
    let mut mb = MB::new().deep_snap(0);
    for k in 1..700 {
        if k % 60 == 30 {
            mb = mb.deep_snap(k * S);
        }
        mb = mb.trade(k * S, if k % 2 == 0 { 50_001 } else { 49_999 }, 300, if k % 2 == 0 { 1 } else { -1 })
               .mark(k * S, 50_000.0 + (k % 7) as f64 * 3.0);
    }
    let mb = mb.end(1000 * S);
    let mut e = ep_cfg(mb, taker_cfg(), 60 * S);
    let n = Episode::obs_dim(&e.cfg);
    let w = e.catalog.len() + 2 + 4 + 4;
    let (mut o1, mut m1, mut o2, mut m2, mut o3, mut m3) =
        (vec![0f32; n], vec![false; w], vec![0f32; n], vec![false; w], vec![0f32; n], vec![false; w]);
    e.step(2, 1, SET10, KEEP, &mut o1, &mut m1); // long with a tight stop
    let px0 = e.sl.unwrap().px;
    assert_eq!(e.out.sl_px_end, usd(px0));
    let mut a = e.clone(); // identical actions: must stay identical to e
    let mut t = e.clone(); // tighten-only: a wider set and a cancel are refused
    t.sl_tighten_only = true;
    t.step(0, 1, SET50, KEEP, &mut o3, &mut m3);
    assert_eq!(t.out.sl_block, 1);
    assert_eq!(t.sl.unwrap().px, px0);
    assert_eq!((t.out.sl_px_pre, t.out.sl_px_post), (usd(px0), usd(px0)));
    for (k, &sl) in [SET50, tpsl_opt::CANCEL, SET10, KEEP].iter().enumerate() {
        e.step(0, 1, sl, KEEP, &mut o1, &mut m1);
        a.step(0, 1, sl, KEEP, &mut o2, &mut m2);
        if k == 1 {
            t.step(0, 1, tpsl_opt::CANCEL, KEEP, &mut o3, &mut m3);
            assert_eq!(t.out.sl_block, 2);
            assert!(t.sl.is_some());
        }
        assert_eq!(e.sl, a.sl);
        assert_eq!(e.out.equity_after.to_bits(), a.out.equity_after.to_bits());
        assert_eq!((e.out.sl_px_pre.to_bits(), e.out.sl_px_post.to_bits(), e.out.sl_block),
                   (a.out.sl_px_pre.to_bits(), a.out.sl_px_post.to_bits(), a.out.sl_block));
        assert_eq!(o1, o2);
        assert_eq!(m1, m2);
    }
    assert!(e.sl.is_some() && !e.sl_tighten_only && !a.sl_tighten_only);
    // a tighter set (stop moved up for the long) is accepted under tighten-only
    let mut u = t.clone();
    let before = u.sl.unwrap().px;
    u.step(0, 1, SET10, KEEP, &mut o3, &mut m3);
    assert!(u.out.sl_block == 0 || u.sl.unwrap().px >= before);
    assert!(u.sl.unwrap().px >= before);
}

// ------------------------------------------------------------------------------------- continuous action mode
/// Discrete grid of the PPO pilots (size 10/25/50/100 %, leverage 1..40 in 7 steps, SL / TP 15..250 bps).
fn grid_cfg() -> Config {
    let mut c = taker_cfg();
    c.size_fracs = vec![0.1, 0.25, 0.5, 1.0];
    c.leverages = vec![1, 2, 3, 5, 10, 20, 40];
    c.sl_bps = vec![15.0, 30.0, 60.0, 120.0, 250.0];
    c.tp_bps = vec![15.0, 30.0, 60.0, 120.0, 250.0];
    c.equity0 = 100.0;
    c.min_equity_terminate = 1.0;
    c.episode_len_ns = 3000 * S;
    c
}

fn cont_cfg() -> Config {
    let mut c = grid_cfg();
    c.action_mode = ActionMode::Continuous;
    c.cont = ContSpec { lev_max: 40, size_frac_min: 0.01, sl_bps_min: 1.0, sl_bps_max: 10_000.0, tp_bps_min: 1.0,
                        tp_bps_max: 100_000.0 };
    c.size_fracs = vec![];
    c.leverages = vec![];
    c.sl_bps = vec![];
    c.tp_bps = vec![];
    c
}

fn split(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Random-walk market: mark every second (moves of up to +/- 40 USD), a deep snapshot around it every 5 s and
/// trades on both sides, so SL / TP triggers fire and IOCs fill at varying prices.
fn walk_market(seed: u64, secs: i64) -> MB {
    let mut st = seed;
    let mut mb = MB::new();
    mb.m.mk_t.clear();
    mb.m.mark_px.clear();
    mb.m.oracle_px.clear();
    mb.m.ctx_funding.clear();
    let mut mid: i64 = 50_000;
    for k in 0..=secs {
        let r = (split(&mut st) % 81) as i64 - 40;
        mid = (mid + r).clamp(45_000, 55_000);
        mb = mb.mark(k * S, mid as f64);
        if k % 5 == 0 {
            mb = mb.snap(k * S, [(mid - 1, 4_000), (mid - 2, 4_000), (mid - 3, 4_000)],
                         [(mid + 1, 4_000), (mid + 2, 4_000), (mid + 3, 4_000)]);
        }
        if k % 3 == 1 {
            let side = if split(&mut st) % 2 == 0 { 1 } else { -1 };
            mb = mb.trade(k * S + S / 2, if side > 0 { mid + 1 } else { mid - 1 }, 200, side);
        }
        if k % 1800 == 900 {
            mb = mb.funding(k * S, 0.0001, mid as f64);
        }
    }
    mb
}

/// Discrete grid action -> the same action in continuous form.
fn to_cont(c: &Config, idx: usize, li: usize, sl: usize, tp: usize) -> ContAction {
    let n = c.size_fracs.len();
    let (kind, frac) = if idx < 2 { (idx, 0.5) } else if idx < 2 + n { (cont_order::BUY, c.size_fracs[idx - 2]) }
                       else { (cont_order::SELL, c.size_fracs[idx - 2 - n]) };
    let el = |o: usize, v: &Vec<f64>| if o < tpsl_opt::SET0 { (o, 7.0) } else { (tpsl_opt::SET0, v[o - tpsl_opt::SET0]) };
    let (sk, sb) = el(sl, &c.sl_bps);
    let (tk, tb) = el(tp, &c.tp_bps);
    ContAction { kind, frac, lev: c.leverages[li], sl_kind: sk, sl_bps: sb, tp_kind: tk, tp_bps: tb }
}

fn same_out(a: &StepOut, b: &StepOut, k: usize) {
    let fa = format!("{:?}", a);
    let fb = format!("{:?}", b);
    assert_eq!(fa, fb, "step {k}: step records differ");
}

#[test]
fn cont_on_grid_points_executes_exactly_like_discrete() {
    for seed in [1u64, 2, 3] {
        let mb = walk_market(seed, 3200);
        let m = Arc::new(mb.m);
        let (cd, cc) = (Arc::new(grid_cfg()), Arc::new(cont_cfg()));
        let mut d = Episode::new(m.clone(), cd.clone(), Arc::new(cd.catalog()), true);
        let mut c = Episode::new(m.clone(), cc.clone(), Arc::new(cc.catalog()), true);
        d.seek(10 * S);
        c.seek(10 * S);
        let (nd, nc) = (Episode::obs_dim(&cd), Episode::obs_dim(&cc));
        assert_eq!(nd, nc);
        let wd = d.catalog.len() + cd.n_lev() + cd.n_sl() + cd.n_tp();
        let wc = c.catalog.len() + cc.n_lev() + cc.n_sl() + cc.n_tp();
        assert_eq!(wc, 4 + 40 + 3 + 3);
        let (mut od, mut md, mut oc, mut mc) = (vec![0f32; nd], vec![false; wd], vec![0f32; nc], vec![false; wc]);
        let mut st = seed * 77;
        let (mut fills, mut sets, mut trig) = (0, 0, 0);
        for k in 0..45 {
            let idx = (split(&mut st) % d.catalog.len() as u64) as usize;
            let li = (split(&mut st) % 7) as usize;
            let sl = (split(&mut st) % 7) as usize;
            let tp = (split(&mut st) % 7) as usize;
            let ca = to_cont(&cd, idx, li, sl, tp);
            cc.check_cont(&ca).unwrap();
            d.step(idx, li, sl, tp, &mut od, &mut md);
            c.step_cont(&ca, &mut oc, &mut mc);
            same_out(&d.out, &c.out, k);
            assert_eq!(od, oc, "step {k}: observations differ");
            fills += d.out.n_fills;
            sets += d.out.sl_set as i32 + d.out.tp_set as i32;
            trig += d.out.sl_n + d.out.tp_n;
            if d.done {
                break;
            }
        }
        let (td, tc) = (d.trace.as_ref().unwrap(), c.trace.as_ref().unwrap());
        assert_eq!(td.e_kind, tc.e_kind);
        assert_eq!(td.e_px, tc.e_px);
        assert_eq!(td.e_sz, tc.e_sz);
        assert_eq!(td.e_fee, tc.e_fee);
        assert_eq!(td.e_code, tc.e_code);
        assert_eq!(td.b_equity, tc.b_equity);
        assert!(fills > 5 && sets > 5 && trig > 0, "seed {seed}: weak coverage fills {fills} sets {sets} triggers {trig}");
    }
}

fn cont_ep(mb: MB, eq0: f64) -> Episode {
    let mut c = cont_cfg();
    c.equity0 = eq0;
    let mut e = ep_cfg(mb, c, 1 * S);
    e.process_until(1 * S);
    e.out = StepOut::default();
    e
}

fn ca(kind: usize, frac: f64, lev: u32) -> ContAction {
    ContAction { kind, frac, lev, sl_kind: tpsl_opt::KEEP, sl_bps: 0.0, tp_kind: tpsl_opt::KEEP, tp_bps: 0.0 }
}

#[test]
fn cont_between_grid_size_leverage_and_distance() {
    let mb = MB::new().deep_snap(0).end(1000 * S);
    let mut e = cont_ep(mb, 1_000.0);
    let mut a = ca(cont_order::BUY, 0.37, 17);
    a.sl_kind = tpsl_opt::SET0;
    a.sl_bps = 42.5;
    a.tp_kind = tpsl_opt::SET0;
    a.tp_bps = 333.3;
    e.execute_cont_for_test(&a);
    assert_eq!(e.acct.lev, 17);
    // order_lots: floor(free * 17 / limit * 1e5) * 0.37, floored; limit = mark * 1.01 rounded toward the mark
    let lim = 505_000.0 / 10.0;
    let open = (1_000.0 * 17.0 / lim * SZ_SCALE).floor() as i64;
    let want = ((open as f64) * 0.37).floor() as i64;
    assert_eq!(e.out.act_req_lots, want);
    assert_eq!(e.acct.pos, want);
    let sl_raw = 50_000.0 * (1.0 - 42.5e-4) * PX_SCALE;
    let tp_raw = 50_000.0 * (1.0 + 333.3e-4) * PX_SCALE;
    assert_eq!(e.sl.unwrap().px, (sl_raw.round() as i64).div_euclid(10) * 10); // down, whole dollars
    assert_eq!(e.tp.unwrap().px, ((tp_raw.round() as i64) + 9).div_euclid(10) * 10); // up
    assert!(usd(e.sl.unwrap().px) <= 50_000.0 * (1.0 - 42.5e-4));
    assert!((e.out.sl_px_set - usd(e.sl.unwrap().px)).abs() < 1e-9 && e.out.tp_px_set > 50_000.0);
}

#[test]
fn cont_order_too_small_is_rejected_with_reason_not_resized() {
    let mb = MB::new().deep_snap(0).end(1000 * S);
    let mut e = cont_ep(mb, 100.0);
    e.execute_cont_for_test(&ca(cont_order::BUY, 0.01, 1)); // ~0.99 USD notional < 10 USD minimum
    assert_eq!(e.out.last_reject, reject::MIN_NOTIONAL);
    assert_eq!(e.out.act_status, act_status::REJECT);
    assert_eq!(e.acct.pos, 0);
    assert!(e.out.act_req_lots > 0 && (btc(e.out.act_req_lots) * 50_000.0) < 10.0);
    // too small even to give one lot: SIZE_ZERO
    let mut e = cont_ep(MB::new().deep_snap(0).end(1000 * S), 0.004);
    e.execute_cont_for_test(&ca(cont_order::SELL, 0.01, 1));
    assert_eq!(e.out.last_reject, reject::SIZE_ZERO);
    // 1 % at 40x of 100 USD is above the minimum: executed
    let mut e = cont_ep(MB::new().deep_snap(0).end(1000 * S), 100.0);
    e.execute_cont_for_test(&ca(cont_order::BUY, 0.01, 40));
    assert_eq!(e.out.act_status, act_status::FULL);
    assert!(e.acct.pos > 0);
}

fn set_both(kind: usize, frac: f64, sl: f64, tp: f64) -> ContAction {
    ContAction { kind, frac, lev: 5, sl_kind: tpsl_opt::SET0, sl_bps: sl, tp_kind: tpsl_opt::SET0, tp_bps: tp }
}

#[test]
fn cont_tpsl_bounds_for_long_and_short() {
    let mk = || cont_ep(MB::new().deep_snap(0).end(1000 * S), 1_000.0);
    // long: SL below the mark (0.01 % .. < 100 %), TP above (0.01 % .. 1000 %)
    let mut e = mk();
    e.execute_cont_for_test(&set_both(cont_order::BUY, 0.5, 1.0, 100_000.0));
    let (sl, tp) = (usd(e.sl.unwrap().px), usd(e.tp.unwrap().px));
    assert!(sl < 50_000.0 && sl >= 49_990.0, "1 bp long SL {sl}");
    assert_eq!(tp, 550_000.0);
    let mut e = mk();
    e.execute_cont_for_test(&set_both(cont_order::BUY, 0.5, 9_999.0, 1.0));
    assert!(e.sl.unwrap().px > 0 && usd(e.sl.unwrap().px) <= 5.0, "99.99 % long SL");
    assert!(usd(e.tp.unwrap().px) > 50_000.0 && usd(e.tp.unwrap().px) <= 50_010.0);
    let mut e = mk();
    e.execute_cont_for_test(&set_both(cont_order::BUY, 0.5, 10_000.0, 50.0));
    assert!(e.sl.is_none() && e.out.sl_reject == reject::TPSL_PRICE, "100 % long SL: price 0 refused");
    assert!(e.tp.is_some() && e.out.tp_reject == reject::NONE);
    // short: SL above the mark (0.01 % .. 100 %), TP below (0.01 % .. < 100 %)
    let mut e = mk();
    e.execute_cont_for_test(&set_both(cont_order::SELL, 0.5, 10_000.0, 9_999.0));
    assert_eq!(usd(e.sl.unwrap().px), 100_000.0);
    assert!(e.tp.unwrap().px > 0 && usd(e.tp.unwrap().px) <= 5.0);
    let mut e = mk();
    e.execute_cont_for_test(&set_both(cont_order::SELL, 0.5, 1.0, 10_000.0));
    assert!(usd(e.sl.unwrap().px) > 50_000.0 && usd(e.sl.unwrap().px) <= 50_010.0);
    assert!(e.tp.is_none() && e.out.tp_reject == reject::TPSL_PRICE, "100 % short TP: price 0 refused");
    let mut e = mk();
    e.execute_cont_for_test(&set_both(cont_order::SELL, 0.5, 1.0, 1.0));
    assert!(usd(e.tp.unwrap().px) < 50_000.0);
    // domain of the active values (caller error, not an exchange reject)
    let c = cont_cfg();
    assert!(c.check_cont(&set_both(cont_order::BUY, 0.5, 0.5, 10.0)).is_err());
    assert!(c.check_cont(&set_both(cont_order::BUY, 0.5, 10.0, 100_001.0)).is_err());
    assert!(c.check_cont(&set_both(cont_order::BUY, 0.005, 10.0, 10.0)).is_err());
    assert!(c.check_cont(&ca(cont_order::BUY, 0.5, 41)).is_err());
    assert!(c.check_cont(&ca(cont_order::BUY, 0.5, 0)).is_err());
    // inactive values are not checked
    assert!(c.check_cont(&ContAction { kind: cont_order::NOOP, frac: -3.0, lev: 1, sl_kind: tpsl_opt::KEEP,
                                       sl_bps: -1.0, tp_kind: tpsl_opt::CANCEL, tp_bps: 1e9 }).is_ok());
}

#[test]
fn cont_tpsl_side_is_the_position_left_after_the_fill() {
    let mk = || cont_ep(MB::new().deep_snap(0).end(1000 * S), 1_000.0);
    let mut e = mk();
    e.execute_cont_for_test(&ca(cont_order::BUY, 0.3, 5));
    assert!(e.acct.pos > 0);
    // a sell of 100 % of the available size reverses to short: the SL is placed above the mark
    e.out = StepOut::default();
    e.execute_cont_for_test(&set_both(cont_order::SELL, 1.0, 50.0, 50.0));
    assert!(e.acct.pos < 0, "reversed");
    assert!(usd(e.sl.unwrap().px) > 50_000.0 && usd(e.tp.unwrap().px) < 50_000.0);
    // close + set in one action: no position after the order element -> NO_POSITION
    e.out = StepOut::default();
    e.execute_cont_for_test(&set_both(cont_order::CLOSE, 0.5, 50.0, 50.0));
    assert_eq!(e.acct.pos, 0);
    assert_eq!((e.out.sl_reject, e.out.tp_reject), (reject::NO_POSITION, reject::NO_POSITION));
}

#[test]
fn cont_mask_offers_kinds_without_a_size_floor() {
    let mb = MB::new().deep_snap(0).end(1000 * S);
    let mut e = cont_ep(mb, 0.2); // even 100 % at 40x (~7.9 USD) is below the minimum notional
    let n = Episode::obs_dim(&e.cfg);
    let w = 4 + 40 + 3 + 3;
    let (mut o, mut m) = (vec![0f32; n], vec![false; w]);
    e.initial_obs(&mut o, &mut m);
    assert_eq!(&m[..4], &[true, false, true, true]);
    assert!(m[4..44].iter().all(|&x| x), "no position: every leverage reachable {:?}", m);
    assert_eq!(&m[44..47], &[true, false, true]);
    assert_eq!(&m[47..50], &[true, false, true]);
    e.step_cont(&ca(cont_order::BUY, 1.0, 40), &mut o, &mut m);
    assert_eq!(e.out.last_reject, reject::MIN_NOTIONAL);
}

// ------------------------------------------------------------------------------------------ TakerBackstopV1
/// Taker config with the TakerBackstopV1 liquidation model, 40x available.
fn liq_cfg(eq0: f64, model: LiqModel) -> Config {
    let mut c = taker_cfg();
    c.liquidation = model;
    c.leverages = vec![1, 5, 40];
    c.equity0 = eq0;
    c
}

/// Long of `lots` at 40x bought at 50 001 at t = 1 s; the step accumulators are cleared afterwards.
fn liq_long(mb: MB, eq0: f64, lots: i64, model: LiqModel) -> (Episode, f64) {
    let mut e = ep_cfg(mb, liq_cfg(eq0, model), 1 * S);
    e.process_until(1 * S);
    assert_eq!(e.update_leverage(40), reject::NONE);
    assert_eq!(e.submit(Op::Ioc, 1, px(50_400), lots, 40, false), reject::NONE);
    assert_eq!(e.acct.pos, lots);
    e.out = StepOut::default();
    let eq = e.acct.equity(e.mark);
    (e, eq)
}

/// equity change since `eq0` = pnl_move + exec_vs_mark - fees + funding + bad_debt + liq_transfer (each result once)
fn liq_identity(e: &Episode, eq0: f64) {
    let o = &e.out;
    let lhs = e.acct.equity(e.mark) - eq0;
    let rhs = o.pnl_move + o.exec_vs_mark - o.fees + o.funding + o.bad_debt + o.liq_transfer;
    assert!((lhs - rhs).abs() < 1e-6, "equity change {lhs} vs decomposition {rhs}");
}

fn open_book() -> MB {
    MB::new().snap(0, [(49_999, 200_000), (49_998, 500), (49_997, 500)], [(50_001, 200_000), (50_002, 500), (50_003, 500)])
}

#[test]
fn liq_v1_full_book_fill_returns_the_rest_of_the_collateral() {
    let mb = open_book()
        .snap(59 * S, [(49_299, 100_000), (49_298, 500), (49_297, 500)], [(49_301, 100_000), (49_302, 500), (49_303, 500)])
        .mark(60 * S, 49_300.0).end(1000 * S);
    let (mut e, eq0) = liq_long(mb, 1_000.0, 50_000, LiqModel::TakerBackstopV1);
    let free0 = e.acct.balance;
    let m0 = e.acct.margin;
    e.process_until(61 * S);
    let o = &e.out;
    assert!(o.liquidated);
    assert_eq!((o.liq_attempts, o.liq_market_fills, o.liq_market_lots, o.liq_vault, o.liq_gap), (1, 1, 50_000, 0, 0));
    assert_eq!(e.acct.pos, 0);
    assert_eq!(e.acct.margin, 0.0);
    // price and fee of the simulated fill, booked against the collateral; the rest returns to the free balance
    let fee = 0.5 * 49_299.0 * 0.00045;
    let coll = m0 + 0.5 * (49_299.0 - 50_001.0) - fee;
    assert!((o.liq_market_notional - 0.5 * 49_299.0).abs() < 1e-6);
    assert!((o.fees_liq - fee).abs() < 1e-9 && (o.fees - fee).abs() < 1e-9);
    assert!((e.acct.balance - (free0 + coll)).abs() < 1e-6);
    assert_eq!(o.bad_debt, 0.0);
    assert!(!e.liq_pending && !o.liq_pending);
    liq_identity(&e, eq0);
    let ev: Vec<i32> = events(&e, ev::LIQ_SETTLE).iter().map(|x| x.3).collect();
    assert_eq!(ev, vec![liq_outcome::ATTEMPT]);
}

#[test]
fn liq_v1_partial_fill_waits_for_a_new_market_event_then_retries() {
    // 20 000 of 50 000 lots fill at 48 900 (rest: no bid inside the 10 % limit); the rest stays between 2/3 of the
    // maintenance and the maintenance -> pending; a funding payment in between is not a market event (no attempt);
    // the snapshot at 61 s brings new depth and the retry closes the rest
    let mb = open_book()
        .snap(59 * S, [(48_900, 20_000), (40_000, 100_000), (39_000, 100_000)], [(49_301, 100_000), (49_302, 500), (49_303, 500)])
        .mark(60 * S, 49_200.0)
        .funding(60 * S + S / 2, 0.0001, 49_200.0)
        .snap(61 * S, [(49_150, 100_000), (49_149, 500), (49_148, 500)], [(49_251, 100_000), (49_252, 500), (49_253, 500)])
        .end(1000 * S);
    let (mut e, eq0) = liq_long(mb, 1_000.0, 50_000, LiqModel::TakerBackstopV1);
    let free0 = e.acct.balance;
    let m0 = e.acct.margin;
    e.process_until(60 * S + S / 2 + 1);
    assert_eq!((e.out.liq_attempts, e.out.liq_market_fills, e.out.liq_market_lots), (1, 1, 20_000));
    assert_eq!(e.acct.pos, 30_000);
    assert!(e.liq_pending && !e.out.liquidated);
    assert!(e.out.funding < 0.0);
    // the rest: value between 2/3 maintenance and maintenance
    let value = e.acct.margin + e.acct.upnl(e.mark);
    let maint = 0.3 * 49_200.0 * 0.0125;
    assert!(value < maint && value > maint * 2.0 / 3.0, "{value} {maint}");
    assert!((e.acct.balance - free0).abs() < 1e-9, "free balance untouched");
    e.process_until(62 * S);
    let o = &e.out;
    assert_eq!((o.liq_attempts, o.liq_market_fills, o.liq_market_lots, o.liq_vault, o.liq_gap), (2, 2, 50_000, 0, 0));
    assert!(o.liquidated && !e.liq_pending && e.acct.pos == 0);
    let f1 = 0.2 * 48_900.0 * 0.00045;
    let f2 = 0.3 * 49_150.0 * 0.00045;
    let coll = m0 + 0.2 * (48_900.0 - 50_001.0) - f1 + o.funding + 0.3 * (49_150.0 - 50_001.0) - f2;
    assert!(coll > 0.0);
    assert!((e.acct.balance - (free0 + coll)).abs() < 1e-6);
    liq_identity(&e, eq0);
}

#[test]
fn liq_v1_partial_fill_below_backstop_goes_to_the_vault_and_keeps_the_free_balance() {
    let mb = open_book()
        .snap(59 * S, [(48_500, 20_000), (40_000, 100_000), (39_000, 100_000)], [(49_301, 100_000), (49_302, 500), (49_303, 500)])
        .mark(60 * S, 49_200.0).end(1000 * S);
    let (mut e, eq0) = liq_long(mb, 1_000.0, 50_000, LiqModel::TakerBackstopV1);
    let free0 = e.acct.balance;
    let m0 = e.acct.margin;
    e.process_until(61 * S);
    let o = &e.out;
    assert_eq!((o.liq_attempts, o.liq_market_fills, o.liq_market_lots, o.liq_vault, o.liq_gap), (1, 1, 20_000, 1, 0));
    assert!(o.liquidated && e.acct.pos == 0 && e.acct.margin == 0.0);
    let coll_rest = m0 + 0.2 * (48_500.0 - 50_001.0) - 0.2 * 48_500.0 * 0.00045;
    let value = coll_rest + 0.3 * (49_200.0 - 50_001.0);
    assert!(value > 0.0 && value < 0.3 * 49_200.0 * 0.0125 * 2.0 / 3.0);
    assert!((o.liq_vault_collateral - value).abs() < 1e-6 && (o.liq_transfer + value).abs() < 1e-6);
    assert!((e.acct.balance - free0).abs() < 1e-9 && (e.acct.equity(e.mark) - free0).abs() < 1e-9);
    liq_identity(&e, eq0);
    let ev: Vec<i32> = events(&e, ev::LIQ_SETTLE).iter().map(|x| x.3).collect();
    assert_eq!(ev, vec![liq_outcome::ATTEMPT, liq_outcome::VAULT]);
}

#[test]
fn liq_v1_recovery_while_pending_stops_the_liquidation() {
    let mb = open_book()
        .snap(59 * S, [(48_900, 20_000), (40_000, 100_000), (39_000, 100_000)], [(49_301, 100_000), (49_302, 500), (49_303, 500)])
        .mark(60 * S, 49_200.0)
        .mark(61 * S, 49_900.0)
        .end(1000 * S);
    let (mut e, eq0) = liq_long(mb, 1_000.0, 50_000, LiqModel::TakerBackstopV1);
    e.process_until(62 * S);
    assert_eq!(e.out.liq_attempts, 1);
    assert_eq!(e.acct.pos, 30_000);
    assert!(!e.liq_pending && !e.out.liquidated);
    liq_identity(&e, eq0);
    let ev: Vec<i32> = events(&e, ev::LIQ_SETTLE).iter().map(|x| x.3).collect();
    assert_eq!(ev, vec![liq_outcome::ATTEMPT, liq_outcome::RECOVERED]);
}

#[test]
fn liq_gap_old_model_goes_negative_new_model_settles_at_the_free_balance() {
    // all-in 40x long (fee of the open partly taken from the margin); mark gaps 3 % below the entry
    let book = || open_book()
        .snap(59 * S, [(48_499, 200_000), (48_498, 500), (48_497, 500)], [(48_501, 200_000), (48_502, 500), (48_503, 500)])
        .mark(60 * S, 48_500.0).end(1000 * S);
    let (mut old, eq_old) = liq_long(book(), 1_000.0, 79_000, LiqModel::MarkV1);
    assert_eq!(old.acct.balance, 0.0);
    old.process_until(61 * S);
    assert!(old.out.liquidated && old.out.bad_debt == 0.0);
    assert!(old.acct.equity(old.mark) < -100.0, "old engine: negative equity {}", old.acct.equity(old.mark));
    let (mut e, eq0) = liq_long(book(), 1_000.0, 79_000, LiqModel::TakerBackstopV1);
    assert!((eq0 - eq_old).abs() < 1e-12);
    let m0 = e.acct.margin;
    e.process_until(61 * S);
    let o = &e.out;
    assert_eq!((o.liq_attempts, o.liq_market_fills, o.liq_vault, o.liq_gap), (1, 1, 0, 1));
    let short = -(m0 + 0.79 * (48_499.0 - 50_001.0) - 0.79 * 48_499.0 * 0.00045);
    assert!(short > 0.0 && (o.bad_debt - short).abs() < 1e-6);
    assert_eq!(e.acct.equity(e.mark), 0.0);
    liq_identity(&e, eq0);
    let ev: Vec<i32> = events(&e, ev::LIQ_SETTLE).iter().map(|x| x.3).collect();
    assert_eq!(ev, vec![liq_outcome::ATTEMPT, liq_outcome::GAP_ADL_APPROX]);
}

#[test]
fn liq_gap_keeps_the_free_balance_outside_the_position() {
    let mb = open_book()
        .snap(59 * S, [(48_499, 200_000), (48_498, 500), (48_497, 500)], [(48_501, 200_000), (48_502, 500), (48_503, 500)])
        .mark(60 * S, 48_500.0).end(1000 * S);
    let (mut e, eq0) = liq_long(mb, 5_000.0, 79_000, LiqModel::TakerBackstopV1);
    let free0 = e.acct.balance;
    assert!(free0 > 3_000.0);
    e.process_until(61 * S);
    assert_eq!(e.out.liq_gap, 1);
    assert!(e.out.bad_debt > 0.0);
    assert!((e.acct.equity(e.mark) - free0).abs() < 1e-9);
    liq_identity(&e, eq0);
}

#[test]
fn liq_v1_no_liquidation_above_maintenance_is_identical_to_the_old_model() {
    // a 2 % fall at 5x: no liquidation in either model -> identical account
    let mk = || open_book().mark(60 * S, 49_000.0).end(1000 * S);
    let run = |model: LiqModel| {
        let mut e = ep_cfg(mk(), liq_cfg(1_000.0, model), 1 * S);
        e.process_until(1 * S);
        e.update_leverage(5);
        e.submit(Op::Ioc, 1, px(50_400), 5_000, 5, false);
        e.process_until(120 * S);
        (e.acct.balance, e.acct.margin, e.acct.pos, e.out.fees)
    };
    assert_eq!(run(LiqModel::MarkV1), run(LiqModel::TakerBackstopV1));
}
