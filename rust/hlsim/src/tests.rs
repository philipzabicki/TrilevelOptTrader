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
    fn end(self, t: i64) -> Self {
        self.std_snap(t)
    }
}

fn cfg(cm: CancelModel) -> Config {
    Config {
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
    e.step(buy, 0, &mut obs, &mut mask);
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
