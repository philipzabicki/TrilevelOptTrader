//! Historical book validation without agent orders: from snapshot k, apply the trades in (t_k, t_k+1] with the
//! engine's own book update and compare the result with the independent snapshot k+1.
use crate::engine::*;
use std::sync::Arc;

#[derive(Default)]
pub struct L2Validation {
    pub t: Vec<i64>,
    pub gap_ns: Vec<i64>,
    pub n_trades: Vec<i64>,
    pub pred_bid: Vec<i64>,
    pub pred_ask: Vec<i64>,
    pub act_bid: Vec<i64>,
    pub act_ask: Vec<i64>,
    /// sum over the top `cmp_levels` price levels of |predicted size - actual size| (lots), both sides
    pub abs_err: Vec<i64>,
    /// same for a "no update" baseline: snapshot k carried forward unchanged
    pub abs_err_static: Vec<i64>,
    /// sum of actual sizes over the compared levels (lots)
    pub act_depth: Vec<i64>,
    /// trade volume printed at a price shown in the running book with enough size (lots)
    pub vol_explained: Vec<i64>,
    /// trade volume printed at a price not shown, or above the shown size (unseen additions / hidden flow)
    pub vol_unexplained: Vec<i64>,
}

fn level_err(pred: &[(i64, i64)], act: &[(i64, i64)], n: usize, is_bid: bool) -> i64 {
    // compare on the union of the first n actual price levels
    let mut e = 0;
    for &(p, s) in act.iter().take(n) {
        let ps = pred.iter().find(|x| x.0 == p).map(|x| x.1).unwrap_or(0);
        e += (ps - s).abs();
    }
    // predicted levels strictly better than the actual best are phantom liquidity
    if let Some(&(best, _)) = act.first() {
        for &(p, s) in pred.iter() {
            if !act.iter().take(n).any(|x| x.0 == p) {
                let inside = if is_bid { p > best } else { p < best };
                if inside {
                    e += s;
                }
            }
        }
    }
    e
}

pub fn validate_l2(m: Arc<Market>, cmp_levels: usize) -> L2Validation {
    let cfg = Arc::new(Config {
        action_set: ActionSet::Limit, ioc_protection: 0.0, tpsl_protection: 0.0, sl_bps: vec![], tp_bps: vec![],
        action_mode: ActionMode::Discrete, cont: ContSpec::default(),
        decision_interval_ns: 60_000_000_000,
        obs_delay_ns: 0,
        action_latency_ns: 0,
        episode_len_ns: 60_000_000_000,
        warmup_ns: 0,
        equity0: 1.0,
        cancel_model: CancelModel::Back,
        max_open_orders: 0,
        min_equity_terminate: 0.0,
        close_slippage: 0.0,
        obs_levels: 1,
        price_steps: vec![],
        size_fracs: vec![],
        leverages: vec![1],
        exec: ExecModel::S3,
        policy_input: PolicyInput::Engine,
        data_limit_continue: false,
        liquidation: LiqModel::MarkV1,
    });
    let cat = Arc::new(Vec::new());
    let mut e = Episode::new(m.clone(), cfg, cat, false);
    let mut out = L2Validation::default();
    let s_n = m.snap_t.len();
    let l = m.levels;
    let snap = |k: usize, bid: bool| -> Vec<(i64, i64)> {
        (0..l)
            .map(|j| if bid { (m.bid_px[k * l + j], m.bid_sz[k * l + j]) } else { (m.ask_px[k * l + j], m.ask_sz[k * l + j]) })
            .filter(|x| x.0 > 0 && x.1 > 0)
            .collect()
    };
    e.seek_snapshot(0);
    let mut i_tr = m.tr_t.partition_point(|&x| x <= m.snap_t[0]);
    for k in 0..s_n.saturating_sub(1) {
        let t1 = m.snap_t[k + 1];
        let (mut ex, mut un, mut nt) = (0i64, 0i64, 0i64);
        while i_tr < m.tr_t.len() && m.tr_t[i_tr] <= t1 {
            let (tp, v, side) = (m.tr_px[i_tr], m.tr_sz[i_tr], m.tr_side[i_tr]);
            let book = if side > 0 { &e.asks } else { &e.bids };
            let shown = book.iter().find(|x| x.0 == tp).map(|x| x.1).unwrap_or(0);
            let x = v.min(shown);
            ex += x;
            un += v - x;
            nt += 1;
            e.apply_trade_for_validation(i_tr);
            i_tr += 1;
        }
        let (ab, aa) = (snap(k + 1, true), snap(k + 1, false));
        let (sb, sa) = (snap(k, true), snap(k, false));
        out.t.push(t1);
        out.gap_ns.push(t1 - m.snap_t[k]);
        out.n_trades.push(nt);
        out.pred_bid.push(e.best_bid().unwrap_or(0));
        out.pred_ask.push(e.best_ask().unwrap_or(0));
        out.act_bid.push(ab.first().map(|x| x.0).unwrap_or(0));
        out.act_ask.push(aa.first().map(|x| x.0).unwrap_or(0));
        out.abs_err.push(level_err(&e.bids, &ab, cmp_levels, true) + level_err(&e.asks, &aa, cmp_levels, false));
        out.abs_err_static.push(level_err(&sb, &ab, cmp_levels, true) + level_err(&sa, &aa, cmp_levels, false));
        out.act_depth.push(ab.iter().take(cmp_levels).map(|x| x.1).sum::<i64>() + aa.iter().take(cmp_levels).map(|x| x.1).sum::<i64>());
        out.vol_explained.push(ex);
        out.vol_unexplained.push(un);
        e.seek_snapshot(k + 1);
    }
    out
}
