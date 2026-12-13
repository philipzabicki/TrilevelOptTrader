//! hlsim: batched Hyperliquid BTC-PERP execution simulator with a PyO3 interface.
pub mod engine;
pub mod validate;
#[cfg(test)]
mod tests;

#[cfg(feature = "python")]
mod py {
    use crate::engine::*;
    use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
    use pyo3::exceptions::{PyKeyError, PyValueError};
    use pyo3::prelude::*;
    use pyo3::types::PyDict;
    use rayon::prelude::*;
    use std::sync::Arc;

    fn req<'py, T: FromPyObjectOwned<'py>>(d: &Bound<'py, PyDict>, k: &str) -> PyResult<T> {
        match d.get_item(k)? {
            Some(v) if !v.is_none() => v.extract::<T>().map_err(|e| { let e: PyErr = e.into(); PyValueError::new_err(format!("{k}: {e}")) }),
            _ => Err(PyKeyError::new_err(format!("required config/market key `{k}` missing or null"))),
        }
    }
    fn v1<'py, T: numpy::Element + Copy + 'static>(d: &Bound<'py, PyDict>, k: &str) -> PyResult<Vec<T>> {
        let a: PyReadonlyArray1<'py, T> = req(d, k)?;
        Ok(a.as_slice()?.to_vec())
    }
    fn v2<'py, T: numpy::Element + Copy + 'static>(d: &Bound<'py, PyDict>, k: &str, levels: usize) -> PyResult<Vec<T>> {
        let a: PyReadonlyArray2<'py, T> = req(d, k)?;
        if a.shape()[1] != levels {
            return Err(PyValueError::new_err(format!("{k}: expected {levels} levels")));
        }
        Ok(a.as_slice()?.to_vec())
    }

    #[pyclass(frozen)]
    pub struct HlMarket {
        pub m: Arc<Market>,
    }

    #[pymethods]
    impl HlMarket {
        #[new]
        fn new(arrays: &Bound<'_, PyDict>, meta: &Bound<'_, PyDict>) -> PyResult<Self> {
            let levels: usize = req(meta, "levels")?;
            let m = Market {
                levels,
                snap_t: v1(arrays, "snap_t")?,
                bid_px: v2(arrays, "bid_px", levels)?,
                bid_sz: v2(arrays, "bid_sz", levels)?,
                ask_px: v2(arrays, "ask_px", levels)?,
                ask_sz: v2(arrays, "ask_sz", levels)?,
                tr_t: v1(arrays, "tr_t")?,
                tr_px: v1(arrays, "tr_px")?,
                tr_sz: v1(arrays, "tr_sz")?,
                tr_side: v1(arrays, "tr_side")?,
                tr_tid: v1(arrays, "tr_tid")?,
                mk_t: v1(arrays, "mk_t")?,
                mark_px: v1(arrays, "mark_px")?,
                oracle_px: v1(arrays, "oracle_px")?,
                ctx_funding: v1(arrays, "ctx_funding")?,
                fund_t: v1(arrays, "fund_t")?,
                fund_rate: v1(arrays, "fund_rate")?,
                fund_ref_px: v1(arrays, "fund_ref_px")?,
                taker_rate: req(meta, "taker_rate")?,
                maker_rate: req(meta, "maker_rate")?,
                mmr: req(meta, "maintenance_margin_rate")?,
                max_leverage: req(meta, "max_leverage")?,
                min_notional: req(meta, "min_order_notional_usd")?,
                end_ns: match meta.get_item("t_end_ns")? {
                    Some(v) if !v.is_none() => v.extract::<i64>()?,
                    _ => 0,
                },
            };
            let sorted = |v: &Vec<i64>| v.windows(2).all(|w| w[0] <= w[1]);
            if m.snap_t.is_empty() || m.mk_t.is_empty() {
                return Err(PyValueError::new_err("empty market"));
            }
            for (k, v) in [("snap_t", &m.snap_t), ("tr_t", &m.tr_t), ("mk_t", &m.mk_t), ("fund_t", &m.fund_t)] {
                if !sorted(v) {
                    return Err(PyValueError::new_err(format!("{k} not sorted")));
                }
            }
            Ok(HlMarket { m: Arc::new(m) })
        }
        #[getter]
        fn t_start(&self) -> i64 {
            self.m.t_start()
        }
        #[getter]
        fn t_end(&self) -> i64 {
            self.m.t_end()
        }
    }

    fn parse_config(d: &Bound<'_, PyDict>) -> PyResult<Config> {
        let ms = |k: &str| -> PyResult<i64> {
            let v: f64 = req(d, k)?;
            Ok((v * 1e6).round() as i64)
        };
        let cm: String = req(d, "cancel_model")?;
        let cancel_model = match cm.as_str() {
            "front" => CancelModel::Front,
            "proportional" => CancelModel::Proportional,
            "back" => CancelModel::Back,
            _ => return Err(PyValueError::new_err("cancel_model must be front|proportional|back")),
        };
        let action_set = match d.get_item("action_set")? {
            Some(v) if !v.is_none() => match v.extract::<String>()?.as_str() {
                "limit" => ActionSet::Limit,
                "taker_tpsl" => ActionSet::TakerTpsl,
                "taker_target" => ActionSet::TakerTarget,
                _ => return Err(PyValueError::new_err("action_set must be limit|taker_tpsl|taker_target")),
            },
            _ => ActionSet::Limit,
        };
        let taker = action_set.is_taker();
        let action_mode = match d.get_item("action_mode")? {
            Some(v) if !v.is_none() => match v.extract::<String>()?.as_str() {
                "discrete" => ActionMode::Discrete,
                "continuous" => ActionMode::Continuous,
                _ => return Err(PyValueError::new_err("action_mode must be discrete|continuous")),
            },
            _ => ActionMode::Discrete,
        };
        let cont_mode = action_mode == ActionMode::Continuous;
        let cont = if cont_mode {
            ContSpec { lev_max: req(d, "lev_max")?, size_frac_min: req(d, "size_frac_min")?,
                       sl_bps_min: req(d, "sl_bps_min")?, sl_bps_max: req(d, "sl_bps_max")?,
                       tp_bps_min: req(d, "tp_bps_min")?, tp_bps_max: req(d, "tp_bps_max")? }
        } else {
            ContSpec::default()
        };
        Ok(Config {
            action_set,
            action_mode,
            cont,
            ioc_protection: if taker { req(d, "ioc_protection")? } else { 0.0 },
            tpsl_protection: if taker { req(d, "tpsl_protection")? } else { 0.0 },
            sl_bps: if taker && !cont_mode { req(d, "sl_bps")? } else { vec![] },
            tp_bps: if taker && !cont_mode { req(d, "tp_bps")? } else { vec![] },
            decision_interval_ns: ms("decision_interval_ms")?,
            obs_delay_ns: ms("obs_delay_ms")?,
            action_latency_ns: ms("action_latency_ms")?,
            episode_len_ns: ms("episode_len_ms")?,
            warmup_ns: ms("warmup_ms")?,
            equity0: req(d, "equity0_usd")?,
            cancel_model,
            max_open_orders: req(d, "max_open_orders")?,
            min_equity_terminate: req(d, "min_equity_terminate_usd")?,
            close_slippage: req(d, "close_slippage")?,
            obs_levels: req(d, "obs_levels")?,
            price_steps: req(d, "price_steps")?,
            size_fracs: if cont_mode { vec![] } else { req(d, "size_fracs")? },
            leverages: if cont_mode { vec![] } else { req(d, "leverages")? },
            exec: parse_exec(d)?,
            policy_input: match d.get_item("policy_input")? {
                Some(v) if !v.is_none() => match v.extract::<String>()?.as_str() {
                    "engine_obs" => PolicyInput::Engine,
                    "account" => PolicyInput::Account,
                    _ => return Err(PyValueError::new_err("policy_input must be engine_obs|account")),
                },
                _ => PolicyInput::Engine,
            },
            data_limit_continue: match d.get_item("data_limit_continue")? {
                Some(v) if !v.is_none() => v.extract::<bool>()?,
                _ => false,
            },
            liquidation: match d.get_item("liquidation_model")? {
                Some(v) if !v.is_none() => match v.extract::<String>()?.as_str() {
                    "mark_v1" => LiqModel::MarkV1,
                    "taker_backstop_v1" => LiqModel::TakerBackstopV1,
                    _ => return Err(PyValueError::new_err("liquidation_model must be mark_v1|taker_backstop_v1")),
                },
                _ => LiqModel::MarkV1,
            },
        })
    }

    /// `exec_model`: absent or "s3" = replay book; "cal" needs `exec_cal` (dict built by
    /// trilevel_v1.rl.execmodel.engine_table): age_edges_s, d_edges, act_edges, step, dp, ratio, size, max_age_s.
    fn parse_exec(d: &Bound<'_, PyDict>) -> PyResult<ExecModel> {
        let kind: Option<String> = match d.get_item("exec_model")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        match kind.as_deref() {
            None | Some("s3") => Ok(ExecModel::S3),
            Some("simple") => {
                let t = d.get_item("exec_simple")?.ok_or_else(|| PyValueError::new_err("exec_model simple needs exec_simple"))?;
                let t = t.cast::<PyDict>()?;
                Ok(ExecModel::Simple { half_spread_bps: req(t, "half_spread_bps")?, slip_bps: req(t, "slip_bps")? })
            }
            Some("curve") => {
                let t = d.get_item("exec_curve")?.ok_or_else(|| PyValueError::new_err("exec_model curve needs exec_curve"))?;
                let t = t.cast::<PyDict>()?;
                let sizes: Vec<f64> = req(t, "sizes_usd")?;
                // the table inline (float32 values) or as a file of little-endian float32 (`table_path`)
                let table: Vec<f32> = match t.get_item("table_path")? {
                    Some(p) if !p.is_none() => {
                        let p: String = p.extract()?;
                        let b = std::fs::read(&p).map_err(|e| PyValueError::new_err(format!("exec_curve table_path {p}: {e}")))?;
                        if b.len() % 4 != 0 {
                            return Err(PyValueError::new_err("exec_curve table file: length not a multiple of 4"));
                        }
                        b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
                    }
                    _ => req(t, "table")?,
                };
                let k = sizes.len();
                if k < 2 || sizes.iter().any(|&s| !(s > 0.0)) || table.len() % (2 * k) != 0 {
                    return Err(PyValueError::new_err("exec_curve: sizes_usd > 0 (>= 2), table length = rows * 2 * k"));
                }
                Ok(ExecModel::Curve(std::sync::Arc::new(ExecCurve {
                    log_sizes: sizes.iter().map(|s| s.log10()).collect(),
                    rows: table.len() / (2 * k),
                    table,
                })))
            }
            Some("cal") => {
                let t = d.get_item("exec_cal")?.ok_or_else(|| PyValueError::new_err("exec_model cal needs exec_cal"))?;
                let t = t.cast::<PyDict>()?;
                let age: Vec<f64> = req(t, "age_edges_s")?;
                // null / absent = no snapshot-age limit (the trade-based table covers old snapshots)
                let max_age: f64 = match t.get_item("max_age_s")? {
                    Some(v) if !v.is_none() => v.extract()?,
                    _ => f64::INFINITY,
                };
                let switch: Option<f64> = match t.get_item("switch_age_s")? {
                    Some(v) if !v.is_none() => Some(v.extract()?),
                    _ => None,
                };
                let tr_age: Vec<f64> = if switch.is_some() { req(t, "tr_age_edges_s")? } else { vec![] };
                Ok(ExecModel::Cal(ExecCal {
                    age_edges_ns: age.iter().map(|x| (x * 1e9).round() as i64).collect(),
                    d_edges: req(t, "d_edges")?,
                    act_edges: req(t, "act_edges")?,
                    step: req(t, "step")?,
                    dp: req(t, "dp")?,
                    ratio: req(t, "ratio")?,
                    size: req(t, "size")?,
                    max_age_ns: if max_age.is_finite() { (max_age * 1e9).round() as i64 } else { i64::MAX },
                    switch_age_ns: switch.map(|x| (x * 1e9).round() as i64).unwrap_or(i64::MAX),
                    tr_age_edges_ns: tr_age.iter().map(|x| (x * 1e9).round() as i64).collect(),
                    tr_dp: if switch.is_some() { req(t, "tr_dp")? } else { vec![] },
                    tr_size: if switch.is_some() { req(t, "tr_size")? } else { vec![] },
                    level: match t.get_item("level")? { Some(v) if !v.is_none() => v.extract()?, _ => vec![] },
                    tr_level: match t.get_item("tr_level")? { Some(v) if !v.is_none() => v.extract()?, _ => vec![] },
                    depth_max_age_ns: match t.get_item("depth_max_age_s")? {
                        Some(v) if !v.is_none() => (v.extract::<f64>()? * 1e9).round() as i64,
                        _ => i64::MAX,
                    },
                    beyond_replay_depth: {
                        let b: String = req(t, "beyond_best")?;
                        match b.as_str() {
                            "truncate" => false,
                            "replay_depth" | "curve" => true,
                            _ => return Err(PyValueError::new_err("beyond_best must be truncate|replay_depth|curve")),
                        }
                    },
                    depth_curve: {
                        let b: String = req(t, "beyond_best")?;
                        if b == "curve" {
                            let cb: Vec<(f64, f64)> = req(t, "depth_curve_buy")?;
                            let cs: Vec<(f64, f64)> = req(t, "depth_curve_sell")?;
                            if cb.is_empty() || cs.is_empty() {
                                return Err(PyValueError::new_err("beyond_best curve needs non-empty depth curves"));
                            }
                            [cb, cs]
                        } else {
                            [vec![], vec![]]
                        }
                    },
                }))
            }
            Some(o) => Err(PyValueError::new_err(format!("exec_model must be s3|cal|simple|curve, got {o}"))),
        }
    }

    #[pyclass]
    pub struct HlEnv {
        eps: Vec<Episode>,
        pool: rayon::ThreadPool,
        cfg: Arc<Config>,
        cat: Arc<Vec<ActionDef>>,
        n_lev: usize,
        n_sl: usize,
        n_tp: usize,
        obs_dim: usize,
        obs: Vec<f32>,
        mask: Vec<bool>,
    }

    macro_rules! gather {
        ($eps:expr, $f:ident) => {
            $eps.iter().map(|e| e.out.$f).collect::<Vec<_>>()
        };
    }

    #[pymethods]
    impl HlEnv {
        #[new]
        #[pyo3(signature = (market, config, batch, n_threads, trace_envs=Vec::new()))]
        fn new(market: &HlMarket, config: &Bound<'_, PyDict>, batch: usize, n_threads: usize,
               trace_envs: Vec<usize>) -> PyResult<Self> {
            let cfg = parse_config(config)?;
            cfg.validate(&market.m).map_err(PyValueError::new_err)?;
            if batch == 0 || n_threads == 0 {
                return Err(PyValueError::new_err("batch and n_threads must be > 0"));
            }
            let cat = Arc::new(cfg.catalog());
            let cfg = Arc::new(cfg);
            let eps = (0..batch)
                .map(|i| Episode::new(market.m.clone(), cfg.clone(), cat.clone(), trace_envs.contains(&i)))
                .collect();
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(n_threads)
                .build()
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            let obs_dim = Episode::obs_dim(&cfg);
            let n_lev = cfg.n_lev();
            let (n_sl, n_tp) = (cfg.n_sl(), cfg.n_tp());
            Ok(HlEnv { eps, pool, obs_dim, obs: vec![0.0; batch * obs_dim],
                       mask: vec![false; batch * (cat.len() + n_lev + n_sl + n_tp)], cfg, cat, n_lev, n_sl, n_tp })
        }

        #[getter]
        fn batch(&self) -> usize {
            self.eps.len()
        }
        #[getter]
        fn obs_dim(&self) -> usize {
            self.obs_dim
        }
        /// size of the order element of the action
        #[getter]
        fn n_actions(&self) -> usize {
            self.cat.len()
        }
        /// size of the leverage element of the action (index into `leverages`)
        #[getter]
        fn n_leverages(&self) -> usize {
            self.n_lev
        }
        /// size of the stop-loss / take-profit action elements (0 = not part of the action)
        #[getter]
        fn n_sl(&self) -> usize {
            self.n_sl
        }
        #[getter]
        fn n_tp(&self) -> usize {
            self.n_tp
        }
        #[getter]
        fn sl_bps(&self) -> Vec<f64> {
            self.cfg.sl_bps.clone()
        }
        #[getter]
        fn tp_bps(&self) -> Vec<f64> {
            self.cfg.tp_bps.clone()
        }
        #[getter]
        fn leverages(&self) -> Vec<u32> {
            (0..self.cfg.n_lev()).map(|j| self.cfg.lev_of(j)).collect()
        }
        #[getter]
        fn action_mode(&self) -> &'static str {
            match self.cfg.action_mode { ActionMode::Discrete => "discrete", ActionMode::Continuous => "continuous" }
        }
        /// continuous domain: lev_max, size_frac_min, sl_bps_min / max, tp_bps_min / max (None in discrete mode)
        fn cont_spec<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
            if self.cfg.action_mode != ActionMode::Continuous {
                return Ok(None);
            }
            let c = &self.cfg.cont;
            let d = PyDict::new(py);
            d.set_item("lev_max", c.lev_max)?;
            d.set_item("size_frac_min", c.size_frac_min)?;
            d.set_item("sl_bps_min", c.sl_bps_min)?;
            d.set_item("sl_bps_max", c.sl_bps_max)?;
            d.set_item("tp_bps_min", c.tp_bps_min)?;
            d.set_item("tp_bps_max", c.tp_bps_max)?;
            Ok(Some(d))
        }

        fn catalog<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            let d = PyDict::new(py);
            d.set_item("op", PyArray1::from_vec(py, self.cat.iter().map(|a| a.op as i32).collect()))?;
            d.set_item("side", PyArray1::from_vec(py, self.cat.iter().map(|a| a.side as i32).collect()))?;
            d.set_item("step", PyArray1::from_vec(py, self.cat.iter().map(|a| a.step).collect()))?;
            d.set_item("size_frac", PyArray1::from_vec(py, self.cat.iter().map(|a| a.size_frac).collect()))?;
            Ok(d)
        }

        fn reset<'py>(&mut self, py: Python<'py>, seeds: Vec<u64>) -> PyResult<Bound<'py, PyDict>> {
            if seeds.len() != self.eps.len() {
                return Err(PyValueError::new_err("one seed per episode"));
            }
            let (d, a) = (self.obs_dim, self.mask_w());
            let (eps, obs, mask, pool) = (&mut self.eps, &mut self.obs, &mut self.mask, &self.pool);
            py.detach(|| {
                pool.install(|| {
                    eps.par_iter_mut()
                        .zip(obs.par_chunks_mut(d))
                        .zip(mask.par_chunks_mut(a))
                        .zip(seeds.par_iter())
                        .for_each(|(((e, o), m), &s)| {
                            e.reset(s);
                            e.initial_obs(o, m);
                        })
                })
            });
            self.pack(py, false)
        }

        /// Start every episode with its first decision at the given time (ns); same decision grid for
        /// comparisons between fragments.
        fn reset_at<'py>(&mut self, py: Python<'py>, t0: Vec<i64>) -> PyResult<Bound<'py, PyDict>> {
            if t0.len() != self.eps.len() {
                return Err(PyValueError::new_err("one start time per episode"));
            }
            let c = &self.cfg;
            for (e, &t) in self.eps.iter().zip(t0.iter()) {
                if t - c.obs_delay_ns <= e.m.t_start() || t + c.episode_len_ns > e.m.t_end() {
                    return Err(PyValueError::new_err("start time outside the fragment (needs obs delay before, episode after)"));
                }
            }
            let (d, a) = (self.obs_dim, self.mask_w());
            let (eps, obs, mask, pool) = (&mut self.eps, &mut self.obs, &mut self.mask, &self.pool);
            py.detach(|| {
                pool.install(|| {
                    eps.par_iter_mut()
                        .zip(obs.par_chunks_mut(d))
                        .zip(mask.par_chunks_mut(a))
                        .zip(t0.par_iter())
                        .for_each(|(((e, o), m), &t)| {
                            e.seek(t);
                            e.initial_obs(o, m);
                        })
                })
            });
            self.pack(py, false)
        }

        /// Diagnostics, no effect on the simulation: per episode resting orders, depletion-ledger entries (bid,
        /// ask), deferred / pending liquidation flags, done.
        fn book_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            let d = PyDict::new(py);
            let e = &self.eps;
            d.set_item("orders", PyArray1::from_vec(py, e.iter().map(|x| x.orders.len() as i64).collect()))?;
            d.set_item("dep_bid", PyArray1::from_vec(py, e.iter().map(|x| x.dep_bid.len() as i64).collect()))?;
            d.set_item("dep_ask", PyArray1::from_vec(py, e.iter().map(|x| x.dep_ask.len() as i64).collect()))?;
            d.set_item("liq_needed", PyArray1::from_vec(py, e.iter().map(|x| x.liq_flags().0).collect()))?;
            d.set_item("liq_pending", PyArray1::from_vec(py, e.iter().map(|x| x.liq_flags().1).collect()))?;
            d.set_item("done", PyArray1::from_vec(py, e.iter().map(|x| x.done).collect()))?;
            d.set_item("pos", PyArray1::from_vec(py, e.iter().map(|x| x.acct.pos).collect()))?;
            Ok(d)
        }

        /// Reset only the episodes where `which` is true (TorchRL partial reset); others keep their state and
        /// their last observation / mask.
        fn reset_masked<'py>(&mut self, py: Python<'py>, seeds: Vec<u64>, which: Vec<bool>) -> PyResult<Bound<'py, PyDict>> {
            if seeds.len() != self.eps.len() || which.len() != self.eps.len() {
                return Err(PyValueError::new_err("one seed and one flag per episode"));
            }
            let (d, a) = (self.obs_dim, self.mask_w());
            let (eps, obs, mask, pool) = (&mut self.eps, &mut self.obs, &mut self.mask, &self.pool);
            py.detach(|| {
                pool.install(|| {
                    eps.par_iter_mut()
                        .zip(obs.par_chunks_mut(d))
                        .zip(mask.par_chunks_mut(a))
                        .zip(seeds.par_iter().zip(which.par_iter()))
                        .for_each(|(((e, o), m), (&s, &w))| {
                            if w {
                                e.reset(s);
                                e.initial_obs(o, m);
                            }
                        })
                })
            });
            self.pack(py, false)
        }
        /// actions: int64 [B, 2] = (order element index, leverage element index), or [B, 4] with the stop-loss and
        /// take-profit elements (action_set taker_tpsl)
        fn step<'py>(&mut self, py: Python<'py>, actions: PyReadonlyArray2<'py, i64>) -> PyResult<Bound<'py, PyDict>> {
            if self.cfg.action_mode == ActionMode::Continuous {
                return Err(PyValueError::new_err("action_mode continuous: use step_cont"));
            }
            let k = if self.n_sl > 0 { 4 } else { 2 };
            if actions.shape() != [self.eps.len(), k] {
                return Err(PyValueError::new_err(format!("actions must be int64 [batch, {k}]")));
            }
            let flat = actions.as_slice()?.to_vec();
            let acts: Vec<(i64, i64, i64, i64)> = flat.chunks(k)
                .map(|c| (c[0], c[1], if k == 4 { c[2] } else { 0 }, if k == 4 { c[3] } else { 0 })).collect();
            let (n, nl) = (self.cat.len() as i64, self.n_lev as i64);
            let (ns, nt) = ((self.n_sl as i64).max(1), (self.n_tp as i64).max(1));
            if acts.iter().any(|&(x, l, s, t)| x < 0 || x >= n || l < 0 || l >= nl || s < 0 || s >= ns || t < 0 || t >= nt) {
                return Err(PyValueError::new_err("action index out of range"));
            }
            let (d, a) = (self.obs_dim, self.mask_w());
            let (eps, obs, mask, pool) = (&mut self.eps, &mut self.obs, &mut self.mask, &self.pool);
            py.detach(|| {
                pool.install(|| {
                    eps.par_iter_mut()
                        .zip(obs.par_chunks_mut(d))
                        .zip(mask.par_chunks_mut(a))
                        .zip(acts.par_iter())
                        .for_each(|(((e, o), m), &(act, lev, sl, tp))| e.step(act as usize, lev as usize, sl as usize, tp as usize, o, m))
                })
            });
            self.pack(py, true)
        }

        /// Continuous action mode, one value per episode: order kind (0 noop, 1 close, 2 buy, 3 sell), size fraction
        /// (read for buy / sell), integer target leverage 1 ..= lev_max, SL kind (0 keep, 1 cancel, 2 set) and distance
        /// in bps (read for a set), TP kind and distance. Every active value is checked against the domain first.
        #[allow(clippy::too_many_arguments)]
        fn step_cont<'py>(&mut self, py: Python<'py>, kind: PyReadonlyArray1<'py, i64>, frac: PyReadonlyArray1<'py, f64>,
                          lev: PyReadonlyArray1<'py, i64>, sl_kind: PyReadonlyArray1<'py, i64>,
                          sl_bps: PyReadonlyArray1<'py, f64>, tp_kind: PyReadonlyArray1<'py, i64>,
                          tp_bps: PyReadonlyArray1<'py, f64>) -> PyResult<Bound<'py, PyDict>> {
            if self.cfg.action_mode != ActionMode::Continuous {
                return Err(PyValueError::new_err("action_mode discrete: use step"));
            }
            let b = self.eps.len();
            let (k, f, l, sk, sb, tk, tb) = (kind.as_slice()?, frac.as_slice()?, lev.as_slice()?, sl_kind.as_slice()?,
                                             sl_bps.as_slice()?, tp_kind.as_slice()?, tp_bps.as_slice()?);
            if [k.len(), f.len(), l.len(), sk.len(), sb.len(), tk.len(), tb.len()].iter().any(|&n| n != b) {
                return Err(PyValueError::new_err("step_cont: one value per episode in every array"));
            }
            let mut acts = Vec::with_capacity(b);
            for i in 0..b {
                if k[i] < 0 || l[i] < 0 || sk[i] < 0 || tk[i] < 0 {
                    return Err(PyValueError::new_err("step_cont: negative kind / leverage"));
                }
                let a = ContAction { kind: k[i] as usize, frac: f[i], lev: l[i] as u32, sl_kind: sk[i] as usize,
                                     sl_bps: sb[i], tp_kind: tk[i] as usize, tp_bps: tb[i] };
                self.cfg.check_cont(&a).map_err(|e| PyValueError::new_err(format!("env {i}: {e}")))?;
                acts.push(a);
            }
            let (d, a) = (self.obs_dim, self.mask_w());
            let (eps, obs, mask, pool) = (&mut self.eps, &mut self.obs, &mut self.mask, &self.pool);
            py.detach(|| {
                pool.install(|| {
                    eps.par_iter_mut()
                        .zip(obs.par_chunks_mut(d))
                        .zip(mask.par_chunks_mut(a))
                        .zip(acts.par_iter())
                        .for_each(|(((e, o), m), act)| e.step_cont(act, o, m))
                })
            });
            self.pack(py, true)
        }

        /// Branch the account: episode `dst` becomes an exact copy of episode `src` (book replay position,
        /// account, orders, SL / TP, flow counters, last step record) together with its last observation and
        /// mask. Used for paired counterfactual replays; the stepping of the other episodes is unchanged.
        fn copy_env(&mut self, src: usize, dst: usize) -> PyResult<()> {
            let b = self.eps.len();
            if src >= b || dst >= b {
                return Err(PyValueError::new_err("env index"));
            }
            if src == dst {
                return Ok(());
            }
            self.eps[dst] = self.eps[src].clone();
            let (d, a) = (self.obs_dim, self.mask_w());
            self.obs.copy_within(src * d..(src + 1) * d, dst * d);
            self.mask.copy_within(src * a..(src + 1) * a, dst * a);
            Ok(())
        }

        /// Diagnostic switch per episode (kept by reset and copied by copy_env): the SL element may not move an
        /// existing stop loss away from the mark nor cancel it (Episode::sl_tighten_only).
        fn set_sl_tighten_only(&mut self, env: usize, on: bool) -> PyResult<()> {
            let e = self.eps.get_mut(env).ok_or_else(|| PyValueError::new_err("env index"))?;
            e.sl_tighten_only = on;
            Ok(())
        }

        /// Book states of the trace are recorded only for t in [t_from, t_to) (events and decisions always).
        fn set_trace_window(&mut self, env: usize, t_from: i64, t_to: i64) -> PyResult<()> {
            let e = self.eps.get_mut(env).ok_or_else(|| PyValueError::new_err("env index"))?;
            if e.trace.is_none() {
                return Err(PyValueError::new_err("trace not enabled for this env"));
            }
            e.trace_book_window = (t_from, t_to);
            Ok(())
        }

        fn trace<'py>(&self, py: Python<'py>, env: usize) -> PyResult<Bound<'py, PyDict>> {
            let e = self.eps.get(env).ok_or_else(|| PyValueError::new_err("env index"))?;
            let tr = e.trace.as_ref().ok_or_else(|| PyValueError::new_err("trace not enabled for this env"))?;
            let d = PyDict::new(py);
            macro_rules! put {
                ($k:literal, $v:expr) => {
                    d.set_item($k, PyArray1::from_vec(py, $v.clone()))?;
                };
            }
            put!("e_t", tr.e_t);
            put!("e_kind", tr.e_kind);
            put!("e_oid", tr.e_oid);
            put!("e_side", tr.e_side);
            put!("e_px", tr.e_px);
            put!("e_sz", tr.e_sz);
            put!("e_queue_ahead", tr.e_queue_ahead);
            put!("e_fee", tr.e_fee);
            put!("e_fill_kind", tr.e_fill_kind);
            put!("e_code", tr.e_code);
            put!("e_hist_tid", tr.e_hist_tid);
            put!("e_step", tr.e_step);
            put!("b_t", tr.b_t);
            put!("b_is_decision", tr.b_is_decision);
            put!("b_kind", tr.b_kind);
            put!("b_mark", tr.b_mark);
            put!("b_pos", tr.b_pos);
            put!("b_entry", tr.b_entry);
            put!("b_equity", tr.b_equity);
            put!("b_balance", tr.b_balance);
            put!("b_margin", tr.b_margin);
            put!("b_lev", tr.b_lev);
            put!("o_row", tr.o_row);
            put!("o_oid", tr.o_oid);
            put!("o_side", tr.o_side);
            put!("o_px", tr.o_px);
            put!("o_remaining", tr.o_remaining);
            put!("o_queue_ahead", tr.o_queue_ahead);
            put!("d_t", tr.d_t);
            put!("d_action", tr.d_action);
            put!("d_lev", tr.d_lev);
            put!("d_obs_t", tr.d_obs_t);
            let l = e.m.levels;
            let rows = tr.b_t.len();
            for (k, v) in [("b_bid_px", &tr.b_bid_px), ("b_bid_sz", &tr.b_bid_sz), ("b_ask_px", &tr.b_ask_px),
                           ("b_ask_sz", &tr.b_ask_sz)] {
                let a = PyArray1::from_vec(py, v.clone()).reshape([rows, l])?;
                d.set_item(k, a)?;
            }
            d.set_item("seed", e.seed)?;
            d.set_item("t0", e.t0)?;
            d.set_item("t_end", e.t_end)?;
            Ok(d)
        }
    }

    impl HlEnv {
        fn mask_w(&self) -> usize {
            self.cat.len() + self.n_lev + self.n_sl + self.n_tp
        }
        fn pack<'py>(&self, py: Python<'py>, with_step: bool) -> PyResult<Bound<'py, PyDict>> {
            let b = self.eps.len();
            let d = PyDict::new(py);
            d.set_item("obs", PyArray1::from_vec(py, self.obs.clone()).reshape([b, self.obs_dim])?)?;
            let (na, nl, ns, nt) = (self.cat.len(), self.n_lev, self.n_sl, self.n_tp);
            let w = self.mask_w();
            let mut mo = Vec::with_capacity(b * na);
            let mut ml = Vec::with_capacity(b * nl);
            let mut ms = Vec::with_capacity(b * ns);
            let mut mt = Vec::with_capacity(b * nt);
            for r in self.mask.chunks(w) {
                mo.extend_from_slice(&r[..na]);
                ml.extend_from_slice(&r[na..na + nl]);
                ms.extend_from_slice(&r[na + nl..na + nl + ns]);
                mt.extend_from_slice(&r[na + nl + ns..]);
            }
            if ns > 0 {
                let a: Bound<'py, PyArray2<bool>> = PyArray1::from_vec(py, ms).reshape([b, ns])?;
                d.set_item("sl_mask", a)?;
                let a: Bound<'py, PyArray2<bool>> = PyArray1::from_vec(py, mt).reshape([b, nt])?;
                d.set_item("tp_mask", a)?;
            }
            let ma: Bound<'py, PyArray2<bool>> = PyArray1::from_vec(py, mo).reshape([b, na])?;
            d.set_item("mask", ma)?;
            let ml: Bound<'py, PyArray2<bool>> = PyArray1::from_vec(py, ml).reshape([b, self.n_lev])?;
            d.set_item("lev_mask", ml)?;
            d.set_item("t", PyArray1::from_vec(py, self.eps.iter().map(|e| e.t_decision).collect()))?;
            d.set_item("lev", PyArray1::from_vec(py, self.eps.iter().map(|e| e.acct.lev).collect()))?;
            if !with_step {
                return Ok(d);
            }
            let e = &self.eps;
            macro_rules! put {
                ($f:ident) => {
                    d.set_item(stringify!($f), PyArray1::from_vec(py, gather!(e, $f)))?;
                };
            }
            put!(t_before);
            put!(t_after);
            put!(equity_before);
            put!(equity_after);
            put!(balance_before);
            put!(balance_after);
            put!(margin_before);
            put!(margin_after);
            put!(upnl_before);
            put!(upnl_after);
            put!(mark_before);
            put!(mark_after);
            put!(pos_before);
            put!(pos_after);
            put!(realized);
            put!(fees);
            put!(funding);
            put!(turnover);
            put!(n_fills);
            put!(n_maker_fills);
            put!(n_taker_fills);
            put!(n_rejects);
            put!(last_reject);
            put!(liquidated);
            put!(bad_debt);
            put!(terminated);
            put!(truncated);
            put!(snapshot_age_s);
            put!(lev_changed);
            put!(lev_reject);
            put!(act_req_lots);
            put!(act_fill_lots);
            put!(act_fill_notional);
            put!(act_status);
            put!(act_reason);
            put!(data_limited);
            put!(data_limit_reason);
            put!(data_limit_lots);
            put!(est_px);
            put!(est_sz);
            put!(est_wide);
            put!(unverified_lots);
            put!(curve_lots);
            put!(depth_missing_lots);
            put!(est_source);
            put!(arrival_snapshot_age_s);
            put!(depth_stale);
            put!(exec_vs_mark);
            put!(exec_vs_mark_maker);
            put!(fees_maker);
            put!(pnl_move);
            put!(act_req_notional);
            put!(act_reversal);
            put!(sl_set);
            put!(sl_cancel);
            put!(sl_reject);
            put!(tp_set);
            put!(tp_cancel);
            put!(tp_reject);
            put!(sl_n);
            put!(sl_trig_px);
            put!(sl_trig_mark);
            put!(sl_trig_t);
            put!(tp_trig_t);
            put!(sl_req_lots);
            put!(sl_fill_lots);
            put!(sl_fill_notional);
            put!(sl_status);
            put!(tp_n);
            put!(tp_trig_px);
            put!(tp_trig_mark);
            put!(tp_req_lots);
            put!(tp_fill_lots);
            put!(tp_fill_notional);
            put!(tp_status);
            put!(tpsl_auto_cancel);
            put!(sl_pos_side);
            put!(tp_pos_side);
            put!(sl_active);
            put!(tp_active);
            put!(fees_tpsl);
            put!(turnover_tpsl);
            put!(fees_liq);
            put!(turnover_liq);
            put!(lev_after);
            put!(pos_act_before);
            put!(pos_act_after);
            put!(sl_px_pre);
            put!(sl_px_post);
            put!(sl_px_end);
            put!(sl_block);
            put!(tp_px_end);
            put!(sl_px_set);
            put!(tp_px_set);
            put!(liq_attempts);
            put!(liq_market_fills);
            put!(liq_market_lots);
            put!(liq_market_notional);
            put!(liq_vault);
            put!(liq_vault_collateral);
            put!(liq_gap);
            put!(liq_transfer);
            put!(liq_pending);
            Ok(d)
        }
    }

    #[pyfunction]
    #[pyo3(signature = (market, cmp_levels))]
    fn validate_l2<'py>(py: Python<'py>, market: &HlMarket, cmp_levels: usize) -> PyResult<Bound<'py, PyDict>> {
        let m = market.m.clone();
        let v = py.detach(|| crate::validate::validate_l2(m, cmp_levels));
        let d = PyDict::new(py);
        d.set_item("t", PyArray1::from_vec(py, v.t))?;
        d.set_item("gap_ns", PyArray1::from_vec(py, v.gap_ns))?;
        d.set_item("n_trades", PyArray1::from_vec(py, v.n_trades))?;
        d.set_item("pred_bid", PyArray1::from_vec(py, v.pred_bid))?;
        d.set_item("pred_ask", PyArray1::from_vec(py, v.pred_ask))?;
        d.set_item("act_bid", PyArray1::from_vec(py, v.act_bid))?;
        d.set_item("act_ask", PyArray1::from_vec(py, v.act_ask))?;
        d.set_item("abs_err", PyArray1::from_vec(py, v.abs_err))?;
        d.set_item("abs_err_static", PyArray1::from_vec(py, v.abs_err_static))?;
        d.set_item("act_depth", PyArray1::from_vec(py, v.act_depth))?;
        d.set_item("vol_explained", PyArray1::from_vec(py, v.vol_explained))?;
        d.set_item("vol_unexplained", PyArray1::from_vec(py, v.vol_unexplained))?;
        Ok(d)
    }

    /// Steps several continuous-mode HlEnv engines in one parallel region over all their episodes, on one thread
    /// pool (instead of one pool and one region per engine). Every episode does exactly the work of
    /// HlEnv.step_cont; the action arrays hold the engines' episodes one engine after another; returns one packed
    /// dict per engine, as HlEnv.step_cont would.
    #[pyclass]
    pub struct HlStepper {
        pool: rayon::ThreadPool,
    }

    #[pymethods]
    impl HlStepper {
        #[new]
        fn new(n_threads: usize) -> PyResult<Self> {
            if n_threads == 0 {
                return Err(PyValueError::new_err("n_threads must be > 0"));
            }
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(n_threads)
                .build()
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            Ok(HlStepper { pool })
        }

        #[allow(clippy::too_many_arguments)]
        fn step_cont<'py>(&self, py: Python<'py>, envs: Vec<Bound<'py, HlEnv>>, kind: PyReadonlyArray1<'py, i64>,
                          frac: PyReadonlyArray1<'py, f64>, lev: PyReadonlyArray1<'py, i64>,
                          sl_kind: PyReadonlyArray1<'py, i64>, sl_bps: PyReadonlyArray1<'py, f64>,
                          tp_kind: PyReadonlyArray1<'py, i64>, tp_bps: PyReadonlyArray1<'py, f64>)
                          -> PyResult<Vec<Bound<'py, PyDict>>> {
            // a second borrow of the same engine fails here: every engine at most once
            let mut gs: Vec<PyRefMut<'py, HlEnv>> = envs.iter().map(|e| e.try_borrow_mut())
                .collect::<Result<_, _>>()
                .map_err(|_| PyValueError::new_err("step_cont: an engine is given twice or is in use"))?;
            let total: usize = gs.iter().map(|g| g.eps.len()).sum();
            let (k, f, l, sk, sb, tk, tb) = (kind.as_slice()?, frac.as_slice()?, lev.as_slice()?, sl_kind.as_slice()?,
                                             sl_bps.as_slice()?, tp_kind.as_slice()?, tp_bps.as_slice()?);
            if [k.len(), f.len(), l.len(), sk.len(), sb.len(), tk.len(), tb.len()].iter().any(|&n| n != total) {
                return Err(PyValueError::new_err("step_cont: one value per episode of all engines in every array"));
            }
            let mut acts = Vec::with_capacity(total);
            let mut x = 0;
            for (j, g) in gs.iter().enumerate() {
                if g.cfg.action_mode != ActionMode::Continuous {
                    return Err(PyValueError::new_err(format!("engine {j}: action_mode discrete")));
                }
                for i in 0..g.eps.len() {
                    if k[x] < 0 || l[x] < 0 || sk[x] < 0 || tk[x] < 0 {
                        return Err(PyValueError::new_err("step_cont: negative kind / leverage"));
                    }
                    let a = ContAction { kind: k[x] as usize, frac: f[x], lev: l[x] as u32, sl_kind: sk[x] as usize,
                                         sl_bps: sb[x], tp_kind: tk[x] as usize, tp_bps: tb[x] };
                    g.cfg.check_cont(&a).map_err(|e| PyValueError::new_err(format!("engine {j} env {i}: {e}")))?;
                    acts.push(a);
                    x += 1;
                }
            }
            {
                let mut items: Vec<(&mut Episode, &mut [f32], &mut [bool])> = Vec::with_capacity(total);
                for g in gs.iter_mut() {
                    let (d, a) = (g.obs_dim, g.mask_w());
                    let HlEnv { eps, obs, mask, .. } = &mut **g;
                    for ((e, o), m) in eps.iter_mut().zip(obs.chunks_mut(d)).zip(mask.chunks_mut(a)) {
                        items.push((e, o, m));
                    }
                }
                let pool = &self.pool;
                py.detach(|| {
                    pool.install(|| {
                        items.into_par_iter()
                            .zip(acts.par_iter())
                            .for_each(|((e, o, m), act)| e.step_cont(act, o, m))
                    })
                });
            }
            gs.iter().map(|g| g.pack(py, true)).collect()
        }
    }

    #[pymodule]
    fn hlsim(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_class::<HlMarket>()?;
        m.add_class::<HlEnv>()?;
        m.add_class::<HlStepper>()?;        m.add_function(wrap_pyfunction!(validate_l2, m)?)?;
        m.add("OBS_FIXED", OBS_FIXED)?;
        m.add("OBS_EXEC", OBS_EXEC)?;
        m.add("OBS_ACCOUNT", OBS_ACCOUNT)?;
        m.add("OBS_TPSL", OBS_TPSL)?;
        Ok(())
    }
}
