"""Report of the soft teacher family (protocol soft_oracle_family_v1): machine table (one row per configuration,
216), tau x W maps and source curves (PNG + SVG), figure data, markdown report. Saved artefacts only: nothing is
computed again except summaries of the stored files (verify.json)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from ..students import common as C
from . import family as F
from . import soft_targets as ST

TAU_COLORS = {"0.0003": "#9ec5f0", "0.001": "#3f8fe0", "0.003": "#0b3d91"}     # one hue, light -> dark = larger tau
INK, MUTED, GRID = "#1f2328", "#59636e", "#d0d7de"


def _j(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def collect(cfg: dict) -> dict:
    d = F.fam_dir(cfg)
    reg, ver, plan, st = _j(d / "registry.json"), _j(d / "verify.json"), _j(d / "plan.json"), _j(d / "status.json")
    bench = F.latest(d, "bench")
    rows = []
    for e in reg["artifacts"]:
        sid = e["soft_teacher_id"]
        s = plan["sources"][e["source_oracle_id"]]
        v = ver["entries"].get(sid, {})
        row = {"soft_teacher_id": sid, "source_oracle_id": e["source_oracle_id"], "mode": s["mode"], "f": s["f"],
               "h_min": s["h_min"], "K": s["K"], "tau": e["tau_str"], "W": e["W"], "B": 2 * e["W"] + 1,
               "semantics": e["semantics"], "status": e["status"], "verify_ok": bool(v.get("ok")),
               "origin": e.get("origin"), "alias_group_size": len(e["alias_group"]) if e.get("alias_group") else 1,
               "content_key": e.get("content_key"), "label_dependency_end": e["label_dependency_end"],
               "period_start": cfg["periods"]["history_start"], "period_end": cfg["periods"]["holdout_start"],
               "source_path": s["path"], "source_sha256": s["sha256"], "source_key": s["source_key"],
               "teacher_code_key": s["teacher_code_key"], "data_key": plan["data"]["data_key"],
               "scoring_policy": F.SEMANTICS["scoring_policy"], "funding_policy": F.SEMANTICS["funding_policy"],
               "fee_policy": F.SEMANTICS["fee_policy"], "terminal": F.SEMANTICS["terminal"],
               "n_trades": s["n_trades"], "M": s["n_events"],
               **{f"events_{k}": n for k, n in s["events_by_kind"].items()}}
        if e["status"] == "COMPLETE":
            if e["origin"] == "reused":
                rr = _j(C.ROOT / e["reuse_record"])
                chk, f32, ls, pc, tm = rr["checks"], rr["float32"], rr["labels_support"], rr["pair_counts"], None
                fsz = {k: v_["bytes"] for k, v_ in rr["files"].items()}
            else:
                m = _j(C.ROOT / e["dir"] / "manifest.json")
                chk, f32 = m["checks"], m["float32"]
                ls, pc, tm = m["diagnostics"]["labels_support"], m["diagnostics"]["pair_counts"], m["timing"]
                fsz = {k: v_["bytes"] for k, v_ in m["files"].items()}
            ds = pc["domain_status"]
            row.update({
                "dom_in": ds["IN_DOMAIN"], "dom_out_of_horizon": ds["OUT_OF_HORIZON"], "dom_no_data": ds["NO_DATA"],
                "pairs_possible": pc["pairs_possible"], "pairs_domain_excluded": pc["pairs_domain_excluded"],
                "pairs_in_domains": pc["pairs_in_domains"], "pairs_priced_ok": pc["pairs_priced_ok"],
                "pairs_order_rejected": pc["pairs_order_rejected"], "pricing_failures": pc["pricing_failures"],
                "err_rho_mass": chk.get("rho_max_abs_mass_err"), "err_label_mass": chk.get("labels_max_abs_mass_err"),
                "err_logZ_fwd_bwd": chk.get("logZ_fwd_bwd_abs_diff"),
                "err_pair_row": chk.get("pair_marginal_row_vs_rho_max_abs"),
                "err_pair_col": chk.get("pair_marginal_col_vs_rho_max_abs"),
                "err_f32_conversion": f32["max_abs_conversion_err"], "err_f32_mass": f32["max_abs_mass_err"],
                "verify_f32_mass": v.get("q_mass_err_f32"), "verify_rho_mass": v.get("rho_mass_err"),
                "soft_share": v.get("soft_share_robust"), "soft_share_te_v2_1e-12": ls["soft_share"], "soft_rows": ls["soft_rows"], "support_rows": ls["rows"],
                "rows_max_q_lt_0.9": ls["rows_max_q_lt_0.9"], "rows_max_q_lt_0.6": ls["rows_max_q_lt_0.6"],
                "mean_entropy_q_nats": ls["mean_entropy_nats"], "mass_FLAT": ls["class_mass_mean"]["FLAT"],
                "mass_LONG": ls["class_mass_mean"]["LONG"], "mass_SHORT": ls["class_mass_mean"]["SHORT"],
                "joint_s": None if tm is None else tm["joint_s"], "write_hash_s": None if tm is None else tm["write_hash_s"],
                "bytes_labels": fsz["labels"], "bytes_event_marginals": fsz["event_marginals"],
                "bytes_events": fsz["events"]})
            ev = v.get("events", {})
            row.update({"ev_mean_mass_source": ev.get("mean_mass_source"),
                        "ev_median_mass_source": ev.get("median_mass_source"),
                        "ev_mean_abs_shift": ev.get("mean_mean_abs_shift"), "ev_mean_entropy": ev.get("mean_entropy"),
                        "ev_mean_eff_moments": ev.get("mean_eff_moments"),
                        "ev_median_eff_moments": ev.get("median_eff_moments"),
                        "ev_mean_mass_edge_lo": ev.get("mean_mass_edge_lo"),
                        "ev_mean_mass_edge_hi": ev.get("mean_mass_edge_hi"),
                        "ev_mean_signed_shift": ev.get("mean_mean_shift"),
                        "ev_mean_later_minus_earlier": ev.get("mean_later_minus_earlier"),
                        "ev_share_mass_source_ge_0.99": ev.get("share_events_mass_source_ge_0.99")})
        else:
            row["reason"] = str(e.get("reason"))
        rows.append(row)
    return {"rows": rows, "reg": reg, "ver": ver, "plan": plan, "status": st, "bench": bench}


def write_table(cfg: dict, data: dict) -> dict:
    base = C.ROOT / cfg["report"]["md"]
    pj, pc = base.with_name(base.stem + "_table.json"), base.with_name(base.stem + "_table.csv")
    rows = data["rows"]
    pj.write_text(json.dumps({"protocol_version": F.PROTOCOL, "family_id": cfg["run"]["family_id"], "n": len(rows),
                              "note": "one row per logical configuration; no ranking, no selection, no Student result",
                              "rows": rows}, indent=1), encoding="utf-8")
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(pc, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return {"json": pj, "csv": pc}


# ------------------------------------------------------------------------------------------------ figures
def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRID, lw=0.5, alpha=0.7)
    ax.set_axisbelow(True)


def figures(cfg: dict, data: dict, out: Path) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)
    rows = [r for r in data["rows"] if r["status"] == "COMPLETE"]
    taus, Ws = ["0.0003", "0.001", "0.003"], [5, 15, 30]
    files = {}
    # 1. tau x W maps for the representative sources
    metrics = [("soft_share", "soft-minute share (max q < 1 − 1e-6)"), ("mean_entropy_q_nats", "mean entropy of q [nats]"),
               ("ev_mean_mass_source", "mean event mass at source minute"), ("ev_mean_abs_shift", "mean E|shift| [min]")]
    reps = cfg["report"]["representative_sources"]
    fig, axs = plt.subplots(len(reps), len(metrics), figsize=(3.1 * len(metrics), 2.6 * len(reps)))
    for i, o in enumerate(reps):
        for j, (k, lab) in enumerate(metrics):
            ax = axs[i, j]
            Z = np.full((3, 3), np.nan)
            for r in rows:
                if r["source_oracle_id"] == o:
                    Z[taus.index(r["tau"]), Ws.index(r["W"])] = r[k]
            vmin = 0.0
            vmax = 1.0 if k in ("soft_share", "ev_mean_mass_source") else np.nanmax([x[k] for x in rows])
            ax.imshow(Z, cmap="Blues", vmin=vmin, vmax=vmax, origin="lower", aspect="auto")
            for a in range(3):
                for b in range(3):
                    v = Z[a, b]
                    frac = (v - vmin) / (vmax - vmin) if vmax > vmin else 0
                    ax.text(b, a, f"{v:.3f}" if v < 10 else f"{v:.1f}", ha="center", va="center", fontsize=8,
                            color="white" if frac > 0.55 else INK)
            ax.set_xticks(range(3), [f"W {w}" for w in Ws])
            ax.set_yticks(range(3), [f"τ {t}" for t in taus])
            ax.tick_params(colors=MUTED, labelsize=7.5, length=0)
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(lab, fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel(o, fontsize=9, color=INK)
    fig.suptitle("Target shape over τ × W for representative sources (sparse → dense); description only, no choice",
                 fontsize=10, color=INK)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out / f"maps_tau_W.{ext}", dpi=140)
    plt.close(fig)
    files["maps"] = "maps_tau_W"
    # 2. curves over the 24 sources ordered by the number of changes M
    cm = [("soft_share", "soft share (max q < 1 − 1e-6)"), ("ev_mean_mass_source", "mean mass at source minute"),
          ("ev_mean_abs_shift", "mean E|shift| [min]"), ("edge", "mean mass on both window edges"),
          ("ev_mean_signed_shift", "mean signed shift [min]")]
    srcs = sorted({r["source_oracle_id"] for r in rows}, key=lambda o: next(r["M"] for r in rows if r["source_oracle_id"] == o))
    Mx = [next(r["M"] for r in rows if r["source_oracle_id"] == o) for o in srcs]
    fig, axs = plt.subplots(len(cm), 3, figsize=(13, 2.5 * len(cm)), sharex=True)
    for j, W in enumerate(Ws):
        for i, (k, lab) in enumerate(cm):
            ax = axs[i, j]
            _style(ax)
            for t in taus:
                ys = []
                for o in srcs:
                    r = next(x for x in rows if x["source_oracle_id"] == o and x["tau"] == t and x["W"] == W)
                    ys.append(r["ev_mean_mass_edge_lo"] + r["ev_mean_mass_edge_hi"] if k == "edge" else r[k])
                ax.plot(Mx, ys, color=TAU_COLORS[t], lw=2, marker="o", ms=4, label=f"τ = {t}")
            ax.set_xscale("log")
            if i == 0:
                ax.set_title(f"W = {W} min", fontsize=10, color=INK)
            if j == 0:
                ax.set_ylabel(lab, fontsize=8.5, color=INK)
            if i == len(cm) - 1:
                ax.set_xlabel("number of source changes M (log); sparse → dense", fontsize=8.5, color=MUTED)
    axs[0, 0].legend(fontsize=8, frameon=False, loc="best")
    fig.suptitle("Soft target shape across the 24 sources (one line per τ, panels by W); description only, no choice",
                 fontsize=10, color=INK)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out / f"curves_sources.{ext}", dpi=140)
    plt.close(fig)
    files["curves"] = "curves_sources"
    # figure data for all 216
    fd = [{k: r.get(k) for k in ("soft_teacher_id", "source_oracle_id", "M", "tau", "W", "soft_share",
                                 "soft_share_te_v2_1e-12", "mean_entropy_q_nats", "ev_mean_mass_source", "ev_mean_abs_shift",
                                 "ev_mean_mass_edge_lo", "ev_mean_mass_edge_hi", "ev_mean_signed_shift",
                                 "ev_mean_eff_moments", "mass_FLAT", "mass_LONG", "mass_SHORT")} for r in rows]
    (out / "figure_data.json").write_text(json.dumps(fd, indent=1), encoding="utf-8")
    return files


# ------------------------------------------------------------------------------------------------ markdown
def _f(x, n=4):
    if x is None:
        return "—"
    if isinstance(x, float):
        if x != 0 and (abs(x) < 1e-3 or abs(x) >= 1e5):
            return f"{x:.2e}"
        return f"{x:.{n}f}"
    return str(x)


def tables_md(data: dict) -> str:
    rows = data["rows"]
    out = ["| soft_teacher_id | origin | M | B | soft share | H(q) | mass@src | E\\|shift\\| | eff. moments | "
           "edge lo+hi | signed shift | FLAT / LONG / SHORT | max err ρ / q | status |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|"]
    for r in rows:
        if r["status"] != "COMPLETE":
            out.append(f"| `{r['soft_teacher_id']}` | — | {r['M']} | {r['B']} | | | | | | | | | | {r['status']} |")
            continue
        out.append(
            f"| `{r['soft_teacher_id']}` | {r['origin']} | {r['M']} | {r['B']} | {_f(r['soft_share'])} | "
            f"{_f(r['mean_entropy_q_nats'])} | {_f(r['ev_mean_mass_source'])} | {_f(r['ev_mean_abs_shift'], 3)} | "
            f"{_f(r['ev_mean_eff_moments'], 3)} | {_f(r['ev_mean_mass_edge_lo'] + r['ev_mean_mass_edge_hi'])} | "
            f"{_f(r['ev_mean_signed_shift'], 3)} | {r['mass_FLAT']:.3f} / {r['mass_LONG']:.3f} / {r['mass_SHORT']:.3f} | "
            f"{_f(r['err_rho_mass'])} / {_f(r['err_label_mass'])} | {'OK' if r['verify_ok'] else 'FAIL'} |")
    return "\n".join(out)


def build(cfg: dict) -> dict:
    data = collect(cfg)
    base = C.ROOT / cfg["report"]["md"]
    figdir = base.with_name(base.stem + "_figs")
    tab = write_table(cfg, data)
    figs = figures(cfg, data, figdir)
    tmd = base.with_name(base.stem + "_tables.md")
    tmd.write_text("# Soft teacher family — all 216 configurations\n\nOne row per logical configuration (no ranking, "
                   "no selection). Columns: see the report.\n\n" + tables_md(data) + "\n", encoding="utf-8")
    md = report_md(cfg, data, figdir, tab, tmd)
    base.write_text(md, encoding="utf-8")
    return {"md": str(base), "table": {k: str(v) for k, v in tab.items()}, "figs": figs}


def report_md(cfg, data, figdir, tab, tmd) -> str:
    rows, reg, ver, plan, st, bench = (data[k] for k in ("rows", "reg", "ver", "plan", "status", "bench"))
    ok = [r for r in rows if r["status"] == "COMPLETE"]
    mx = lambda k: max((r[k] for r in ok if r.get(k) is not None), default=None)   # noqa: E731
    cnt = reg["counts"]
    lr = st.get("last_run", {})
    rel = lambda p: Path(p).relative_to(C.ROOT / Path(cfg["report"]["md"]).parent).as_posix()   # noqa: E731
    srcs = plan["sources"]
    disk = sum((r.get("bytes_labels") or 0) + (r.get("bytes_event_marginals") or 0) + (r.get("bytes_events") or 0)
               for r in ok if r["origin"] == "computed")
    jt = [r["joint_s"] for r in ok if r.get("joint_s") is not None]
    wt = [r["write_hash_s"] for r in ok if r.get("write_hash_s") is not None]
    L = []
    a = L.append
    a("# Rodzina 216 miękkich nauczycieli — eksport developmentu (2026-11-13)\n")
    a(f"Protokół `{F.PROTOCOL}`, config [`configs/soft_oracle_family_v1.json`](../configs/soft_oracle_family_v1.json), "
      "kontrakt [docs/soft_oracle_family_contract.md](../docs/soft_oracle_family_contract.md), kod "
      "`src/trilevel_v1/target_eng/{family,soft_targets,family_report}.py`, wyniki "
      f"`{cfg['run']['root']}/{cfg['run']['family_id']}/` (poza gitem). Instrukcja "
      "`TRILEVELOPTTRADER_SOFT_ORACLE_FAMILY_216_20261113.md` v1 (zgoda użytkownika 2026-11-13).\n")
    a("**τ i W to nasze decyzje planistyczne** (siatka zatwierdzona przez użytkownika 2026-11-13, "
      "`provenance = user_approved_planning_grid`, `tuned = false`, `selected_optimum = false`) — nie stałe teoretyczne, "
      "nie wynik strojenia, nie udowodnione optimum. Raport opisuje kształt targetów; **nie wybiera konfiguracji** i nie "
      "zawiera J / PnL Studenta (brak treningów).\n")
    a("## Status\n")
    a("| Pozycja | Wynik |\n|---|---|")
    a(f"| Źródła | {len(srcs)}/24 rozwiązane (EXACT, mtm_v2, klucz `{plan['teacher_key']}`, replay ≤ "
      f"{_f(max(s['replay_rel_check'] for s in srcs.values()))}); bez ponownego solve; f0_h0 poza rodziną |")
    a(f"| Rodzina | **{cnt['COMPLETE']}/216 COMPLETE** — computed {cnt['computed']}, reused {cnt['reused']}, "
      f"blocked / failed {cnt['blocked_or_failed']}; status rodziny **{ver['family_status']}** |")
    a(f"| Odczyt loaderem | {ver['n_verified_ok']}/{ver['n_logical']} (hashe plików, float32, masa, domeny, wiersze, "
      "wsparcie, czas) |")
    a(f"| Aliasy (identyczne q) | {len(reg['alias_groups'])} grup; wszystkie wpisy logiczne zachowane |")
    cen = ver["central_reuse_comparison"]
    a("| Reużyte centralne warianty (τ 0,001, W 15) | " + "; ".join(
        f"`{k}`: q bitowo {'=' if v['q_bitwise_equal'] else '≠'}, ρ bitowo {'=' if v['rho_bitwise_equal'] else '≠'}"
        for k, v in cen.items()) + " (przeliczone teraz vs pliki z c8340ee) |")
    a(f"| Historyczne artefakty | hashe reużytych eksportów TE v2 bez zmian: {ver['historical_reuse_hashes_unchanged']}; "
      f"źródła bez zmian: {ver['source_hashes_unchanged']} |")
    a("| Loader soft | **READY** (`soft_targets.load`, ochrona horyzontu i holdoutu, brak fallbacku do hard / Q) |")
    a("| Migracja metryki generatora cech | **NOT_PERFORMED_IN_THIS_SCOPE** (strażnik `featgen/soft_guard.py`) |")
    a("| Treningi / feature-fit / holdout | nie uruchamiane / nie odczytany |\n")
    a("## Zgodność numeryczna (maksimum po 216 konfiguracjach)\n")
    a("| Kontrola | Maks. błąd | Tolerancja |\n|---|---:|---:|")
    tol = cfg["checks"]
    for k, lab, t in (("err_rho_mass", "masa ρ", "rho_mass_atol"), ("err_label_mass", "masa q float64", "label_mass_atol"),
                      ("err_pair_row", "marginały par (wiersze) vs ρ", "pair_marginal_vs_rho_atol"),
                      ("err_pair_col", "marginały par (kolumny) vs ρ", "pair_marginal_vs_rho_atol"),
                      ("err_logZ_fwd_bwd", "log Z przód / tył", "logZ_fwd_bwd_atol"),
                      ("err_f32_conversion", "konwersja float32", "float32_conversion_atol"),
                      ("err_f32_mass", "masa po float32", "float32_mass_atol"),
                      ("verify_f32_mass", "masa q odczytanych loaderem", "float32_mass_atol")):
        a(f"| {lab} | {_f(mx(k))} | {tol[t]:g} |")
    a(f"\nBłędy wyceny par / końców: {sum(r.get('pricing_failures') or 0 for r in ok)}; masa poza domeną: 0 we "
      "wszystkich (weryfikacja z plików); świadek źródła (przesunięcie 0) w domenie i rosnący porządek zdarzeń we "
      "wszystkich. Żadna kontrola nie była naprawiana clippingiem ani renormalizacją.\n")
    a("## Źródła (24)\n")
    a("| Źródło | tryb | f | h_min | K | transakcje | zmiany M | OPEN / CLOSE / REVERSAL | plik |\n"
      "|---|---|---:|---:|---:|---:|---:|---|---|")
    for o, s in srcs.items():
        ek = s["events_by_kind"]
        a(f"| `{o}` | {s['mode']} | {_f(s['f']) if s['f'] is not None else 'unlimited'} | {s['h_min']} | "
          f"{s['K'] if s['K'] is not None else '—'} | {s['n_trades']} | {s['n_events']} | "
          f"{ek.get('OPEN', 0)} / {ek.get('CLOSE', 0)} / {ek.get('REVERSAL', 0)} | `{Path(s['path']).name}` |")
    a("\nf97.4_h0: rekord refitu `source: computed` → plik pełnego developmentu w cache expanding "
      "(`ref_train_20250322T104800Z_20260801T000000Z_f97.4_h0`), sprawdzony kluczem, statusem, K, h_eff, obiektywem i "
      "replayem. Metadane historycznego wykonawcy źródeł (loty, wyłączone minuty settlementu / taryfy) są zapisane "
      "osobno od polityki soft.\n")
    a("## Kształt targetów\n")
    a("Definicja miękkiej minuty w tym raporcie: wiersz wsparcia z max_c q < 1 − 1e-6 (z zapisanych q float32). "
      "Definicja TE v2 (max_c q < 1 − 1e-12, float64) jest zachowana w tabeli jako `soft_share_te_v2_1e-12`, ale **nie "
      "nadaje się do porównań**: próg leży poniżej tolerancji masy 1e-9, więc zaokrąglenia pewnych wierszy (~1e-11) "
      "liczą się jako miękkie i udział zależy od τ niemonotonicznie (funl_h0, W 5: 0,965 / 0,998 / 0,633 dla τ "
      "0,0003 / 0,001 / 0,003; przy progu 1e-6: 0,585 / 0,620 / 0,621; pomiar 2026-11-14). Etykiety i kontrole tego "
      "nie dotyczą. Większa entropia lub większy udział soft **nie** oznacza lepszego nauczyciela; to opis, nie "
      "kryterium.\n")
    a(f"![Mapy τ × W]({rel(figdir / 'maps_tau_W.png')})\n")
    a(f"![Krzywe po źródłach]({rel(figdir / 'curves_sources.png')})\n")
    a("Reprezentatywne źródła (rzadkie / średnie / gęste):\n")
    a("| Konfiguracja | soft share | H(q) | masa@źródło | E\\|przes.\\| | edge lo+hi | podpisane przes. | FLAT / LONG / SHORT |"
      "\n|---|---:|---:|---:|---:|---:|---:|---|")
    for r in ok:
        if r["source_oracle_id"] in cfg["report"]["representative_sources"]:
            a(f"| `{r['soft_teacher_id']}` | {_f(r['soft_share'])} | {_f(r['mean_entropy_q_nats'])} | "
              f"{_f(r['ev_mean_mass_source'])} | {_f(r['ev_mean_abs_shift'], 3)} | "
              f"{_f(r['ev_mean_mass_edge_lo'] + r['ev_mean_mass_edge_hi'])} | {_f(r['ev_mean_signed_shift'], 3)} | "
              f"{r['mass_FLAT']:.3f} / {r['mass_LONG']:.3f} / {r['mass_SHORT']:.3f} |")
    a(f"\nPełna tabela 216 wierszy: [{Path(tab['json']).name}]({Path(tab['json']).name}), "
      f"[{Path(tab['csv']).name}]({Path(tab['csv']).name}), [{tmd.name}]({tmd.name}); dane wykresów "
      f"[figure_data.json]({rel(figdir / 'figure_data.json')}).\n")
    a("## Loader i ochrona horyzontów\n")
    a("`trilevel_v1.target_eng.soft_targets.load(soft_teacher_id, label_dependency_end=...)` zwraca q float32 (N, 3) "
      "FLAT / LONG / SHORT, wiersze i minuty decyzji, minuty etykiet (open t + 1), maskę wsparcia, zweryfikowany manifest "
      "i `target_kind = soft_position_probabilities`. Bez int64 / argmax / średniej znaków / target_delta_log; inny "
      "rodzaj targetu, brak artefaktu lub niezgodny hash = błąd, nigdy fallback do hard / Q. Koniec zależności etykiet "
      "jest częścią adresu: pełny eksport (2026-08-01) **nie** zastąpi targetów treningu kończącego się wcześniej — "
      "`find` / `required_artifact` zgłaszają brak i specyfikację artefaktu prefiksu (źródło rozwiązane na prefiksie, "
      "soft na prefiksie), nic nie liczą przy odczycie. Horyzont / minuty w holdoucie = odmowa. Klasa źródła tylko "
      "jawnie (`load_source_class_diagnostic`, rola `source_reference_only`). `signature(st)` daje id, rodzaj, klucz "
      "treści i hash etykiet do kluczy przyszłej selekcji cech / preprocessingu / treningów.\n")
    a("## Generator cech: miejsca migracji (nie wykonane w tym zakresie)\n")
    a("Kierunek soft jest zatwierdzony; metryka v4 nie została zmieniona i nie jest „dostosowana”. Stara ścieżka "
      "odmawia soft jawnie (`featgen/soft_guard.py`, zainstalowany na `featgen.data.load_targets` z `featgen/__init__.py`, "
      "poza hashowanymi modułami score v4 — hash kampanii bez zmian).\n")
    a("| Miejsce | Obecne wejście → wyjście | Co wymaga migracji |\n|---|---|---|")
    a("| `featgen/data.load_targets` | tabela Oracle (`final_manifest.json`) → `y` (n, 3) przewagi Q_log(a) − Q_log(KEEP), "
      "`legal`, `decision`, `eps_req`, stan referencji | źródło targetu: `soft_targets.load` (q (n, 3), wsparcie, horyzont "
      "foldu) zamiast tabel Q |")
    a("| `featgen/loss.py` (`problem`, `loss`, `grad_hess`, `decide`, `decision_metrics`) | adv-sq-minute-1.0 na przewagach "
      "z maską legalności; decyzja argmax nad {KEEP, akcje} | strata / gradient / hesjan dla rozkładu q — **definicja do "
      "uzgodnienia** (nie CE ani kwadrat q z urzędu) |")
    a("| `featgen/metric3.py` / `metric4.py` (`StageMetric`, `StageMetric4`, `fit_reference`, `correction*`, F0 "
      "`hist_gbdt`) | F0 na R, korekty D_X / D_XZ na C, score na V z tą samą stratą; s0..s3 przesunięcia | te same bloki "
      "z nową stratą; nowe wartości score nieporównywalne ze starymi |")
    a("| `featgen/reference.py` (`fit_gbdt`, `oof_reference`) | GBDT na przewagach (g, h z adv-sq) | gradienty / "
      "hesjany nowej straty |")
    a("| `featgen/common.DevContext` / `search4` / `campaign4` | `data.load_targets(dev_period, oracle)`; klucze bez "
      "id targetu | klucze z `signature` (soft_teacher_id, content_key, labels_sha256, horyzont) |")
    a("\nStare zestawy cech kampanii `d511f4fafd7e` zostają historyczne; nie były selekcjonowane pod rodzinę soft.\n")
    a("## Czas, zasoby, miejsce\n")
    if bench:
        p = bench["points"]
        a(f"Benchmark (`{Path(F.fam_dir(cfg)).name}/bench_*.json`, funl_h0, τ 0,001, i7-13650HX, Numba "
          f"{bench['env'].get('numba')}, {bench['env'].get('numba_threads')} wątków): pierwsze wywołanie kerneli "
          f"{_f(bench['first_call_s'], 2)} s (ładowanie cache Numby); W 15 — warm {_f(p['W15']['warm_median_s'], 2)} s "
          f"(pierwsze {_f(p['W15']['first_s'], 2)} s), kontrole {_f(p['W15']['checks_diag_s'], 2)} s, zapis + hash "
          f"{_f(p['W15']['write_hash_s'], 2)} s; W 30 — warm {_f(p['W30']['warm_median_s'], 2)} s (pierwsze "
          f"{_f(p['W30']['first_s'], 2)} s), kontrole {_f(p['W30']['checks_diag_s'], 2)} s, zapis + hash "
          f"{_f(p['W30']['write_hash_s'], 2)} s, tensor par {_f(p['W30']['pair_tensor_gb'], 2)} GiB, szczyt RSS "
          f"{_f(p['W30']['peak_rss_gb_after'], 2)} GB. Wariant porcjowany W 30 (8192 przejść): "
          f"{_f(p['W30_chunk8192']['seconds'], 2)} s, bitowo zgodny: {p['W30_chunk8192']['bitwise_equal']} → "
          "eksport bez porcjowania. GPU nieużyte i nietestowane (brak buildera GPU).\n")
    a(f"Eksport: {_f(lr.get('seconds'), 1)} s ostatniego przebiegu (proces jeden, Numba prange), suma inferencji "
      f"{_f(sum(jt), 1)} s, zapis + hash {_f(sum(wt), 1)} s, szczyt RSS {lr.get('peak_rss_gb')} GB; miejsce nowych "
      f"artefaktów {disk / 2 ** 30:.2f} GiB. Prognoza planu: obliczenia {_f(plan['estimate']['compute_s'], 0)} s, zapis "
      f"{_f(plan['estimate']['write_hash_s'], 0)} s, {plan['estimate']['disk_bytes'] / 2 ** 30:.2f} GiB.\n")
    a("## Wznowienie i odczyt\n")
    a("```powershell\nscripts\\run_soft_oracle_family.ps1 -Status     # stan\nscripts\\run_soft_oracle_family.ps1 "
      "-Export     # wznowienie: liczy tylko brakujące / uszkodzone\nscripts\\run_soft_oracle_family.ps1 -Verify -Report\n"
      "```\n")
    a("```python\nfrom trilevel_v1.target_eng import soft_targets as ST\nst = ST.load(ST.soft_teacher_id(\"f4_h120\", "
      "0.001, 15), label_dependency_end=\"2026-08-01T00:00:00Z\")\nq, rows = st.support()          # float32 (N, 3)\n```\n")
    a("## Granice\n")
    a("Bez treningów Studentów, predykcji, selekcji / migracji metryki generatora cech, nowych źródeł f / h_min, tabel "
      "Q, holdoutu, refitów, handlu i eksportów prefiksów foldów. Wynik nie rozszerza zgody; kolejne etapy (metryka soft "
      "generatora, artefakty foldów, treningi) wymagają osobnego zadania.\n")
    return "\n".join(L)
