"""Report of the taker depth study: reports/rl_exec_depth_btc_perp.md + tables in reports/rl_exec_depth/."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from . import execdepth as X

MD = Path("reports/rl_exec_depth_btc_perp.md")
KEY_Q = [10, 100, 500, 1000, 2000, 4000, 8000, 20000, 50000, 100000, 500000, 1000000, 2000000, 5000000]


def _f(x, n=3):
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{n}f}"


def walks_table(df: pl.DataFrame) -> pl.DataFrame:
    return (df.filter(pl.col("limit") == "ioc").group_by("side", "notional_usd")
            .agg(pl.len().alias("n"), pl.col("vwap_bp_vs_best").median().alias("vwap_best_med"),
                 pl.col("vwap_bp_vs_best").quantile(0.9).alias("vwap_best_p90"),
                 pl.col("vwap_bp_vs_best").max().alias("vwap_best_max"),
                 pl.col("vwap_bp_vs_mid").median().alias("vwap_mid_med"),
                 pl.col("filled_frac").mean().alias("filled_frac_mean"),
                 (pl.col("filled_frac") < 0.999).mean().alias("share_partial"),
                 pl.col("truncated").mean().alias("share_truncated"))
            .sort("side", "notional_usd"))


def prep_val(df: pl.DataFrame) -> pl.DataFrame:
    df = df.filter(pl.col("req") > 0)
    if "status" in df.columns:
        df = df.filter(pl.col("status").is_null() | (pl.col("status") != 4))
    df = df.filter(pl.col("ref_age_s") <= X.FRESH_S)
    return df.with_columns(
        vwap=pl.when(pl.col("fill") > 0).then(pl.col("notional") / (pl.col("fill") / 1e5)),
        refv=pl.when(pl.col("ref_fill") > 0).then(pl.col("ref_cost") / pl.col("ref_fill") / 10.0)).with_columns(
        vwap_err_bp=pl.col("side") * (pl.col("vwap") - pl.col("refv")) / pl.col("refv") * 1e4,
        fill_err=(pl.col("fill") - pl.col("ref_fill")) / pl.col("req"),
        pos_ref=pl.col("pos_before") + pl.col("side") * pl.col("ref_fill"),
        covered=pl.min_horizontal(pl.col("ref_book_usd") / pl.col("q_usd"), pl.lit(1.0))).with_columns(
        pos_err_usd=(pl.col("pos_after") - pl.col("pos_ref")) / 1e5 * pl.col("mark"),
        size_band=pl.when(pl.col("q_usd") <= 8000).then(pl.lit("agent <= 8k")).otherwise(pl.lit("large >= 20k")))


def val_summary(v: pl.DataFrame, by) -> pl.DataFrame:
    return (v.group_by(by).agg(
        pl.len().alias("n"), pl.col("vwap_err_bp").median().alias("vwap_err_med_bp"),
        pl.col("vwap_err_bp").abs().quantile(0.9).alias("vwap_abs_err_p90_bp"),
        pl.col("fill_err").mean().alias("fill_err_mean"),
        (pl.col("fill_err") < -0.001).mean().alias("share_underfill"),
        (pl.col("fill_err") > 0.001).mean().alias("share_overfill"),
        pl.col("pos_err_usd").abs().mean().alias("pos_abs_err_usd_mean"),
        (pl.col("pos_err_usd").abs() > 1.0).mean().alias("share_pos_err_gt_1usd"),
        pl.col("curve_lots").gt(0).mean().alias("share_curve_used"),
        pl.col("depth_missing").gt(0).mean().alias("share_depth_cancelled"))
        .sort(by))


def md_table(df: pl.DataFrame, cols: list[str], heads: list[str], fmt: dict | None = None) -> list[str]:
    fmt = fmt or {}
    out = ["| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)]
    for r in df.iter_rows(named=True):
        cells = []
        for c in cols:
            x = r[c]
            cells.append(fmt[c](x) if c in fmt else (_f(x) if isinstance(x, float) else str(x)))
        out.append("| " + " | ".join(cells) + " |")
    return out


def main() -> None:
    out = Path("reports/rl_exec_depth")
    out.mkdir(parents=True, exist_ok=True)
    cal = pl.read_parquet(X.RUN / "walks_calibration.parquet")
    val = pl.read_parquet(X.RUN / "walks_validation.parquet")
    curve = json.loads(X.CURVE.read_text(encoding="utf-8"))
    wc, wv = walks_table(cal), walks_table(val)
    wc.write_csv(out / "walks_calibration_summary.csv")
    wv.write_csv(out / "walks_validation_summary.csv")
    V = prep_val(pl.read_parquet(X.RUN / "validation.parquet"))
    s_main = val_summary(V, ["scenario", "age", "engine", "size_band"])
    s_main.write_csv(out / "validation_summary.csv")
    s_q = val_summary(V.filter(pl.col("age") != "fresh"), ["scenario", "engine", "q_usd"])
    s_q.write_csv(out / "validation_by_size.csv")
    L = []
    a = L.append
    a("# Model wykonania taker BTC-PERP: przejście po L2 i krzywa brakującej głębokości (2026-11-24)\n")
    a("Polecenie użytkownika z 2026-11-24. Przesiew architektur RL jest wstrzymany do oceny tego wyniku. Holdout "
      "(od 2026-08-01) zamknięty: żaden plik z tego okresu nie był czytany. Kod: `src/trilevel_v1/rl/execdepth.py`, "
      "`execdepth_val.py`, `execdepth_report.py`; silnik `rust/hlsim/src/engine.rs` (wariant `curve`); krzywa "
      "`configs/rl_exec_depth_curve_v1.json`; tabele `reports/rl_exec_depth/`; duże pliki `data/rl/runs/exec_depth_v1/`.\n")
    # stop
    a("## 0. Wstrzymanie przesiewu\n")
    a("Sterownik kampanii v2 zabity 2026-11-24 przed kolejnym etapem (awans i finał nie wystartują). Dwa trwające "
      "przebiegi zatrzymane zaraz po zapisie checkpointu 3 M: `data/rl/runs/window_hpo_v1/v2/runs/s10/apr_s37/"
      "ckpt_0049.pt` (22:34:53 UTC) i `.../s11/feb_s37/ckpt_0049.pt` (22:34:59 UTC), oba wznawialne (stan Adama i RNG), "
      "jeszcze nieocenione. Po zatrzymaniu: 0 procesów treningu, GPU bezczynne. Ostatnia w pełni ukończona próba: "
      "s09 (TCN W32, oba bloki); s10 ma oceniony luty. Wyniki, checkpointy i logi zachowane.\n")
    # walks
    a("## 1. Przejście po poziomach L2 (pełniejsze dane)\n")
    a(f"Źródło: S3 `l2Book` BTC, 20 poziomów na stronę, kadencja ~0,54 s (development do połowy czerwca 2026). Sonda "
      f"co {X.PROBE_MIN} min o hh:mm:00 + {X.ARRIVAL_MS} ms (chwila dotarcia zlecenia), tylko migawka nie starsza niż "
      f"{X.FRESH_S:.0f} s. Kalibracja: {len(X.cal_days())} dni {X.CAL_RANGE[0]} → {X.CAL_RANGE[1]} (co {X.CAL_STEP}. "
      f"dzień), walidacja: {len(X.val_days())} późniejszych dni {X.VAL_RANGE[0]} → {X.VAL_RANGE[1]} (co {X.VAL_STEP}. "
      f"dzień), bez dni z luką mark > 1 h. Siatka {len(X.GRID)} wielkości od 10 USD do 5 mln USD, zagęszczona do "
      "~10 tys. USD: zlecenia agenta (100 USDC × do 40× = 4 tys. USD), zamknięcia i SL/TP do wielkości pozycji, "
      "odwrócenia do ~2×. Kupno po stronie ask, sprzedaż po bid. Limit IOC = mark ± 1 % (zwykłe zlecenia, "
      "zamknięcia), ± 10 % (SL/TP).\n")
    a("Kalibracja, limit 1 % (VWAP w bp od najlepszej ceny, na niekorzyść; `obcięte` = przejście skończyło się na "
      "ostatnim zapisanym poziomie):\n")
    a("| strona | USD | n | VWAP mediana | VWAP p90 | VWAP maks. | wykonane (śr.) | częściowe | obcięte |")
    a("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in wc.filter(pl.col("notional_usd").is_in([float(x) for x in KEY_Q])).iter_rows(named=True):
        a(f"| {r['side']} | {r['notional_usd']:,.0f} | {r['n']} | {r['vwap_best_med']:.3f} | {r['vwap_best_p90']:.3f} | "
          f"{r['vwap_best_max']:.2f} | {100 * r['filled_frac_mean']:.2f}% | {100 * r['share_partial']:.2f}% | "
          f"{100 * r['share_truncated']:.2f}% |")
    a("\nTo samo na dniach walidacji: `reports/rl_exec_depth/walks_validation_summary.csv`. Pełne wyniki per sonda "
      "(VWAP, wykonana ilość w limicie 1 % i 10 %, obcięcie, głębokość 20 poziomów) w "
      "`data/rl/runs/exec_depth_v1/walks_*.parquet`.\n")
    for side in ("buy", "sell"):
        c = curve["coverage"][side]
        a(f"- {side}: łączna wartość 20 poziomów p10 {c['book_usd_20_levels']['p10'] / 1e6:.2f} mln USD, mediana "
          f"{c['book_usd_20_levels']['median'] / 1e6:.2f} mln, p90 {c['book_usd_20_levels']['p90'] / 1e6:.2f} mln "
          f"({c['probes']} sond kalibracji).")
    # curve
    a("\n## 2. Krzywa głębokości i wariant symulatora `curve`\n")
    a(curve["rule"] + ".\n")
    a("| USD | kupno: centralna [bp] | kupno: gorsza (p90) | sprzedaż: centralna | sprzedaż: gorsza | zmierzona |")
    a("|---:|---:|---:|---:|---:|---|")
    cb, cs = curve["curves"]["buy"], curve["curves"]["sell"]
    for i, q in enumerate(cb["central"]["q_usd"]):
        if q in KEY_Q:
            a(f"| {q:,.0f} | {cb['central']['bp'][i]:.3f} | {cb['worse']['bp'][i]:.3f} | {cs['central']['bp'][i]:.3f} | "
              f"{cs['worse']['bp'][i]:.3f} | {'tak' if cb['central']['measured'][i] else 'ekstrapolacja'} |")
    a("\nSilnik (`exec_model` cal, `exec_beyond_best: \"curve\"`, `exec_depth_variant`: `central` | `worse`):\n"
      "- najlepszy poziom = estymata `hyb` (cena i ilość, jak dotąd);\n"
      "- dalej poziomy replayu, gdy migawka ma ≤ 6 s (jak `replay_depth`);\n"
      "- brakująca głębokość (za ostatnim użytecznym poziomem albo w luce archiwum wszystko za estymowanym best) z "
      "krzywej: cena segmentu = best `hyb` × (1 ± dystans krzywej przy skumulowanym nominale), zaokrąglona do ważnej "
      "ceny na niekorzyść, nigdy lepsza od ostatniego poziomu; ostatni punkt krzywej ma nieograniczoną pojemność;\n"
      "- wykonuje się wszystko, co krzywa umieszcza w limicie IOC; reszta wygasa jako BOOK_LIMIT. Koniec zapisu L2 nie "
      "anuluje reszty (brak DEPTH_NO_DATA) i nie ucina epizodu;\n"
      "- wyjście kroku `curve_lots` (ilość z krzywej). Testy Rust: luka archiwum wypełniona bez anulowania, "
      "zatrzymanie na limicie IOC, kontynuacja po świeżych poziomach replayu.\n")
    # validation
    a("## 3. Walidacja: stary vs nowy silnik na ukrytych migawkach\n")
    a("Dni walidacji (nieużyte do krzywej i do kalibracji `hyb`). Referencja = to samo zlecenie (te same żądane loty, "
      "ten sam limit) przeprowadzone po świeżej migawce 20 poziomów w chwili dotarcia. Potem usunięte wszystkie "
      "migawki z okna (t − A, t + 2 s] wokół zlecenia (A = 10 / 60 / 300 s; `fresh` = bez ukrywania) i identyczne "
      "zlecenia w silniku: `old` = centralna `hyb` + `replay_depth`, `new` = centralna `hyb` + krzywa centralna, "
      "`new_worse` = krzywa p90. Scenariusze: `open` (z płaskiej pozycji, 22 wielkości), `reverse` (pozycja ~Q/2 "
      "otwarta 7 min wcześniej na świeżych danych, potem zlecenie przeciwne: zamknięcie + nowa strona), `sltp` "
      "(pozycja Q z SL i TP 15 bp; zlecenie = reduce-only IOC wyzwolenia, limit 10 %, migawki ukryte wokół minuty "
      "wyzwolenia). Odrzucenia regułami giełdy (np. minimalny nominał) wyłączone z porównania.\n")
    a("Błąd VWAP = (VWAP silnika − VWAP referencji) w bp na niekorzyść pozycji; błąd ilości = (wykonane − wykonane w "
      "referencji) / żądane; błąd pozycji = pozycja po zleceniu − pozycja według referencji (USD).\n")
    cols = ["scenario", "age", "engine", "size_band", "n", "vwap_err_med_bp", "vwap_abs_err_p90_bp", "fill_err_mean",
            "share_underfill", "pos_abs_err_usd_mean", "share_pos_err_gt_1usd", "share_curve_used",
            "share_depth_cancelled"]
    heads = ["scenariusz", "ukrycie", "silnik", "wielkości", "n", "błąd VWAP med. [bp]", "|błąd VWAP| p90 [bp]",
             "błąd ilości śr.", "niedopełnione", "|błąd pozycji| śr. [USD]", "błąd pozycji > 1 USD", "użyta krzywa",
             "anulowane (brak głębokości)"]
    pct = lambda x: f"{100 * x:.2f}%"  # noqa: E731
    L += md_table(s_main, cols, heads, {"fill_err_mean": lambda x: f"{x:+.4f}", "vwap_err_med_bp": lambda x: _f(x, 3),
                                        "share_underfill": pct, "share_pos_err_gt_1usd": pct, "share_curve_used": pct,
                                        "share_depth_cancelled": pct, "pos_abs_err_usd_mean": lambda x: _f(x, 2)})
    a("")
    # largest orders
    big = V.filter((pl.col("q_usd") >= 20000) & (pl.col("age") != "fresh"))
    tb = (big.group_by("scenario", "q_usd", "engine").agg(
        pl.len().alias("n"), pl.col("covered").mean().alias("covered_mean"), pl.col("ref_trunc").mean().alias("ref_trunc"),
        pl.col("vwap_err_bp").median().alias("vwap_err_med_bp"), pl.col("fill_err").mean().alias("fill_err_mean"),
        pl.col("pos_err_usd").abs().mean().alias("pos_abs_err_usd")).sort("scenario", "q_usd", "engine"))
    tb.write_csv(out / "validation_large_orders.csv")
    a("### Największe zlecenia (≥ 20 tys. USD, migawki ukryte)\n")
    a("`pokrycie` = średni udział nominału zlecenia mieszczący się w 20 zapisanych poziomach referencji; "
      "`ref. obcięta` = referencja skończyła się na ostatnim poziomie (jej VWAP i ilość są wtedy dolną granicą).\n")
    L += md_table(tb, ["scenario", "q_usd", "engine", "n", "covered_mean", "ref_trunc", "vwap_err_med_bp",
                       "fill_err_mean", "pos_abs_err_usd"],
                  ["scenariusz", "USD", "silnik", "n", "pokrycie", "ref. obcięta", "błąd VWAP med. [bp]",
                   "błąd ilości śr.", "|błąd pozycji| [USD]"],
                  {"q_usd": lambda x: f"{x:,.0f}", "covered_mean": pct, "ref_trunc": pct,
                   "fill_err_mean": lambda x: f"{x:+.4f}", "pos_abs_err_usd": lambda x: _f(x, 1)})
    a("\nPer wielkość dla wszystkich scenariuszy: `reports/rl_exec_depth/validation_by_size.csv`.\n")
    # verdict numbers
    ag = V.filter(pl.col("age") != "fresh")

    def m(eng, scen, col, band="agent <= 8k"):
        x = ag.filter((pl.col("engine") == eng) & (pl.col("scenario") == scen) & (pl.col("size_band") == band))
        return float(x[col].abs().mean()) if col == "pos_err_usd" else float((x[col] < -0.001).mean())
    a("## 4. Wnioski\n")
    for scen in ("open", "reverse", "sltp"):
        a(f"- `{scen}`, wielkości agenta, ukryte migawki: niedopełnione zlecenia old {100 * m('old', scen, 'fill_err'):.1f}% "
          f"vs new {100 * m('new', scen, 'fill_err'):.1f}%; średni |błąd pozycji| old "
          f"{m('old', scen, 'pos_err_usd'):.2f} USD vs new {m('new', scen, 'pos_err_usd'):.2f} USD.")
    old_h = ag.filter((pl.col("engine") == "old") & (pl.col("scenario") == "open") & (pl.col("q_usd") >= 500000))
    best_usd = old_h.with_columns(fu=pl.col("fill") / 1e5 * pl.col("mark"))
    q10, q50 = float(best_usd["fu"].quantile(0.1)), float(best_usd["fu"].median())
    cancel_from = (ag.filter((pl.col("engine") == "old") & (pl.col("depth_missing") > 0))["q_usd"].min())
    a(f"- **Dla wielkości agenta (do 8 tys. USD, także odwrócenia i SL/TP) stary i nowy silnik dają identyczny wynik**, "
      "również przy ukrytych migawkach. W luce archiwum estymata `hyb` najlepszego poziomu (tabela transakcyjna) "
      f"mieści typowo ~{q50 / 1e3:.0f} tys. USD (p10 {q10 / 1e3:.0f} tys.), więc stary silnik anulował resztę "
      f"(DEPTH_NO_DATA) dopiero od zleceń {cancel_from:,.0f} USD. W walidacji żadne zlecenie w zakresie agenta nie "
      "zostało anulowane ani ucięte z powodu końca danych L2.\n"
      "- Wyniki dla ukrycia 10 / 60 / 300 s są identyczne: od 1 s wieku migawki estymata `hyb` zależy tylko od ostatniej "
      "transakcji (i jej wieku), nie od wieku migawki, a głębokość replayu i tak nie jest używana powyżej 6 s.\n"
      "- **Duże zlecenia (≥ 500 tys. USD) w luce:** stary silnik wykonuje tylko część pokrytą estymowanym best "
      "(średnie niedopełnienie 34–78 % żądanej ilości, błąd pozycji setki tysięcy USD), nowy wykonuje całość po krzywej: błąd ilości ≈ 0 "
      "(dodatni tam, gdzie referencja sama jest obcięta na 20. poziomie), mediana błędu VWAP od −0,09 bp (500 tys.) do "
      "−0,7 bp (2 mln, referencja obcięta w 17 % sond). Wariant `new_worse` (p90) daje +0,4 bp przy 500 tys. i "
      "+2 bp przy 2 mln: krzywa centralna lekko zaniża poślizg dużych zleceń, gorsza go zawyża.\n"
      "- Na świeżych migawkach oba silniki używają tych samych poziomów replayu; różnice względem referencji to "
      "estymata `hyb` najlepszej ceny (|błąd| p90 ≤ 0,13 bp dla wielkości agenta). Przy zleceniach większych niż 20 "
      "zapisanych poziomów (od ~1 mln USD) stary silnik anulował resztę także na świeżych danych, nowy dopełnia ją "
      "z krzywej.\n"
      "- Praktycznie dla agenta ze 100 USDC zmiana modelu nie zmienia wykonania; usuwa natomiast przypadek "
      "anulowania i ucięcia przy dużych zleceniach i w lukach archiwum, ze zmierzonym poślizgiem z L2.\n")
    a("## 5. Odtworzenie\n")
    a("```powershell\n$env:PYTHONPATH='src'\n.venv-rl\\Scripts\\python.exe -m trilevel_v1.rl.execdepth measure\n"
      ".venv-rl\\Scripts\\python.exe -m trilevel_v1.rl.execdepth fit\n"
      ".venv-rl\\Scripts\\python.exe -m trilevel_v1.rl.execdepth validate\n"
      ".venv-rl\\Scripts\\python.exe -m trilevel_v1.rl.execdepth report\n```\n")
    tp = out / "tests.txt"
    if tp.exists():
        a("Testy:\n\n```\n" + tp.read_text(encoding="utf-8").strip() + "\n```\n")
    MD.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(MD)
