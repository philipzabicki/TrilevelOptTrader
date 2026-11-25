"""Report of the gate x short-history study: reports/rl_gate_tcn_v1.md (+ table.json in reports/rl_gate_tcn_v1/)."""
from __future__ import annotations

import subprocess
from pathlib import Path

from . import gate_tcn as G
from . import hpo_run as R
from . import hpo_v2 as V2

OUT = Path("reports/rl_gate_tcn_v1.md")
NAMES = {"s00": "s00 (MLP W1, konto od 1. warstwy)", "A": "A — MLP 64D", "B": "B — bramki + MLP",
         "C": "C — MLP + TCN 16 min", "D": "D — bramki + MLP + TCN", "Cr": "C-kontrola (16 kopii bieżącej)",
         "Dr": "D-kontrola (16 kopii bieżącej)"}
MONTH = {"feb": "luty", "apr": "kwiecień", "mar": "marzec"}


def f(x, n=5):
    return "–" if x is None else f"{x:+.{n}f}"


def usd(x):
    return "–" if x is None else f"{x:+.2f}"


def rows_table(rows) -> list[str]:
    out = ["| wariant | blok | seed | wynik netto USDC | dzienny log-wzrost vs FLAT | PnL przed prowizjami | prowizje | "
           "funding | obrót USD | maks. DD | trening [s] | kroki/s |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        out.append(f"| {NAMES[r['variant']]} | {MONTH[r['block']]} | {r['seed']} | {usd(r['pnl_usd'])} | "
                   f"{f(r['score'])} | {usd(r['pnl_before_fees_usd'])} | {r['fees_usd']:.2f} | "
                   f"{usd(r['funding_usd'])} | {r['turnover_usd']:,.0f} | {r['max_drawdown']:.1%} | "
                   f"{r['train_wall_s']:.0f} | {r['steps_per_s_median'] or 0:,.0f} |")
    return out


def v2_ckpt_lines() -> list[str]:
    out = ["| przebieg | rodzina / okno | wynik netto USDC | dzienny log-wzrost | prowizje | obrót USD |",
           "|---|---|---:|---:|---:|---:|"]
    for name, b in (("s10", "apr"), ("s11", "feb"), ("s10", "feb")):
        rec = R._j(V2.rd(name, b, 37) / "run.json")
        e = rec["evals"].get("49")
        if e is None:
            continue
        p = rec["params"]
        out.append(f"| {name}/{MONTH[b]} s37 @49 | {p['family']} W{p['window']} | {usd(e['pnl_usd'])} | {f(e['score'])} | "
                   f"{sum(s['fees_usd'] for s in e['segments']):.2f} | "
                   f"{sum(s['turnover_usd'] for s in e['segments']):,.0f} |")
    return out


def main() -> None:
    G.activate()
    t = G.table()
    R._jw(t, G.REPORT / "table.json")
    plan = R._j(G.STUDY / "plan.json")
    gm = R._j(G.GROUPS)
    rows = t["rows"]
    r1 = [r for r in rows if r["seed"] == 37 and r["block"] in ("feb", "apr") and r["variant"] in ("s00", "A", "B", "C", "D")]
    L = ["# PPO: bramki grup cech × krótka historia rynku (rl_gate_tcn_v1)", "",
         f"Gałąź `rl/hyperliquid-env`, kod `{subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()}`, "
         f"plan `data/rl/runs/gate_tcn_v1/plan.json` (config sha `{plan['config_sha256'][:12]}`, zamrożony "
         f"{plan['frozen_utc'][:19]} UTC przed pierwszym treningiem). Holdout od 2026-08-01 nieczytany.", "",
         "## 1. Domknięcie ocen v2 (kampania nadal wstrzymana)", "",
         "Oba checkpointy były zarejestrowane w `run.json` (iteracja 49, 3 010 560 decyzji, resumable). Oceniono tylko "
         "je (`python -m trilevel_v1.rl.hpo_v2 eval-ckpt --run s10/apr_s37@49` / `s11/feb_s37@49`): ta sama ścieżka "
         "`hpo_run.evaluate_ckpt`, wykonanie central hyb + replay_depth, ciągłe konto od 100 USDC, mtm_v2. Wyniki "
         "dopisano do `run.json` i tabeli przesiewu (`reports/rl_window_hpo_v1.md`, `v2_screening.json`); s11/kwiecień "
         "nie był trenowany i pozostaje pusty. Żaden etap launchera nie został uruchomiony.", ""]
    L += v2_ckpt_lines()
    L += ["", "## 2. Warianty", "",
          "Wspólne: te same fragmenty treningowe i harmonogram odwiedzin v2 (lowdisc, 1 iteracja na odwiedziny), "
          "PPO z s00 (lr 3e-4, gamma 0,999, entropia 0,01, reszta jak w studium), bf16, wykonanie central hyb + "
          "replay_depth, skaler dopasowany na historii treningowej bloku (sha identyczne z v2), seed 37, 49 iteracji.",
          "",
          "- Enkoder rynku: Linear(354,128) → tanh → Linear(128,64) → tanh. Głowice (aktor i krytyk osobno, "
          "identyczne we wszystkich wariantach): concat(64D rynku, LayerNorm(24 pola konta)) → Linear(128) → tanh → "
          "głowice akcji / wartość.",
          "- Bramki (B, D): Linear(354, 23) na obserwacji danej minuty, logity zainicjalizowane zerami, mnożnik "
          "2·sigmoid(logit) = 1 na starcie, mnoży całą grupę przed enkoderem.",
          "- TCN (C, D): ten sam enkoder (i bramki) na każdej z 16 minut (bieżąca + 15 poprzednich), rezydualne "
          "przyczynowe Conv1d szer. 64, kernel 2, dylatacje 1/2/4/8 (pole recepcji dokładnie 16), wyjście w bieżącej "
          "pozycji → Linear(64,64) dodane do reprezentacji bieżącej minuty.",
          "- Kontrola historii: identyczna architektura, TCN dostaje 16 kopii kodu bieżącej minuty (z tabeli czytany "
          "tylko wiersz bieżący).",
          "- Testy `tests/test_rl_gate_tcn.py`: okno = wiersze r−15…r od najstarszego; zmiana wierszy > r nie zmienia "
          "wyjścia żadnego wariantu; C/D zależą od r−15, nie od r−16; A/B i kontrola nie zależą od r−1; mnożniki "
          "startują od 1 (B = A przy tych samych wagach); bramka skaluje całą grupę; kontrola = C/D przy stałej "
          "trajektorii.", "",
          "Liczba parametrów (aktor / krytyk): " + ", ".join(
              f"{v} {c['actor']:,} / {c['critic']:,}" for v, c in plan["param_counts"].items()) + ".", "",
          "### Grupy cech (`reports/rl_gate_tcn_v1/groups.json`, mapa wszystkich 354 kolumn)", "",
          gm["rule"], "", "| # | grupa | kolumn |", "|---:|---|---:|"]
    L += [f"| {g['index']} | {g['name']} | {g['n_columns']} |" for g in gm["groups"]]
    L += ["", "## 3. Runda 1 (seed 37, luty i kwiecień, 3 010 560 decyzji)", ""]
    L += rows_table(r1)
    L += ["", "s00 = istniejący przebieg przesiewu v2 (ten sam budżet, harmonogram i ocena), pokazany jako dodatkowy punkt "
          "odniesienia; nie wchodzi w regułę.", "",
          "### Różnice dziennego wyniku netto (log-wzrost / dobę; w nawiasie różnica USDC)", "",
          "| różnica | efekt | luty | kwiecień | średnia |", "|---|---|---:|---:|---:|"]
    for d in t["diffs_seed37"]:
        L.append(f"| {d['diff']} | {d['effect']} | {f(d['feb'])} ({usd(d['feb_pnl_usd'])}) | "
                 f"{f(d['apr'])} ({usd(d['apr_pnl_usd'])}) | {f(d['mean'])} |")
    dec = t.get("decision")
    L += ["", "## 4. Reguła replikacji", ""]
    if dec is None:
        L.append("Decyzja jeszcze nie zapisana.")
    else:
        L += ["| wariant | poprawa vs A luty | poprawa vs A kwiecień | średnia | oba miesiące |", "|---|---:|---:|---:|---|"]
        for c in dec["candidates"]:
            L.append(f"| {c['variant']} | {f(c['improvement']['feb'])} | {f(c['improvement']['apr'])} | "
                     f"{f(c['mean_improvement'])} | {'tak' if c['both_months'] else 'nie'} |")
        L.append("")
        if dec["stop"]:
            L.append("Żaden wariant nie poprawia A jednocześnie w lutym i kwietniu → zgodnie z instrukcją koniec na "
                     "rundzie 1 (bez replikacji i kontroli historii).")
        else:
            L.append(f"Wybrany wariant: **{dec['chosen']}** (największa średnia poprawa spośród poprawiających w obu "
                     "miesiącach). Replikacja: wybrany i A, seed 38, luty / kwiecień / marzec (marzec trenowany "
                     "wyłącznie na fragmentach kończących się do 2026-03-01).")
            r2 = [r for r in rows if not (r["seed"] == 37 and r["block"] in ("feb", "apr")) and r["variant"] != "s00"]
            r2 += [r for r in rows if r["variant"] in ("Cr", "Dr") and r["seed"] == 37]
            seen, r2u = set(), []
            for r in r2:
                k = (r["variant"], r["block"], r["seed"])
                if k not in seen:
                    seen.add(k)
                    r2u.append(r)
            L += ["", "### Runda 2", ""] + rows_table(r2u)
            ch = dec["chosen"]
            L += ["", f"| seed | blok | {ch}−A |", "|---:|---|---:|"]
            L += [f"| {x['seed']} | {MONTH[x['block']]} | {f(x[f'{ch}-A'])} |" for x in t["replication"]]
            if "history_control" in t:
                L += ["", f"| seed | blok | {ch}−{ch}r (prawdziwa historia − 16 kopii) |", "|---:|---|---:|"]
                L += [f"| {x['seed']} | {MONTH[x['block']]} | {f(x[f'{ch}-{ch}r'])} |" for x in t["history_control"]]
    L += ["", "## 5. Wnioski", ""]
    L += conclusions(t)
    L += ["", "Dłuższe okna, stanowe GRU i S5 nie były uruchamiane (osobna decyzja po tym raporcie).", "",
          "Odtworzenie: `scripts\\run_rl_gate_tcn.ps1 -From round1` (pomija ukończone przebiegi), raport "
          "`python -m trilevel_v1.rl.gate_tcn report`. Dane: `data/rl/runs/gate_tcn_v1/runs/<wariant>/<blok>_s<seed>/`."]
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(OUT)


def conclusions(t) -> list[str]:
    rows = [r for r in t["rows"] if r["variant"] != "s00"]
    out = []
    pos = [r for r in rows if r["score"] > 0]
    if pos:
        out.append("Wynik powyżej FLAT (dzienny log-wzrost > 0) osiągają: " + ", ".join(
            f"{r['variant']} {MONTH[r['block']]} s{r['seed']} ({f(r['score'])}, {usd(r['pnl_usd'])} USDC)" for r in pos)
                   + ".")
    else:
        out.append("Żaden nowy wariant nie przebija FLAT w żadnym bloku ani seedzie (wszystkie wyniki ≤ 0).")
    allpos = {v for v in ("A", "B", "C", "D", "Cr", "Dr")
              if [r for r in rows if r["variant"] == v] and all(r["score"] > 0 for r in rows if r["variant"] == v)}
    out.append("Wariant dodatni we wszystkich swoich blokach i seedach: " + (", ".join(sorted(allpos)) or "brak") + ".")
    dec = t.get("decision")
    if dec and not dec["stop"]:
        rep = [x[f"{dec['chosen']}-A"] for x in t["replication"]]
        if None in rep:
            out.append("Replikacja niekompletna.")
        else:
            ch = dec["chosen"]
            n = sum(x > 0 for x in rep)
            n38 = sum(x[f"{ch}-A"] > 0 for x in t["replication"] if x["seed"] == 38)
            out.append(f"{ch} − A dodatnie w {n} z {len(rep)} par (blok × seed); w seedzie 38: {n38} z 3. "
                       + ("Poprawa względem A powtarza się." if n == len(rep) else
                          "Poprawa względem A nie powtarza się we wszystkich parach."))
        if "history_control" in t:
            hc = [x[f"{dec['chosen']}-{dec['chosen']}r"] for x in t["history_control"]]
            if None not in hc:
                out.append(f"Prawdziwa historia − kontrola z 16 kopiami: dodatnie w {sum(x > 0 for x in hc)} z {len(hc)} "
                           f"par, średnio {f(sum(hc) / len(hc))}/dobę.")
        exh = [r for r in rows if r["variant"] == "A" and r["exhausted"]]
        if exh:
            out.append("Zastrzeżenie: A wyczerpuje konto w " + ", ".join(f"{MONTH[r['block']]} s{r['seed']}" for r in exh)
                       + " (wynik bloku = dolna granica ln(1/100)/dni), więc duże różnice C−A w tych blokach mierzą głównie "
                       "uniknięcie wyczerpania, nie zysk; C traci w nich nadal (poza marcem s38). A (osobny enkoder 64D) "
                       "obraca kapitałem znacznie częściej niż s00 i wypada od niego wyraźnie gorzej w obu miesiącach.")
        if "history_control" in t:
            hc = [x[f"{dec['chosen']}-{dec['chosen']}r"] for x in t["history_control"]]
            if None not in hc and sum(x > 0 for x in hc) * 2 <= len(hc):
                out.append("Sama historia nie tłumaczy poprawy: kontrola z 16 kopiami bieżącej minuty jest równie dobra lub "
                           "lepsza w 3 z 5 par; dodatnia średnia wynika z jednej pary (marzec s38). Poprawa C względem A "
                           "pochodzi głównie z gałęzi TCN jako dodatkowej warstwy przetwarzania bieżącej minuty, nie z "
                           "trajektorii.")
    elif dec and dec["stop"]:
        out.append("Żaden wariant nie poprawił A w obu miesiącach rundy 1; replikacji nie wykonano.")
    return out


if __name__ == "__main__":
    main()
