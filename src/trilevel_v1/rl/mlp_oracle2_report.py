"""Report of rl_mlp_oracle_v2: reports/rl_mlp_oracle_v2.md + small tables in reports/rl_mlp_oracle_v2/.

Facts only; the answers section is written by hand after reading the tables (placeholder @@ANSWERS@@).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from . import mlp_oracle2 as M

REP = Path("reports/rl_mlp_oracle_v2.md")
TAB = Path("reports/rl_mlp_oracle_v2")


def f4(x):
    return "—" if x is None else f"{x:.4f}"


def usd(x):
    return f"{x:,.2f}".replace(",", " ")


def short(s):
    return f"{s[:16]}…"


def clip_txt(r):
    return "brak" if r.get("clip") is None else f"{r['clip']:.4f}"


def april_reference() -> dict:
    """50/50 score of the April-block constant reference (computed once, stored beside the run)."""
    p = M.OUT / "april_reference.json"
    if M._j(p):
        return M._j(p)
    d = M.Data()
    va = d.blocks["2026-04"]["valid"]
    out = {}
    for h in M.TEACHERS:
        c = d.prior("2026-04", h)
        out[h] = {"prior": c.tolist(), **M.score_5050(M.ce_np(np.broadcast_to(c, (len(va), 3)), d.q[h][va]),
                                                       d.near[h][va])}
    M._jw(out, p)
    return out


def screening_rows(O, scr):
    srows = []
    for row in scr["runs"]:
        res = {h: M._j(O / "screen" / row["recipe_id"] / h / "result.json") for h in M.TEACHERS}
        for f in M.FRACS:
            cp = {h: [c for c in res[h]["checkpoints"] if c["epochs"] == f] for h in M.TEACHERS}
            if not all(cp.values()):
                continue
            cp = {h: v[0] for h, v in cp.items()}
            r = {"recipe": row["recipe_id"], "batch": row["recipe"]["batch"], "lr": row["recipe"]["lr_label"],
                 "schedule": row["recipe"]["schedule"], "clip": row["recipe"].get("clip"), "epochs": f,
                 "mean": 0.5 * (cp["t221"]["valid"]["t221"]["score"] + cp["t68"]["valid"]["t68"]["score"]),
                 "updates": cp["t221"]["updates"]}
            for h in M.TEACHERS:
                for k in ("score", "ce_near", "ce_far"):
                    r[f"{h}_{k}"] = cp[h]["valid"][h][k]
                r[f"{h}_train_s"] = cp[h]["train_s"]
                for k in ("median", "p99", "max"):
                    r[f"{h}_gn_{k}"] = res[h]["grad_norm"][k]
                r[f"{h}_spikes"] = res[h]["grad_norm"]["spike_steps"]
                r[f"{h}_clipped_share"] = res[h]["clipped_share"]
            srows.append(r)
    return srows


def main() -> int:
    O = M.OUT
    cnt, scr, sel, cmp_, cal = (M._j(O / k) for k in ("data_counts.json", "screen.json", "selection.json",
                                                         "compare.json", "calibration.json"))
    TAB.mkdir(parents=True, exist_ok=True)
    aref = april_reference()
    L = []
    w = L.append
    srows = screening_rows(O, scr)
    pl.DataFrame(srows).write_csv(TAB / "screening.csv")

    w("# Ponowny test MLP triala 39 dla t221 i t68 (rl_mlp_oracle_v2)\n")
    w("Polecenie użytkownika z 2026-11-28 i odpowiedzi z tego dnia (reguła przycinania, modele kalibracji). "
      "Gałąź `study/mlp-oracle-v2`, worktree `TrilevelOptTrader-mlp2`, bez push i merge. "
      "Config `configs/rl_mlp_oracle_v2.json` oddziela decyzje użytkownika od szczegółów technicznych zapisanych "
      "przed pierwszym treningiem. Kod: `src/trilevel_v1/rl/mlp_oracle2.py`, raport: `mlp_oracle2_report.py`, "
      "launcher: `scripts/run_rl_mlp_oracle2.ps1`, testy: `tests/test_rl_mlp_oracle2.py`. "
      f"Dane: `{O}`.\n")
    w("**Zastrzeżenie (jak w v1).** Cechy t221 i t68 wybrano w v4 na wierszach do 2026-06-02, z użyciem etykiet. "
      "Etykiety pochodzą ze ścieżek Oracle'a na całym developmencie i mogą zależeć od cen do 2026-08-01. Kwiecień "
      "i maj–lipiec nie są więc niezależną walidacją. Holdoutu od 2026-08-01 nie czytano.\n")
    w("## Odpowiedzi\n")
    w("@@ANSWERS@@\n")

    # ---------------------------------------------------------------- 1. data
    w("## 1. Dane, wiersze i funkcja straty\n")
    w(f"- **Usunięty filtr pochodzenia świec.** W v1 wiersz odpadał, gdy wśród wierszy t−119…t była minuta "
      f"odtworzona (`Data.__init__` w `mlp_oracle.py`). Teraz kwalifikuje się {cnt['eligible_rows']} wierszy "
      f"(v1: 663589), w tym {cnt['v1_rule_rows_now_kept']} przywróconych. Wykluczenia mają tylko dwie przyczyny. "
      f"Wiersze 0–43199 nie mają wsparcia etykiety, które zaczyna się 2025-04-21 10:48. Wiersz 715031 nie ma "
      f"etykiety t + 1 w developmencie. Development ma {cnt['synthetic_minutes_dev']} minut odtworzonych, z czego "
      f"{cnt['synthetic_minutes_in_eligible_rows']} w wierszach kwalifikujących się.")
    w(f"- **Tabela wejściowa nie zawiera filtra.** `features2` obejmuje każdą minutę developmentu, a flaga "
      f"`synthetic` służy tylko diagnostyce. Wiersze odtworzone po rozgrzewce mają "
      f"{cnt['nonfinite_feature_cells_at_synthetic_eligible_rows']} wartości nieskończonych. Wiersze "
      f"kwalifikujące się mają łącznie {cnt['nonfinite_feature_cells_eligible']} komórek NaN, wszystkie w 24 "
      f"kolumnach RP `*_center_dist`. Oznaczają one brak poziomu wsparcia lub oporu w definicji cechy. Jak w "
      f"v1 uzupełnia je mediana ze skalera bloku, a wiersze nie są wykluczane. 354 cechy zachowują te same "
      f"definicje i wersję (sha256 `{short(M._j(M.V1.FEAT_DIR / 'meta.json')['sha256'])}`).")
    w("- **Targety.** Użyto zweryfikowanych pełnych targetów z v1. Każdy nauczyciel ma własną ścieżkę na całym "
      f"developmencie, a q ma kolejność FLAT, LONG, SHORT. Pliki są czytane tylko do odczytu z "
      f"`{M.V1_RUN / 'targets'}`, z kontrolą sha256 względem manifestów. Wiersz t niesie cechy domkniętej świecy t, "
      "a etykieta opisuje pozycję po otwarciu t + 1.")
    w("- **Strata 50/50.** Dla każdego Oracle'a strata to 0.5 · średnie CE na minutach etykiet w oknach ±5 od zmian "
      "jego twardej ścieżki (okna liczone raz) plus 0.5 · średnie CE na pozostałych minutach. W treningu "
      "wiersz z grupy o liczebności n ma wagę N/(2n). N to cały zbiór treningowy bloku i nauczyciela. Strata "
      "batcha to średnia ważonych CE. Test `test_weighted_batches_equal_direct_5050` potwierdza, że suma po "
      "batchach (256 i 1024, losowa permutacja) równa się bezpośredniej średniej dwóch grup.\n")
    w("| blok | trening | walidacja | t221 trening wokół / poza | t221 walidacja wokół / poza | "
      "t68 trening wokół / poza | t68 walidacja wokół / poza |")
    w("|---|---|---|---|---|---|---|")
    for b, r in cnt["blocks"].items():
        t1, t2 = r["teachers"]["t221"], r["teachers"]["t68"]
        w(f"| {b} | {r['train_rows']} | {r['valid_rows']} | {t1['train_near']} / {t1['train_far']} | "
          f"{t1['valid_near']} / {t1['valid_far']} | {t2['train_near']} / {t2['train_far']} | "
          f"{t2['valid_near']} / {t2['valid_far']} |")
    w("")

    # ---------------------------------------------------------------- 2. screening
    w("## 2. Dobór receptury (kwiecień, trial 39, seed 37)\n")
    p39 = M.trial39()
    am = 0.5 * (aref["t221"]["score"] + aref["t68"]["score"])
    w(f"Architektura triala 39 (`85869bd744124177`): 3 × 26, relu/silu/relu, historia 10 min, dropout "
      f"{p39['dropout']}, weight decay {p39['weight_decay']}, lr triala {p39['lr']}. Trening obejmuje etykiety "
      f"sprzed 2026-04-01, a ocena kwiecień. Użyto dwóch osobnych MLP z jedną głowicą i AdamW. Odniesieniem jest "
      f"stały rozkład: q ważone 50/50 na treningu bloku kwietniowego. Jego wynik w kwietniu to "
      f"t221 {f4(aref['t221']['score'])} (wokół {f4(aref['t221']['ce_near'])}, poza {f4(aref['t221']['ce_far'])}), "
      f"t68 {f4(aref['t68']['score'])} (wokół {f4(aref['t68']['ce_near'])}, poza {f4(aref['t68']['ce_far'])}), "
      f"średnio {f4(am)}.\n")
    w("**Przycinanie (reguła użytkownika z 2026-11-28).** Każda receptura zaczyna bez przycinania i zapisuje normę "
      "gradientu przed aktualizacją wag. Gdy w którymkolwiek MLP pojawi się krok z normą powyżej 10× mediany "
      "norm tego przebiegu, obie konfiguracje są powtarzane z przycinaniem i tym samym seedem. Próg to większe "
      "z dwóch p99. Żaden przebieg nie miał NaN ani inf.\n")
    w("| receptura bez przycinania | kroki > 10× mediany t221 / t68 | p99 t221 / t68 | wspólny próg |")
    w("|---|---|---|---|")
    runs = scr["runs"]
    for r in runs:
        if r.get("clip_from"):
            continue
        tg = r["triggers"]
        nxt = [x for x in runs if x.get("clip_from") == r["recipe_id"]]
        tail = (f"{nxt[0]['p99']['t221']:.3f} / {nxt[0]['p99']['t68']:.3f} | {nxt[0]['threshold']:.4f} |" if nxt
                else "— | bez powtórki |")
        w(f"| {r['recipe_id']} | {tg['t221']['spike_steps']} / {tg['t68']['spike_steps']} | " + tail)
    w("")
    w("Wynik to kwietniowe CE 50/50 (mniej = lepiej). Normy obejmują cały przebieg 2 epok. Czas to trening do "
      "punktu kontrolnego, bez ewaluacji. Strzałka oznacza wybór.\n")
    w("| receptura | epoki | aktual. | średnia | t221 | t221 wokół / poza | t68 | t68 wokół / poza | "
      "czas s t221 / t68 | norma med / p99 / max t221 | t68 | % kroków przyciętych t221 / t68 |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in srows:
        mark = " **←**" if (r["recipe"] == sel["recipe_id"] and r["epochs"] == sel["epochs"]) else ""
        w(f"| {r['recipe']}{mark} | {r['epochs']:g} | {r['updates']} | {r['mean']:.4f} | {r['t221_score']:.4f} | "
          f"{r['t221_ce_near']:.4f} / {r['t221_ce_far']:.4f} | {r['t68_score']:.4f} | "
          f"{r['t68_ce_near']:.4f} / {r['t68_ce_far']:.4f} | {r['t221_train_s']:.1f} / {r['t68_train_s']:.1f} | "
          f"{r['t221_gn_median']:.2f} / {r['t221_gn_p99']:.2f} / {r['t221_gn_max']:.1f} | "
          f"{r['t68_gn_median']:.2f} / {r['t68_gn_p99']:.2f} / {r['t68_gn_max']:.1f} | "
          f"{100 * r['t221_clipped_share']:.2f} / {100 * r['t68_clipped_share']:.2f} |")
    w("")
    rk = sorted(sel["candidates"], key=lambda c: (c["value"], c["order"]))
    rc = sel["recipe"]
    w(f"**Wybór** (zapisany przed majem–lipcem w `selection.json`): batch {rc['batch']}, lr {rc['lr']:g} "
      f"({rc['lr_label']}), harmonogram {rc['schedule']}, przycinanie {clip_txt(rc)}, długość {sel['epochs']:g} "
      f"epoki. Średnia kwietniowa {sel['value']:.4f} (t221 {sel['scores']['t221']:.4f}, t68 "
      f"{sel['scores']['t68']:.4f}) wobec {am:.4f} stałego rozkładu. Ocenianych wariantów: {sel['n_candidates']}. "
      f"Następne miejsca: " + "; ".join(f"{c['recipe_id']} @ {c['epochs']:g} ep. {c['value']:.4f}" for c in rk[1:4])
      + ".\n")

    # ---------------------------------------------------------------- 3. comparison
    w("## 3. Osobne MLP i wspólny model z dwiema głowicami (maj–lipiec)\n")
    w(f"Każdy wariant trenowano od zera na seedzie 37, na etykietach sprzed ocenianego miesiąca. Receptura i "
      f"długość pochodzą z kwietnia ({cmp_['epochs']:g} epoki, przycinanie {clip_txt(cmp_['recipe'])}). Wspólny "
      "model ma ciało triala 39 i dwie głowice; jego strata to średnia strat 50/50 obu Oracle'i. Odniesieniem jest "
      "stały rozkład q ważony 50/50 na treningu bloku. Replay wykonuje argmax w każdej minucie miesiąca, na "
      "własnym rachunku od FLAT i 10 000 USDC, z księgowaniem mtm_v2. Argmax odniesienia daje stałą pozycję.\n")
    w("| Oracle | miesiąc | wariant | 50/50 | CE wokół | CE poza | CE wszystkie | PnL USDC | opłaty | transakcje |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    crow = []
    for h in M.TEACHERS:
        for b in M.COMPARE_MONTHS:
            c = cmp_["cells"][b]
            for lab, v in ((f"osobny MLP {h}", c[f"sep_{h}"]), (f"wspólny, głowica {h}", c["shared"]),
                           ("stały rozkład", c["prior"])):
                x = v[h]
                rp = x["replay"]
                w(f"| {h} | {b} | {lab} | {x['score']:.4f} | {x['ce_near']:.4f} | {x['ce_far']:.4f} | "
                  f"{x['ce_all']:.4f} | {usd(rp['pnl_usdc'])} | {usd(rp['fees'])} | {rp['trades']} |")
                crow.append({"oracle": h, "month": b, "variant": lab, "score": x["score"], "ce_near": x["ce_near"],
                             "ce_far": x["ce_far"], "ce_all": x["ce_all"], "pnl_usdc": rp["pnl_usdc"],
                             "fees": rp["fees"], "trades": rp["trades"], "J": rp["J"]})
    pl.DataFrame(crow).write_csv(TAB / "comparison.csv")
    w("")
    w("| Oracle | poprawa osobnego MLP nad stałym rozkładem: maj | czerwiec | lipiec | średnia | "
      "wspólny − osobny: maj | czerwiec | lipiec | średnia |")
    w("|---|---|---|---|---|---|---|---|---|")
    for h in M.TEACHERS:
        s_ = cmp_["summary"][h]
        w(f"| {h} | " + " | ".join(f"{s_['improvement_vs_prior'][b]:+.4f}" for b in M.COMPARE_MONTHS)
          + f" | **{s_['mean_improvement']:+.4f}** | "
          + " | ".join(f"{s_['shared_minus_separate'][b]:+.4f}" for b in M.COMPARE_MONTHS)
          + f" | {s_['mean_shared_minus_separate']:+.4f} |")
    w("")
    w("Poprawa to wynik stałego rozkładu minus wynik osobnego MLP; wartość dodatnia oznacza, że MLP jest lepszy. "
      "Dodatnia wartość „wspólny − osobny” oznacza, że na tych samych minutach głowica wspólnego modelu wypada "
      "gorzej od osobnego MLP.\n")
    ch = cmp_["choice"]
    w(f"**Oracle wybrany do następnego study: {ch['oracle']}.** Reguła: największa średnia poprawa osobnego MLP "
      f"nad własnym stałym rozkładem w maju–lipcu."
      + (" **Oba osobne modele przegrywają ze stałym rozkładem.**" if ch["both_lose_to_reference"] else "") + "\n")

    # ---------------------------------------------------------------- 4. calibration
    w("## 4. Diagnoza kalibracji\n")
    w("**Historycznego checkpointu brak.** `rl_mlp_oracle_v1` kasował `ckpt/last.pt` triala 39 po każdym bloku. "
      "Z modelu sprzed czerwca zachowały się tylko predykcje na czerwiec, bez lipca. Diagnozę wykonano więc na "
      "**nowych zamrożonych modelach bloku czerwcowego z części 3**, trenowanych na etykietach sprzed "
      "2026-06-01. Są to osobne MLP t221 i t68 oraz wspólny model z dwiema głowicami; użytkownik wybrał oba "
      "warianty. Wyniki dotyczą tych modeli, nie starego triala 39.\n")
    w("Temperaturę T > 0 dopasowano na czerwcu, osobno dla każdej głowicy. Mieszanka ma postać "
      "(1 − a)·p_surowe + a·c, gdzie c to stały rozkład bloku czerwcowego. Udział a dobrano wyłącznie na "
      "czerwcu. Lipcowe wyniki 50/50 liczono na tych samych minutach. Dla porównania podano też stały rozkład "
      "bloku lipcowego z części 3 (trening sprzed lipca).\n")
    w("| model | głowica | T | a | lipiec: surowa | temperatura | mieszanka | stały (blok czerwcowy) | "
      "stały (blok lipcowy) | CE wokół: surowa / T / mieszanka / stały | CE poza: surowa / T / mieszanka / stały | "
      "argmax zachowany |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|")
    krow = []
    for var, rec in cal["models"].items():
        for h, x in rec["heads"].items():
            j, k = x["july"], x["argmax_check"]
            w(f"| {var} | {h} | {x['temperature']:.4f} | {x['mixture_share_constant']:.4f} | "
              f"{j['raw']['score']:.4f} | {j['temperature']['score']:.4f} | {j['mixture']['score']:.4f} | "
              f"{j['constant_june_block']['score']:.4f} | {j['constant_july_block']['score']:.4f} | "
              f"{j['raw']['ce_near']:.4f} / {j['temperature']['ce_near']:.4f} / {j['mixture']['ce_near']:.4f} / "
              f"{j['constant_june_block']['ce_near']:.4f} | {j['raw']['ce_far']:.4f} / "
              f"{j['temperature']['ce_far']:.4f} / {j['mixture']['ce_far']:.4f} / "
              f"{j['constant_june_block']['ce_far']:.4f} | "
              f"{'tak' if k['position_choice_preserved'] else 'NIE'} ({k['july_argmax_equal']}/{k['july_rows']}) |")
            krow.append({"model": var, "head": h, "T": x["temperature"], "a": x["mixture_share_constant"],
                         **{f"july_{kk}": j[kk]["score"] for kk in j},
                         **{f"june_{kk}": vv for kk, vv in x["june_fit"].items()}})
    pl.DataFrame(krow).write_csv(TAB / "calibration.csv")
    w("")
    w("Dopasowanie na czerwcu (wynik 50/50 na czerwcu):\n")
    w("| model | głowica | surowa | temperatura | mieszanka | stały |")
    w("|---|---|---|---|---|---|")
    for var, rec in cal["models"].items():
        for h, x in rec["heads"].items():
            jf = x["june_fit"]
            w(f"| {var} | {h} | {jf['raw']:.4f} | {jf['temperature']:.4f} | {jf['mixture']:.4f} | "
              f"{jf['constant_june_block']:.4f} |")
    w("")

    # ---------------------------------------------------------------- 5. paths
    w("## 5. Konfiguracje, checkpointy i artefakty\n")
    w(f"- Plan zamrożony przed pierwszym treningiem: `{O / 'plan.json'}`. Poprawka zapisu norm gradientu "
      f"(Parquet zamiast `write_npz`, bez wpływu na liczone wartości): `{O / 'plan_amendments.json'}`.")
    w(f"- Przesiew: `{O / 'screen.json'}`. Dla każdego przebiegu katalog `screen/<receptura>/<Oracle>/` zawiera "
      "`result.json`, `grad_norms.parquet` (norma i flaga przycięcia w każdym kroku) oraz `ckpt_e0.25.pt`, "
      "`ckpt_e0.5.pt`, `ckpt_e1.pt`, `ckpt_e2.pt`. Tabela: `reports/rl_mlp_oracle_v2/screening.csv`.")
    w(f"- Wybór receptury: `{O / 'selection.json'}` (sha256 `{short(cmp_['selection_sha256'])}`, porównanie "
      "sprawdza ten plik).")
    w(f"- Porównanie: `{O / 'compare.json'}`. Dla każdego modelu katalog `compare/<wariant>/<miesiąc>/` zawiera "
      "`result.json`, checkpoint `ckpt_e<epoki>.pt`, `prediction.parquet` i `replay.json`. Tabela: "
      "`reports/rl_mlp_oracle_v2/comparison.csv`.")
    w(f"- Kalibracja: `{O / 'calibration.json'}`. Tabela: `reports/rl_mlp_oracle_v2/calibration.csv`.")
    w(f"- Skalery bloków: `{O / 'scalers'}`. Liczności: `{O / 'data_counts.json'}`. Odniesienie kwietniowe: "
      f"`{O / 'april_reference.json'}`.")
    w("")
    txt = "\n".join(L)
    old = REP.read_text(encoding="utf-8") if REP.exists() else ""
    if "@@ANSWERS@@" not in old and "## Odpowiedzi" in old:          # keep hand-written answers on regeneration
        ans = old.split("## Odpowiedzi\n", 1)[1].split("\n## 1.", 1)[0].strip()
        txt = txt.replace("@@ANSWERS@@", ans)
    REP.write_text(txt + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
