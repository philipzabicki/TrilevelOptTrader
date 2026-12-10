# Eksplorator cech features2 (MLP v6 / TCN v2)

Otwórz `index.html` (podwójne kliknięcie; działa z dysku, bez serwera i bez sieci).

- Dane: `data/rl/features2/features.npz` (SHA-256 1147e674ac7dd3ba88e18ca94ba42c43aab5b0000fce219bce03fd4889467143), 850392 wierszy x 354 cechy,
  2025-03-22 10:48 .. 2026-11-02 23:59 UTC, w tym warm-up i replaye sierpień-październik.
- Skaler: `train_before_july.json` z `tcn_oracle_v2` i `mlp_oracle_v6` (identyczne pliki), prep sha 917c7021bf5d06e9,
  627191 wierszy treningu.
- Odtworzenie (worktree TrilevelOptTrader-rl):

      $env:PYTHONPATH = "src"
      .venv-rl\Scripts\python.exe -m trilevel_v1.rl.feature_audit_html            # budowa (~kilka min)
      .venv-rl\Scripts\python.exe -m trilevel_v1.rl.feature_audit_html --verify   # + kontrole w przeglądarce

  Budowa czyta tabele audytu `reports/rl_feature_audit_v1/` (polecenie `python -m trilevel_v1.rl.feature_audit stats`
  i `corr` je odtwarza). Kontrole zapisują `check/verification.json` i zrzuty ekranu w `check/`.
