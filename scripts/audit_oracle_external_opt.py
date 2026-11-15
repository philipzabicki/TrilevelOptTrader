"""Read-only audit of the authorised external-optimisation budget and artifact lineage."""
import sys
import numpy as np
from trilevel_v1.extopt import common as C, run as R, space as S

cfg = C.load_config()
plan, ledger = R.require_plan(cfg)
rd = C.run_dir(cfg)
partial = '--partial' in sys.argv
assert R.authorised(ledger) == 8
assert plan['original_eight_proposals_identical']
assert C.code_hash() == plan['code_hash']
assert [t['params'] for t in ledger['trials'][:8]] == [S.record(S.from_record(p)) for p in plan['start_plan']]
assert all(t['origin'] == 'lhs' for t in ledger['trials'][:8])
count = studies = evaluations = known_prefixes = 0
max_allocated = max_reserved = 0.0
for t in ledger['trials'][:8]:
    p = S.from_record(t['params'])
    assert S.teacher_id(p) == t['teacher_id']
    for k, cal in enumerate(plan['calendar']):
        fd = C.fold_dir(cfg, t['teacher_id'], k)
        res = C.jread(fd / 'student/result.json')
        if not res:
            assert partial
            continue
        teacher = C.jread(fd / 'teacher.json')
        label = C.jread(fd / 'labels/manifest.json')
        feat = C.jread(fd / 'features/selected_features.json')
        assert teacher['complete'] and res['complete'] and feat['complete'] and label['complete']
        assert label['export_status']['status'] == 'COMPLETE'
        assert label['alignment_with_reference_side']
        assert label['tau_hex'] == p['tau'].hex() and label['W'] == p['W']
        assert label['key'] == teacher['labels_key'] == feat['labels_key'] == res['labels_key']
        assert feat['unit_key'] == res['features']['unit_key']
        assert feat['final_base_plus_hash'] == res['features']['base_plus_hash']
        assert feat['fingerprint_scope'] == 'outer_training_prefix_only'
        assert feat['generation_rows'] < cal['train_rows'][1]
        assert feat['n_studies'] == 18 and len(feat['steps']) == 18
        assert all(s['n_valid'] == 64 for s in feat['steps'])
        assert feat['valid_evaluations'] == 1152
        assert res['model']['epochs'] == 3 and res['model']['lr_horizon_epochs'] == 15
        assert res['rows']['train_valid_disjoint']
        assert res['rows']['last_training_label_row'] < cal['valid_rows'][0]
        assert res['rows']['train_end_row'] == cal['train_rows'][1]
        assert res['terminal'] == 'mtm_v2' and res['equity0'] == 10000.0
        assert res['student']['checks_ok'] and res['oracle']['checks_ok']
        assert np.isfinite(res['student']['log_equity_ratio'])
        assert np.isfinite(res['oracle']['log_equity_ratio'])
        sources = res['features']['evaluation_sources']
        assert len(sources) == len(feat['accepted'])
        assert all(x['known_training_prefix_equal'] for x in sources)
        assert C.sha_file(C.ROOT / res['model']['weights']) == res['model']['weights_sha256']
        assert C.sha_file(C.ROOT / res['prediction']['file']) == res['prediction']['file_sha256']
        count += 1
        studies += feat['n_studies']
        evaluations += feat['valid_evaluations']
        known_prefixes += len(sources)
        max_allocated = max(max_allocated, res['model']['peak_vram_allocated_through_prediction_gb'])
        max_reserved = max(max_reserved, res['model']['peak_vram_reserved_through_prediction_gb'])
    if t['state'] == R.COMPLETE:
        derived = R.trial_result(cfg, t, write=False)
        assert derived['X'] == t['X'] and derived['Y'] == t['Y']
if not partial:
    assert count == 72 and studies == 1296 and evaluations == 82944
    assert R.n_evaluated(ledger) == 8 and len(ledger['trials']) == 9
    pending = ledger['trials'][8]
    assert pending['state'] == R.PENDING and pending['origin'] == 'tpe'
    assert pending['sampler']['model_based'] and pending['sampler']['n_told'] == 8
    assert pending['sampler']['random_calls'] == 0
    regenerated_spy = {}
    regenerated = S.propose(cfg, R.told(ledger), 8, regenerated_spy)
    assert S.record(regenerated) == pending['params']
    assert regenerated_spy == pending['sampler']
    assert pending['X'] is None and pending['Y'] is None
    assert not C.trial_dir(cfg, pending['teacher_id']).exists()
    import optuna
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    db = optuna.load_study(study_name=cfg['protocol_version'], storage=f"sqlite:///{(rd / 'optuna.db').as_posix()}")
    actual = db.get_trials()
    assert len(actual) == 8
    for obs, tr in zip(actual, ledger['trials'][:8]):
        assert obs.values == [tr['X'], tr['Y']]
        assert obs.params == S.frozen_trial(cfg, S.from_record(tr['params']), tr['X'], tr['Y']).params
    winner = C.jread(rd / 'winner_check.json')
    assert winner['X_equal'] and winner['Y_equal'] and winner['all_folds_equal']
    model_checks = [C.jread(C.fold_dir(cfg, winner['teacher_id'], k) / 'student/model_verification.json')
                    for k in range(9)]
    assert all(m and m['complete'] and m['ok'] and m['decisions_equal'] for m in model_checks)
    assert all(m['scores_bitwise_equal'] and m['max_abs_score_difference'] == 0 for m in model_checks)
out = dict(t=C.now(), partial=partial, valid_folds=count, studies=studies, generator_evaluations=evaluations,
           exact_known_training_prefixes=known_prefixes, complete_trials=R.n_evaluated(ledger),
           max_cuda_allocated_through_prediction_gb=max_allocated,
           max_cuda_reserved_through_prediction_gb=max_reserved,
           code_hash_matches_frozen_plan=True, original_eight_lhs_identical=True,
           ninth_tpe_regenerated_exact=True if not partial else None,
           winner_models_bitwise_reproduced=9 if not partial else None,
           lineage_and_account_checks_ok=True, holdout_start='2026-08-01',
           source='scripts/audit_oracle_external_opt.py (no fits or ledger mutation; final audit reconstructs pending proposal in memory)')
C.jwrite(out, rd / ('partial_audit.json' if partial else 'final_audit.json'))
print(out)
