"""Readable snapshots remain read-only and do not inspect completed feature studies."""
from copy import deepcopy
import importlib.util
from unittest.mock import patch

from trilevel_v1.extopt import common as C, run as R, space as S

spec = importlib.util.spec_from_file_location("ninefold_status_view", C.ROOT / "scripts/trilevel_ninefold_status.py")
view = importlib.util.module_from_spec(spec)
spec.loader.exec_module(view)


def sample():
    ledger = deepcopy(C.jread(C.ROOT / "reports/trilevel_ninefold_v3/trials.json"))
    ledger["trials"] = ledger["trials"][:10]
    ledger["trials"].append(R.new_trial(10, S.from_record(ledger["trials"][0]["params"]), "TPE"))
    ledger["budget"]["grants"] = [{"n": 24}]
    return ledger


def test_compact_sorted_status_does_not_mutate_or_read_finished_studies(tmp_path):
    ledger = sample()
    before = deepcopy(ledger)
    with patch.object(C, "run_dir", return_value=tmp_path), patch.object(C, "jwrite") as write, \
            patch.object(view, "progress", return_value=["  Cechy: 0/2048 (0%) | generacja 1/2 | RP 0/21"]), \
            patch.object(C, "jread", side_effect=AssertionError("completed studies must not be scanned")):
        lines = view.render({}, ledger)
    assert ledger == before
    write.assert_not_called()
    assert lines[0] == "TRILEVEL v3 | ukończone 10/24 | pozostało 14"
    table = [line for line in lines if line.split() and line.split()[0].isdigit()]
    assert len(table) == 10 and "t05" in table[0]
    assert all(len(line) <= 80 for line in lines)
    assert not any("f_hex" in line or "{" in line or "COMPLETE" in line for line in lines)
    assert "-31,70%" in table[0]
    assert any(line.startswith("Poz.") and "Próba" in line for line in lines)
    assert "Poz. = miejsce w rankingu; Próba = stały identyfikator tXX." in lines


def test_details_show_nine_folds_and_full_parameters(tmp_path):
    ledger = sample()
    with patch.object(C, "run_dir", return_value=tmp_path), patch.object(view.ST, "load_result", return_value=None):
        lines = view.render({}, ledger, "5")
    assert "t05" in lines[0]
    assert "0.7281765728006747" in "\n".join(lines)
    assert len([line for line in lines if line[:6].strip().isdigit()]) == 9
    assert any("dziewięciu osobnych rachunków" in line for line in lines)


def test_active_training_and_selected_epoch_progress(tmp_path):
    ledger = sample()
    trial = ledger["trials"][-1]
    with patch.object(C, "run_dir", return_value=tmp_path), patch.object(view.ST, "load_result", return_value=None), \
            patch.object(C, "jread", side_effect=[None, {"stopping": {
                "epochs_common": 5, "best_epoch": 3, "best": 0.764321}}]):
        assert "epoka 5/15 | najlepsza 3" in view.progress({}, trial)[0]
    with patch.object(C, "run_dir", return_value=tmp_path), patch.object(view.ST, "load_result", return_value={"complete": True}), \
            patch.object(C, "jread", side_effect=[{"selected_epochs": 3}, None]):
        assert "9/9 foldów | wybrana wspólna epoka 3" in view.progress({}, trial)[0]


def test_preparing_teacher_is_not_reported_as_feature_search(tmp_path):
    trial = sample()["trials"][-1]
    with patch.object(C, "run_dir", return_value=tmp_path), patch.object(C, "jread", return_value=None), \
            patch.object(view.ST, "load_result", return_value=None):
        lines = view.progress({"features": {"generator_budget_per_generation": 1024}}, trial)
    assert "Przygotowanie ścieżek Oracle’a" in lines[0]
    assert "generacja" not in lines[0]
