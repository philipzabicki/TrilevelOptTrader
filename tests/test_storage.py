"""Storage is lossless; optional-cache failure cannot discard a completed fit."""
from __future__ import annotations

import errno
import json
import zipfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from hlhist import array_cache as AC, io


def test_npz_preserves_bits_dtype_shape_and_is_compressed(tmp_path):
    a = np.array([0., -0., np.nan, np.inf, -np.inf], dtype=np.float64)
    a.view(np.uint64)[2] = 0x7ff8000000000042
    arrays = {'float': a, 'fortran': np.asfortranarray(np.arange(30).reshape(5, 6)),
              'strided': a[::-1], 'empty': np.empty((0, 2), np.float32),
              'bool': np.array([True, False]), 'scalar': np.array(17, np.int32)}
    p = tmp_path/'cache.npz'
    assert AC.write_npz(p, arrays)
    with zipfile.ZipFile(p) as z:
        assert all(i.compress_type == zipfile.ZIP_DEFLATED for i in z.infolist())
    with np.load(p, allow_pickle=False) as z:
        assert set(z.files) == set(arrays)
        for k, v in arrays.items():
            assert z[k].dtype == v.dtype and z[k].shape == v.shape
            assert z[k].tobytes() == v.tobytes()


@pytest.mark.parametrize('error', [errno.ENOSPC, errno.EACCES, errno.EIO])
def test_failed_npz_keeps_previous_cache_and_removes_partial(tmp_path, monkeypatch, error):
    p = tmp_path/'cache.npz'; p.write_bytes(b'previous cache')
    def fail(member, array, **kwargs):
        member.write(b'partial'); raise OSError(error, 'injected failure')
    monkeypatch.setattr(np.lib.format, 'write_array', fail)
    logs=[]
    if error == errno.ENOSPC:
        assert AC.write_npz(p, {'x':np.ones(10)}, log=logs.append) is False
        assert 'disk full' in logs[0]
    else:
        with pytest.raises(OSError) as e:
            AC.write_npz(p, {'x':np.ones(10)})
        assert e.value.errno == error
    assert p.read_bytes() == b'previous cache'
    assert list(tmp_path.iterdir()) == [p]


def test_pickle_is_rejected(tmp_path):
    with pytest.raises(ValueError, match='Object arrays'):
        AC.write_npz(tmp_path/'bad.npz', {'x':np.array([object()], dtype=object)})
    assert not list(tmp_path.iterdir())


def test_retire_only_named_cache(tmp_path):
    keep = tmp_path/'f0_1111111111111111.npz'; keep.write_bytes(b'keep')
    gone = tmp_path/'f0_2222222222222222.npz'; gone.write_bytes(b'obsolete')
    AC.retire_npz(tmp_path, '2222222222222222')
    AC.retire_npz(tmp_path, '2222222222222222')
    assert keep.read_bytes() == b'keep' and not gone.exists()
    with pytest.raises(ValueError):
        AC.retire_npz(tmp_path, '../outside')


def test_parquet_preserves_schema_nulls_timestamps_and_float_bits(tmp_path):
    f = np.array([0., -0., np.nan, np.inf, -np.inf], dtype='float64')
    f.view(np.uint64)[2] = 0x7ff8000000000042
    table = pa.table({'f': f, 'nullable': pa.array([None, 1., None, 2., 3.]),
                      'i': pa.array([1, 2, None, 4, 5], pa.int16()),
                      's': ['a', None, 'żółć', '', 'a'],
                      't': pa.array([1, 2, 3, 4, 5], pa.timestamp('ns', tz='UTC'))})
    p = tmp_path/'table.parquet'; io.atomic_write_parquet(table, p); after = pq.read_table(p)
    assert table.schema == after.schema
    for name in table.column_names:
        before, result = table[name].combine_chunks(), after[name].combine_chunks()
        assert before.is_null().equals(result.is_null())
        if name == 'f':
            assert before.buffers()[1].to_pybytes() == result.buffers()[1].to_pybytes()
        else:
            assert before.equals(result)
    assert pq.ParquetFile(p).metadata.row_group(0).column(0).compression == 'ZSTD'


def test_storage_revision_preserves_frozen_study_hash_and_unknown_edits_invalidate():
    from trilevel_v1.featgen import select5
    witness=json.loads(Path(AC.__file__).with_name('array_cache_compat.json').read_text())
    assert AC.v5_module_hash(witness['selector_raw']) == witness['compatible_selector'] == '7a79360e8b3c581b'
    assert select5.module_hash() != witness['compatible_selector']  # The new BASE+ engine has its own frozen identity.
    assert AC.v5_module_hash('0000000000000000') != witness['compatible_selector']


def test_finished_sequence_retires_f0_cache_without_changing_resume(tmp_path):
    # Uses a real two-generation sequence, including accepted features and EMPTY_ADD.
    import runpy
    helpers = runpy.run_path(str(Path(__file__).with_name('test_feature_generators_soft_v5.py')))
    factory = helpers['make_seq']
    seq = factory(tmp_path, tmp_path/'sequence', 2)
    first = seq.run()
    assert first['status'] == 'COMPLETE'
    assert not list(seq.cache.glob('f0_*.npz'))
    resumed = factory(tmp_path, tmp_path/'sequence', 3).run()
    assert resumed['accepted'] == first['accepted'] and resumed['steps'] == first['steps']


def test_failed_sequence_checkpoint_retains_current_f0_for_resume(tmp_path, monkeypatch):
    import runpy
    from trilevel_v1.featgen import select5
    helpers=runpy.run_path(str(Path(__file__).with_name('test_feature_generators_soft_v5.py')))
    seq=helpers['make_seq'](tmp_path, tmp_path/'sequence', 2)
    original=select5.atomic_json
    def fail_checkpoint(obj, path):
        if Path(path) == seq.state_path:
            raise OSError(errno.ENOSPC, 'injected sequence checkpoint failure')
        return original(obj,path)
    monkeypatch.setattr(select5, 'atomic_json', fail_checkpoint)
    with pytest.raises(OSError):
        seq.run()
    assert list(seq.cache.glob('f0_*.npz'))
