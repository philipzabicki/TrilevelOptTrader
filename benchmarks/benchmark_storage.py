"""Real-artifact lossless storage comparison; scratch data always in --scratch."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import psutil

from hlhist.array_cache import write_npz


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--npz', type=Path, required=True)
    ap.add_argument('--parquet', type=Path)
    ap.add_argument('--scratch', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    a.scratch.mkdir(parents=True, exist_ok=True)
    with np.load(a.npz, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    report = {'python': platform.python_version(), 'numpy': np.__version__, 'arrow': pa.__version__,
              'platform': platform.platform(), 'npz_source': str(a.npz),
              'npz_sha256': hashlib.file_digest(a.npz.open('rb'), 'sha256').hexdigest(), 'npz': {}}
    with tempfile.TemporaryDirectory(dir=a.scratch) as td:
        for name, writer in [('stored', lambda p: np.savez(p, **arrays)),
                             ('deflate6', lambda p: np.savez_compressed(p, **arrays)),
                             ('deflate6_atomic', lambda p: write_npz(p, arrays))]:
            p = Path(td)/f'{name}.npz'; writes=[]; reads=[]
            for _ in range(5):
                t=time.perf_counter(); writer(p); writes.append(time.perf_counter()-t)
                t=time.perf_counter()
                with np.load(p, allow_pickle=False) as z:
                    actual={k:z[k] for k in z.files}
                reads.append(time.perf_counter()-t)
                assert set(actual)==set(arrays)
                for k,v in arrays.items():
                    assert actual[k].dtype==v.dtype and actual[k].shape==v.shape
                    assert actual[k].tobytes()==v.tobytes()
            report['npz'][name]={'bytes':p.stat().st_size,'write_median_s':statistics.median(writes),
                                 'write_range_s':[min(writes),max(writes)],
                                 'read_median_s':statistics.median(reads),'exact_bits':True}
        if a.parquet:
            table=pq.read_table(a.parquet)
            floats=[f.name for f in table.schema if pa.types.is_floating(f.type)]
            dictionaries=[f.name for f in table.schema if f.name not in floats]
            report['parquet_source']=str(a.parquet);report['parquet']={}
            variants={'default':{},'float_bss':{'use_byte_stream_split':floats,'use_dictionary':dictionaries},
                      'float_bss_zstd3':{'use_byte_stream_split':floats,'use_dictionary':dictionaries,'compression_level':3}}
            for name, options in variants.items():
                p=Path(td)/f'{name}.parquet'; times=[]; reads=[]
                for _ in range(5):
                    t=time.perf_counter();pq.write_table(table,p,compression='zstd',**options);times.append(time.perf_counter()-t)
                    t=time.perf_counter();actual=pq.read_table(p);reads.append(time.perf_counter()-t)
                    assert table.equals(actual)
                    for before,after in zip(table.columns,actual.columns):
                        if pa.types.is_floating(before.type):
                            assert before.combine_chunks().buffers()[1].to_pybytes()==after.combine_chunks().buffers()[1].to_pybytes()
                report['parquet'][name]={'bytes':p.stat().st_size,'write_median_s':statistics.median(times),
                                        'write_range_s':[min(times),max(times)],
                                        'read_median_s':statistics.median(reads),'exact_bits':True}
    mem=psutil.Process().memory_info()
    report['peak_rss_bytes']=getattr(mem,'peak_wset',mem.rss)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
