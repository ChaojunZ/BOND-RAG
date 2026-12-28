import argparse
import asyncio
import json
import resource
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from bond_rag.runtime import atomic_json, load, profile_key, query_rows, read_json
from bond_rag.options import Options


def payload_bytes(batches):
    return sum(len(json.dumps([asdict(item) for item in batch], ensure_ascii=False).encode('utf-8'))
               for batch in batches)


async def measure(args):
    from bond_rag_core.cli import _marker
    from bond_rag_core.system import BondFederation
    from bond_rag_core.schemas import QueryKeywords
    from bond_rag.alignment import install
    from bond_rag.native import install_router
    import bond_rag.model as model

    c, info = load(args)
    marker = read_json(Path(c.local_rag.working_root) / 'bond_build_marker.json')
    if not marker.get('complete') or marker.get('fingerprint') != _marker(c):
        raise RuntimeError('Complete local indexes required')
    queries = query_rows(c, args.limit) if args.profiles else []
    cache = read_json(args.profiles) if args.profiles else None
    if cache and (cache['signature'] != profile_key(c, info, queries)
                  or set(cache['profiles']) != {q['query_id'] for q in queries}):
        raise ValueError('Profile cache does not match configuration and queries')
    args.work_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='boundary-', dir=args.work_dir) as temp:
        c.retrieval.cloud_working_dir = temp
        c.retrieval.min_clients = c.retrieval.max_clients = c.retrieval.target_clients = args.budget
        x = BondFederation(c)
        install(x.publisher.aligner)
        phases = {}
        try:
            await x.initialize()
            start = perf_counter()
            t = perf_counter()
            fps = await asyncio.gather(*(client.export_entity_fingerprints(c.publication)
                                         for client in x.clients.values()))
            phases['fingerprint_export_s'] = perf_counter() - t
            t = perf_counter()
            alignment = x.publisher.aligner.align([item for batch in fps for item in batch])
            phases['entity_alignment_s'] = perf_counter() - t
            t = perf_counter()
            relations = await asyncio.gather(*(client.publish_boundary_relations(
                alignment.boundary_local_ids.get(cid, set()), c.publication)
                for cid, client in x.clients.items()))
            phases['relation_export_s'] = perf_counter() - t
            materialize = x.cloud._materialize_global_relations

            def timed_materialize(*values, **kwargs):
                t = perf_counter()
                result = materialize(*values, **kwargs)
                phases['relation_integration_s'] = perf_counter() - t
                return result

            t = perf_counter()
            x.cloud._materialize_global_relations = timed_materialize
            try:
                stats = await x.cloud.build(alignment.entities,
                                            [item for batch in relations for item in batch], alignment)
            finally:
                x.cloud._materialize_global_relations = materialize
            phases['graph_assembly_s'] = perf_counter() - t - phases['relation_integration_s']
            phases['total_construction_s'] = perf_counter() - start
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024)
            local_snapshots = await asyncio.gather(*(client._graph_snapshot() for client in x.clients.values()))
            local_edges = sum(len(edges) for _, edges in local_snapshots)
            n_relations = sum(map(len, relations))
            data = {'config': str(args.config), 'local_fingerprint': info['local_fingerprint'],
                    'native_signature': info['native_signature'], 'budget': args.budget,
                    'published_fingerprints': sum(map(len, fps)),
                    'published_relation_references': n_relations, 'local_relation_references': local_edges,
                    'publication_fraction': n_relations / local_edges if local_edges else None,
                    'fingerprint_payload_bytes': payload_bytes(fps),
                    'relation_payload_bytes': payload_bytes(relations),
                    'peak_process_rss_bytes_through_construction': peak,
                    'graph': stats, 'offline': phases}
            if queries:
                install_router(x.router)
                router = model.BondRAGRouter(x.router, c.retrieval, x.clients, Options())
                discover = model.discover
                elapsed = []

                def timed_discover(*values, **kwargs):
                    t = perf_counter()
                    result = discover(*values, **kwargs)
                    elapsed.append((perf_counter() - t) * 1000)
                    return result

                model.discover = timed_discover
                try:
                    for q in queries:
                        await router.plan(q['question'], QueryKeywords(**cache['profiles'][q['query_id']]))
                finally:
                    model.discover = discover
                data['path_exploration'] = {'queries': len(queries), 'calls': len(elapsed),
                                            'ms_per_query': sum(elapsed) / len(queries)}
        finally:
            await x.close()
        data['graph_storage_bytes'] = sum(p.stat().st_size for p in Path(temp).rglob('*') if p.is_file())
    data['total_payload_bytes'] = data['fingerprint_payload_bytes'] + data['relation_payload_bytes']
    atomic_json(args.out, data)
    print(args.out)


def main():
    p = argparse.ArgumentParser(description='Measure boundary construction and cached-query path exploration.')
    p.add_argument('--config', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--work-dir', type=Path, default=Path('runs/system_metrics'))
    p.add_argument('--profiles')
    p.add_argument('--limit', type=int, default=300)
    p.add_argument('--budget', type=int, default=2)
    a = p.parse_args()
    if not 1 <= a.budget <= 10:
        p.error('Client budget must be between 1 and 10')
    asyncio.run(measure(a))


if __name__ == '__main__':
    main()
