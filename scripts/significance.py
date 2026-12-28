import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

DATASETS = {'hotpot': 'hotpot300', '2wiki': '2wiki300', 'emanual': 'emanual300_train_qseed42'}
BASELINES = ('random', 'dense_centroid', 'ragroute', 'mkp_qa', 'ragspot_full', 'fedgrag_route', 'resllm')
METRICS = {'AR@5': 'all_recall_at_k', 'F1': 'answer_f1', 'CR': 'client_recall', 'ACR': 'client_full_coverage'}
PROTOCOL = ('local_fingerprint', 'cloud_fingerprint', 'base_cloud_stats_sha', 'base_config_digest',
            'native_signature', 'runtime_code', 'bond_rag_code', 'baseline_code', 'query_digest',
            'profiles_sha', 'options', 'hashseed', 'top_k', 'answer_evaluated', 'n',
            'latency_protocol', 'communication_protocol')
LABELS = ('question', 'gold_answer', 'support_titles', 'support_clients', 'profile_sha')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode()).hexdigest()


def load_run(root, dataset, seed, budget, method, n):
    path = root / f'seed{seed}' / DATASETS[dataset] / f'n{n}_ans1' / f'B{budget}_{method}.jsonl'
    manifest = json.loads(path.with_suffix('.manifest.json').read_text(encoding='utf-8'))
    if (manifest['method'], manifest['budget'], str(manifest['hashseed']), manifest['n'],
        manifest['top_k'], manifest['answer_evaluated']) != (method, budget, str(seed), n, 5, True):
        raise ValueError(f'Incompatible manifest: {path}')
    rows = {}
    run_id = digest(manifest)
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        qid = row['query_id']
        if (qid in rows or row['run_id'] != run_id or row['mode'] != method
                or row['budget'] != budget or row['top_k'] != 5 or not row['answer_evaluated']
                or row['build_fingerprint'] != manifest['local_fingerprint']
                or row['cloud_variant_build_id'] != manifest['cloud_variant_build_id']
                or len(set(row['accessed_clients'])) != budget):
            raise ValueError(f'Incompatible or duplicate row: {path}, {qid}')
        rows[qid] = row
    if len(rows) != n:
        raise ValueError(f'Incomplete run: {path}')
    return manifest, rows


def paired_differences(reference, comparison, field, support_count=None):
    m, a = reference
    z, b = comparison
    if any(m[k] != z[k] for k in PROTOCOL) or a.keys() != b.keys():
        raise ValueError('Incompatible paired runs')
    for qid in sorted(a):
        x, y = a[qid], b[qid]
        if any(x[k] != y[k] for k in LABELS):
            raise ValueError(f'Mismatched query labels: {qid}')
        if support_count is not None and len(set(x['support_clients'])) != support_count:
            continue
        u, v = float(x[field]), float(y[field])
        if not (0 <= u <= 1 and 0 <= v <= 1):
            raise ValueError(f'Invalid metric: {qid}, {field}')
        yield qid, u - v


def sign_flip(observations, permutations=10000, random_seed=42):
    groups = defaultdict(float)
    n = 0
    for qid, difference in observations:
        groups[qid] += difference
        n += 1
    if not n or permutations < 1:
        raise ValueError('Nonempty observations and positive randomization count required')
    values = np.array([groups[qid] for qid in sorted(groups)], dtype=float)
    observed = abs(values.sum())
    rng = np.random.default_rng(random_seed)
    exceed = 0
    for offset in range(0, permutations, 256):
        count = min(256, permutations - offset)
        signs = 2 * rng.integers(0, 2, size=(count, len(values)), dtype=np.int8) - 1
        exceed += int(np.count_nonzero(np.abs(signs @ values) >= observed - 1e-12))
    return {'n_observations': n, 'n_queries': len(groups), 'delta_pp': 100 * values.sum() / n,
            'p_raw': (exceed + 1) / (permutations + 1)}


def holm(rows, alpha=0.05):
    previous = 0.0
    for i, row in enumerate(sorted(rows, key=lambda r: r['p_raw'])):
        previous = max(previous, min(1.0, row['p_raw'] * (len(rows) - i)))
        row['p_holm'] = previous
        row['significant_gain'] = previous < alpha and row['delta_pp'] > 0
    return rows


def main():
    p = argparse.ArgumentParser(description='Query-grouped paired sign-flip tests with Holm correction.')
    p.add_argument('--root', type=Path, default=Path('results/bond_rag/multiseed'))
    p.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44, 45, 46])
    p.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    p.add_argument('--budgets', nargs='+', type=int, default=[2])
    p.add_argument('--metrics', nargs='+', choices=METRICS, default=['AR@5', 'F1'])
    p.add_argument('--support-count', type=int)
    p.add_argument('--n', type=int, default=300)
    p.add_argument('--permutations', type=int, default=10000)
    p.add_argument('--random-seed', type=int, default=42)
    p.add_argument('--out', type=Path, default=Path('results/significance.csv'))
    a = p.parse_args()
    if len(set(a.seeds)) != len(a.seeds) or a.n < 1 or a.permutations < 1:
        p.error('Unique seeds, positive query count and positive randomization count required')
    output = []
    for dataset in a.datasets:
        for budget in a.budgets:
            runs = {(seed, method): load_run(a.root, dataset, seed, budget, method, a.n)
                    for seed in a.seeds for method in ('bond_rag', *BASELINES)}
            identities = {}
            for seed in a.seeds:
                for qid, r in runs[seed, 'bond_rag'][1].items():
                    identity = (r['question'], r['gold_answer'], sorted(r['support_titles']))
                    if qid in identities and identities[qid] != identity:
                        raise ValueError(f'Query identity changed across seeds: {qid}')
                    identities[qid] = identity
            for metric in a.metrics:
                comparisons = []
                for method in BASELINES:
                    observations = [pair for seed in a.seeds for pair in paired_differences(
                        runs[seed, 'bond_rag'], runs[seed, method], METRICS[metric], a.support_count)]
                    comparisons.append({'dataset': dataset, 'budget': budget, 'metric': metric,
                                        'baseline': method, 'seeds': ' '.join(map(str, a.seeds)),
                                        'support_count': a.support_count or 'all',
                                        'permutations': a.permutations, 'random_seed': a.random_seed,
                                        **sign_flip(observations, a.permutations, a.random_seed)})
                output.extend(holm(comparisons))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    print(a.out)


if __name__ == '__main__':
    main()
