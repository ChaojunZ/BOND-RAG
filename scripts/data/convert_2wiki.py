#!/usr/bin/env python3
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random


def load_raw(path, dataset):
    if dataset == '2wiki':
        records = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(records, list):
            raise ValueError('Official 2Wiki input must be a JSON list (dev.json).')
        return records
    raise ValueError('Unsupported dataset')


def text_id(title, text):
    h = hashlib.sha256((title+'\x00'+text).encode('utf-8')).hexdigest()[:16]
    return f'{title} (docid_{h})'


def context_pairs(ctx):
    if isinstance(ctx, dict):
        return list(zip(ctx['title'], ctx['sentences']))
    return [(x[0],x[1]) for x in ctx]


def support_pairs(support):
    if isinstance(support, dict):
        return list(zip(support['title'], support['sent_id']))
    return support


def convert_2wiki(ex, title_map):
    qid = str(ex.get('_id', ex.get('id', '')))
    if not qid or not str(ex.get('answer','')).strip():
        raise ValueError('Missing 2Wiki query id or answer')
    ctx=[]; by_original=defaultdict(list)
    for title, sentences in context_pairs(ex['context']):
        title = str(title)
        sentences = [str(s) for s in sentences]
        if not sentences or not any(s.strip() for s in sentences):
            raise ValueError(f'Empty document in {qid}: {title}')
        unique = text_id(title, '\n'.join(sentences))
        title_map[unique] = title
        ctx.append([unique, sentences])
        by_original[title].append((unique,sentences))
    gold=[]
    for title,sent_id in support_pairs(ex['supporting_facts']):
        variants=by_original[str(title)]
        if not variants:
            raise ValueError(f'Gold title missing from context in {qid}: {title}')

        if len({x[0] for x in variants}) != 1:
            raise ValueError(f'Ambiguous same-title paragraphs within query {qid}: {title}')
        idx=int(sent_id)
        if not (0 <= idx < len(variants[0][1])):
            raise ValueError(f'Bad gold sentence index in {qid}: {title} #{idx}')
        gold.append([variants[0][0],idx])
    if not gold:
        raise ValueError(f'No supporting facts in {qid}')
    return {'_id':qid,'question':ex['question'],'answer':ex['answer'],
            'type':str(ex.get('type','')),'level':'',
            'context':ctx,'supporting_facts':gold}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--dataset',choices=['2wiki'],required=True)
    ap.add_argument('--input',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--count',type=int,default=300)
    ap.add_argument('--seed',type=int,default=42)
    args=ap.parse_args()
    if args.count != 300:
        raise ValueError('This protocol intentionally uses exactly 300 queries')
    raw=load_raw(args.input,args.dataset)
    if len(raw)<args.count:
        raise ValueError(f'Not enough valid dev queries: {len(raw)}')
    rng=random.Random(args.seed)
    indices=list(range(len(raw)))
    rng.shuffle(indices)
    selected=[raw[i] for i in indices[:args.count]]
    title_map={}; rows=[]
    for ex in selected:
        rows.append(convert_2wiki(ex,title_map))
    ids=[r['_id'] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate query ids')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    map_file=args.output.with_suffix('.title_map.json')
    map_file.write_text(json.dumps(title_map,ensure_ascii=False,indent=2),encoding='utf-8')
    meta={'dataset':args.dataset,'official_source':str(args.input.resolve()),
          'raw_sha256':hashlib.sha256(args.input.read_bytes()).hexdigest(),
          'sampling':'random.Random(seed).shuffle(indices)[:300] on labeled dev',
          'seed':args.seed,'n_queries':len(rows),'n_unique_document_keys':len(title_map),
          'question_types':dict(Counter(str(r['type']) for r in rows)),
          'support_document_counts':dict(Counter(len(set(x[0] for x in r['supporting_facts'])) for r in rows)),
          'support_unit':'source document with sentence-annotated support',
          'warning':'Gold labels used only for offline metrics, not document-to-client random partition.'}
    args.output.with_suffix('.metadata.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(meta,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
