from __future__ import annotations
from collections import defaultdict, Counter
from pathlib import Path
import hashlib
import random
from .utils import json_load, json_dump, jsonl_write, stable_hash


def parse_context(value):
    if isinstance(value, dict):
        return list(zip(value['title'], value['sentences']))
    return [(x[0],x[1]) for x in value]


def parse_support(value):
    if isinstance(value,dict):
        return list(zip(value['title'], value['sent_id']))
    return value


def prepare_hotpot(input_file, output_dir, n=300, clients=10, seed=42, partition='random'):
    if n<1 or clients<2 or partition not in ('random','support_cut'):
        raise ValueError('Invalid partition arguments')
    all_examples=json_load(input_file)
    if isinstance(all_examples,dict): all_examples=all_examples.get('data',all_examples.get('validation',[]))
    if not isinstance(all_examples,list) or n>len(all_examples): raise ValueError('Invalid HotpotQA source or sample size')
    rng=random.Random(seed)
    indices=list(range(len(all_examples)))
    rng.shuffle(indices)
    selected=[all_examples[i] for i in indices[:n]]
    documents={}
    questions=[]
    variations=Counter()
    for ex in selected:
        qid=str(ex.get('_id') or ex.get('id') or stable_hash(str(ex),'q-'))
        ctx=parse_context(ex['context'])
        supports=[(str(t),int(i)) for t,i in parse_support(ex['supporting_facts'])]
        support_titles=list(dict.fromkeys(t for t,_ in supports))
        titles=[]
        for title,sentences in ctx:
            title=str(title)
            sentences=[str(s) for s in sentences]
            titles.append(title)
            doc_id=stable_hash(title,'doc-')
            if title not in documents:
                documents[title]={'doc_id':doc_id,'title':title,'sentences':sentences}
            elif documents[title]['sentences']!=sentences:
                variations[title]+=1
                if sum(map(len,sentences))>sum(map(len,documents[title]['sentences'])):
                    documents[title]['sentences']=sentences
        questions.append({'query_id':qid,'question':str(ex['question']),
                          'answer':str(ex.get('answer','')),'type':str(ex.get('type','')),
                          'level':str(ex.get('level','')),'context_titles':titles,
                          'supporting_facts':supports,'support_titles':support_titles})
    ids=[f'client-{i:02d}' for i in range(clients)]

    ordered=sorted(documents,key=lambda t:hashlib.sha256(f'{seed}|{t}'.encode()).hexdigest())
    alloc={title: ids[j%clients] for j,title in enumerate(ordered)}
    if partition=='support_cut':

        votes=defaultdict(Counter)
        for j,q in enumerate(questions):
            for k,title in enumerate(q['support_titles']):
                if title in documents: votes[title][ids[(j+k)%clients]]+=1
        loads=Counter()
        for title in sorted(votes,key=lambda x:(-sum(votes[x].values()),x)):
            best=max(votes[title].values())
            choices=[i for i,v in votes[title].items() if v==best]
            alloc[title]=min(choices,key=lambda x:(loads[x],x)); loads[alloc[title]]+=1
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    for c in ids:
        rows=[]
        for title,d in sorted(documents.items()):
            if alloc[title]!=c: continue
            rows.append({**d,'text':f"Title: {title}\n"+'\n'.join(f'[{j}] {s}' for j,s in enumerate(d['sentences']))})
        jsonl_write(out/f'{c}.documents.jsonl',rows)
    for q in questions:
        q['document_clients']={t:alloc[t] for t in q['context_titles'] if t in alloc}
        q['support_clients']=sorted({alloc[t] for t in q['support_titles'] if t in alloc})
    jsonl_write(out/'queries.jsonl',questions)
    manifest={'source':str(Path(input_file).resolve()),'seed':seed,'num_queries':n,
              'num_clients':clients,'partition':partition,'unique_documents':len(documents),
              'client_document_counts':{c:sum(x==c for x in alloc.values()) for c in ids},
              'support_split_rate':sum(len(q['support_clients'])>=2 for q in questions)/n,
              'title_context_variants':len(variations),
              'warning':('support_cut uses Gold only to build a stress-test partition; do not use as unbiased evaluation' if partition=='support_cut' else
                         'random document partition uses no Gold labels; only document-level support evaluation is guaranteed when title contexts vary')}
    json_dump(out/'manifest.json',manifest)
    return manifest
