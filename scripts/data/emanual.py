#!/usr/bin/env python3
from __future__ import annotations
import argparse, hashlib, json, os, tempfile, unicodedata, random
from collections import Counter, OrderedDict
from pathlib import Path
import yaml
N_CLIENTS=10
def sha(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def hashstr(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def norm(value: object) -> str:
    if value is None:
        return ""
    return " ".join(unicodedata.normalize("NFC", str(value)).split())


def qnorm(value: object) -> str:
    return norm(value).casefold()


def atomic_write(path: str | Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise RuntimeError(
                f"Refusing to overwrite different existing file: {path}. "
                "Use a fresh output root or archive the previous run."
            )
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
        tmp = Path(f.name)
    os.replace(tmp, path)


def write_json(path: str | Path, obj: object) -> None:
    atomic_write(path, (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    payload = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
    atomic_write(path, payload.encode("utf-8"))


def documents(row: dict) -> tuple[list[str], dict[str, str], dict[str, dict]]:
    docs = row.get("documents")
    groups = row.get("documents_sentences")
    if not isinstance(docs, list) or not docs or not isinstance(groups, list) or len(docs) != len(groups):
        raise ValueError("Invalid documents/documents_sentences alignment")

    titles: list[str] = []
    key_to_title: dict[str, str] = {}
    records: dict[str, dict] = {}
    for raw_text, group in zip(docs, groups):
        text = norm(raw_text)
        if not text:
            raise ValueError("Empty candidate passage")
        title = "EManual passage " + hashstr(text)[:24]
        titles.append(title)
        records[title] = {
            "doc_id": "doc-" + hashstr(title)[:20],
            "title": title,
            "sentences": [text],
            "text": "Title: " + title + "\n" + text,
        }
        if not isinstance(group, list):
            raise ValueError("documents_sentences item must be a list")
        for pair in group:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError("Expected [sentence_key, sentence_text]")
            key, sentence = pair
            if not isinstance(key, str) or not key:
                raise ValueError("Empty or non-string sentence key")
            if key in key_to_title and key_to_title[key] != title:
                raise ValueError(f"Sentence key maps to multiple passages: {key}")
            key_to_title[key] = title
    return list(dict.fromkeys(titles)), key_to_title, records


def row_eligibility(row: dict, key_to_title: dict[str, str]) -> tuple[list[str], list[str], list[str]]:
    reasons: list[str] = []
    question = norm(row.get("question"))
    answer = norm(row.get("response"))
    if not question:
        reasons.append("empty_question")
    if not answer:
        reasons.append("empty_response")
    if row.get("adherence_score") is not True:
        reasons.append("not_adherent")
    if row.get("unsupported_response_sentence_keys"):
        reasons.append("unsupported_response")

    support = row.get("sentence_support_information")
    if not isinstance(support, list) or not support:
        reasons.append("missing_support_annotation")
        support = []
    if any(isinstance(item, dict) and item.get("fully_supported") is False for item in support):
        reasons.append("explicit_not_fully_supported")
    if any(not isinstance(item, dict) for item in support):
        reasons.append("malformed_support_annotation")

    response_sentences = row.get("response_sentences") or []
    response_keys = {
        x[0] for x in response_sentences
        if isinstance(x, (list, tuple)) and len(x) >= 1 and isinstance(x[0], str)
    }
    annotated_keys = {
        x.get("response_sentence_key") for x in support
        if isinstance(x, dict) and isinstance(x.get("response_sentence_key"), str)
    }
    if not response_keys or response_keys != annotated_keys:
        reasons.append("incomplete_response_annotation")

    raw_support_keys: set[str] = set()
    for item in support:
        if not isinstance(item, dict):
            continue
        keys = item.get("supporting_sentence_keys")
        if not isinstance(keys, list):
            reasons.append("malformed_support_annotation")
            continue
        raw_support_keys.update(k for k in keys if isinstance(k, str) and k)
    mapped_support = sorted(raw_support_keys.intersection(key_to_title))
    if not mapped_support:
        reasons.append("no_mapped_document_support")

    relevant = row.get("all_relevant_sentence_keys") or []
    if not isinstance(relevant, list):
        relevant = []
    mapped_relevant = sorted({k for k in relevant if isinstance(k, str) and k in key_to_title})
    return mapped_support, mapped_relevant, sorted(set(reasons))


def extract_split(rows: list[dict], split: str) -> tuple[dict, list[dict], list[dict], dict]:
    all_docs: dict[str, dict] = {}
    row_context: dict[int, tuple[list[str], dict[str, str]]] = {}
    groups: OrderedDict[str, list[tuple[int, dict, list[str], dict[str, str]]]] = OrderedDict()


    for idx, row in enumerate(rows):
        q = norm(row.get("question"))
        titles, keymap, records = documents(row)
        for title, record in records.items():
            previous = all_docs.get(title)
            if previous is not None and previous != record:
                raise RuntimeError(f"Passage hash collision: {title}")
            all_docs[title] = record
        row_context[idx] = (titles, keymap)
        if q:
            groups.setdefault(qnorm(q), []).append((idx, row, titles, keymap))

    queries: list[dict] = []
    label_rows: list[dict] = []
    excluded: list[dict] = []
    valid_answer_rows = 0
    selected_source_ids: set[str] = set()

    for normalized_question, variants in groups.items():
        eligible: list[tuple[int, dict, list[str], dict[str, str], list[str], list[str]]] = []
        variant_failures: list[dict] = []
        for idx, row, titles, keymap in variants:
            mapped_support, mapped_relevant, reasons = row_eligibility(row, keymap)
            if reasons:
                variant_failures.append({
                    "query_id": f"emanual-{split}-{row.get('id', idx)}",
                    "source_id": str(row.get("id", idx)),
                    "reasons": reasons,
                })
            else:
                valid_answer_rows += 1
                eligible.append((idx, row, titles, keymap, mapped_support, mapped_relevant))

        if eligible:
            idx, row, titles, keymap, mapped_support, mapped_relevant = eligible[0]
            source_id = str(row.get("id", idx))
            qid = f"emanual-{split}-{source_id}"
            if qid in selected_source_ids:
                qid = f"emanual-{split}-{hashstr(normalized_question)[:16]}"
            selected_source_ids.add(qid)
            support_titles = sorted({keymap[k] for k in mapped_support})
            relevant_titles = sorted({keymap[k] for k in mapped_relevant})
            query = {
                "query_id": qid,
                "question": norm(row.get("question")),
                "answer": norm(row.get("response")),
                "type": "emanual",
                "level": "",
                "context_titles": titles,
                "support_titles": support_titles,
                "supporting_facts": [[title, 0] for title in support_titles],
            }
            queries.append(query)
            label_rows.append({
                "query_id": qid,
                "source_id": str(row.get("source_id", source_id)),
                "generation_model_name": row.get("generation_model_name"),
                "supporting_sentence_keys": mapped_support,
                "ignored_nondocument_keys": sorted({
                    k for item in row.get("sentence_support_information", [])
                    for k in (item.get("supporting_sentence_keys") or [])
                    if isinstance(k, str) and k and k not in keymap
                }),
                "relevant_titles": relevant_titles,
                "sentence_key_to_title": keymap,
            })
            excluded.extend(variant_failures)
            for duplicate in eligible[1:]:
                drow = duplicate[1]
                excluded.append({
                    "query_id": f"emanual-{split}-{drow.get('id', duplicate[0])}",
                    "source_id": str(drow.get("id", duplicate[0])),
                    "reasons": ["duplicate_question_variant"],
                })
        else:
            excluded.extend(variant_failures)


    empty_question_rows = sum(not norm(r.get("question")) for r in rows)
    for idx, row in enumerate(rows):
        if not norm(row.get("question")):
            excluded.append({"query_id": f"emanual-{split}-{row.get('id', idx)}", "reasons": ["empty_question"]})

    if not queries:
        raise RuntimeError(f"No eligible {split} queries after the declared quality filters")
    if len(all_docs) < N_CLIENTS:
        raise RuntimeError(f"Only {len(all_docs)} unique passages; cannot form {N_CLIENTS} clients")

    raw_id_counts = Counter(str(r.get("id", i)) for i, r in enumerate(rows))
    reason_counts = Counter(reason for item in excluded for reason in item.get("reasons", []))
    stats = {
        "split": split,
        "raw_rows": len(rows),
        "unique_questions": len(groups),
        "duplicate_raw_id_rows": sum(max(0, n - 1) for n in raw_id_counts.values()),
        "duplicate_question_rows": len(rows) - len(groups) - empty_question_rows,
        "valid_generated_answer_rows": valid_answer_rows,
        "num_queries": len(queries),
        "excluded_rows": len(excluded),
        "excluded_reason_counts": dict(reason_counts),
        "empty_question_rows": empty_question_rows,
        "unique_documents": len(all_docs),
        "support_document_counts": dict(Counter(len(q["support_titles"]) for q in queries)),
        "avg_support_documents": sum(len(q["support_titles"]) for q in queries) / len(queries),
    }
    return all_docs, queries, label_rows, excluded, stats


def allocate_documents(all_docs: dict, seed: int, nclients: int = N_CLIENTS) -> dict[str, str]:
    clients = [f"client-{i:02d}" for i in range(nclients)]
    ordered = sorted(all_docs, key=lambda title: hashstr(f"{seed}|{title}"))
    return {title: clients[i % nclients] for i, title in enumerate(ordered)}


def attach_clients(queries: list[dict], allocation: dict[str, str]) -> list[dict]:
    out = []
    for original in queries:
        q = dict(original)
        q["document_clients"] = {t: allocation[t] for t in q["context_titles"] if t in allocation}
        q["support_clients"] = sorted({allocation[t] for t in q["support_titles"]})
        out.append(q)
    return out


def make_train_questions(train_rows: list[dict], test_rows: list[dict]) -> list[dict]:
    test_text = {qnorm(r.get("question")) for r in test_rows if qnorm(r.get("question"))}
    seen: set[str] = set()
    seen_ids: set[str] = set()
    result: list[dict] = []
    for idx, row in enumerate(train_rows):
        question = norm(row.get("question"))
        key = qnorm(question)
        source_id = str(row.get("id", idx))
        if not key or key in test_text or key in seen or source_id in seen_ids:
            continue
        seen.add(key)
        seen_ids.add(source_id)
        result.append({"query_id": f"emanual-train-{source_id}", "question": question})
    return result


def read_rows(path):
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()


def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def make_data(train_rows, test_rows, mode, count, sample_seed):
    td,tq,tl,te,ts=extract_split(train_rows,'train')
    vd,vq,vl,ve,vs=extract_split(test_rows,'test')
    official_test={qnorm(r['question']) for r in test_rows}
    eligible=[q for q in tq if qnorm(q['question']) not in official_test]

    eligible.sort(key=lambda q:(qnorm(q['question']),q['query_id']))
    random.Random(sample_seed).shuffle(eligible)
    fixed=list(vq) if mode=='combined' else []
    needed=count-len(fixed)
    if not 0<=needed<=len(eligible):
        raise ValueError(f'Cannot select {count} evaluation questions in {mode} mode')
    queries=fixed+eligible[:needed]
    eval_text={qnorm(q['question']) for q in queries}
    train=[q for q in make_train_questions(train_rows,test_rows) if qnorm(q['question']) not in eval_text]
    assert len(queries)==count and len(eval_text)==count
    assert len({q['query_id'] for q in queries})==count
    assert not eval_text & {qnorm(q['question']) for q in train}
    assert not {q['query_id'] for q in queries} & {q['query_id'] for q in train}
    if len(train)<20:
        raise ValueError('Too few disjoint training questions for the learned baselines')
    docs=dict(td)
    if mode=='combined':
        for k,v in vd.items():
            if k in docs and docs[k]!=v:raise ValueError('Passage identity collision')
            docs[k]=v
    labels_by_id={r['query_id']:r for r in tl+vl}
    labels=[labels_by_id[q['query_id']] for q in queries]
    for q in queries:
        assert set(q['support_titles']) and set(q['support_titles'])<=set(q['context_titles'])<=set(docs)
    return docs,queries,train,labels,ts,vs,len(eligible)


def prepare(args):
    if not Path('configs').is_dir():raise RuntimeError('Run from the BOND-RAG project root')
    train_rows=read_rows(args.train)
    test_rows=read_rows(args.test)
    docs,queries,train,labels,ts,vs,pool=make_data(train_rows,test_rows,args.mode,args.count,args.query_seed)
    tag=f'emanual{args.count}_{args.mode}_qseed{args.query_seed}'
    source_hash={'train':sha(args.train),'test':sha(args.test)}
    rawroot=Path('data/raw/emanual_expanded')/tag


    source=rawroot/'evaluation_compatible.json'
    compatible=[{'_id':q['query_id'],'question':q['question'],'answer':q['answer'],
                 'type':'emanual','level':'','context':[[t,docs[t]['sentences']] for t in q['context_titles']],
                 'supporting_facts':q['supporting_facts']} for q in queries]
    write_json(source,compatible)
    write_jsonl(rawroot/'training_questions.jsonl',train)
    write_jsonl(rawroot/'evaluation_label_mapping.jsonl',labels)
    write_json(rawroot/'dataset_stats.json',{'mode':args.mode,'query_sampling_seed':args.query_seed,
         'train_source_stats':ts,'test_source_stats':vs,'eligible_train_outside_official_test':pool,
         'evaluation_queries':len(queries),'training_queries':len(train),'unique_documents':len(docs),
         'evaluation_train_count':sum(q['query_id'].startswith('emanual-train-') for q in queries),
         'evaluation_test_count':sum(q['query_id'].startswith('emanual-test-') for q in queries),
         'source_sha256':source_hash,'eval_query_digest':digest([(q['query_id'],q['question']) for q in queries]),
         'label_protocol':'RAGBench generated reference answers and automatic support annotations, not human gold'})
    template=yaml.safe_load(Path(args.base_config).read_text(encoding='utf-8'))
    for seed in args.seeds:
        name=f'{tag}_random_10clients_seed{seed}'
        prep=Path('data')/name
        cfg=Path('configs')/f'{name}.yaml'
        work=Path('runs')/name
        alloc=allocate_documents(docs,seed)
        qs=attach_clients(queries,alloc)
        clients=[f'client-{i:02d}' for i in range(N_CLIENTS)]
        counts=Counter(alloc.values())
        for cid in clients:
            write_jsonl(prep/f'{cid}.documents.jsonl',[docs[t] for t in sorted(docs) if alloc[t]==cid])
        write_jsonl(prep/'queries.jsonl',qs)
        write_jsonl(prep/'label_mapping.jsonl',labels)
        manifest={'source':str(source),'seed':seed,'partition_seed':seed,'query_sampling_seed':args.query_seed,
             'partition':'random','num_clients':N_CLIENTS,'num_queries':len(qs),'unique_documents':len(docs),
             'client_document_counts':{c:counts[c] for c in clients},
             'support_split_rate':sum(len(q['support_clients'])>1 for q in qs)/len(qs),
             'support_client_counts':dict(Counter(len(q['support_clients']) for q in qs)),
             'avg_support_documents':sum(len(q['support_titles']) for q in qs)/len(qs),
             'feasible_B2_K5':sum(len(q['support_clients'])<=2 and len(q['support_titles'])<=5 for q in qs)/len(qs),
             'training_queries':len(train),'source_sha256':source_hash,'mode':args.mode,
             'query_digest':digest([(q['query_id'],q['question']) for q in qs]),
             'title_context_variants':0,'corpus_protocol':'all passages from raw Train rows (plus Test rows in combined mode); normalized exact-text deduplication',
             'label_protocol':'RAGBench generated reference answers and automatic support annotations, not human gold',
             'prepared_files_sha256':{p.name:sha(p) for p in sorted(prep.glob('*.jsonl'))}}
        write_json(prep/'manifest.json',manifest)

        trainpath=Path('data/baselines')/f'{name}_train_queries.jsonl'
        write_jsonl(trainpath,train)
        write_json(trainpath.with_suffix('.metadata.json'),{
            'dataset':'emanual','seed':args.query_seed,'count':len(train),
            'source_sha256':sha(args.train),'prepared_manifest_sha256':sha(prep/'manifest.json'),
            'test_digest':digest([(q['query_id'],q['question']) for q in qs]),'training_sha256':sha(trainpath)})
        import copy
        c=copy.deepcopy(template)
        c['data'].update(hotpot_input=str(source),prepared_dir=str(prep),num_queries=len(qs),num_clients=N_CLIENTS,seed=seed,partition='random')
        c['local_rag']['working_root']=str(work/'clients')
        c['retrieval']['cloud_working_dir']=str(work/'cloud')
        if args.qwen_api_base:c['models']['qwen_api_base']=args.qwen_api_base
        atomic_write(cfg,yaml.safe_dump(c,sort_keys=False,allow_unicode=True).encode('utf-8'))
        print(json.dumps({'seed':seed,'config':str(cfg),'prepared':str(prep),'train_file':str(trainpath),
            'num_queries':len(qs),'num_training_queries':len(train),'documents':len(docs),
            'support_client_counts':manifest['support_client_counts'],'cross_rate':manifest['support_split_rate']},ensure_ascii=False))


def main():
    p=argparse.ArgumentParser(description='Prepare EManual evaluation queries, auxiliary queries and client partitions.')
    p.add_argument('--train',default='data/raw/emanual_ragbench/train-00000-of-00001.parquet')
    p.add_argument('--test',default='data/raw/emanual_ragbench/test-00000-of-00001.parquet')
    p.add_argument('--mode',choices=['train','combined'],default='train')
    p.add_argument('--count',type=int,default=300)
    p.add_argument('--query-seed',type=int,default=42)
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44,45,46])
    p.add_argument('--base-config',default='configs/hotpot300_10clients.yaml')
    p.add_argument('--qwen-api-base',default=None)
    a=p.parse_args()
    if a.count<1 or len(set(a.seeds))!=len(a.seeds) or any(s<0 for s in a.seeds):p.error('invalid count or seeds')
    prepare(a)

if __name__=='__main__':main()
