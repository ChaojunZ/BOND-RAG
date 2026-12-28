import json
from dataclasses import dataclass
from .schemas import EvidenceChunk

PROMPT='''You answer HotpotQA questions using ONLY the supplied document excerpts.
Return exactly JSON: {"answer":"short supported answer", "sufficient":true, "evidence_refs":[1,2]}.
No outside knowledge or unstated inference. For unsupported answers return
{"answer":"insufficient evidence","sufficient":false,"evidence_refs":[]}.
For binary questions answer exactly yes or no when supported. Use no markdown.'''

@dataclass
class ReaderResult:
    answer: str
    sufficient: bool
    evidence_refs: list[int]
    parse_status: str


def parse_reader(text: str)->ReaderResult:
    try:
        data=json.loads(text.strip().strip('`'))
    except (ValueError,TypeError):
        try:
            from json_repair import repair_json
            data=repair_json(text,return_objects=True)
        except Exception:
            data={}
    if not isinstance(data,dict):data={}
    answer=str(data.get('answer') or 'insufficient evidence').strip()
    sufficient=bool(data.get('sufficient',False)) and answer.casefold()!='insufficient evidence'
    refs=[]
    for r in data.get('evidence_refs') or []:
        try:
            k=int(r)
            if k>0 and k not in refs:refs.append(k)
        except (ValueError,TypeError):pass
    return ReaderResult(answer if sufficient else 'insufficient evidence',sufficient,refs,'json' if data else 'invalid')


async def read_answer(llm,question:str, evidence:list[EvidenceChunk],max_new_tokens=160)->ReaderResult:
    chunks=[]
    for j,e in enumerate(evidence,1):
        title=e.file_path.removeprefix('hotpot://') if e.file_path else 'unknown'
        chunks.append(f'[Reference {j}]\nTitle: {title}\n{e.content}')
    payload=f'Question: {question}\n\nRetrieved evidence:\n'+'\n\n'.join(chunks)
    raw=await llm(payload,system_prompt=PROMPT,response_format={'type':'json_object'},
                  bond_role='common_reader',max_new_tokens=max_new_tokens,temperature=0.,enable_cot=False)
    return parse_reader(raw)
