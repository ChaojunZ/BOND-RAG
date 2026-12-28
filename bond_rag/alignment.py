from collections import defaultdict
import re
import unicodedata


TYPE_GROUPS = {
    'person': {'person','human','individual','people'},
    'organization': {'organization','organisation','company','corporation','institution','government','business'},
    'location': {'location','place','city','country','region','geographical location','geographic location','state'},
    'work': {'work','film','movie','book','song','novel','creative work','tv series'},
    'event': {'event','historical event'},
    'product': {'product','device','hardware','software'},
    'protocol': {'protocol','standard','communication protocol'},
    'substance': {'chemical','element','chemical element','substance'},
    'food': {'food','fruit','vegetable'},
}
TYPE_MAP = {label:group for group,labels in TYPE_GROUPS.items() for label in labels}

def identity_key(value):


    s=unicodedata.normalize('NFKC',str(value or '')).strip().strip('"\'`“”‘’')
    return re.sub(r'\s+', ' ', s.replace('_',' ')).strip().casefold()

def type_group(value):
    return TYPE_MAP.get(identity_key(value))

def conservative_groups(rows):
    blocks=defaultdict(list)
    for i,r in enumerate(rows):
        key=identity_key(r.display_name or r.local_entity_id)
        if key:blocks[key].append(i)
    out=[]
    for key,indices in sorted(blocks.items()):
        by_client=defaultdict(list)
        for i in indices:by_client[rows[i].client_id].append(i)
        clean=[i for i in indices if len(by_client[rows[i].client_id])==1]
        known=defaultdict(list);unknown=[]
        for i in clean:
            t=type_group(rows[i].entity_type)
            if t:known[t].append(i)
            else:unknown.append(i)
        if len(known)<=1:
            groups=[clean]
        else:
            groups=list(known.values())
        for g in groups:
            if len(g)>1:out.append(sorted(g,key=lambda i:(rows[i].client_id,rows[i].local_entity_id)))
    return out

def install(aligner):


    from bond_rag_core.alignment import EntityAligner
    from .native import check
    import types
    fn=EntityAligner.align
    s=check(fn,'align');start=s.index('    exact_groups:');end=s.index('    clusters:')
    body='''    for members in conservative_groups(rows):
        for idx in members[1:]:
            uf.union(members[0],idx)

'''
    env=dict(fn.__globals__, conservative_groups=conservative_groups)
    exec(compile(s[:start]+body+s[end:],'<bond-alignment>','exec'),env)
    aligner.align=types.MethodType(env['align'],aligner)
