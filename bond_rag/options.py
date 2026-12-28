from dataclasses import dataclass, asdict

@dataclass(frozen=True)
class Options:
    max_hops:int=3
    beam_width:int=8
    relation_hits:int=32
    max_facts:int=24
    anchor_seeds:int=4
    min_relation:float=.24
    fact_mass:float=.65
    original_mass:float=.35
    prior:float=.05
    semantic_backoff:bool=True
    backoff_hits:int=48
    evidence_bonus:float=.40
    recovery_chunks:int=3
    weak_recovery_chunks:int=4
    def __post_init__(self):
        if not (1<=self.max_hops<=4 and 1<=self.beam_width<=32 and 1<=self.max_facts<=64 and 1<=self.anchor_seeds<=8 and 1<=self.relation_hits<=128 and 1<=self.backoff_hits<=128):raise ValueError('Invalid bounded search options')
        if not (0<=self.min_relation<=1 and 0<=self.fact_mass<=1 and 0<=self.original_mass<=1 and abs(self.fact_mass+self.original_mass-1)<1e-8 and 0<=self.prior<=1 and 0<=self.evidence_bonus<=2):raise ValueError('Invalid weights')
        if not (1<=self.recovery_chunks<=self.weak_recovery_chunks<=16):raise ValueError('Invalid recovery quotas')


METHODS={'bond_rag':('conservative','bond_rag','coverage',False,False)}


BASELINES=('random','dense_centroid','ragroute','mkp_qa','ragspot_full','fedgrag_route','resllm')
