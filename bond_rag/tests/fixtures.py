from dataclasses import dataclass

@dataclass
class Snap:
    entities:dict
    relations:dict
    entity_to_relations:dict

def ent(name,owner):return {'canonical_name':name,'aliases':[],'owner_clients':[owner],'alignment_confidence':1.,'local_refs':[]}
def rel(src,dst,label,owner,rid):return {'source_global_id':src,'target_global_id':dst,'relation':label,'keywords':label,'description':label,'owner_clients':[owner],'confidence':.9,'local_edge_refs':[{'client_id':owner,'local_source_id':src,'local_target_id':dst,'source_ids':[rid+'1',rid+'2'],'pointer_confidence':.9}]}
class Cloud:
    def __init__(self):
        self.snap=Snap({'a':ent('Device A','A'),'p':ent('Protocol P','A'),'o':ent('Organization O','B'),'q':ent('Protocol Q','C'),'x':ent('Organization X','C')},
           {'r1':rel('a','p','supports protocol','A','r1'),'r2':rel('p','o','specified by','B','r2'),'r3':rel('q','x','specified by','C','r3')},
           {'a':['r1'],'p':['r1','r2'],'o':['r2'],'q':['r3'],'x':['r3']})
        self.e_calls=0
    async def load_snapshot(self):return self.snap
    async def search_entities(self,q,k):self.e_calls+=1;return [{'id':'a','distance':.99}]
    async def search_relations(self,q,k):
        if q=='supports protocol':return [{'id':'r1','distance':.95}]
        if q=='specified by':return [{'id':'r3','distance':.98},{'id':'r2','distance':.9}]
        return [{'id':'r1','distance':.8},{'id':'r2','distance':.8},{'id':'r3','distance':.8}]
