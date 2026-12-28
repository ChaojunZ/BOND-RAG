from __future__ import annotations
import hashlib, inspect, textwrap, types

EXPECTED = {'router': '2a2a7f06d8617dacda00e1357729ba5d48d82d1480b7a5d27d3159b41bfcdf5c', 'fetch': '18a64614b736c87dda4912cfd15b818be9267d9a6051702118835984fd41798b', 'align': '943a7b9d5fbf6bb0f55245d4fe5664b0dcdfa89fc352e7c560f09f41ba02ad65'}

def source(fn):
    return textwrap.dedent(inspect.getsource(fn)).replace('\r\n','\n')

def check(fn, key):
    s = source(fn)
    got=hashlib.sha256(s.encode()).hexdigest()
    if got != EXPECTED[key]:
        raise RuntimeError(f'Unsupported native {key}: {got}; expected {EXPECTED[key]}. '
                           'Use a compatible BOND-RAG installation.')
    return s

def once(s, old, new):
    if s.count(old)!=1: raise RuntimeError(f'Source anchor missing or duplicated: {old[:100]}')
    return s.replace(old,new,1)

def compile_fn(fn,s):
    env=dict(fn.__globals__); env['__name__']=fn.__module__
    exec(compile(s, f'<bond-native:{fn.__qualname__}>','exec'),env)
    return env[fn.__name__]

def router_source(fn):
    s=check(fn,'router')

    s=once(s,'    ranking=sorted(self.client_ids,key=lambda x:(-priors[x],x))',
           '    self._native_signals={c:dict(signals[c]) for c in self.client_ids}\n    self._native_priors=dict(priors)\n    ranking=sorted(self.client_ids,key=lambda x:(-priors[x],x))')
    return s


def install_router(router):
    from bond_rag_core.router import CoverageRouter
    f=compile_fn(CoverageRouter.plan,router_source(CoverageRouter.plan))
    router.plan=types.MethodType(f,router)
