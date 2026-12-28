from __future__ import annotations
import argparse, asyncio
from pathlib import Path


async def prepare(args):
    from bond_rag_core.config import load_config
    from bond_rag_core.cli import preflight
    from bond_rag_core.system import BondFederation
    from . import publication, mkp_qa

    c=load_config(args.config)
    preflight(c,'evaluate')
    if args.publication:
        data=publication.prepare(c,args.publication,args.index_root)
        print(f"[ReSLLM] published metadata ready: {args.publication} ({sum(len(x['items']) for x in data['registry'].values())} cards)")
    if args.mkp_checkpoint:
        if not args.train_queries:
            raise ValueError("--train-queries is required with --mkp-checkpoint")
        x=BondFederation(c)
        try:
            await x.initialize()
            await mkp_qa.train(c,x.embed,args.train_queries,args.mkp_checkpoint,args.index_root)
        finally:
            await x.close()
        print(f"[MKP-QA] checkpoint ready: {args.mkp_checkpoint}")


def main():
    p=argparse.ArgumentParser(description="Prepare ReSLLM metadata and MKP-QA checkpoints.")
    p.add_argument("--config",required=True)
    p.add_argument("--index-root")
    p.add_argument("--publication",help="Output JSON for ReSLLM's published metadata")
    p.add_argument("--mkp-checkpoint",help="Output JSON for MKP-QA's trained multi-label head")
    p.add_argument("--train-queries",help="Disjoint training query JSONL for MKP-QA")
    a=p.parse_args()
    if not a.publication and not a.mkp_checkpoint:
        p.error("Specify --publication and/or --mkp-checkpoint")
    asyncio.run(prepare(a))


if __name__=="__main__":
    main()
