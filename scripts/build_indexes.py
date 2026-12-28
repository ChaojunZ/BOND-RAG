#!/usr/bin/env python3
import argparse, asyncio
from pathlib import Path
from bond_rag_core.config import load_config
from bond_rag_core.cli import _marker, _cloud_marker, build, preflight
from bond_rag_core.utils import json_load

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config",required=True)
    a=ap.parse_args()
    c=load_config(a.config);preflight(c,"build")
    local_marker=Path(c.local_rag.working_root)/"bond_build_marker.json"
    local_ok=False
    if local_marker.is_file():
        m=json_load(local_marker)
        local_ok=bool(m.get("complete")) and m.get("fingerprint")==_marker(c)
    cloud_stats=Path(c.retrieval.cloud_working_dir)/"build_stats.json"
    cloud_ok=False
    if cloud_stats.is_file():
        m=json_load(cloud_stats)
        cloud_ok=m.get("cloud_fingerprint")==_cloud_marker(c)
    if local_ok and cloud_ok:
        print("Seed indexes already complete; reusing local and native cloud.")
        return
    if local_ok:
        print("Local index valid; rebuilding only native cloud.")
        asyncio.run(build(c,cloud_only=True,force_cloud=True))
    else:
        print("Local index missing/incompatible; rebuilding this seed's local and native cloud.")
        asyncio.run(build(c,force_local=True,force_cloud=True))

if __name__=="__main__":main()
