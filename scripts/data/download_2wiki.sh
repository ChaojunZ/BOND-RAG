#!/usr/bin/env bash

set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p data/raw/2wiki
raw="data/raw/2wiki"
target="$raw/dev.json"
tmp="$raw/.dev.json.download.$$"
trap 'rm -f "$tmp"' EXIT

validate_json() {
    python - "$1" <<'PYVALID'
import json, sys
from pathlib import Path
p=Path(sys.argv[1])
try:
    x=json.loads(p.read_text(encoding="utf-8"))
    assert isinstance(x,list) and len(x)>=300, "expected a list of >=300 records"
    required={"question","answer","context","supporting_facts"}
    for j,v in enumerate(x[:300]):
        assert isinstance(v,dict) and required <= v.keys(), f"missing fields in record {j}"
        assert v.get("_id") or v.get("id"), f"missing ID at record {j}"
        assert isinstance(v["question"],str) and v["question"].strip(),f"bad question at record {j}"
        assert str(v["answer"]).strip(),f"bad answer at record {j}"
        assert isinstance(v["context"],(list,dict)),f"bad context at record {j}"
        assert isinstance(v["supporting_facts"],(list,dict)),f"bad support at record {j}"
    print(f"[2Wiki] JSON schema OK: {len(x)} labeled records; {p.stat().st_size/1e6:.2f} MB")
except Exception as exc:
    print(f"[2Wiki] Validation failed: {exc}",file=sys.stderr)
    sys.exit(1)
PYVALID
}

if [[ -s "$target" ]]; then
    echo "[2Wiki] Existing $target found; validating without downloading."
    validate_json "$target"
    sha256sum "$target"
    exit 0
fi


PINNED_SHA="48b9bdc69654dc580fda5f935a48b88cb89f11887587310af60d406c8d0111a6"
PINNED_URL="https://huggingface.co/datasets/RAGLAB/data/resolve/9c3cbca5e7cb97f16c7cabf8fa6e8d1e871995d2/eval_datasets/2WikiMultiHopQA/dev.json"
VOIDFUL_URL="https://huggingface.co/datasets/voidful/2WikiMultihopQA/resolve/16852fde9d85cba158cf7e6517e7a3f9415a28c0/dev.json"
urls=()
names=()
checksums=()
if [[ -n "${TWOWIKI_DEV_URL:-}" ]]; then
    urls+=("$TWOWIKI_DEV_URL"); names+=("user-supplied"); checksums+=("")
fi
urls+=("$PINNED_URL" "$VOIDFUL_URL")
names+=("RAGLAB-pinned" "voidful-pinned")
checksums+=("$PINNED_SHA" "")

success=0
for ((idx=0; idx<${#urls[@]}; idx++)); do
    url="${urls[$idx]}"
    label="${names[$idx]}"
    expected="${checksums[$idx]}"
    echo "[2Wiki] Trying $label mirror (connect timeout 12s)..."
    rm -f "$tmp"
    if ! curl -fsSL --connect-timeout 12 --retry 1 --retry-delay 2 \
         --max-time 900 --speed-time 45 --speed-limit 256 \
         -o "$tmp" "$url"; then
        echo "[2Wiki] Could not download from $label; next source..." >&2
        continue
    fi
    if [[ -n "$expected" ]]; then
        actual=$(sha256sum "$tmp" | awk '{print $1}')
        if [[ "$actual" != "$expected" ]]; then
            echo "[2Wiki] SHA256 mismatch for pinned mirror; rejecting content!" >&2
            echo "[2Wiki] Expected: $expected; got: $actual" >&2
            continue
        fi
    fi
    if ! validate_json "$tmp"; then
        echo "[2Wiki] Downloaded file is not the expected dev.json; trying next source." >&2
        continue
    fi
    mv "$tmp" "$target"
    python - "$target" "$url" "$label" <<'PYMETA'
import hashlib,json,sys
from pathlib import Path
from datetime import datetime,timezone
p=Path(sys.argv[1])
meta={"file":str(p),"source":sys.argv[2],"mirror":sys.argv[3],
      "sha256":hashlib.sha256(p.read_bytes()).hexdigest(),
      "size_bytes":p.stat().st_size,
      "downloaded_utc":datetime.now(timezone.utc).isoformat()}
(p.parent/"download_provenance.json").write_text(
    json.dumps(meta,indent=2,ensure_ascii=False),encoding="utf-8")
PYMETA
    success=1
    break
done

if [[ "$success" != 1 ]]; then
    cat >&2 <<'EOF'
[2Wiki] All mirrors failed. This indicates server outbound connectivity or access issue.
Alternative: download a verified dev.json in your local browser and copy it to:
  data/raw/2wiki/dev.json
Then rerun:
  bash scripts/download_data.sh
  bash scripts/run_main.sh 42
Please record the download source and sha256sum for reproducibility.
EOF
    exit 1
fi
echo "[2Wiki] Ready at $target"
sha256sum "$target"
