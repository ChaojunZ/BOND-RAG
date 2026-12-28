import importlib.util
from pathlib import Path
import yaml

path = Path(__file__).resolve().parent/'data/emanual.py'
spec = importlib.util.spec_from_file_location('emanual_prep', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
original_write = module.atomic_write

def keep_existing_config(path, data):
    path = Path(path)
    if path.parent == Path('configs') and path.suffix == '.yaml' and path.exists():
        old, new = yaml.safe_load(path.read_text()), yaml.safe_load(data)
        if old['data'] != new['data'] or old['local_rag']['working_root'] != new['local_rag']['working_root'] or old['retrieval']['cloud_working_dir'] != new['retrieval']['cloud_working_dir']:
            raise RuntimeError(f'Configuration differs from the prepared dataset: {path}')
        print('Using existing configuration:',path)
        return
    original_write(path, data)

module.atomic_write = keep_existing_config
module.main()
