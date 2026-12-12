"""Identify compatible artifacts and prepare additional categories on demand."""
import hashlib
import json
from pathlib import Path
import tempfile

from filelock import FileLock
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from inspection.evaluation import localization
from inspection.spc import simulated_spc
from inspection.data import build_manifest
from inspection.economics import choose, evaluate, sweep
from inspection.experiment import experiment

IDENTITY_COLUMNS = ["image", "pixel_sha256", "mask", "mask_sha256", "height", "width", "split"]
CACHE_SCHEMA = 1


def manifest_identity(manifest):
    data = manifest[IDENTITY_COLUMNS].to_json(orient="records")
    return hashlib.sha256(data.encode()).hexdigest()


def model_configuration(config):
    return {key:value for key,value in config.items() if key != "cost"}


def compatible_folder(category, manifest, config, results, cache):
    identity = manifest_identity(manifest)
    provenance = results/category/"dataset_identity.json"
    fit_config = model_configuration(config)
    if provenance.is_file():
        expected = json.loads(provenance.read_text())
        if expected == {"identity":identity,"configuration":fit_config} and complete(results/category, academic=True):
            return results/category, True
    key = hashlib.sha256(json.dumps([CACHE_SCHEMA,identity,fit_config,config["cost"]],sort_keys=True).encode()).hexdigest()
    return cache/key/category, False


def complete(folder, *, academic=False):
    required = ["manifest.csv", "template.npz", "memory_bank.pt"]
    required.extend(f"{name}_{split}.csv" for name in ("baseline","patchcore") for split in ("validation","test"))
    if not academic:
        required.extend(["metrics.csv","policies.csv","spc.csv"])
    return all((folder/name).is_file() for name in required)


def prepare_category(root, category, manifest, config, device, destination, progress):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(destination.parent/".prepare.lock"), timeout=0):
        if complete(destination):
            return
        with tempfile.TemporaryDirectory(prefix="preparing-",dir=destination.parent) as temporary:
            staging = Path(temporary)
            experiment(root,staging,category,config,device,False,manifest=manifest,progress=progress)
            folder = staging/category
            progress("Calculating held-out metrics, economic thresholds and simulated SPC")
            technical, policies, spc = [], [], []
            cost = config["cost"]
            for name in ("baseline","patchcore"):
                val = pd.read_csv(folder/f"{name}_validation.csv")
                test = pd.read_csv(folder/f"{name}_test.csv")
                curve = sweep(val.label,val.score,cost)
                for split, frame in (("validation",val),("test",test)):
                    maps = folder/f"{name}_{split}_maps.npz"
                    technical.append(dict(model=name,split=split,auroc=roc_auc_score(frame.label,frame.score),
                                          ap=average_precision_score(frame.label,frame.score),**localization(maps)))
                    maps.unlink()
                for policy in ("f1","economic"):
                    selected = choose(curve,policy)
                    outcome = evaluate(test.label,test.score>=selected.threshold,cost)
                    policies.append(dict(model=name,policy=policy,threshold=selected.threshold,**outcome))
                    if policy=="economic":
                        paths,_ = simulated_spc(category,name,dict(**outcome,val_fpr=selected.fpr,val_fnr=selected.fnr),cost)
                        spc.extend(paths)
            pd.DataFrame(technical).to_csv(folder/"metrics.csv",index=False)
            pd.DataFrame(policies).to_csv(folder/"policies.csv",index=False)
            pd.DataFrame(spc).to_csv(folder/"spc.csv",index=False)
            folder.rename(destination)


def file_inventory(root, category):
    """Invalidate the UI's cached content validation when category files change."""
    return tuple((str(path.relative_to(root)),stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns)
                 for path in sorted((root/category).glob("*/*/*.png")) if path.is_file()
                 for stat in [path.stat()])


def validate_category(root, category, config):
    return build_manifest(root,category,config["seed"],config["validation_fraction"],
                          academic=False,mask_hashes=True)
