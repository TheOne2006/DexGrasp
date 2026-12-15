"""Keep the V1 internal split out of both V2 training and V2 official-target evaluation."""

import json
import os
import shutil
from pathlib import Path
from common import STAGE, WORK, read, save, sha
from partitions import filename
from inventory import X, V


def relabel():
    storage = X / "legacy"
    storage.mkdir(exist_ok=True)
    for x in range(720, 732):
        old = f"test-{x:04d}"
        new = filename(x * 50)
        assert new == f"internal-{x:04d}"
        prior = read(WORK / "packed" / (old + ".json"))
        for folder in ["scenes", "shards", "rollouts", "interventions"]:
            orig = STAGE / folder / (old + (".jsonl" if folder == "scenes" else ".h5"))
            final = orig.with_name(new + orig.suffix)
            src = V / folder / orig.name
            if folder == "scenes":
                if not final.exists():
                    lines = []
                    for row in src.read_text().splitlines():
                        s = json.loads(row)
                        assert 36000 <= s["id"] < 36600 and s["split"] == "test"
                        s["split"] = "internal"
                        s["tally"]["instances"] = s["n"]
                        lines.append(json.dumps(s, ensure_ascii=False, separators=(",", ":")))
                    temp = final.with_suffix(".tmp")
                    temp.write_text("\n".join(lines) + "\n")
                    temp.replace(final)
                if orig.exists():
                    orig.rename(storage / ("scenes-" + orig.name))
            else:
                if orig.exists():
                    assert not final.exists() and sha(orig) == sha(src)
                    orig.rename(final)
                assert sha(final) == sha(src)
        prior["tag"] = new
        prior["totals"]["instances"] = prior["totals"]["targets"]
        prior["hashes"] = {
            p.replace(old, new): sha(STAGE / p.replace(old, new)) for p in prior["hashes"]
        }
        save(WORK / "packed" / (new + ".json"), prior)
        idx = Path(os.environ["WEB"]) / "data/index" / (old + ".json")
        if idx.exists():
            shutil.move(str(idx), str(storage / ("index-" + idx.name)))
    print("relabelled 12 internal blocks, 600 legacy layouts")


if __name__ == "__main__":
    relabel()
