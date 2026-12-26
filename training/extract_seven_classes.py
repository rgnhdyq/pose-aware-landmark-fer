"""Extend RAF-DB feature tables to seven classes without overwriting original four-class data."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from training.extract_datasets import compute_dhash64, _extract_worker
from core.feature_extractor import FEATURE_SCHEMA_VERSION

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data"
LABELS={1:"surprise",2:"fear",3:"disgust",4:"smile",5:"sad",6:"anger",7:"neutral"}
OLD={1,4,5,7}

def catalog():
    seen=set(); results={}
    for split in ("train","test"):
        frame=pd.read_parquet(DATA/f"raf_db_{split}.parquet")
        # Keep old four-class hashes preferred within a split, then add the newly requested three.
        order=[i for i,l in enumerate(frame.label) if l in OLD]+[i for i,l in enumerate(frame.label) if l not in OLD]
        for i in order:
            row=frame.iloc[i]; raw=row.image["bytes"]
            img=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
            if img is None: continue
            h=compute_dhash64(img)
            if h in seen: continue
            seen.add(h)
            label=LABELS[int(row.label)]
            results[(split,f"{h:016x}",label)]=(i,raw,split,f"raf_{'tr' if split=='train' else 'te'}_{h:016x}",label,h)
    return results

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--workers",type=int,default=4);args=parser.parse_args()
    items=catalog();summary={"label_map":LABELS,"schema":FEATURE_SCHEMA_VERSION,"backends":{}}
    print("Canonical samples",len(items),flush=True)
    for backend in ("mediapipe","hrffa"):
        old=pd.read_parquet(DATA/f"raf_{backend}_v2.parquet")
        lookup={(r.split,str(r.dhash),r.label):i for i,r in enumerate(old.itertuples(index=False))}
        keep_keys=[k for k in items if k in lookup]
        keep=old.iloc[[lookup[k] for k in keep_keys]].copy()
        keep["sample_id"]=[items[k][0] for k in keep_keys]
        # Reuse successfully extracted old examples, retry extraction for previously missed ones.
        missing=[row for k,row in items.items() if k not in lookup]
        workers=min(args.workers, 2 if backend=="mediapipe" else args.workers)
        chunks=[missing[i::workers] for i in range(workers)]
        data=[];failed=0
        print(backend,"reused",len(keep),"extract",len(missing),flush=True)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futs=[executor.submit(_extract_worker,backend,chunk,2) for chunk in chunks]
            for fut in as_completed(futs):
                recs,fail=fut.result();data.extend(recs);failed+=fail
                print(backend,"extracted",len(data),"failed",failed,flush=True)
        df=pd.concat([keep,pd.DataFrame(data)],ignore_index=True).sort_values(["split","sample_id"])
        assert not df.dhash.duplicated().any()
        assert set(df.label)==set(LABELS.values())
        out=DATA/f"raf_{backend}_v4.parquet"
        tmp=out.with_suffix(".tmp.parquet");df.to_parquet(tmp,index=False);tmp.replace(out)
        summary["backends"][backend]={"rows":len(df),"reused":len(keep),"failed":failed,"counts":df.groupby(["split","label"]).size().unstack(fill_value=0).to_dict()}
        print(backend,len(df),summary["backends"][backend]["counts"],flush=True)
    (DATA/"extraction_seven_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")

if __name__=="__main__":main()
