"""Paired Valentini evaluation with per-sample checkpoints, failure rows and aggregates."""
import argparse,csv,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from modules.audio_preprocessing import load_audio
from modules.noise_enhancement import enhance
from modules.evaluation import score,paired_audio_metrics
from modules.speech_recognition import transcribe

def save_reports(rows, base, elapsed):
    import pandas as pd
    base.parent.mkdir(parents=True,exist_ok=True)
    csvpath=base.with_suffix(".csv"); jsonpath=base.with_suffix(".json")
    pd.DataFrame(rows).to_csv(csvpath,index=False,encoding="utf-8-sig")
    jsonpath.write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding="utf-8")
    good=[r for r in rows if r.get("status")=="success"]
    bad=[r for r in rows if r.get("status")=="failed"]
    fields=["baseline_wer","enhanced_wer","baseline_cer","enhanced_cer","noisy_snr_db","enhanced_snr_db","snr_improvement_db","noisy_stoi","enhanced_stoi","baseline_latency_s","enhanced_latency_s","baseline_rtf","enhanced_rtf"]
    agg={"successful_samples":len(good),"failed_samples":len(bad),"run_elapsed_seconds":round(elapsed,3),"metrics":{},"unavailable_metrics":{},"unavailable_metric_details":{},"failed_stems":[r.get("stem") for r in bad]}
    for key in fields:
        values=[]
        for row in good:
            try:
                if row.get(key) not in (None,""): values.append(float(row[key]))
            except (TypeError,ValueError): pass
        agg["metrics"][key]={"mean":sum(values)/len(values) if values else None,"n":len(values)}
        if len(values)<len(good): agg["unavailable_metrics"][key]=len(good)-len(values)
    for key in ("baseline","enhanced"):
        refs=[str(r.get("reference", "")) for r in good if r.get("reference")]
        hyps=[str(r.get(f"{key}_text", "")) for r in good if r.get("reference")]
        agg["metrics"][f"{key}_corpus_wer_cer"]=score(" ".join(refs)," ".join(hyps)) if refs else {"wer":None,"cer":None}
    for key in ("pesq_status","stoi_status"):
        reasons={}
        for row in good:
            if row.get(key): reasons[str(row[key])]=reasons.get(str(row[key]),0)+1
        if reasons: agg["unavailable_metric_details"][key]=reasons
    aggpath=base.with_name(base.name+".aggregate.json")
    aggpath.write_text(json.dumps(agg,ensure_ascii=False,indent=2),encoding="utf-8")
    aggregate_rows=[{"metric":k,"mean":v["mean"],"n":v["n"]} for k,v in agg["metrics"].items() if isinstance(v,dict) and "mean" in v]
    for k,v in agg["metrics"].items():
        if isinstance(v,dict) and "wer" in v:
            aggregate_rows.extend([{"metric":k+"_wer","mean":v["wer"],"n":len(good)},{"metric":k+"_cer","mean":v["cer"],"n":len(good)}])
    aggcsv=base.with_name(base.name+".aggregate.csv"); pd.DataFrame(aggregate_rows).to_csv(aggcsv,index=False,encoding="utf-8-sig")
    return csvpath,jsonpath,aggcsv,aggpath,agg

def main():
    p=argparse.ArgumentParser(); p.add_argument("manifest",type=Path); p.add_argument("--model",choices=["tiny","base","small"],default="base"); p.add_argument("--limit",type=int,default=0,help="0 means all manifest rows"); p.add_argument("--out",type=Path,default=Path("results/evaluation")); p.add_argument("--resume",action="store_true"); a=p.parse_args()
    with a.manifest.open(encoding="utf-8-sig",newline="") as f: rows=list(csv.DictReader(f))
    if a.limit: rows=rows[:a.limit]
    csvpath=a.out.with_suffix(".csv"); out=[]
    if a.resume and csvpath.exists():
        with csvpath.open(encoding="utf-8-sig",newline="") as f: out=list(csv.DictReader(f))
    done={r.get("stem") for r in out if r.get("status")=="success"}
    started=time.perf_counter(); warmed=False
    try:
        for i,row in enumerate(rows,1):
            stem=row.get("stem") or Path(row.get("noisy_path") or row.get("noisy","")).stem
            if stem in done: print(f"{i}/{len(rows)} already complete: {stem}",flush=True); continue
            noisy_path=row.get("noisy_path") or row.get("noisy"); clean_path=row.get("clean_path") or row.get("clean")
            item={"stem":stem,"file":noisy_path,"status":"failed"}
            try:
                if not noisy_path or not clean_path: raise ValueError("Manifest needs noisy_path and clean_path")
                if str(row.get("clean_noisy_sample_aligned","true")).lower() not in {"true","1"}: raise ValueError("clean/noisy WAV metadata is not aligned")
                reference=row.get("transcript","").strip()
                if not reference: raise ValueError("Reference transcript is missing or empty")
                noisy=load_audio(noisy_path,normalize=False); clean=load_audio(clean_path,normalize=False)
                if len(noisy.samples)!=len(clean.samples) or noisy.sample_rate!=clean.sample_rate: raise ValueError("Loaded clean/noisy signals do not align")
                enhanced,method=enhance(noisy.samples,noisy.sample_rate)
                if not warmed:
                    transcribe(noisy.samples,noisy.sample_rate,"en",a.model)
                    warmed=True
                base=transcribe(noisy.samples,noisy.sample_rate,"en",a.model)
                hyp=transcribe(enhanced,noisy.sample_rate,"en",a.model)
                base_latency=base["latency_seconds"]; enhanced_latency=hyp["latency_seconds"]
                item.update({"status":"success","language":"en","model":a.model,"beam_size":3,"enhancer":method,"reference":reference,"baseline_text":base["text"],"enhanced_text":hyp["text"],"baseline_latency_s":base_latency,"enhanced_latency_s":enhanced_latency,"baseline_rtf":base_latency/(len(noisy.samples)/noisy.sample_rate),"enhanced_rtf":enhanced_latency/(len(enhanced)/noisy.sample_rate),"baseline_wer":score(reference,base["text"])["wer"],"enhanced_wer":score(reference,hyp["text"])["wer"],"baseline_cer":score(reference,base["text"])["cer"],"enhanced_cer":score(reference,hyp["text"])["cer"]})
                item.update(paired_audio_metrics(clean.samples,noisy.samples,enhanced,noisy.sample_rate))
            except Exception as exc:
                item["error"]=f"{type(exc).__name__}: {exc}"
            out=[r for r in out if r.get("stem")!=stem]+[item]
            elapsed=time.perf_counter()-started
            save_reports(out,a.out,elapsed)
            print(f"{i}/{len(rows)} {item['status']}: {stem}"+(f" — {item['error']}" if item.get("error") else ""),flush=True)
    except KeyboardInterrupt:
        print("Interrupted. Completed sample rows are checkpointed; rerun with --resume.",flush=True)
    paths=save_reports(out,a.out,time.perf_counter()-started)
    print(f"Evaluated rows in report: {len(out)}; successful: {paths[4]['successful_samples']}; failed: {paths[4]['failed_samples']}",flush=True)
    print("Reports:",*[str(p.resolve()) for p in paths[:4]],sep="\n",flush=True)
if __name__=="__main__": main()
