"""Safely extract and validate the supplied English Valentini test archives."""
import argparse, csv, hashlib, io, re, wave, zipfile
from pathlib import Path, PurePosixPath

ARCHIVES={"clean":"clean_testset_wav.zip","noisy":"noisy_testset_wav.zip","transcripts":"testset_txt.zip"}
def safe_extract(archive: Path, destination: Path):
    destination=destination.resolve(); destination.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        bad=z.testzip()
        if bad: raise ValueError(f"Corrupt ZIP member {bad} in {archive.name}")
        for info in z.infolist():
            rel=PurePosixPath(info.filename)
            if rel.is_absolute() or ".." in rel.parts or not rel.parts: raise ValueError(f"Unsafe archive path: {info.filename}")
            if "__MACOSX" in rel.parts or rel.name.startswith("."): continue
            target=(destination/Path(*rel.parts)).resolve()
            if destination not in target.parents and target!=destination: raise ValueError(f"Archive path escapes dataset: {info.filename}")
            if info.is_dir(): target.mkdir(parents=True,exist_ok=True)
            else:
                target.parent.mkdir(parents=True,exist_ok=True)
                with z.open(info) as src,target.open("wb") as dst:
                    while chunk:=src.read(1024*1024): dst.write(chunk)

def files_by_stem(folder, suffix):
    d={}
    for path in folder.rglob(f"*{suffix}"):
        key=path.stem.lower()
        if key in d: raise ValueError(f"Duplicate {suffix} stem {key}: {d[key]} and {path}")
        d[key]=path
    return d

def wav_info(path):
    with wave.open(str(path),"rb") as w:
        return {"sample_rate":w.getframerate(),"channels":w.getnchannels(),"duration_seconds":w.getnframes()/w.getframerate(),"frames":w.getnframes(),"sample_width_bytes":w.getsampwidth()}

def transcript_text(path):
    raw=path.read_bytes()
    for enc in ("utf-8-sig","utf-8","cp1252"):
        try: return raw.decode(enc).strip()
        except UnicodeDecodeError: pass
    return raw.decode("utf-8",errors="replace").strip()

def validate(root: Path, manifest: Path):
    clean=files_by_stem(root/"clean",".wav"); noisy=files_by_stem(root/"noisy",".wav"); txt=files_by_stem(root/"transcripts",".txt")
    cs,ns,ts=set(clean),set(noisy),set(txt)
    rows=[]
    for stem in sorted(cs|ns|ts):
        c,n,t=clean.get(stem),noisy.get(stem),txt.get(stem)
        row={"stem":stem,"clean_path":str(c.resolve()) if c else "","noisy_path":str(n.resolve()) if n else "","transcript_path":str(t.resolve()) if t else "","clean_available":bool(c),"noisy_available":bool(n),"transcript_available":bool(t),"clean_noisy_match":bool(c and n)}
        for prefix,path in (("clean",c),("noisy",n)):
            if path:
                try:
                    inf=wav_info(path); row.update({f"{prefix}_{k}":v for k,v in inf.items()})
                except Exception as e: row[f"{prefix}_error"]=str(e)
        if c and n and "clean_frames" in row and "noisy_frames" in row:
            row["clean_noisy_sample_aligned"]=all(row[f"clean_{key}"]==row[f"noisy_{key}"] for key in ("sample_rate","channels","frames"))
        else: row["clean_noisy_sample_aligned"]=False
        if t:
            row["transcript"]=transcript_text(t)
            row["transcript_nonempty"]=bool(row["transcript"])
        rows.append(row)
    manifest.parent.mkdir(parents=True,exist_ok=True)
    fields=sorted({k for r in rows for k in r})
    with manifest.open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    pairs=cs&ns; allthree=pairs&ts
    print(f"clean WAV: {len(cs)}; noisy WAV: {len(ns)}; transcript TXT: {len(ts)}")
    print(f"clean/noisy paired by case-insensitive stem: {len(pairs)}; paired with transcript: {len(allthree)}")
    print(f"clean only: {sorted(cs-ns)[:10]}; noisy only: {sorted(ns-cs)[:10]}; audio without transcript: {sorted(pairs-ts)[:10]}; transcript without audio: {sorted(ts-(cs|ns))[:10]}")
    print(f"nonempty references: {sum(bool(r.get('transcript_nonempty')) for r in rows)}; paired audio metadata aligned (rate/channels/frames): {sum(bool(r.get('clean_noisy_sample_aligned')) for r in rows)}")
    if rows:
        print("sample:", rows[0])
        from collections import Counter
        for pfx in ("clean","noisy"):
            valid=[r for r in rows if f"{pfx}_sample_rate" in r]
            print(pfx,"rates",Counter(r[f"{pfx}_sample_rate"] for r in valid),"channels",Counter(r[f"{pfx}_channels"] for r in valid),"durations_s",(round(min(r[f"{pfx}_duration_seconds"] for r in valid),3),round(max(r[f"{pfx}_duration_seconds"] for r in valid),3)) if valid else None)
    print("manifest:",manifest.resolve())
    return rows

def main():
    p=argparse.ArgumentParser(); p.add_argument("--archives",type=Path,default=Path.home()/"Downloads"); p.add_argument("--root",type=Path,default=Path("dataset/official_test")); p.add_argument("--manifest",type=Path,default=Path("dataset/manifests/valentini_test_manifest.csv")); p.add_argument("--extract",action="store_true"); a=p.parse_args()
    if a.extract:
        for kind,name in ARCHIVES.items():
            archive=a.archives/name
            if not archive.is_file(): raise FileNotFoundError(archive)
            safe_extract(archive,a.root/kind)
    validate(a.root,a.manifest)
if __name__=="__main__": main()
