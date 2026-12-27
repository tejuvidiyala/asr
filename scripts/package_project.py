"""Create a distributable ZIP of the project, validated data, and reports."""
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/"Robust_Multilingual_Speech_Recognition_Project.zip"
SKIP_DIRS={".git",".venv","__pycache__",".pytest_cache"}

def main():
    files=[]
    for path in ROOT.rglob("*"):
        rel=path.relative_to(ROOT)
        if any(part in SKIP_DIRS for part in rel.parts): continue
        if not path.is_file() or path==DEST: continue
        files.append(path)
    with zipfile.ZipFile(DEST,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as archive:
        for path in sorted(files):
            archive.write(path,Path(ROOT.name)/path.relative_to(ROOT))
    with zipfile.ZipFile(DEST,"r") as archive:
        bad=archive.testzip()
        if bad: raise RuntimeError(f"ZIP validation failed at {bad}")
    print(f"Created {DEST} with {len(files)} files ({DEST.stat().st_size:,} bytes)")

if __name__=="__main__": main()
