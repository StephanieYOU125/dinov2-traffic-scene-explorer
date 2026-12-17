#!/usr/bin/env python3
"""Select equally spaced frames per source-video filename prefix; default to symlinks."""
from pathlib import Path
from collections import defaultdict
import argparse, shutil
import numpy as np
p=argparse.ArgumentParser(description=__doc__); p.add_argument('--source',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--per-video',type=int,default=20); p.add_argument('--copy',action='store_true'); a=p.parse_args()
groups=defaultdict(list)
for f in sorted(a.source.glob('*.jpg')):
 if not f.name.startswith('.'): groups[f.stem.rsplit('_',1)[0]].append(f.resolve())
if not groups: raise SystemExit('No source images found. Check source directory.')
if a.per_video<1: raise SystemExit('per-video must be positive')
a.output.mkdir(parents=True,exist_ok=True)
for name,files in sorted(groups.items()):
 n=min(a.per_video,len(files))
 for i in np.linspace(0,len(files)-1,n).round().astype(int):
  src=files[i]; dst=a.output/src.name
  if dst.exists() or dst.is_symlink(): continue
  if a.copy: shutil.copy2(src,dst)
  else: dst.symlink_to(src)
 print(name,n)
