#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Redraw the README's images (docs/images) with the v2mesh and v2m of this checkout.
#
# usage: tools/readme_images.sh ANTS_DIR SIAMIZE_TPM COLIN27_LABELS [work dir]
#   ANTS_DIR        brain2mesh's c1..c5ANTS40-44Years_head.nii.gz
#   SIAMIZE_TPM     an 18-class probability map from siamize (.bnii)
#   COLIN27_LABELS  the Colin27 head's labels (.nii: 1 scalp 2 skull 3 CSF 4 GM 5 WM)
# Needs numpy, nibabel, matplotlib, Pillow and xvfb-run; V2MESH and V2M name other programs.
set -eu
[ $# -ge 3 ] || { sed -n '5,9s/^# \{0,1\}//p' "$0"; exit 2; }
here=$(cd "$(dirname "$0")/.." && pwd)
ants=$1 tpm=$2 colin=$3 w=${4:-$(mktemp -d)}
v2mesh=${V2MESH:-$here/build/v2mesh} v2m=${V2M:-$here/v2m/bin/v2m}
export V2MPLOT_MAX_GB=${V2MPLOT_MAX_GB:-20}
mkdir -p "$w"

python3 - "$ants" "$colin" "$w" << 'EOF'
import sys
import nibabel as nib
import numpy as np

ants, colin, w = sys.argv[1:]
c = [nib.load("%s/c%dANTS40-44Years_head.nii.gz" % (ants, k)) for k in (2, 1, 3, 4, 5)]
p = np.stack([i.get_fdata(dtype=np.float32) for i in c], 3)
nib.save(nib.Nifti1Image(p, c[0].affine), w + "/ants.nii")
v = np.asarray(nib.load(colin).dataobj).astype(np.uint8)
nib.save(nib.Nifti1Image(v[:, :, 115:116], np.eye(4)), w + "/slice.nii")
EOF

"$v2mesh" -i "$w/ants.nii" --size 6 --tpm-sigma 1 --gpu -o "$w/ants.jmsh"
"$v2mesh" -i "$tpm" --gpu -o "$w/tpm18.jmsh"
"$v2mesh" -i "$w/slice.nii" --size 3 -o "$w/s3.jmsh"
"$v2mesh" -i "$w/slice.nii" --size 1.5 -o "$w/s15.jmsh"
"$v2mesh" --shape gray2d --dim 160 --size 5 -o "$w/gray.jmsh"

python3 "$here/tools/v2mcut.py" "$w/ants.jmsh" "$w/ants_tpm_cut.png" --names WM,GM,CSF,skull,scalp \
    --title "Head model from the ANTS 40-44-year atlas"
python3 "$here/tools/v2mslice.py" "$w/tpm18.jmsh" "$w/tpm18_slices.png" --pos=-14,-10,5 \
    --zoom 0.25,0.75,0.42,0.76 --title "18-class siamize head model" \
    --names GM,WM,CSF,CSFv,cerGM,Thal,Pal,Put,Caud,Accu,Amyg,Hippo,Dura,vascular,skull,scalp,anomalies
python3 "$here/tools/v2m2d.py" "$w/trimesh_demo.png" "$w/s3.jmsh" "Colin27 slice, --size 3" \
    "$w/s15.jmsh" "Colin27 slice, --size 1.5" "$w/gray.jmsh" "gray-scale phantom"
# v2m: the labels cut open; the brain alone
xvfb-run -a "$v2m" "$colin" --clip 0,1,0,0.55,0,1 --shot-size 900x760 --screenshot "$w/v2m_a.png"
xvfb-run -a "$v2m" "$colin" --hide 1,2,3 --shot-size 900x760 --screenshot "$w/v2m_b.png"

python3 - "$w" "$here/docs/images" << 'EOF'
import sys
from PIL import Image

w, out = sys.argv[1:]
a, b = (Image.open("%s/v2m_%s.png" % (w, k)).convert("RGB") for k in "ab")
im = Image.new("RGB", (a.width + b.width, a.height))
im.paste(a, (0, 0))
im.paste(b, (a.width, 0))
im.save(w + "/v2m_volume.png")
for n in ("ants_tpm_cut", "tpm18_slices", "trimesh_demo", "v2m_volume"):  # 256 colours: a third of the size
    im = Image.open("%s/%s.png" % (w, n)).convert("RGB")
    if im.width > 2200:
        im = im.resize((2200, round(im.height * 2200 / im.width)), Image.LANCZOS)
    # (the widest spread of colours, then refined: near tissues' colours stay apart)
    im = im.quantize(256, method=Image.Quantize.MAXCOVERAGE, kmeans=2, dither=Image.Dither.NONE)
    im.save("%s/%s.png" % (out, n), optimize=True)
EOF
ls -l "$here/docs/images"
