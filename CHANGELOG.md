# Changelog

## 0.6.0 (unreleased)

**Faster.** The Colin27 head at `--size 4` (5.3 M elements) takes about half the
time of 0.5.0: 16.8 s then, 8.3 s now, on a TITAN V and a Ryzen 7 9800X3D.

- The repair rounds redo only the tets that changed, and find the place of their
  new nodes in parallel.
- The optimiser's smoothing, the tet labels and the edge checks run on the GPU.
- The GPU Delaunay decides its sign tests in single precision first, and in
  double only when that is not certain. It is still exact.
- The GPU Delaunay's result is loaded and finished in parallel.
- The relaxation kernels compile in about 2 s instead of 15 s the first time.

**The same mesh everywhere.** A GPU of any brand, the CPU, any number of threads,
Linux, macOS and Windows: the same input and options now give the same mesh, byte
for byte. Until now the GPU's mesh differed a little from the CPU's, and Linux's
from macOS's. The meshes also differ a little from 0.5.0's, with similar quality.

**Fixed**

- `--inflate` gave a slightly different surface at every run.
- v2m: label volumes are drawn with surface lighting; each label was one flat colour.
- The GPU path works on AMD GPUs and on `pocl`. The kernels did not build there
  (`undefined hidden symbol`), and 0.5.0 ran on the CPU instead. The Radeon VII
  and RX 5700 XT tested give the same meshes as the NVIDIA cards, byte for byte.
- On a GPU without double precision (Intel Arc), one line says that the Delaunay
  runs on the CPU, not hundreds of compiler errors. An Arc A770 gives the same
  meshes too.
- Apple GPUs: the relaxation could hang for good, or give a wrong, changing mesh.
  Their driver does not keep buffer fills and copies in order with the kernels;
  v2mesh does without them there.
- Smoothing: a node whose neighbours used all 64 tracked colours could be moved
  at the same time as one of them.
- Thin layers: exact distances and layer thickness when sizing the elements.
- jdai 0.2.3: small malformed input files can no longer ask for gigabytes of
  memory, and errors thrown in 64-bit MinGW builds no longer corrupt the caller's
  numbers.

**Documentation**

- The README lists the devices tested, and describes `--inflate`, `--mode
  convert`, `--tpm-pair` and `--tpm-gap`.
- What makes a mesh reproducible.
- New images and timings, made with this version (`tools/readme_images.sh`), and
  where to download the programs.

## 0.5.0 (2026-12-18)

The first release on PyPI.
