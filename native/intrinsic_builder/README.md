> CIPC release: use the portable build commands in the repository README (`build/intrinsic`, bundled `third_party` dependencies). Absolute paths below are historical experiment records.

# Intrinsic hierarchy preprocessing adapter

This separate command-line executable calls the public implementation of
**Surface Multigrid via Intrinsic Prolongation**, Liu, Zhang, Ben-Chen and
Jacobson (2021), which is the intrinsic mapping work referenced by PSQ.

- Source: https://github.com/HTDerekLiu/surface_multigrid_code
- Pinned commit: `adc49abe10a97200a3a5735bd370e98560091a37`
- Its libigl submodule: `70d2abaa53616af35c7857bf8f52c8a234f150ff`
- Eigen: 3.4.0.
- Original license: GPL-3.0, preserved in `external/surface_multigrid_code/LICENSE`.
- This linked adapter is marked GPL-3.0-or-later. No project-wide license for
  unrelated source files or the shirt assets is implied.

We add a headless exporter and a probabilistic quadric adapter, retaining joint
self-parameterization and the exported intrinsic barycentric maps and containing
coarse triangle indices. These maps are not nearest-point interpolation.
`SSP_qslim_probabilistic.cpp` is an adapted copy of the author's GPL source;
the external checkout remains unchanged. The linked target uses this copy in
place of the original `SSP_qslim.cpp`.

The current adapter also preserves polygonal material boundaries. Mixed
interior/boundary collapses keep the original boundary point; straight boundary
edges use a segment-constrained quadric optimum; corners remain fixed and
interior chords joining boundary vertices are rejected. `joint_lscm_planar.cpp`
uses a shared physical plane frame for coplanar patches and checks coverage and
orientation, retaining the upstream triangle-quality gates. Curved patches
still use the upstream joint LSCM. `query_fine_to_coarse_checked.cpp` rejects
out-of-domain queries instead of clipping substantial negative weights.
All local overrides leave the external checkout unchanged.

Python preprocessing separately checks `U @ coarse_rest == fine_rest` for
planar input, including composed maps. PSQ offset recovery is not a substitute
for this check. Rebuild the default executable before creating new assets;
historical assets and binaries are not migrated automatically.

The default metric adds uncertainty to each classical face plane using
[Trettner and Kobbelt's reference implementation](https://github.com/Philip-Trettner/probabilistic-quadrics).
Its MIT license is retained in `external/probabilistic-quadrics-master`.
The downloaded branch archive is identified by the reference header SHA-256
`3e80a263705920b6900bda815887119fa989ada04fe14991127d7bd073a9365c`,
not an asserted pinned Git commit. Classical boundary terms and the original
small regularization remain. Normal standard deviation defaults to 0.01 and
position standard deviation to 0.01 times mean triangle edge length. These are
explicit local settings, not recovered author scene parameters. Use
`--quadric ordinary` for the historical metric.

For displacement-controlled plate experiments, `--lock-boundary` forbids
collapses incident on any original boundary vertex. This optional mode retains
the boundary polygon and vertex positions (up to OBJ serialization precision),
but can prevent reaching aggressive target counts. It is off by default and
requires a rebuilt executable. The plate demo uses a separate binary under
`output/intrinsic_plate_build`, leaving historical binaries unchanged.

The Python solver uses the exported hierarchy and implements PSQ's nonlinear
normal/tangent offsets separately. The original finest topology is retained.
The executable exports reversible patch histories in `expansion_N.json`.
Python preparation validates their full oriented topology/rest reconstruction,
then saves `expansion_i_j.json` and dependency-color statistics with the assets.
The runtime CPU safe expansion lives in `progressive/safe_expansion.py`; see
[`docs/SAFE_EXPANSION.md`](../../docs/SAFE_EXPANSION.md) for scope and validation.

Example Windows build after fetching the pinned source and libigl submodule:

```powershell
cmake -S native/intrinsic_builder -B output/intrinsic_planar_fix_build -G "Visual Studio 17 2022" "-DIGL_ROOT=C:/Users/zuotian/Desktop/zengruotian/progressive_dynamics/external/libigl-70d2abaa53616af35c7857bf8f52c8a234f150ff"
cmake --build output/intrinsic_planar_fix_build --config Release --parallel 4
output/intrinsic_planar_fix_build/Release/intrinsic_builder.exe --self-test
.venv/Scripts/python.exe -m progressive.prepare_intrinsic --targets 1000 --quadric probabilistic --contact-clearance 0.0002 --output output/my_intrinsic_assets
.venv/Scripts/python.exe -m unittest tests.test_intrinsic_planar -v
```

The explicit libigl directory above is the archive for the same pinned commit,
downloaded from GitHub codeload after the submodule network fetch failed.
If the submodule is populated, omit `IGL_ROOT` to use it instead. Adjust absolute
paths for another checkout. CMake uses `external/eigen-3.4.0` by default.

The current probabilistic two-level shirt (`output/shirt_paper_2level`) has
533/4090 vertices and 1000/8000 faces, nonzero PSQ offsets, unchanged finest
topology, and passes rest self-intersection and 0.2 mm clearance checks.
Historical ordinary mode produced a 534/4090 hierarchy. New boundary constraints
can change mesh counts and weights; historical results do not certify a new build.

The probabilistic three-level attempt (`output/shirt_paper_3level`) has no rest
self-intersections but its middle layer has only 0.017519 mm clearance, below
0.2 mm. It is explicitly marked infeasible. The historical ordinary three-level
attempt had actual intersections. These are distinct failure conditions.
Inspect BOTH `nonintersecting_rest_hierarchy` and
`thickness_feasible_rest_hierarchy`. Per-level null
`minimum_distance_below_clearance_m` means no pair inside the checked clearance,
not a global infinite distance. Preprocessing reports these failures without
repairing them; simulation additionally preflights cloth and obstacle geometry
at every level before stepping any level.

Inputs and outputs are local files. Nothing is uploaded or published.
