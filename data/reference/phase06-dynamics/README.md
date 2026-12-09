# Phase 06 dynamics reference assets (acquisition recipe)

`manifest.json` records the exact external reference files that the Phase 06 dynamics work was frozen against: the JPL/NAIF DE440s
planetary kernel, the DE440 GM table, the DE440 test-point file, and the IERS/USNO Earth-orientation and leap-second tables.

**The bytes are not distributed in this tree.** No code or test in it reads them. Their terms differ by source (see
`THIRD_PARTY_NOTICES.md`; the IERS Bulletin B file is pending confirmation from IERS), and the files are re-obtainable, so this directory
carries a recipe instead. The Git history of the revision 9 to 11 research branches still contains the files.

To reacquire a file, download it from its source URL and check the SHA-256 against the manifest. Time-dependent tables (`bulb.dat`,
`tai-utc.dat`) are re-issued by their providers: a current download will normally differ from the frozen copy, and only the frozen copy
reproduces the recorded Phase 06 numbers.

| File | Source | Bytes | SHA-256 (frozen copy) | Retrieved (UTC) |
|---|---|---|---|---|
| `gm_de440.tpc` | https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/gm_de440.tpc | 12,406 | `924ddf4fb9ead9fe8a1aa55780bcabde40b09d00065d58226e24b68d8092f140` | Sat, 14 Nov 2026 10:27:26 GMT |
| `bulb.dat` | https://maia.usno.navy.mil/ser7/bulb.dat | 18,425 | `a3f778764ebff369035a98f20c99f293f9da83ce3eb27617582e25bf87787341` | Sat, 14 Nov 2026 10:27:27 GMT |
| `tai-utc.dat` | https://maia.usno.navy.mil/ser7/tai-utc.dat | 3,321 | `3524e1ae34d67e858873a89e59983bbc5bd100221da898e796c1b36036a310c3` | Sat, 14 Nov 2026 10:27:27 GMT |
| `de440s.bsp` | https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de440s.bsp | 32,726,016 | `c1c7feeab882263fc493a9d5a5b2ddd71b54826cdf65d8d17a76126b260a49f2` | Sat, 14 Nov 2026 10:27:25 GMT |
| `testpo.440` | https://ssd.jpl.nasa.gov/ftp/eph/planets/ascii/de440/testpo.440 | 858,238 | `45084a7f406b8e41032e7d99dd8042d4df97a9f752a68c06d1a27af16693429f` | Sat, 14 Nov 2026 10:27:26 GMT |

```bash
mkdir -p data/reference/phase06-dynamics/raw && cd data/reference/phase06-dynamics/raw
curl -fLO https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de440s.bsp
sha256sum de440s.bsp   # compare with the table above
```
