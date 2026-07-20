# Data provenance

The raw files are not committed (33 MB covariance); fetch them with
`make data`, which verifies byte counts.

| file | bytes | source |
|---|---|---|
| `PantheonPlusSH0ES.dat` | 579,283 (1701 rows + header) | [PantheonPlusSH0ES/DataRelease](https://github.com/PantheonPlusSH0ES/DataRelease), `Pantheon+_Data/4_DISTANCES_AND_COVAR/Pantheon+SH0ES.dat` |
| `PantheonPlusSH0ES_STATSYS.cov` | 33,284,960 (first token 1701, then 1701^2 values row-major) | same release, `Pantheon+SH0ES_STAT+SYS.cov` |
| `desi_dr2_bao_mean.txt` | 472 (13 measurements: z, value, quantity) | [CobayaSampler/bao_data](https://github.com/CobayaSampler/bao_data), `desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_mean.txt` (retrieved 2026-07-20; the official Cobaya-integrated DESI DR2 BAO likelihood release) |
| `desi_dr2_bao_cov.txt` | 2,547 (13×13 covariance) | same release, `desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_cov.txt` |

The Pantheon+ covariance has ASCII-truncation asymmetry of order
3e-8 mag^2; the loader symmetrizes it and refuses anything larger than
1e-6. The BAO files are committed (they are tiny) as well as fetched;
loader gates pin LRG1 DM/rd = 13.58758434, Lya DH/rd = 8.6315456748,
BGS DV/rd = 7.94167639 and the LRG1 DM–DH correlation −0.45, and the
flat-ΛCDM control fit reproduces the published DR2 BAO-alone
Ω_m = 0.2975 ± 0.0086.
