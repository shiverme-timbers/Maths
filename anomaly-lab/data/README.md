# Data provenance

The raw files are not committed (33 MB covariance); fetch them with
`make data`, which verifies byte counts.

| file | bytes | source |
|---|---|---|
| `PantheonPlusSH0ES.dat` | 579,283 (1701 rows + header) | [PantheonPlusSH0ES/DataRelease](https://github.com/PantheonPlusSH0ES/DataRelease), `Pantheon+_Data/4_DISTANCES_AND_COVAR/Pantheon+SH0ES.dat` |
| `PantheonPlusSH0ES_STATSYS.cov` | 33,284,960 (first token 1701, then 1701^2 values row-major) | same release, `Pantheon+SH0ES_STAT+SYS.cov` |

The covariance has ASCII-truncation asymmetry of order 3e-8 mag^2; the
loader symmetrizes it and refuses anything larger than 1e-6.
