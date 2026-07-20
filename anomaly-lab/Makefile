PY = .venv/bin/python

.PHONY: all data test figures phase1 phase2 phase3 phase4 clean

all: test figures

data:
	mkdir -p data
	curl -sSL --retry 3 -o data/PantheonPlusSH0ES.dat \
	  "https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/main/Pantheon%2B_Data/4_DISTANCES_AND_COVAR/Pantheon%2BSH0ES.dat"
	curl -sSL --retry 3 -o data/PantheonPlusSH0ES_STATSYS.cov \
	  "https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/main/Pantheon%2B_Data/4_DISTANCES_AND_COVAR/Pantheon%2BSH0ES_STAT%2BSYS.cov"
	curl -sSL --retry 3 -o data/desi_dr2_bao_mean.txt \
	  "https://raw.githubusercontent.com/CobayaSampler/bao_data/master/desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_mean.txt"
	curl -sSL --retry 3 -o data/desi_dr2_bao_cov.txt \
	  "https://raw.githubusercontent.com/CobayaSampler/bao_data/master/desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_cov.txt"
	@test $$(wc -c < data/PantheonPlusSH0ES.dat) -eq 579283 || (echo "DAT byte count mismatch" && exit 1)
	@test $$(wc -c < data/PantheonPlusSH0ES_STATSYS.cov) -eq 33284960 || (echo "COV byte count mismatch" && exit 1)
	@test $$(wc -c < data/desi_dr2_bao_mean.txt) -eq 472 || (echo "BAO mean byte count mismatch" && exit 1)
	@test $$(wc -c < data/desi_dr2_bao_cov.txt) -eq 2547 || (echo "BAO cov byte count mismatch" && exit 1)
	@echo "data verified"

test:
	$(PY) -m pytest tests/ -q

phase1:
	$(PY) src/phase1.py

phase2:
	$(PY) src/phase2.py

phase3:
	$(PY) src/phase3.py

phase4:
	$(PY) src/phase4_curved_ledger.py

phase5:
	$(PY) src/phase5.py

phase6:
	$(PY) src/phase6.py

phase7:
	$(PY) src/phase7.py

phase8:
	$(PY) src/phase8.py

phase9:
	$(PY) src/phase9.py

phase10:
	$(PY) src/phase10.py

phase11:
	$(PY) src/phase11.py

phase12:
	$(PY) src/phase12.py

phase13:
	$(PY) src/phase13.py

phase14:
	$(PY) src/phase14.py

phase15:
	$(PY) src/phase15.py

figures: phase1 phase2 phase3 phase4 phase5 phase6 phase7 phase8 phase9 phase10 phase11 phase12 phase13 phase14 phase15

clean:
	rm -rf figures/*.png figures/*.csv
