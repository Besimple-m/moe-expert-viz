.PHONY: setup build model smoke test app data-setup data-scales gb10-setup gb10-smoke gb10-scale gb10-app gb10-llama-build

setup:
	bash scripts/bootstrap.sh

build:
	cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON
	cmake --build build --target moe-trace -j 6

model:
	HF_HOME="$(CURDIR)/.cache/huggingface" ./.venv/bin/python scripts/download_model.py

smoke:
	bash scripts/run_smoke.sh

test:
	./.venv/bin/python -m pytest

app:
	HOME="$(CURDIR)/.cache/home" XDG_CACHE_HOME="$(CURDIR)/.cache/xdg" STREAMLIT_BROWSER_GATHER_USAGE_STATS=false ./.venv/bin/python -m streamlit run app.py

data-setup:
	bash scripts/bootstrap_data.sh

data-scales:
	bash scripts/prepare_dataset_scales.sh

gb10-setup:
	bash scripts/bootstrap_gb10.sh

gb10-smoke:
	bash scripts/run_gb10_smoke.sh

gb10-scale:
	bash scripts/run_gb10_scale.sh "$(or $(SCALE),s120)"

gb10-app:
	HOME="$(CURDIR)/.cache/home" XDG_CACHE_HOME="$(CURDIR)/.cache/xdg" STREAMLIT_BROWSER_GATHER_USAGE_STATS=false ./.venv-gpu/bin/python -m streamlit run app.py

gb10-llama-build:
	cmake -S . -B build-gpu -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_NATIVE=ON
	cmake --build build-gpu --target moe-trace -j 16
