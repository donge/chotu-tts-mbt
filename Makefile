MOON ?= moon
WASM_OPT ?= $(shell if [ -x "$(CURDIR)/.tools/binaryen-version_134.a/bin/wasm-opt" ]; then echo "$(CURDIR)/.tools/binaryen-version_134.a/bin/wasm-opt"; elif [ -x "$(CURDIR)/../chotu-tts-nano/.tools/binaryen-version_134.a/bin/wasm-opt" ]; then echo "$(CURDIR)/../chotu-tts-nano/.tools/binaryen-version_134.a/bin/wasm-opt"; else echo wasm-opt; fi)
PYTHON ?= $(shell if [ -x "$(CURDIR)/.venv/bin/python" ]; then echo "$(CURDIR)/.venv/bin/python"; elif [ -x "$(CURDIR)/../chotu-tts-nano/.venv/bin/python" ]; then echo "$(CURDIR)/../chotu-tts-nano/.venv/bin/python"; else echo python3; fi)

WASM_BUILD = _build/wasm/release/build/src/src.wasm
WASM_OUT = demo/vendor/chotu_tts_core_bg.wasm
GLUE_SRC = glue/chotu_tts_core.js
GLUE_OUT = demo/vendor/chotu_tts_core.js

.PHONY: all wasm size serve clean

all: wasm

# Build MoonBit -> wasm (ReleaseSmall), then shrink with Binaryen and install into demo/.
wasm:
	$(MOON) build --target wasm --release
	$(WASM_OPT) -Oz --enable-simd --enable-bulk-memory \
		--enable-nontrapping-float-to-int --enable-sign-ext --enable-multivalue \
		--strip-debug --strip-producers \
		$(WASM_BUILD) -o $(WASM_OUT).tmp && mv $(WASM_OUT).tmp $(WASM_OUT)
	cp $(GLUE_SRC) $(GLUE_OUT)

size:
	$(PYTHON) scripts/size_report.py

serve:
	python3 -m http.server 8787 --directory demo

clean:
	rm -rf _build target
