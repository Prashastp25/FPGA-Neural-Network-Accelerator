# FPGA CNN Accelerator + Compiler — README

**Project:** Efficient FPGA-Based Accelerator for Convolutional Neural Networks (with compiler)
**Author:** Prashast Pandey
**Status:** Proof-of-concept / Simulation-focused

---

> A complete end-to-end system that compiles small CNN topologies (ONNX) into FPGA-ready configurations and runs inference on a parametrizable Verilog accelerator. Includes a lightweight compiler/translator, Python simulation harness, and demonstration testbenches.

---

## Table of Contents

* [Overview](#overview)
* [Highlights / Key Features](#highlights--key-features)
* [Architecture](#architecture)
* [Repository Structure](#repository-structure)
* [Getting Started (Quickstart)](#getting-started-quickstart)
* [Build & Run (detailed)](#build--run-detailed)
* [How the Compiler Works](#how-the-compiler-works)
* [Testing & Verification](#testing--verification)
* [Benchmark & Results](#benchmark--results)
* [Roadmap / Future Work](#roadmap--future-work)
* [Credits & License](#credits--license)
* [Contact](#contact)

---

## Overview

This project provides:

1. A parametrizable Verilog accelerator (`accelerator.v`, `convolver.v`, `quantizer.v`, `relu.v`, `pooler.v`) that supports pipelined convolution, activation and pooling stages with quantization options.
2. A simple compiler (`compiler/`) that ingests an ONNX-like layer description and emits configuration files + Verilog wrappers to map the CNN onto the accelerator.
3. A Python simulation harness (`sim/`) that ties PyTorch/NumPy models to the Verilog testbench (via PyVerilator / Verilator-style flow) to produce bit-accurate comparisons.
4. Demo scripts and testbenches to reproduce simulation waveforms and performance numbers.

This is intended to demonstrate the software + hardware workflow: model → compiler → FPGA accelerator → verify.

---

## Highlights / Key Features

* **End-to-end toolchain**: Convert a small CNN (conv → relu → pool) into accelerator configs automatically.
* **Quantization support**: Fixed-point quantization stage to trade off accuracy for area/power.
* **Pipelined parallel MACs**: High-throughput convolution core with line/window buffers.
* **Simulation-first**: Bit-accurate verification using Verilator + Python test harness.
* **Reproducible benchmarks**: Scripts to measure cycles, latency, and resource estimates (from synthesis reports).

---

## Architecture

```
[Model (ONNX/JSON)]  -->  [Compiler (Python)]  -->  [Generated Config + Wrappers]
                                                 |
                                                 v
                                         [Verilog Accelerator]
                                                 |
                                                 v
                                        [Verilator Simulation]
                                                 |
                                                 v
                                         [Verifier (Python)]
```

* Compiler maps layers to accelerator ops and generates:

  * parameter headers
  * weight/activation initialization files
  * a Verilog top wrapper that instantiates `accelerator.v` with the correct config
* The Python harness drives test vectors, collects outputs, compares to NumPy/PyTorch reference.

---

## Repository Structure

```
/ (root)
├─ accelerator/                # Verilog RTL
│  ├─ accelerator.v
│  ├─ convolver.v
│  ├─ relu.v
│  ├─ pooler.v
│  ├─ quantizer.v
│  └─ accelerator_tb.v
├─ compiler/                   # Compiler + mappers
│  ├─ onnx_parser.py
│  ├─ mapper.py
│  └─ emit_verilog.py
├─ sim/                        # Simulation harness
│  ├─ run_verilator.py
│  ├─ test_vectors/
│  └─ verify.py
├─ docs/
│  ├─ slides.pdf
│  └─ poster.pdf
├─ synth_reports/              # sample synthesis / timing / util reports
├─ demo/                       # demo video, gifs (placeholders)
├─ tools/
│  └─ quant_tools.py
├─ benchmarks/
│  └─ run_bench.sh
├─ README.md                   # <-- you are here
└─ LICENSE
```

---

## Getting Started (Quickstart)

### Prerequisites

* Python 3.8+
* Verilator (for simulation) — optional if you only want to read docs
* Vivado (for synth) — only required if you want to synthesize on Xilinx devices
* NumPy, PyTorch (optional, for reference model)
* make, gcc, pip

### Quick demo (simulation only)

```bash
# 1. Install Python deps
pip install -r compiler/requirements.txt

# 2. Generate Verilog wrapper & test vectors from sample model
python compiler/onnx_parser.py --model models/sample_cnn.onnx --out build/

# 3. Run Verilator-based simulation (produces waveform + output log)
python sim/run_verilator.py --top build/top_wrapper.v --tb accelerator/accelerator_tb.v

# 4. Verify outputs against NumPy reference
python sim/verify.py --ref sim/test_vectors/ref_outputs.npy --sim sim/test_vectors/sim_outputs.npy
```

If everything is correct, the verifier prints:

```
✅ Bit-accurate match within quantization tolerance.
```

---

## Build & Run (detailed)

### 1) Compile a model

* Place a small CNN export (ONNX) into `models/` (example provided `models/sample_cnn.onnx`)
* Run the compiler:

```bash
python compiler/onnx_parser.py --model models/sample_cnn.onnx --out build/
```

This creates:

* `build/top_wrapper.v` — a top-level Verilog file wired to the accelerator
* `build/weights.mem` — weight initialization memory files
* `build/config.json` — mapping & scheduling metadata

### 2) Simulate with Verilator

* Install Verilator and required Python packages
* Run the provided script:

```bash
python sim/run_verilator.py --top build/top_wrapper.v --tb accelerator/accelerator_tb.v
```

This will:

* compile the Verilog with Verilator
* run the simulation
* dump waveforms (`build/waveform.vcd`) and outputs (`build/sim_outputs.npy`)

### 3) Reference (NumPy/PyTorch)

* Produce reference outputs via the Python model:

```bash
python sim/gen_reference.py --model models/sample_cnn.onnx --out build/ref_outputs.npy
```

### 4) Verify

```bash
python sim/verify.py --ref build/ref_outputs.npy --sim build/sim_outputs.npy
```

---

## How the Compiler Works (high-level)

1. **Parse** ONNX graph to canonical layer list (conv/relu/pool/reshape).
2. **Quantize** weights & activations according to a user-specified bit-width.
3. **Tile & schedule** convolution to match accelerator MAC array geometry.
4. **Emit**:

   * Verilog parameter file (defines MAC width, parallelism)
   * Memory initializer files for weights
   * Top-level wrapper that sequences operations via `en`/`pool_type` control signals

The compiler is intentionally simple — designed for small networks (suitable for edge inference demos). Extensions to handle complex graphs (depthwise conv, batchnorm fusion, large models) are planned.

---

## Testing & Verification

* `accelerator_tb.v` includes a pseudo-random test vector generator (LFSR) and deterministic test cases (zero, full-scale, identity).
* `sim/verify.py` computes:

  * bitwise/quantization-tolerant equality
  * cycle counts and latency numbers
* Waveforms are dumped to `build/waveform.vcd` for visual inspection.

---

## Benchmark & Results (example)

> **Platform:** Vivado 2020.2, target: ZedBoard (xc7z020clg484-1) — *simulation-only; no physical hardware tested.*

* **Clock frequency (simulated):** 100 MHz
* **RTL resource estimates (example small config):**

  * Slice LUTs: ~29 (0.05%)
  * Slice Registers: ~32 (0.03%)
  * Block RAM: 0
  * DSP: 0
* **Estimated on-chip power (post-route):** 0.105 W (model estimate)
* **Latency:** Depends on layer dims and tiling — measured by `benchmarks/run_bench.sh`

> Note: numbers above are for the small proof-of-concept configuration. Real accelerators use DSPs and BRAMs for better efficiency; this design focuses on modular clarity and verification.

---

## Roadmap / Future Work

* Support for larger conv kernels, depthwise separable convs.
* DSP/BRAM-backed implementation for real-board synthesis and lower latency.
* A richer compiler optimizer: layer fusion, scheduling heuristics, packing into DSP tiles.
* A web-based visualization tool for activations and quantization error.
* Dockerized simulation environment and CI integration for automated verification.

---

## Demo & Artifacts

* **Demo Video:** `demo/demo.mp4` *(add your recorded demo here)*
* **Slides / Poster:** `docs/slides.pdf`, `docs/poster.pdf`
* **Synthesis & Timing Reports:** `synth_reports/` (sample outputs)

---

## Contributing

This repo is intentionally set as a personal portfolio project. If you want to contribute:

1. Fork the repo.
2. Open a PR with a clear description of the feature or bug fix.
3. Include tests for any new functionality, and update the docs.

---

## License

MIT License — see `LICENSE` for details.

---
