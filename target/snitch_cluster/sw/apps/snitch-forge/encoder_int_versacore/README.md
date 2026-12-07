# Integer transformer encoder on FlexiGen

The program runs one encoder layer with four attention heads, batch size one, full-range int8 inputs and int32 accumulators. The full workload takes **12,318 cycles** from input DMA through output DMA on the Verilated cluster. Both supported sizes matched the NumPy reference byte for byte with seeds 42 and 753.

## Mapping

The cluster has two RV32IMA harts, one output-stationary VersaCore and 128 KiB of TCDM in 32 banks of 64 bits. Hart 0 submits matrix jobs. Hart 1 controls the bulk DMA and the xDMA reader extensions. All ten steps of the layer run on the datapaths. [Cluster configuration](../../../../cfg/snax_versacore_encoder_cluster.hjson) · [RISC-V program](src/encoder_int_versacore.c)

The same 512 signed int8 MACs support two spatial shapes. Hart 0 writes the shape ID to `VC_ARRAY_SHAPE` and sets the corresponding streamer channel masks, tile counts and strides. Each active A or B channel gathers eight adjacent reduction elements from one row. Both shapes produce 64 int32 sums, so each output tile occupies four 512-bit beats before requantization and one beat after it.

| Shape ID | Mᵤ × Kᵤ × Nᵤ | Active A / B channels | Output tile |
| --- | --- | --- | --- |
| 0 | 8 × 8 × 8 | 8 / 8 | 8 rows × 8 columns |
| 1 | 4 × 8 × 16 | 4 / 16 | 4 rows × 16 columns |

| Workload steps | Hardware and arithmetic |
| --- | --- |
| 1–2. Q, K, V and scores | VersaCore projects Q and K and computes V transposed as Wv Xᵀ. Two existing D-writer rescale stages implement the signed floor shift and clamp. |
| 3–5. Row max, exponentials and reciprocal | The xDMA softmax reader takes one row, computes E and its sum c, then divides 2²³ by c. It emits the exponent planes and the row statistics. |
| 6–7. E V and normalization | Each head uses two signed int8 GEMMs with E split into lo = E mod 128 and hi = E >> 7. The xDMA normalization reader forms U = Ulo + 128 Uhi, multiplies by the row reciprocal, shifts by 23 and writes the head's columns of O. |
| 8 and 10. Output and FF2 projections with residuals | The C reader expands the int8 skip tile to int32 and shifts it left by the projection shift. Adding it to the accumulator gives exactly floor(dot / 2ˢ) + skip at the D writer, including for negative sums. Saturation follows the addition. |
| 9. FF1 and ReLU | VersaCore computes the product. The D writer shifts by 10 and clamps to [0, 127]. |

The softmax adapts the range reduction, polynomial exponential and restoring division from PR 544 to the encoder's constants and Q23 reciprocal. Keeping E until after E V preserves the specified rounding order. E is at most 686, so both exponent planes fit nonnegative signed int8. Splitting E V gives 18 physical array jobs for the layer's 14 logical matrix products. [PR 544](https://github.com/KULeuven-MICAS/snax_cluster/pull/544) · [Softmax RTL](../../../../../../hw/chisel/src/main/scala/snax/DataPathExtension/EncoderSoftmax.scala) · [Normalization RTL](../../../../../../hw/chisel/src/main/scala/snax/DataPathExtension/EncoderNormalize.scala) · [Residual RTL](../../../../../../hw/chisel/src/main/scala/snax/DataPathExtension/EncoderResidual.scala)

X and the six weights start in simulated external memory (L2) in the workload's row-major layout. Y ends in L2 in token order. At full size the DMA reads 51,200 bytes and writes 2,048 bytes. Internally, G and W2 have an extra 8 bytes per row so the eight FF2 row reads reach different TCDM banks. Each attention row has a 264-byte record holding both E planes, the reciprocal and sum, and both partial products. The tensor workspace occupies 110,336 bytes at full size and 19,520 bytes at check size. The harness timing records and Snitch runtime use additional TCDM space.

## RTL results

The default instrumented ELF reads the hart 0 cycle counter. The total includes descriptor setup, synchronization, accelerator execution and the two DMA sections. Boot, reference comparison and reporting fall outside that interval. Individual step timers sit inside the run section.

| Measured interval | Full (32,64,4,256) | Check (8,32,4,64) |
| --- | ---: | ---: |
| DMA in | 913 | 226 |
| Q, K, V projections | 1,456 | 518 |
| Scores, four heads | 735 | 461 |
| Row max, exp, sum and reciprocal | 3,310 | 710 |
| E V, both planes | 1,507 | 892 |
| Recombine, normalize and scatter | 844 | 238 |
| Output projection and residual | 452 | 135 |
| FF1 and ReLU | 1,392 | 144 |
| FF2 and residual | 1,488 | 160 |
| **Run section including orchestration** | **11,350** | **3,430** |
| DMA out | 55 | 44 |
| **DMA in through DMA out** | **12,318** | **3,700** |
| Mismatching Y bytes, each tested seed | 0 / 2,048 | 0 / 256 |

At the workload's **400 MHz** comparison frequency, these counts correspond to **30.795 µs** and **9.250 µs**. Timing closure at 400 MHz, logic and SRAM area, and dynamic and leakage energy per layer have not been measured. A comparable physical result requires a Nangate45 synthesis run with memory macro bindings and power analysis over the DMA-in through DMA-out interval.

## Reproduce

From the repository root in the SNAX development environment, with the submodules initialized, run the following for the full size and seed 42. The first target generates the cluster-specific streamer and xDMA CSR headers.

```sh
cd target/snitch_cluster
cfg=cfg/snax_versacore_encoder_cluster.hjson
app=sw/apps/snitch-forge/encoder_int_versacore
make CFG_OVERRIDE="$cfg" rtl-gen
make CFG_OVERRIDE="$cfg" VLT_HIER_CFG=vlt/versacore_hier.vlt bin/snitch_cluster.vlt -j16
make CFG_OVERRIDE="$cfg" sw -j12
mkdir -p logs
bin/snitch_cluster.vlt --disable-tracing "$app/build/encoder_int_versacore.elf"
```

The same RTL runs the check size. The app rebuilds its inputs and golden output when any dimension or the seed changes. A passing run prints `snitch-forge errors: 0` and exits with status zero. [Data generator and reference](data/datagen.py)

```sh
make -C "$app" CFG_OVERRIDE="$cfg" L=8 D=32 F=64 SEED=753
bin/snitch_cluster.vlt --disable-tracing "$app/build/encoder_int_versacore.elf"
```

The Chisel unit tests cover the row arithmetic, signed residual expansion and ready/valid backpressure. Run them from `hw/chisel` with `sbt 'testOnly snax.DataPathExtension.Encoder*Tester'`.
