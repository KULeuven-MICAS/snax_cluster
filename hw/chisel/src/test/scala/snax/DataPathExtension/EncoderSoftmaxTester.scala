// Copyright 2026 KU Leuven.
// Solderpad Hardware License, Version 0.51, see LICENSE for details.
// SPDX-License-Identifier: SHL-0.51

package snax.DataPathExtension

import scala.util.Random

import chisel3._
import chiseltest._
import org.scalatest.flatspec.AnyFlatSpec

class EncoderSoftmaxTester extends AnyFlatSpec with ChiselScalatestTester {
  private def bytes(values: Seq[Int]): BigInt =
    values.reverse.foldLeft(BigInt(0))((bits, value) => (bits << 8) | (value & 255))

  private def expected(row: Seq[Int]): Seq[BigInt] = {
    val max    = row.max
    val e      = row.map { score =>
      val z = (max - score) / 11
      val p = score - max + 11 * z
      ((p + 21) * (p + 21) + 245) >> z
    }
    val sum    = e.sum
    val planes = e.map(_ & 127).padTo(32, 0) ++ e.map(_ >> 7).padTo(32, 0)
    Seq(bytes(planes), (BigInt(sum) << 32) | ((1 << 23) / sum))
  }

  for {
    lanes <- Seq(8, 16, 32)
    bits  <- Seq(1, 2)
  } {
    "EncoderSoftmax" should s"emit exact rows across stalls and restarts with $lanes exp lanes and $bits quotient bits" in {
      test(new EncoderSoftmax(lanes, bits)(new HasEncoderSoftmax().extensionParam))
        .withAnnotations(Seq(VerilatorBackendAnnotation)) { dut =>
          val rng = new Random(544)
          dut.io.enable_i.poke(true.B)
          for (length <- Seq(32, 8, 32)) {
            // Include all 256 signed score distances (exact multiples of 11 included), ties and both extremes.
            val distances =
              (0 to 255).grouped(length - 1).map(group => (Seq(127) ++ group.map(127 - _)).padTo(length, 127))
            val rows      = Seq(Seq.fill(length)(-128), Seq.fill(length)(127), Seq.fill(length - 1)(-128) :+ 127) ++
              distances.toSeq ++ Seq.fill(10)(Seq.fill(length)(rng.nextInt(256) - 128))
            val inputs    = rows.map(row => bytes(row ++ Seq.fill(64 - length)(127)))
            val outputs   = rows.flatMap(expected)

            dut.io.csr_i(0).poke(length.U)
            dut.io.data_i.valid.poke(false.B)
            dut.io.data_o.ready.poke(false.B)
            dut.io.start_i.poke(true.B)
            dut.clock.step()
            dut.io.start_i.poke(false.B)

            var sent             = 0
            var received         = 0
            var offering         = false
            var cycles           = 0
            var firstInputCycle  = -1
            val firstBeatLatency = 1 + 2 * ((length + lanes - 1) / lanes) + 14 / bits
            while (received < outputs.length && cycles < rows.length * 100) {
              offering = sent < inputs.length && (offering || rng.nextBoolean())
              dut.io.data_i.valid.poke(offering.B)
              if (offering) dut.io.data_i.bits.poke(inputs(sent).U)
              val ready = rng.nextBoolean()
              dut.io.data_o.ready.poke(ready.B)
              if (firstInputCycle >= 0 && received == 0) {
                dut.io.data_o.valid.expect((cycles >= firstInputCycle + firstBeatLatency).B)
              }
              if (dut.io.data_o.valid.peekBoolean()) {
                dut.io.data_o.bits.expect(outputs(received).U)
                if (ready) received += 1
              }
              if (offering        && dut.io.data_i.ready.peekBoolean()) {
                if (sent == 0) firstInputCycle = cycles
                sent += 1
                offering                       = false
              }
              dut.clock.step()
              cycles += 1
            }
            assert(
              sent == rows.length            && received == outputs.length,
              s"stalled after $sent inputs and $received outputs"
            )
            dut.io.data_i.valid.poke(false.B)
            dut.io.busy_o.expect(false.B)
          }
        }
    }
  }
}
