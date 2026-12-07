// Copyright 2026 KU Leuven.
// Solderpad Hardware License, Version 0.51, see LICENSE for details.
// SPDX-License-Identifier: SHL-0.51

package snax.DataPathExtension

import scala.util.Random

import chisel3._
import chiseltest._
import org.scalatest.flatspec.AnyFlatSpec

class EncoderNormalizeTester extends AnyFlatSpec with ChiselScalatestTester {
  private def pack(values: Seq[Int], bits: Int): BigInt = {
    val mask = (BigInt(1) << bits) - 1
    values.reverse.foldLeft(BigInt(0))((out, value) => (out << bits) | (BigInt(value) & mask))
  }

  private def row(e: Seq[Int], width: Int)(value: (Int, Int) => Int): (Seq[BigInt], BigInt) = {
    val v = Seq.tabulate(e.length, width)(value)
    def product(weights: Seq[Int]): Seq[Int] =
      (0 until width).map { col =>
        weights.indices.map(i => weights(i) * v(i)(col)).sum
      }
    val c      = e.sum
    val f      = (1 << 23) / c
    val low    = product(e.map(_ & 127))
    val high   = product(e.map(_ >> 7))
    // Disturb the inactive input lanes. The writer emits zero padding for a short head.
    val inputs = Seq(Seq(f, c), low, high).map(words => pack(words.padTo(16, 0xabcde), 32))
    // Compute the reference from the undivided E matrix, independently of the input planes.
    val y      = product(e).map(u => Math.floorDiv(u.toLong * f, 1L << 23).toInt.max(-128).min(127))
    (inputs, pack(y, 8))
  }

  "EncoderNormalize" should "recombine signed partials, floor Q23 results and preserve stalled rows at both head widths" in {
    test(new EncoderNormalize()(new HasEncoderNormalize().extensionParam))
      .withAnnotations(Seq(VerilatorBackendAnnotation)) { dut =>
        dut.io.enable_i.poke(true.B)
        val rng = new Random(544)
        for (width <- Seq(8, 16, 8)) {
          val tokens   = if (width == 8) 8 else 32
          val uniform  = Seq.fill(tokens)(686)
          // Scores 0,-15,-36,-127,... give a sum of exactly 1024, exercising exact -128/+127.
          val exactSum = Seq(686, 267, 71).padTo(tokens, 0)
          val rows     = Seq(
            row(exactSum, width)((_, col) => if (col % 2 == 0) -128 else 127),
            row(uniform, width)((_, col) => if (col % 2 == 0) 127 else -128),
            row(uniform, width)((i, col) => if (i == 0) (if (col % 2 == 0) -1 else 1) else 0),
            row(Seq(686).padTo(tokens, 0), width)((_, col) => col - width / 2)
          ) ++ Seq.fill(32) {
            val scores = Seq.fill(tokens)(rng.nextInt(256) - 128)
            val max    = scores.max
            val e      = scores.map { s =>
              val delta = max - s
              val x     = 21 - delta % 11
              (x * x + 245) >> (delta / 11)
            }
            row(e, width)((_, _) => rng.nextInt(256) - 128)
          }
          val inputs   = rows.flatMap(_._1)
          val outputs  = rows.map(_._2)

          dut.io.csr_i(0).poke(width.U)
          dut.io.start_i.poke(true.B)
          dut.io.data_i.valid.poke(false.B)
          dut.io.data_o.ready.poke(false.B)
          dut.clock.step()
          dut.io.start_i.poke(false.B)
          var sent     = 0
          var received = 0
          var offering = false
          var stalled  = false
          var cycles   = 0
          while (received < outputs.size && cycles < rows.size * 100) {
            offering = sent < inputs.size && (offering || rng.nextBoolean())
            dut.io.data_i.valid.poke(offering.B)
            if (offering) dut.io.data_i.bits.poke(inputs(sent).U)
            val ready = rng.nextBoolean()
            dut.io.data_o.ready.poke(ready.B)
            val valid = dut.io.data_o.valid.peekBoolean()
            assert(!stalled || valid, "output valid dropped during backpressure")
            if (valid) {
              dut.io.data_o.bits.expect(outputs(received).U)
              if (ready) received += 1
            }
            stalled = valid && !ready
            if (offering && dut.io.data_i.ready.peekBoolean()) {
              sent += 1
              offering = false
            }
            dut.clock.step()
            cycles += 1
          }
          assert(sent == inputs.size     && received == outputs.size)
          dut.io.data_i.valid.poke(false.B)
          dut.io.busy_o.expect(false.B)
        }
      }
  }
}
