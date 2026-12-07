// Copyright 2026 KU Leuven.
// Solderpad Hardware License, Version 0.51, see LICENSE for details.
// SPDX-License-Identifier: SHL-0.51

package snax.DataPathExtension

import chisel3._
import chiseltest._
import org.scalatest.flatspec.AnyFlatSpec

class EncoderResidualTester extends AnyFlatSpec with ChiselScalatestTester {
  private def pack(values: Seq[Int], width: Int): BigInt = {
    val mask = (BigInt(1) << width) - 1
    values.reverse.foldLeft(BigInt(0))((bits, value) => (bits << width) | (BigInt(value) & mask))
  }

  "EncoderResidual" should "preserve signed skip values and tile order across stalls" in {
    test(new EncoderResidual()(new HasEncoderResidual().extensionParam))
      .withAnnotations(Seq(VerilatorBackendAnnotation)) { dut =>
        // Exercise every int8 value at each shift. Varying the selector between
        // adjacent tiles also catches a CSR used after its tile was accepted.
        val tiles    = for {
          group <- 0 until 4
          shift <- Seq(8, 10)
        } yield ((0 until 64).map(lane => group * 64 + lane - 128), shift)
        val expected = tiles.flatMap { case (values, shift) =>
          values.grouped(16).map(beat => pack(beat.map(_ << shift), 32))
        }

        dut.io.start_i.poke(false.B)
        dut.io.enable_i.poke(true.B)
        var sent     = 0
        var received = 0
        var cycle    = 0
        while (received < expected.size && cycle < 80) {
          val ready = cycle % 7 != 2 && cycle % 7 != 3
          dut.io.data_o.ready.poke(ready.B)
          dut.io.data_i.valid.poke((sent < tiles.size).B)
          if (sent < tiles.size) {
            val (values, shift) = tiles(sent)
            dut.io.csr_i(0).poke((if (shift == 8) 0.U else 1.U))
            dut.io.data_i.bits.poke(pack(values, 8).U)
          }
          if (dut.io.data_o.valid.peekBoolean()) {
            dut.io.data_o.bits.expect(expected(received).U)
            if (ready) received += 1
          }
          if (sent < tiles.size && dut.io.data_i.ready.peekBoolean()) sent += 1
          dut.clock.step()
          cycle += 1
        }
        assert(sent == tiles.size       && received == expected.size)
        dut.io.data_i.valid.poke(false.B)
        dut.io.busy_o.expect(false.B)
      }
  }
}
