package snax_acc.simd

import chisel3._

import chiseltest._
import org.scalatest.flatspec.AnyFlatSpec

/** RescalePE against the exact result: ((in - input_zp) * multiplier) / 2^shift, rounded to nearest with ties up when
  * double_round_i is set and rounded down otherwise, plus output_zp, clamped to [min_int, max_int].
  */
class RescalePETest extends AnyFlatSpec with ChiselScalatestTester {

  def reference(in: Int, izp: Int, ozp: Int, mul: Int, shift: Int, round: Boolean, lo: Int, hi: Int): Int = {
    val p = (BigInt(in) - izp) * mul
    val r = if (round) (p + (BigInt(1) << (shift - 1))) >> shift else p >> shift
    (r + ozp).max(lo).min(hi).toInt
  }

  "RescalePE" should "round negative and positive results to nearest" in {
    test(new RescalePE(DefaultConfig.rescaleSIMDConfig)) { dut =>
      val rng      = new scala.util.Random(17)
      // directed: exact -1.0, -2.44, -0.3, 2.5, -2.5 and 1.0 with multiplier 2^30 and shift 40
      val directed = Seq(-1024, -2501, -307, 2560, -2560, 1024).map(x => (x, 0, 0, 1 << 30, 40))
      val random   = Seq.fill(3000) {
        val shift = 20 + rng.nextInt(43) // 20 .. 62
        val mul   = rng.nextInt() | 1    // any sign
        // keep (in - izp) * mul / 2^(shift - 1) inside 32 bits, as the datapath assumes
        val bound = ((BigInt(1) << (shift + 28)) / BigInt(mul).abs).min(BigInt(Int.MaxValue / 2)).max(1).toInt
        val in    = rng.nextInt(2 * bound) - bound
        (in, rng.nextInt(256) - 128, rng.nextInt(256) - 128, mul, shift)
      }
      dut.io.output_o.ready.poke(true.B)
      dut.io.ctrl_i.max_int_i.poke(127.S)
      dut.io.ctrl_i.min_int_i.poke((-128).S)
      dut.io.ctrl_i.len.poke(1.U)
      for {
        round <- Seq(true, false)
        (in, izp, ozp, mul, shift) <- directed ++ random
      } {
        dut.io.ctrl_i.double_round_i.poke(round.B)
        dut.io.ctrl_i.input_zp_i.poke(izp.S)
        dut.io.ctrl_i.output_zp_i.poke(ozp.S)
        dut.io.ctrl_i.multiplier_i.poke(mul.S)
        dut.io.ctrl_i.shift_i.poke(shift.S)
        dut.io.input_i.valid.poke(true.B)
        dut.io.input_i.bits.poke(in.S)
        val exp = reference(in, izp, ozp, mul, shift, round, -128, 127)
        dut.io.output_o.bits.expect(
          exp.S,
          s"in=$in input_zp=$izp output_zp=$ozp multiplier=$mul shift=$shift double_round=$round"
        )
      }
    }
  }
}
