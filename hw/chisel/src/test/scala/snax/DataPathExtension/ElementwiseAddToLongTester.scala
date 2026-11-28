package snax.DataPathExtension
import scala.util.Random

import chiseltest._
import org.scalatest.flatspec.AnyFlatSpec

class ElementwiseAddToLong3Tester extends DataPathExtensionTester(TreadleBackendAnnotation) {

  def hasExtension = new HasElementwiseAddToLong(in_elementWidth = 8, out_elementWidth = 32, dataWidth = 512)

  val amount_of_vectors = 3
  val csr_vec           = Seq(amount_of_vectors)

  val inputData  = collection.mutable.Buffer[BigInt]()
  val outputData = collection.mutable.Buffer[BigInt]()

  for (_ <- 0 until 128) {
    val InputMatrix1: Array[Array[Int]] = Array.fill(8, 8)(Random.between(-128, 127))
    val InputMatrix2: Array[Array[Int]] = Array.fill(8, 8)(Random.between(-128, 127))
    val InputMatrix3: Array[Array[Int]] = Array.fill(8, 8)(Random.between(-128, 127))
    inputData.append(BigInt(InputMatrix1.flatten.map { i => f"${i & 0xff}%02X" }.reverse.reduce(_ + _), 16))
    inputData.append(BigInt(InputMatrix2.flatten.map { i => f"${i & 0xff}%02X" }.reverse.reduce(_ + _), 16))
    inputData.append(BigInt(InputMatrix3.flatten.map { i => f"${i & 0xff}%02X" }.reverse.reduce(_ + _), 16))

    val OutputMatrix  = InputMatrix1.zip(InputMatrix2.zip(InputMatrix3)).map { case (a, (b, c)) =>
      a.zip(b.zip(c)).map { case (x, (y, z)) => x + y + z }
    }
    val OutputMatrix1 = OutputMatrix.slice(0, 2)
    val OutputMatrix2 = OutputMatrix.slice(2, 4)
    val OutputMatrix3 = OutputMatrix.slice(4, 6)
    val OutputMatrix4 = OutputMatrix.slice(6, 8)
    outputData.append(BigInt(OutputMatrix1.flatten.map { i => f"$i%08X" }.reverse.reduce(_ + _), 16))
    outputData.append(BigInt(OutputMatrix2.flatten.map { i => f"$i%08X" }.reverse.reduce(_ + _), 16))
    outputData.append(BigInt(OutputMatrix3.flatten.map { i => f"$i%08X" }.reverse.reduce(_ + _), 16))
    outputData.append(BigInt(OutputMatrix4.flatten.map { i => f"$i%08X" }.reverse.reduce(_ + _), 16))
  }

  val input_data_vec = inputData.toSeq

  val output_data_vec = outputData.toSeq
}

/** The same sums with gaps in the input stream (valid low for 1 to 3 cycles before some beats, always before the last
  * beat of a window) and an output that is ready in about half of the cycles. Every output beat must still come out
  * once, in order.
  */
class ElementwiseAddToLongGapTester extends AnyFlatSpec with ChiselScalatestTester {
  "ElementwiseAddToLong" should "sum correctly when the input has gaps" in {
    val rng    = new Random(3)
    val window = 3
    val ins    = collection.mutable.Buffer[BigInt]()
    val outs   = collection.mutable.Buffer[BigInt]()
    for (_ <- 0 until 64) {
      val m   = Array.fill(window, 64)(rng.between(-128, 128))
      ins ++= m.map(v => BigInt(v.map(i => f"${i & 0xff}%02X").reverse.reduce(_ + _), 16))
      val sum = (0 until 64).map(i => m.map(_(i)).sum)
      outs ++= sum.grouped(16).map(g => BigInt(g.map(i => f"$i%08X").reverse.reduce(_ + _), 16))
    }
    val ext = new HasElementwiseAddToLong(in_elementWidth = 8, out_elementWidth = 32, dataWidth = 512)
    test(new DataPathExtensionHarness(ext)).withAnnotations(Seq(TreadleBackendAnnotation)) { dut =>
      dut.io.csr_i(0).poke(window)
      dut.io.enable_i.poke(true)
      dut.io.start_i.poke(true)
      dut.clock.step(1)
      dut.io.start_i.poke(false)
      var inIdx  = 0
      var outIdx = 0
      var gap    = 1
      var idle   = 0
      while (outIdx < outs.length && idle < 1000) {
        val offer = inIdx < ins.length && gap == 0
        dut.io.data_i.valid.poke(offer)
        if (offer) dut.io.data_i.bits.poke(ins(inIdx)) else if (gap > 0) gap -= 1
        val ready = rng.nextBoolean()
        dut.io.data_o.ready.poke(ready)
        idle += 1
        if (ready && dut.io.data_o.valid.peekBoolean()) {
          assert(dut.io.data_o.bits.peekInt() == outs(outIdx), s"output beat $outIdx is wrong")
          outIdx += 1; idle = 0
        }
        if (offer && dut.io.data_i.ready.peekBoolean()) {
          inIdx += 1; idle = 0
          gap              = if (inIdx % window == window - 1) 1 + rng.nextInt(3) else rng.nextInt(2)
        }
        dut.clock.step(1)
      }
      assert(outIdx == outs.length, s"only $outIdx of ${outs.length} output beats came out")
      dut.io.data_i.valid.poke(false)
      dut.io.data_o.ready.poke(true)
      for (_ <- 0 until 20) {
        assert(!dut.io.data_o.valid.peekBoolean(), "an extra output beat came out")
        dut.clock.step(1)
      }
    }
  }
}
