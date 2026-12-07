// Copyright 2026 KU Leuven.
// Solderpad Hardware License, Version 0.51, see LICENSE for details.
// SPDX-License-Identifier: SHL-0.51

package snax.DataPathExtension

import chisel3._
import chisel3.util._

class HasEncoderSoftmax(expLanes: Int = 8, quotientBits: Int = 1) extends HasDataPathExtension {
  implicit val extensionParam: DataPathExtensionParam =
    new DataPathExtensionParam(moduleName = "EncoderSoftmax", userCsrNum = 1, dataWidth = 512)

  def instantiate(clusterName: String): EncoderSoftmax =
    Module(new EncoderSoftmax(expLanes, quotientBits) {
      override def desiredName = clusterName + namePostfix
    })
}

/** Integer softmax for the FlexiGen encoder. The ln(2) range reduction, quadratic exp and restoring division follow
  * snax_cluster PR #544 (bcfcee346fe0). This specialization consumes one packed int8 score row and defers normalization
  * until after E*V as required by the encoder. CSR 0 is the number of valid score bytes (8 or 32). Bytes/words are
  * numbered from the LSB of a beat. Output beat 0 contains E[0:32] mod 128, then E[0:32] / 128, each as 32 nonnegative
  * int8s. Output beat 1 contains the uint32 Q23 reciprocal and uint32 row sum in words 0 and 1.
  */
class EncoderSoftmax(expLanes: Int = 8, quotientBits: Int = 1)(implicit p: DataPathExtensionParam)
    extends DataPathExtension {
  require(Set(8, 16, 32).contains(expLanes))
  require(Set(1, 2).contains(quotientBits))
  private val groups                                                               = 32 / expLanes
  private val divideCycles                                                         = 14 / quotientBits
  val idle :: reduceRange :: polynomial :: divide :: emitExp :: emitFactors :: Nil = Enum(6)
  val state                                                                        = RegInit(idle)

  val shortRow = Reg(Bool())
  val scores   = Reg(Vec(groups, Vec(expLanes, SInt(8.W))))
  val maxScore = Reg(SInt(8.W))
  val group    = Reg(UInt(log2Ceil(groups).max(1).W))
  val mantissa = Reg(Vec(expLanes, UInt(5.W))) // p + 21, in [11,21]
  val shifts   = Reg(Vec(expLanes, UInt(5.W)))
  val exps     = Reg(Vec(groups, Vec(expLanes, UInt(10.W))))
  val sum      = Reg(UInt(15.W))               // 686 <= c <= 32*686

  // PR #544's serial restoring division with a fixed 2^23 dividend. Since c >= 686, the
  // leading quotient bits are zero: the first 10 dividend bits (512) can initialize the
  // remainder directly. Shift in the remaining 14 zero bits, one or two per cycle.
  val remainder = Reg(UInt(15.W))
  val quotient  = Reg(UInt(14.W))
  val divStep   = Reg(UInt(log2Ceil(divideCycles).W))

  val input    = ext_data_i.bits(255, 0).asTypeOf(chiselTypeOf(scores))
  val inputMax = VecInit((0 until 32).map { i =>
    val x = input(i / expLanes)(i % expLanes)
    if (i < 8) x else Mux(shortRow, (-128).S(8.W), x)
  }).reduceTree((a, b) => Mux(a > b, a, b))

  // PR #544 tests ln2 times successive powers of two. Including equality gives exactly
  // floor(delta/11) even at a multiple of 11. The fifth bit covers delta up to 255.
  val current   = if (groups == 1) scores(0) else scores(group)
  val groupExps = Wire(Vec(expLanes, UInt(10.W)))
  for (i <- 0 until expLanes) {
    val delta = (maxScore - current(i)).asUInt // unsigned distance lies in [0,255]
    val z     = Wire(Vec(5, Bool()))
    val rem   = (4 to 0 by -1).foldLeft(delta) { (r, bit) =>
      val threshold = (11 << bit).U
      z(bit) := r >= threshold
      Mux(z(bit), r - threshold, r)
    }
    when(state === reduceRange) {
      mantissa(i) := 21.U - rem
      shifts(i)   := z.asUInt
    }
    val e     = (mantissa(i) * mantissa(i) + 245.U) >> shifts(i)
    groupExps(i) := (if (i < 8) e else Mux(shortRow, 0.U, e))
  }
  val groupSum = groupExps.reduceTree(_ +& _)

  val lowPlane  = Wire(Vec(32, UInt(8.W)))
  val highPlane = Wire(Vec(32, UInt(8.W)))
  for (i <- 0 until 32) {
    val stored = exps(i / expLanes)(i % expLanes)
    val e      = if (i < 8) stored else Mux(shortRow, 0.U, stored)
    lowPlane(i)  := e(6, 0)
    highPlane(i) := e(9, 7)
  }
  ext_data_i.ready := state === idle && !ext_start_i
  ext_data_o.valid := state === emitExp || state === emitFactors
  ext_data_o.bits  := Mux(state === emitExp, Cat(highPlane.asUInt, lowPlane.asUInt), Cat(sum.pad(32), quotient.pad(32)))
  ext_busy_o       := state =/= idle

  when(ext_start_i) {
    shortRow := ext_csr_i(0) === 8.U
    state    := idle
  }.otherwise {
    switch(state) {
      is(idle) {
        when(ext_data_i.fire) {
          scores   := input
          maxScore := inputMax
          group    := 0.U
          sum      := 0.U
          state    := reduceRange
        }
      }
      is(reduceRange) { state := polynomial }
      is(polynomial) {
        if (groups == 1) exps(0) := groupExps else exps(group) := groupExps
        sum                      := sum + groupSum
        when(shortRow || group === (groups - 1).U) {
          remainder := 512.U
          quotient  := 0.U
          divStep   := 0.U
          state     := divide
        }.otherwise {
          group := group + 1.U
          state := reduceRange
        }
      }
      is(divide) {
        val shifted = remainder << quotientBits
        val digit   = Wire(UInt(quotientBits.W))
        if (quotientBits == 1) {
          digit     := shifted >= sum
          remainder := Mux(digit.orR, shifted - sum, shifted)
        } else {
          // Radix four: choose the largest multiple of c at most 4 * remainder.
          val twice  = sum << 1
          val triple = twice +& sum
          digit     := Mux(shifted >= triple, 3.U, Mux(shifted >= twice, 2.U, (shifted >= sum).asUInt))
          remainder := shifted - VecInit(0.U, sum, twice, triple)(digit)
        }
        quotient := Cat(quotient(13 - quotientBits, 0), digit)
        divStep := divStep + 1.U
        when(divStep === (divideCycles - 1).U) { state := emitExp }
      }
      is(emitExp) { when(ext_data_o.fire) { state := emitFactors } }
      is(emitFactors) { when(ext_data_o.fire) { state := idle } }
    }
  }
}
