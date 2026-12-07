// Copyright 2026 KU Leuven.
// Solderpad Hardware License, Version 0.51, see LICENSE for details.
// SPDX-License-Identifier: SHL-0.51

package snax.DataPathExtension

import chisel3._
import chisel3.util._

class HasEncoderNormalize() extends HasDataPathExtension {
  implicit val extensionParam: DataPathExtensionParam =
    new DataPathExtensionParam(moduleName = "EncoderNormalize", userCsrNum = 1, dataWidth = 512)

  def instantiate(clusterName: String): EncoderNormalize =
    Module(new EncoderNormalize {
      override def desiredName = clusterName + namePostfix
    })
}

/** Recombine the two E*V products and apply the row's Q23 reciprocal. Each row arrives in three 512-bit beats: the
  * softmax statistics (f in word 0), then the low-plane and high-plane int32 products. CSR 0 selects 8 or 16 columns.
  * The output row occupies the low bytes of one beat.
  */
class EncoderNormalize()(implicit p: DataPathExtensionParam) extends DataPathExtension {
  private val readFactor :: readLow :: readHigh :: scaleFirst :: scaleLast :: emit :: Nil = Enum(6)
  private val state                                                                       = RegInit(readFactor)
  private val shortHead                                                                   = Reg(Bool())
  // f <= 2^23 / 686. For up to 32 tokens |lo| <= 32*127*128 and |hi| <= 32*5*128.
  private val factor                                                                      = Reg(UInt(14.W))
  private val low                                                                         = Reg(Vec(16, SInt(20.W)))
  private val sums   = Reg(Vec(2, Vec(8, SInt(23.W)))) // |U| <= 32*686*128
  private val result = Reg(Vec(2, Vec(8, SInt(8.W))))
  private val words  = ext_data_i.bits.asTypeOf(Vec(16, SInt(32.W)))

  ext_data_i.ready := !ext_start_i && (state === readFactor || state === readLow || state === readHigh)
  ext_data_o.valid := state === emit
  ext_data_o.bits  := Cat(Mux(shortHead, 0.U(64.W), result(1).asUInt), result(0).asUInt)
  ext_busy_o       := state =/= readFactor

  when(ext_start_i) {
    shortHead := ext_csr_i(0) === 8.U
    state     := readFactor
  }.otherwise {
    when(ext_data_i.fire) {
      switch(state) {
        is(readFactor) {
          factor := words(0).asUInt
          state  := readLow
        }
        is(readLow) {
          for (i <- 0 until 16) low(i) := words(i)
          state := readHigh
        }
        is(readHigh) {
          for (i <- 0 until 16) {
            val high = words(i)(15, 0).asSInt
            sums(i / 8)(i % 8) := (high << 7) + low(i)
          }
          state := scaleFirst
        }
      }
    }
    when(state === scaleFirst || state === scaleLast) {
      val half = state === scaleLast
      for (i <- 0 until 8) {
        val normalized = (sums(half)(i) * factor.zext) >> 23
        result(half)(i) := Mux(normalized < (-128).S, (-128).S, Mux(normalized > 127.S, 127.S, normalized))
      }
      state := Mux(shortHead || half, emit, scaleLast)
    }
    when(ext_data_o.fire) { state := readFactor }
  }
}
