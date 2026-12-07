// Copyright 2026 KU Leuven.
// Solderpad Hardware License, Version 0.51, see LICENSE for details.
// SPDX-License-Identifier: SHL-0.51

package snax.DataPathExtension

import chisel3._

class HasEncoderResidual() extends HasDataPathExtension {
  implicit val extensionParam: DataPathExtensionParam =
    new DataPathExtensionParam(moduleName = "EncoderResidual", userCsrNum = 1, dataWidth = 512)

  def instantiate(clusterName: String): EncoderResidual =
    Module(new EncoderResidual {
      override def desiredName = clusterName + namePostfix
    })
}

/** Expand one 8x8 int8 skip tile to the four int32 beats of VersaCore's C input. Adding skip << s to the dot product
  * before D's floor shift gives floor(dot / 2^s) + skip, including when the dot product is negative. CSR bit 0 selects
  * s = 8 (output projection) or s = 10 (second FFN).
  */
class EncoderResidual()(implicit p: DataPathExtensionParam) extends DataPathExtension {
  val tile    = Reg(Vec(4, Vec(16, SInt(8.W))))
  val beat    = RegInit(0.U(2.W))
  val valid   = RegInit(false.B)
  val shift10 = Reg(Bool())

  val values = tile(beat)
  val scaled = Wire(Vec(16, SInt(32.W)))
  for (i <- 0 until 16) {
    scaled(i) := Mux(shift10, values(i) << 10, values(i) << 8)
  }
  ext_data_o.bits := scaled.asUInt
  ext_data_o.valid := valid
  ext_data_i.ready := !valid || (beat === 3.U && ext_data_o.ready)
  ext_busy_o       := valid

  when(ext_data_o.fire) {
    beat := beat + 1.U
    when(beat === 3.U) { valid := false.B }
  }
  // Accept the next tile on the previous tile's last transfer.
  when(ext_data_i.fire) {
    tile    := ext_data_i.bits.asTypeOf(chiselTypeOf(tile))
    shift10 := ext_csr_i(0)(0)
    beat    := 0.U
    valid   := true.B
  }
}
