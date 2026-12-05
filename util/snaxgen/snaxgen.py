#!/usr/bin/env python3

# Copyright 2023 KU Leuven.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Ryan Antonio <ryan.antonio@esat.kuleuven.be>

# -------------------------------------------------------
# This wrappergen is specific to configure the templates
# and wrappers towards the SNAX shell
# -------------------------------------------------------
from mako.lookup import TemplateLookup
from mako.template import Template
from jsonref import JsonRef
import hjson
import json
import argparse
import copy
import os
import math
import sys
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname


# Loader of a $ref to another file: hjson, read as the cluster file is
def hjson_loader(uri: str, **kwargs):
    with open(url2pathname(urlparse(uri).path), "r") as f:
        return hjson.loads(f.read(), use_decimal=True)


# Extract json file; a $ref to another file is relative to the file's real folder
# (cfg/lru.hjson is a symlink). clustergen.py reads its config through here too.
def get_config(cfg_path: str):
    cfg_file = Path(cfg_path).resolve()
    with open(cfg_file, "r") as jsonf:
        srcfull = jsonf.read()

    # Format hjson file
    cfg = hjson.loads(srcfull, use_decimal=True)
    cfg = JsonRef.replace_refs(cfg, base_uri=cfg_file.as_uri(), loader=hjson_loader)
    return cfg


def read_schema(path):
    """Read a single schema file and return the parsed JSON content.
    Aborts if the JSON file could not be decoed."""
    with open(path, "r") as f:
        try:
            schema = json.load(f)
        except json.decoder.JSONDecodeError as e:
            exit("Invalid schema file: {}".format(e))
    return schema


# Write <gen_path>/snax_forge.f, the RTL of the accelerators a snax-forge bundle brings:
# for each accelerator entry with snax_forge_rtl, in core order, the files that list names
# (relative to the cfg file's real folder, each line to the list's own folder), then snaxgen's
# own files for it (no CSR manager: snax_disable_csr_manager). Absolute paths; empty when no
# entry has snax_forge_rtl. The vsim and Verilator builds read it.
def write_snax_forge_f(cfg_cores, cfg_path: str, gen_path: str) -> None:
    cfg_dir = Path(cfg_path).resolve().parent
    files = []
    for core in cfg_cores:
        for acc in core.get("snax_acc_cfg", []):
            if "snax_forge_rtl" not in acc:
                continue
            listing = (cfg_dir / acc["snax_forge_rtl"]).resolve()
            if not listing.is_file():
                exit(f"snax_forge_rtl: no file list {listing}")
            for line in listing.read_text().splitlines():
                if not line.strip():
                    continue
                files.append((listing.parent / line.strip()).resolve())
            tag = acc["snax_acc_name"]
            acc_dir = Path(gen_path).resolve() / tag
            # One streamer per set: <tag>_<set>_* for an entry with snax_streamer_sets
            units = [f"{tag}_{s['name']}" for s in streamer_sets(acc)] \
                if "snax_streamer_sets" in acc else [tag]
            for unit in units:
                files += [acc_dir / f"{unit}_Streamer.sv", acc_dir / f"{unit}_streamer_wrapper.sv"]
            files += [acc_dir / f"{tag}_wrapper.sv"]
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        exit(f"snax_forge.f: files that are not there: {missing}")
    with open(os.path.join(gen_path, "snax_forge.f"), "w") as f:
        f.write("".join(f"{file}\n" for file in files))


# Read template
def get_template(tpl_path: str) -> Template:
    dir_name = os.path.dirname(tpl_path)
    file_name = os.path.basename(tpl_path)
    tpl_list = TemplateLookup(directories=[dir_name], output_encoding="utf-8")
    tpl = tpl_list.get_template(file_name)
    return tpl


# Generate file
def gen_file(cfg, tpl, target_path: str, file_name: str) -> None:
    # Check if path exists first if no, create directory
    if not (os.path.exists(target_path)):
        os.makedirs(target_path)

    # Writing file
    file_path = target_path + file_name
    with open(file_path, "w") as f:
        f.write(str(tpl.render_unicode(cfg=cfg)))
    return


# Call chisel environment and generate the system verilog file
def gen_chisel_file(chisel_path, chisel_param, gen_path):
    cmd = f" cd {chisel_path} && \
        sbt 'runMain {chisel_param} {gen_path}' "
    print(f"Running command: {cmd}")
    if os.system(cmd) != 0:
        raise ChildProcessError("Chisel generation error. ")

    return


# Count number of CSRs for streamer
def streamer_csr_num(acc_cfgs):
    # Regardless if shared or not, it is the same total
    # This is the total number of loop dimension registers
    num_t_loop_dim = 0
    if "data_reader_params" in acc_cfgs["snax_streamer_cfg"]:
        num_t_loop_dim += sum(
            acc_cfgs["snax_streamer_cfg"]["data_reader_params"]["temporal_dim"]
        )

    if "data_writer_params" in acc_cfgs["snax_streamer_cfg"]:
        num_t_loop_dim += sum(
            acc_cfgs["snax_streamer_cfg"]["data_writer_params"]["temporal_dim"]
        )

    if "data_reader_writer_params" in acc_cfgs["snax_streamer_cfg"]:
        num_t_loop_dim += sum(
            acc_cfgs["snax_streamer_cfg"]["data_reader_writer_params"]["temporal_dim"]
        )

    num_s_loop_dim = 0
    if "data_reader_params" in acc_cfgs["snax_streamer_cfg"]:
        num_s_loop_dim += sum(
            (
                len(i)
                for i in acc_cfgs["snax_streamer_cfg"]["data_reader_params"][
                    "spatial_bounds"
                ]
            )
        )
    if "data_writer_params" in acc_cfgs["snax_streamer_cfg"]:
        num_s_loop_dim += sum(
            (
                len(i)
                for i in acc_cfgs["snax_streamer_cfg"]["data_writer_params"][
                    "spatial_bounds"
                ]
            )
        )
    if "data_reader_writer_params" in acc_cfgs["snax_streamer_cfg"]:
        num_s_loop_dim += sum(
            (
                len(i)
                for i in acc_cfgs["snax_streamer_cfg"]["data_reader_writer_params"][
                    "spatial_bounds"
                ]
            )
        )

    address_remapper_csr_num = 0
    if (
        "data_reader_params" in acc_cfgs["snax_streamer_cfg"]
        and "tcdm_logic_word_size"
        in acc_cfgs["snax_streamer_cfg"]["data_reader_params"]
    ):
        address_remapper_csr_num += len(
            acc_cfgs["snax_streamer_cfg"]["data_reader_params"]["tcdm_logic_word_size"]
        )
    if (
        "data_writer_params" in acc_cfgs["snax_streamer_cfg"]
        and "tcdm_logic_word_size"
        in acc_cfgs["snax_streamer_cfg"]["data_writer_params"]
    ):
        address_remapper_csr_num += len(
            acc_cfgs["snax_streamer_cfg"]["data_writer_params"]["tcdm_logic_word_size"]
        )
    if (
        "data_reader_writer_params" in acc_cfgs["snax_streamer_cfg"]
        and "tcdm_logic_word_size"
        in acc_cfgs["snax_streamer_cfg"]["data_reader_writer_params"]
    ):
        address_remapper_csr_num += len(
            acc_cfgs["snax_streamer_cfg"]["data_reader_writer_params"][
                "tcdm_logic_word_size"
            ]
        )

    # Calculation of data movers
    num_data_reader = 0
    num_data_writer = 0
    num_data_reader_writer = 0
    num_data_mover = 0

    if "data_reader_params" in acc_cfgs["snax_streamer_cfg"]:
        num_data_reader = len(
            acc_cfgs["snax_streamer_cfg"]["data_reader_params"][
                "num_channel"
            ]  # noqa: E501
        )

    if "data_writer_params" in acc_cfgs["snax_streamer_cfg"]:
        num_data_writer = len(
            acc_cfgs["snax_streamer_cfg"]["data_writer_params"][
                "num_channel"
            ]  # noqa: E501
        )

    if "data_reader_writer_params" in acc_cfgs["snax_streamer_cfg"]:
        num_data_reader_writer = len(
            acc_cfgs["snax_streamer_cfg"]["data_reader_writer_params"][
                "num_channel"
            ]  # noqa: E501
        )

    # This sets the total number of base pointers
    num_data_mover = num_data_reader + num_data_writer + num_data_reader_writer

    num_configurable_channel = 0

    if "data_reader_params" in acc_cfgs["snax_streamer_cfg"]:
        if (
            "configurable_channel"
            in acc_cfgs["snax_streamer_cfg"]["data_reader_params"]
        ):
            num_configurable_channel += sum(
                int(
                    acc_cfgs["snax_streamer_cfg"]["data_reader_params"][
                        "configurable_channel"
                    ][i]
                    * (
                        acc_cfgs["snax_streamer_cfg"]["data_reader_params"][
                            "num_channel"
                        ][i]
                        + 31
                    )
                    / 32
                )
                for i in range(
                    len(
                        acc_cfgs["snax_streamer_cfg"]["data_reader_params"][
                            "configurable_channel"
                        ]
                    )
                )
            )
    if "data_writer_params" in acc_cfgs["snax_streamer_cfg"]:
        if (
            "configurable_channel"
            in acc_cfgs["snax_streamer_cfg"]["data_writer_params"]
        ):
            num_configurable_channel += sum(
                int(
                    acc_cfgs["snax_streamer_cfg"]["data_writer_params"][
                        "configurable_channel"
                    ][i]
                    * (
                        acc_cfgs["snax_streamer_cfg"]["data_writer_params"][
                            "num_channel"
                        ][i]
                        + 31
                    )
                    / 32
                )
                for i in range(
                    len(
                        acc_cfgs["snax_streamer_cfg"]["data_writer_params"][
                            "configurable_channel"
                        ]
                    )
                )
            )
    if "data_reader_writer_params" in acc_cfgs["snax_streamer_cfg"]:
        if (
            "configurable_channel"
            in acc_cfgs["snax_streamer_cfg"]["data_reader_writer_params"]
        ):
            num_configurable_channel += sum(
                int(
                    acc_cfgs["snax_streamer_cfg"]["data_reader_writer_params"][
                        "configurable_channel"
                    ][i]
                    * int(
                        acc_cfgs["snax_streamer_cfg"]["data_reader_writer_params"][
                            "num_channel"
                        ][i]
                        + 31
                    )
                    / 32
                )
                for i in range(
                    len(
                        acc_cfgs["snax_streamer_cfg"]["data_reader_writer_params"][
                            "configurable_channel"
                        ]
                    )
                )
            )

    streamer_csr_num = (
        # Total temporal loop dimensions and strides
        2 * num_t_loop_dim  # Number of temporal strides and loopbounds
        + num_s_loop_dim  # Number of spatial strides
        + 2 * num_data_mover  # Number of base pointers, 2 for each
        + num_configurable_channel  # Number of configurable channels
        + address_remapper_csr_num  # Number of address remapper
        + 1  # Performance counter
        + 1  # Busy register
        + 1  # Start register
    )

    # datapath extension CSRs.
    # Note: this only works for transposer with one possible shape!
    if "has_transpose" in acc_cfgs["snax_streamer_cfg"]:
        if acc_cfgs["snax_streamer_cfg"]["has_transpose"]:
            streamer_csr_num += 2

    # Note: this only works for transposer
    # with multiple possible shapes and
    # for both two streamers have the extension!
    if "has_flexible_transpose" in acc_cfgs["snax_streamer_cfg"]:
        if acc_cfgs["snax_streamer_cfg"]["has_flexible_transpose"]:
            streamer_csr_num += 4

    if "has_int32_to_fp16_converter" in acc_cfgs["snax_streamer_cfg"]:
        if acc_cfgs["snax_streamer_cfg"]["has_int32_to_fp16_converter"]:
            streamer_csr_num += 1

    if "has_rescaledown_dynamic" in acc_cfgs["snax_streamer_cfg"]:
        if acc_cfgs["snax_streamer_cfg"]["has_rescaledown_dynamic"]:
            streamer_csr_num += 6

    if "has_C_broadcast" in acc_cfgs["snax_streamer_cfg"]:
        if acc_cfgs["snax_streamer_cfg"]["has_C_broadcast"]:
            streamer_csr_num += 1

    # The CSRs of the datapath extensions no flag above counts, given as a number: per
    # mover with extensions its enable CSR, and each extension's own CSRs (its userCsrNum)
    streamer_csr_num += acc_cfgs["snax_streamer_cfg"].get(
        "datapath_extension_csr_num", 0
    )

    return streamer_csr_num


# An accelerator entry's CSRs start at 960 (0x3C0) and end at 1533 (0x5FD) at most:
# 0x5FE and 0x5FF are the task queues
SNAX_CSR_BASE = 960
SNAX_CSR_LAST = 1533


# Stop with a message that names the accelerator entry
def refuse_acc(acc_cfg, reason):
    sys.exit(f"snaxgen: accelerator entry '{acc_cfg.get('snax_acc_name', '?')}': {reason}")


# An accelerator entry's streamer sets, in order: [{name, snax_streamer_cfg, snax_num_rw_csr,
# snax_num_ro_csr}]. An entry with snax_streamer_cfg is one set, named after the entry, with
# the entry's own CSR counts; an entry with snax_streamer_sets lists them; an entry with
# neither has none. Refuses an entry the sets path cannot generate.
def streamer_sets(acc_cfg):
    if "snax_streamer_sets" not in acc_cfg:
        if "snax_streamer_cfg" not in acc_cfg:
            return []
        return [
            {
                "name": acc_cfg["snax_acc_name"],
                "snax_streamer_cfg": acc_cfg["snax_streamer_cfg"],
                "snax_num_rw_csr": acc_cfg.get("snax_num_rw_csr", 0),
                "snax_num_ro_csr": acc_cfg.get("snax_num_ro_csr", 0),
            }
        ]
    if "snax_streamer_cfg" in acc_cfg:
        refuse_acc(acc_cfg, "has both snax_streamer_cfg and snax_streamer_sets; give one")
    if not acc_cfg.get("snax_disable_csr_manager", False):
        refuse_acc(
            acc_cfg,
            "streamer sets need the shell's own CSRs (snax_disable_csr_manager: true)",
        )
    sets = acc_cfg["snax_streamer_sets"]
    if not sets:
        refuse_acc(acc_cfg, "snax_streamer_sets is empty")
    names = [s["name"] for s in sets]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        refuse_acc(acc_cfg, f"duplicate streamer set names {duplicates}")
    return [
        {
            "name": s["name"],
            "snax_streamer_cfg": s["snax_streamer_cfg"],
            "snax_num_rw_csr": s["snax_num_rw_csr"],
            "snax_num_ro_csr": s["snax_num_ro_csr"],
        }
        for s in sets
    ]


# An accelerator entry's CSR range table, one row per streamer set in order. Set k's
# streamer has [streamer_base, streamer_base + streamer_csr_num), its own CSRs (R/W, then
# R/O) [csr_base, csr_base + csr_num); set 0's streamer starts at 960. The shell sees the
# sets' own CSRs as one block: set k's CSR i is at shell_offset + i. Refuses a layout
# past 1533.
def csr_range_table(acc_cfg):
    table = []
    base = SNAX_CSR_BASE
    shell_offset = 0
    for streamer_set in streamer_sets(acc_cfg):
        num_streamer = streamer_csr_num(streamer_set)
        num_rw = streamer_set["snax_num_rw_csr"]
        num_ro = streamer_set["snax_num_ro_csr"]
        table.append(
            {
                "name": streamer_set["name"],
                "streamer_base": base,
                "streamer_csr_num": num_streamer,
                "csr_base": base + num_streamer,
                "csr_num": num_rw + num_ro,
                "num_rw_csr": num_rw,
                "num_ro_csr": num_ro,
                "shell_offset": shell_offset,
            }
        )
        base += num_streamer + num_rw + num_ro
        shell_offset += num_rw + num_ro
    if base - 1 > SNAX_CSR_LAST:
        refuse_acc(
            acc_cfg,
            f"its CSRs end at {base - 1}, past {SNAX_CSR_LAST} (0x5FD; "
            "0x5FE and 0x5FF are the task queues)",
        )
    return table


# The CSR header of each streamer of an accelerator entry, one per streamer set, in order:
# (its file name, its folder under sw/snax/). A single-set entry (snax_streamer_cfg):
# streamer_csr_addr_map.h in its snax_library_name's folder, or its tag's; an entry with
# snax_streamer_sets: streamer_<set>_csr_addr_map.h per set, in the tag's folder.
def streamer_headers(acc_cfg):
    tag = acc_cfg["snax_acc_name"]
    if "snax_streamer_sets" not in acc_cfg:
        library = acc_cfg["snax_streamer_cfg"].get("snax_library_name", tag)
        return [("streamer_csr_addr_map.h", library)]
    return [(f"streamer_{s['name']}_csr_addr_map.h", tag) for s in streamer_sets(acc_cfg)]


# The streamers of an accelerator entry, one per streamer set: the cfg its streamer wrapper
# is rendered with and StreamerGen runs on, the extra StreamerGen arguments, and its header
# folder (relative to the chisel folder). A single-set entry (snax_streamer_cfg) is the
# entry itself, as before; set k of an entry with snax_streamer_sets is named
# <tag>_<set> (every module of its streamer prefixed <tag>_<set>_), starts at its range
# table row and writes streamer_<set>_csr_addr_map.h with macros prefixed <SET>_ into the
# entry's header folder.
def streamer_units(acc_cfg):
    header_root = "../../target/snitch_cluster/sw/snax/{}/include"
    headers = streamer_headers(acc_cfg)
    if "snax_streamer_sets" not in acc_cfg:
        return [(acc_cfg, "", header_root.format(headers[0][1]))]
    units = []
    for streamer_set, row, (header_name, header_folder) in zip(
        streamer_sets(acc_cfg), acc_cfg["csr_range_table"], headers
    ):
        unit_cfg = dict(acc_cfg)
        unit_cfg["tag_name"] = f"{acc_cfg['tag_name']}_{streamer_set['name']}"
        unit_cfg["snax_streamer_cfg"] = streamer_set["snax_streamer_cfg"]
        unit_cfg["streamer_csr_num"] = row["streamer_csr_num"]
        extra_args = (
            f" --csr-base {row['streamer_base']}"
            f" --macro-prefix {streamer_set['name'].upper()}_"
            f" --header-name {header_name}"
            # firtool names every module of the set's streamer <tag>_<set>_*
            f" --module-prefix {unit_cfg['tag_name']}_"
        )
        units.append((unit_cfg, extra_args, header_root.format(header_folder)))
    return units


def find_keys_with_keyword(data, keyword, parent_key=""):
    """
    Recursively searches for keys containing a specific keyword.
    """
    results = {}

    if isinstance(data, dict):
        for key, value in data.items():
            full_key = f"{parent_key}.{key}" if parent_key else key
            # If the key contains the keyword
            if keyword in key:
                results[full_key] = value
            results.update(find_keys_with_keyword(value, keyword, full_key))

    elif isinstance(data, list):
        for index, item in enumerate(data):
            results.update(
                find_keys_with_keyword(item, keyword, f"{parent_key}[{index}]")
            )

    return results


def infer_versacore_extension_params(acc_cfg):
    """Map array_shape to the output converters' input-beat packing factors.

    A shape produces Mu * Nu 32-bit results, serialized into stream beats.
    When these fill only part of the extension input, the converter collects
    extra batches of the useful lanes. The 32-to-8 / 32-to-16 conversion ratio
    is handled by the extension itself. Explicit tables remain supported.
    """
    if acc_cfg["snax_acc_name"] != "snax_versacore":
        return

    streamer_cfg = acc_cfg["snax_streamer_cfg"]
    output_extensions = []
    for mover in ("data_writer_params", "data_reader_writer_params"):
        extensions = streamer_cfg.get(mover, {}).get("datapath_extensions", [])
        for index, extension_list in enumerate(extensions):
            # Shared reader/writer pairs put the writer at the odd index.
            if mover == "data_reader_writer_params" and index % 2 == 0:
                continue
            for name in (
                "HasRescaleDownEfficientDynamic",
                "HasInt32ToFp16Converter",
            ):
                if name in extension_list:
                    output_extensions.append(extension_list[name])

    if not output_extensions:
        return

    serial_width = acc_cfg["snax_versacore_serial_c_d_width"]
    if serial_width <= 0 or serial_width % 32:
        raise ValueError("VersaCore output stream width must be a multiple of 32")
    shapes_by_type = acc_cfg["snax_versacore_spatial_unrolling"]
    widths = acc_cfg["snax_versacore_output_d_element_width"]
    if not shapes_by_type or len(shapes_by_type) != len(widths):
        raise ValueError(
            "VersaCore output widths must match the spatial-unrolling modes"
        )

    useful_widths_by_type = []
    for shapes, element_width in zip(shapes_by_type, widths):
        if element_width != 32:
            raise ValueError(
                "Inferring output extension loops requires 32-bit D elements"
            )
        table = []
        for shape in shapes:
            if len(shape) != 3 or any(dim <= 0 for dim in shape):
                raise ValueError(
                    "VersaCore array shapes must contain positive Mu, Ku, Nu"
                )
            output_width = shape[0] * shape[2] * element_width
            if max(serial_width, output_width) % min(serial_width, output_width):
                raise ValueError(
                    "VersaCore shape output must tile the serializer width exactly"
                )
            table.append(min(serial_width, output_width))
        if not table:
            raise ValueError(
                "VersaCore output extension needs at least one array shape"
            )
        if useful_widths_by_type and table != useful_widths_by_type[0]:
            raise ValueError(
                "VersaCore array_shape must select the same output loop factors "
                "for every data type"
            )
        useful_widths_by_type.append(table)

    for extension in output_extensions:
        data_width = extension.setdefault("dataWidth", serial_width)
        if data_width < serial_width or data_width % serial_width:
            raise ValueError(
                "VersaCore output extension dataWidth must be a multiple "
                "of the serializer width"
            )
        choices = [data_width // width for width in useful_widths_by_type[0]]
        extension.setdefault("extra_loops_choice", choices.copy())


def generate_xdma(cfg, cfg_cores, num_cores, args):
    """Generate the cluster xDMA.

    The SW #define header (snax-xdma-addr.h) is always (re)generated so it
    tracks the active cfg. In sw_only mode the RTL wrapper + the XDMATopGen RTL
    emission are skipped (XDMATopGen --sw-only writes only the header), so the
    SW build regenerates the header cheaply without a CIRCT run -- mirroring the
    streamer's StreamerSwHeaderGen path.
    """
    sw_only = args.sw_only == "true"
    snax_xdma_cfg = None
    for i in range(num_cores):
        if "snax_xdma_cfg" in cfg_cores[i]:
            snax_xdma_cfg = cfg_cores[i]["snax_xdma_cfg"]
    if snax_xdma_cfg is None:
        return

    print("------------------------------------------------")
    print("    Generate XDMA" + (" (SW header only)" if sw_only else ""))
    print("------------------------------------------------")

    # RTL wrapper SystemVerilog is RTL-only; skip it in sw_only mode.
    if not sw_only:
        tpl_rtl_wrapper = get_template(args.tpl_path + "snax_xdma_wrapper.sv.tpl")
        xdma_wrapper_cfg = dict(cfg["cluster"])
        xdma_wrapper_cfg["max_mem_size_kiB"] = snax_xdma_cfg["max_mem_size_kiB"]
        gen_file(
            cfg=xdma_wrapper_cfg,
            tpl=tpl_rtl_wrapper,
            target_path=args.gen_path + cfg["cluster"]["name"] + "_xdma/",
            file_name=cfg["cluster"]["name"] + "_xdma_wrapper.sv",
        )

    gen_chisel_file(
        chisel_path=args.chisel_path,
        chisel_param="snax.xdma.xdmaTop.XDMATopGen",
        gen_path=" --clusterName "
        + str(cfg["cluster"]["name"])
        + " --tcdmDataWidth "
        + str(cfg["cluster"]["data_width"])
        + " --axiDataWidth "
        + str(cfg["cluster"]["dma_data_width"])
        + " --axiAddrWidth "
        + str(cfg["cluster"]["addr_width"])
        + " --tcdmSize "
        + str(cfg["cluster"]["tcdm"]["size"])
        + " --xdmaCfg "
        + hjson.dumpsJSON(obj=snax_xdma_cfg, separators=(",", ":")).replace(" ", "")
        + " --hw-target-dir "
        + args.gen_path
        + cfg["cluster"]["name"]
        + "_xdma/"
        + " --sw-target-dir "
        + args.gen_path
        + "../sw/snax/xdma/include/snax-xdma-addr.h"
        + (" --sw-only" if sw_only else ""),
    )


# Main function run and parsing
def main():
    # Parse all arguments
    parser = argparse.ArgumentParser(
        description="Wrapper generator for any file. \
            Inputs are simply the template and configuration files."
    )
    parser.add_argument(
        "--cfg_path",
        type=str,
        default="./",
        help="Points to the configuration file path",
    )
    parser.add_argument(
        "--tpl_path",
        type=str,
        default="./",
        help="Points to the streamer template file path",
    )
    parser.add_argument(
        "--test_path",
        type=str,
        default="./",
        help="Points to the testharness path",
    )
    parser.add_argument(
        "--chisel_path",
        type=str,
        default="./",
        help="Points to the streamer chisel source path",
    )
    parser.add_argument(
        "--bypass_accgen",
        type=str,
        default="false",
        help="Bypass default accelerator generation",
    )
    parser.add_argument(
        "--gen_path", type=str, default="./", help="Points to the output directory"
    )
    parser.add_argument(
        "--get_bender_targets",
        action="store_true",
        help="Get the bender targets for the whole system",
    )
    parser.add_argument(
        "--get_forge_headers",
        action="store_true",
        help="Print, for each accelerator entry with snax_forge_rtl, one line per streamer "
        "(set): its header's name in the bundle's include/ and snaxgen's header, relative "
        "to target/snitch_cluster (snax_forge.mk compares them)",
    )
    parser.add_argument(
        "--disable_header_gen",
        type=str,
        default="false",
        help="Disable the generation of header files for the streamer.",
    )
    parser.add_argument(
        "--sw_only",
        type=str,
        default="false",
        help=(
            "Generate only SW-facing headers (e.g. streamer_csr_addr_map.h) "
            "via the lightweight StreamerSwHeaderGen entry point. Skips all "
            "SystemVerilog wrapper templating and the heavy accelerator / "
            "XDMA / sparse-interconnect Chisel elaborations. Intended for "
            "`make sw` so SW builds don't require full RTL generation."
        ),
    )

    # Get the list of parsing
    args = parser.parse_args()

    # Grab config and template then generate the combination of two
    cfg = get_config(args.cfg_path)

    # First grab all accelerator configurations
    num_cores = len(cfg["cluster"]["hives"][0]["cores"])
    cfg_cores = cfg["cluster"]["hives"][0]["cores"]

    # Cycle through each core and check if they have accelerator configs
    # Then dump them into a dictionary set
    num_core_w_acc = 0
    acc_cfgs = []

    # The streamer headers of a snax-forge bundle's entries: the bundle's and snaxgen's
    if args.get_forge_headers:
        for core in cfg_cores:
            for acc in core.get("snax_acc_cfg", []):
                if "snax_forge_rtl" not in acc:
                    continue
                for header_name, header_folder in streamer_headers(acc):
                    print(f"{header_name} sw/snax/{header_folder}/include/{header_name}")
        return

    # For generating all bender targets
    if args.get_bender_targets:

        def get_bender_targets(cfg):
            targets = []
            # If cfg is dictionary, then first check if it has
            # bender_target, then iterate over the rest
            if isinstance(cfg, dict):
                for name, content in cfg.items():
                    if name == "bender_target":
                        targets.extend(content)
                    else:
                        targets.extend(get_bender_targets(content))
            # If cfg is a list, then iterate over the list
            elif isinstance(cfg, list):
                for item in cfg:
                    targets.extend(get_bender_targets(item))
            # Return the list of targets with removing duplicates
            return list(set(targets))

        bender_targets = get_bender_targets(cfg)
        for i in bender_targets:
            print(" -t " + i, end="")
        print()
        return

    print("------------------------------------------------")
    print("    Generating accelerator specific wrappers    ")
    print("------------------------------------------------")

    if args.bypass_accgen == "false":
        for i in range(num_cores):
            if "snax_acc_cfg" in cfg_cores[i]:
                num_core_w_acc += 1
                acc_cfgs.append(copy.deepcopy(cfg_cores[i]["snax_acc_cfg"][0]))

        for acc_cfg in acc_cfgs:
            infer_versacore_extension_params(acc_cfg)

        # Placing the TCDM components again into accelerator configurations
        # Because they are part of the cluster-level configurations
        for i in range(len(acc_cfgs)):
            # TCDM configurations
            tcdm_data_width = cfg["cluster"]["data_width"]
            acc_cfgs[i]["tcdm_data_width"] = tcdm_data_width
            acc_cfgs[i]["tcdm_dma_data_width"] = cfg["cluster"]["dma_data_width"]
            tcdm_depth = (
                cfg["cluster"]["tcdm"]["size"]
                * 1024
                // cfg["cluster"]["tcdm"]["banks"]
                // 8
            )
            acc_cfgs[i]["tcdm_depth"] = tcdm_depth
            tcdm_num_banks = cfg["cluster"]["tcdm"]["banks"]
            acc_cfgs[i]["tcdm_num_banks"] = tcdm_num_banks
            tcdm_addr_width = tcdm_num_banks * tcdm_depth * (tcdm_data_width // 8)
            tcdm_addr_width = int(math.log2(tcdm_addr_width))
            acc_cfgs[i]["tcdm_addr_width"] = tcdm_addr_width
            # Chisel parameter tag names
            acc_cfgs[i]["tag_name"] = acc_cfgs[i]["snax_acc_name"]
            # The CSR range table, one row per streamer set (checks the entry's sets first)
            acc_cfgs[i]["csr_range_table"] = csr_range_table(acc_cfgs[i])
            # Calculating number of registers for streamer (per set for snax_streamer_sets)
            if "snax_streamer_sets" not in acc_cfgs[i]:
                acc_cfgs[i]["streamer_csr_num"] = streamer_csr_num(acc_cfgs[i])

        # Generate template out of given configurations
        for i in range(len(acc_cfgs)):
            # First part is for chisel generation
            # CSR manager scala parameter generation
            if not acc_cfgs[i].get("snax_disable_csr_manager", False):
                chisel_target_path = (
                    args.chisel_path + "src/main/scala/snax/reqRspManager/"
                )
                file_name = "ReqRspManagerParamGen.scala"
                tpl_scala_param_file = args.tpl_path + "reqrspman_param_gen.scala.tpl"
                tpl_scala_param = get_template(tpl_scala_param_file)
                gen_file(
                    cfg=acc_cfgs[i],
                    tpl=tpl_scala_param,
                    target_path=chisel_target_path,
                    file_name=file_name,
                )

            rtl_target_path = args.gen_path + acc_cfgs[i]["snax_acc_name"] + "/"

            sw_only = args.sw_only == "true"

            # SV wrapper templates and the CSR-manager Chisel pass are
            # RTL-only. In sw_only mode we skip them entirely; the SW build
            # only needs the streamer CSR address-map header.
            if not sw_only:
                # This is for RTL wrapper and chisel generation
                # This first one generates the CSR manager wrapper
                if not acc_cfgs[i].get("snax_disable_csr_manager", False):
                    file_name = acc_cfgs[i]["snax_acc_name"] + "_csrman_wrapper.sv"
                    tpl_csrman_wrapper_file = args.tpl_path + "snax_csrman_wrapper.sv.tpl"
                    tpl_csrman_wrapper = get_template(tpl_csrman_wrapper_file)
                    gen_file(
                        cfg=acc_cfgs[i],
                        tpl=tpl_csrman_wrapper,
                        target_path=rtl_target_path,
                        file_name=file_name,
                    )

                # This first one generates the streamer wrapper, one per streamer set
                tpl_streamer_wrapper_file = (
                    args.tpl_path + "snax_streamer_wrapper.sv.tpl"
                )  # noqa: E501
                tpl_streamer_wrapper = get_template(tpl_streamer_wrapper_file)
                for unit_cfg, _, _ in streamer_units(acc_cfgs[i]):
                    file_name = unit_cfg["tag_name"] + "_streamer_wrapper.sv"
                    gen_file(
                        cfg=unit_cfg,
                        tpl=tpl_streamer_wrapper,
                        target_path=rtl_target_path,
                        file_name=file_name,
                    )

                # This generates the top wrapper (with streamer sets: their streamers
                # and the shell behind snax_csr_range_demux)
                file_name = acc_cfgs[i]["snax_acc_name"] + "_wrapper.sv"
                tpl_rtl_wrapper_file = args.tpl_path + "snax_acc_wrapper.sv.tpl"
                tpl_rtl_wrapper = get_template(tpl_rtl_wrapper_file)
                gen_file(
                    cfg=acc_cfgs[i],
                    tpl=tpl_rtl_wrapper,
                    target_path=rtl_target_path,
                    file_name=file_name,
                )

                # Generate chisel component using chisel generation script
                if not acc_cfgs[i].get("snax_disable_csr_manager", False):
                    gen_chisel_file(
                        chisel_path=args.chisel_path,
                        chisel_param="snax.reqRspManager.ReqRspManagerGen",
                        gen_path=rtl_target_path,
                    )

            # Pass the prepared per-accelerator config, including inferred
            # extension parameters, to both RTL and SW-header generation.
            # In sw_only mode use the lightweight entry point that skips
            # CIRCT and emits only streamer_csr_addr_map.h.
            chisel_streamer_target = (
                "snax.streamer.StreamerSwHeaderGen"
                if sw_only
                else "snax.streamer.StreamerGen"
            )
            # The TCDM size (KiB) the streamer is built for
            tcdm_size = int(
                acc_cfgs[i]["tcdm_num_banks"]
                * acc_cfgs[i]["tcdm_depth"]
                * (acc_cfgs[i]["tcdm_data_width"] / 8)
                / 1024
            )
            # One streamer per streamer set, with its header folder (relative to the
            # chisel folder)
            for unit_cfg, extra_args, header_dir in streamer_units(acc_cfgs[i]):
                streamer_cfg = {
                    f"{unit_cfg['tag_name']}_streamer": unit_cfg["snax_streamer_cfg"]
                }
                # Generate chisel component using chisel generation script
                gen_chisel_file(
                    chisel_path=args.chisel_path,
                    chisel_param=chisel_streamer_target,
                    gen_path=" --streamercfg "
                    + hjson.dumpsJSON(obj=streamer_cfg, separators=(",", ":")).replace(
                        " ", ""
                    )
                    + " --tcdm-size "
                    + str(tcdm_size)
                    + " --tcdm-data-width "
                    + str(unit_cfg["tcdm_data_width"])
                    + " --tag-name "
                    + unit_cfg["tag_name"]
                    + " --header-dir "
                    + header_dir
                    + extra_args
                    + " --hw-target-dir "
                    + rtl_target_path,
                )

        print("Generation of accelerator specific wrappers done!")
    else:
        print("Skipping wrapper generation!")

    # ---------------------------------------
    # Generate SNAX Chisel Accelerators
    # ---------------------------------------
    # TODO: We need to improve this when Xyi is back
    # refactor the accelerator and XDMA generation
    # but the idea is that it needs to come from the
    # configuration file only
    if args.sw_only == "true":
        # SW-only build: still regenerate the xDMA SW header (cheap, no RTL) so
        # it tracks the active cfg, then skip the RTL-only accelerator /
        # sparse-interconnect generation.
        generate_xdma(cfg, cfg_cores, num_cores, args)
        print("Skipping accelerator / sparse-interconnect generation (sw_only)")
        return

    # The RTL a snax-forge bundle brings, after its accelerator's own files above
    write_snax_forge_f(cfg_cores, args.cfg_path, args.gen_path)

    print("------------------------------------------------")
    print("    Generate SNAX Chisel Accelerators")
    print("------------------------------------------------")
    for i in range(len(acc_cfgs)):
        chisel_acc_path = args.chisel_path + "../chisel_acc"
        rtl_target_path = args.gen_path + acc_cfgs[i]["snax_acc_name"] + "/"

        if acc_cfgs[i]["snax_acc_name"] == "snax_streamer_gemmX":
            if not (
                "snax_gemmx_tile_size" in acc_cfgs[i]
                and "snax_gemmx_mesh_row" in acc_cfgs[i]
                and "snax_gemmx_mesh_col" in acc_cfgs[i]
                and "snax_gemmx_serial_c32_d32_width" in acc_cfgs[i]
                and "snax_gemmx_serial_d8_width" in acc_cfgs[i]
                and "with_pipeline" in acc_cfgs[i]
            ):
                raise ValueError(
                    "Missing gemmX configuration. \n"
                    "Please set snax_gemmx_mesh_row, snax_gemmx_mesh_col, "
                    "snax_gemmx_tile_size, snax_gemmx_serial_c32_d32_width, "
                    "snax_gemmx_serial_d8_width, with_pipeline"
                )
            gen_chisel_file(
                chisel_path=chisel_acc_path,
                chisel_param="snax_acc.gemmx.BlockGemmRescaleSIMDGen "
                + " --meshRow "
                + str(acc_cfgs[i]["snax_gemmx_mesh_row"])
                + " --meshCol "
                + str(acc_cfgs[i]["snax_gemmx_mesh_col"])
                + " --tileSize "
                + str(acc_cfgs[i]["snax_gemmx_tile_size"])
                + " --serialC32D32Width "
                + str(acc_cfgs[i]["snax_gemmx_serial_c32_d32_width"])
                + " --serialD8Width "
                + str(acc_cfgs[i]["snax_gemmx_serial_d8_width"])
                + " --withPipeline "
                + str(acc_cfgs[i]["with_pipeline"]),
                gen_path=rtl_target_path,
            )
        elif acc_cfgs[i]["snax_acc_name"] == "snax_versacore":
            snax_versacore_cfg = acc_cfgs[i]
            gen_chisel_file(
                chisel_path=chisel_acc_path,
                chisel_param="snax_acc.versacore.VersaCoreGen"
                + " --versacoreCfg "
                + hjson.dumpsJSON(
                    obj=snax_versacore_cfg, separators=(",", ":")
                ).replace(" ", ""),
                gen_path=" --hw-target-dir " + rtl_target_path,
            )
        elif acc_cfgs[i]["snax_acc_name"] == "snax_data_reshuffler":
            gen_chisel_file(
                chisel_path=chisel_acc_path,
                chisel_param="snax_acc.reshuffle.Reshuffler",
                gen_path=rtl_target_path,
            )
        else:
            print("Nothing to generate ")

    # Generate xdma for the whole cluster (RTL + SW header; see generate_xdma).
    generate_xdma(cfg, cfg_cores, num_cores, args)

    # ---------------------------------------
    # Generating Sparse Interconnect
    # ---------------------------------------
    if (
        "sparse_interconnect" in cfg["cluster"]["tcdm"]
        and cfg["cluster"]["tcdm"]["sparse_interconnect"]
    ):
        print("------------------------------------------------")
        print("    Generating Sparse Interconnect")
        print("------------------------------------------------")

        sparse_config = []
        # Calculate params for the tcdm
        narrow_ports = 0
        for i in range(num_cores):
            if "snax_acc_cfg" in cfg_cores[i]:
                for acc in cfg_cores[i]["snax_acc_cfg"]:
                    assert (
                        "snax_tcdm_ports" in acc
                    ), "Please specify snax_tcdm_ports in the accelerator configuration"
                    narrow_ports += int(acc["snax_tcdm_ports"])
                    if "sparse_interconnect_config" in acc:
                        sparse_config.extend(acc["sparse_interconnect_config"])
                    else:
                        sparse_config.append((int(acc["snax_tcdm_ports"]), 1))
            if "snax_xdma_cfg" in cfg_cores[i]:
                narrow_ports += 16
                sparse_config.append((16, 1))
        # then come the cores
        for i in range(num_cores):
            narrow_ports += 1  # core connection (no ssr assumed)
            sparse_config.append((1, 1))
        # finally, the AXI connection
        narrow_ports += 1
        sparse_config.append((1, 1))
        cfg["cluster"]["sparse_interconnect_cfg"] = {}
        cfg["cluster"]["sparse_interconnect_cfg"]["NumInp"] = narrow_ports
        cfg["cluster"]["sparse_interconnect_cfg"]["NumOut"] = int(
            cfg["cluster"]["tcdm"]["banks"]
        )
        cfg["cluster"]["sparse_interconnect_cfg"]["sparse_config"] = json.dumps(
            sparse_config
        )
        # Width of the cluster's tcdm_user_t (snitch_cluster.sv): core_id of
        # cf_math_pkg::idx_width(NrCores) bits, NrCores over all hives as
        # clustergen counts them, then is_core and tcdm_priority (1 bit each).
        # The wrapper checks it against $bits of the user field.
        nr_cores = sum(len(hive["cores"]) for hive in cfg["cluster"]["hives"])
        core_id_width = max(1, (nr_cores - 1).bit_length())
        cfg["cluster"]["sparse_interconnect_cfg"]["UserWidth"] = core_id_width + 2

        tpl_rtl_wrapper_file = args.tpl_path + "sparse_interconnect_wrapper.sv.tpl"

        tpl_rtl_wrapper = get_template(tpl_rtl_wrapper_file)

        gen_file(
            cfg=cfg["cluster"],
            tpl=tpl_rtl_wrapper,
            target_path=args.gen_path,
            file_name="sparse_interconnect_wrapper.sv",
        )

        tcdm_depth = (
            cfg["cluster"]["tcdm"]["size"]
            * 1024
            // cfg["cluster"]["tcdm"]["banks"]
            // 8
        )

        tcdm_num_banks = cfg["cluster"]["tcdm"]["banks"]
        tcdm_data_width = cfg["cluster"]["data_width"]

        tcdm_addr_width = tcdm_num_banks * tcdm_depth * (tcdm_data_width // 8)

        # memory address width
        memory_addr_width = int(math.log2(tcdm_depth))
        # tcdm request address width
        tcdm_addr_width = int(math.log2(tcdm_addr_width))

        gen_chisel_file(
            chisel_path=args.chisel_path,
            chisel_param="snax.sparse_interconnect.SparseInterconnectGen"
            + " --NumInp "
            + str(cfg["cluster"]["sparse_interconnect_cfg"]["NumInp"])
            + " --NumOut "
            + str(cfg["cluster"]["sparse_interconnect_cfg"]["NumOut"])
            + " --memAddrWidth "
            + str(memory_addr_width)
            + " --tcdmAddrWidth "
            + str(tcdm_addr_width)
            + " --dataWidth "
            + str(cfg["cluster"]["data_width"])
            + " --strbWidth "
            + str(int(cfg["cluster"]["data_width"] / 8))
            + " --priorityWidth "
            + str(1)
            + " --userWidth "
            + str(cfg["cluster"]["sparse_interconnect_cfg"]["UserWidth"])
            + " --sparseConfig "
            + f"\"{cfg['cluster']['sparse_interconnect_cfg']['sparse_config']}\""
            + " --hw-target-dir "
            + str(args.gen_path),
            gen_path="",
        )

    # ---------------------------------------
    # Generation of testharness
    # ---------------------------------------
    cluster_schema_path = "../../docs/schema/snitch_cluster.schema.json"
    harness_cfg = read_schema(cluster_schema_path)

    if "enable_debug" not in cfg["cluster"]:
        cfg["cluster"]["enable_debug"] = harness_cfg["properties"]["enable_debug"][
            "default"
        ]

    if "iso_crossings" not in cfg["cluster"]["timing"]:
        cfg["cluster"]["timing"]["iso_crossings"] = harness_cfg["properties"]["timing"][
            "properties"
        ]["iso_crossings"][
            "default"
        ]  # noqa: E501

    if "sram_cfg_expose" not in cfg["cluster"]:
        cfg["cluster"]["sram_cfg_expose"] = harness_cfg["properties"][
            "sram_cfg_expose"
        ]["default"]

    test_target_path = args.test_path
    file_name = "testharness.sv"
    tpl_testharness_file = args.tpl_path + "testharness.sv.tpl"  # noqa: E501
    tpl_testharness = get_template(tpl_testharness_file)
    gen_file(
        cfg=cfg,
        tpl=tpl_testharness,
        target_path=test_target_path,
        file_name=file_name,
    )
    print("Testharness generation done!")


if __name__ == "__main__":
    main()
