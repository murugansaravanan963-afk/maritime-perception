#!/usr/bin/env python3
"""
DE10-Lite YOLOv8 Mode-B hardware byte-exact regression harness.

This script deliberately loads the exact validated 86-byte ModelSim input
from regression_packet.bin instead of inventing a replacement packet.

SPI protocol used here:
  1. Input packet is sent in one SPI transaction.
  2. Wait for FPGA processing.
  3. Result is read in a separate SPI transaction.
  4. First returned byte is the prefetch/dummy byte.
  5. Next 26 bytes are compared byte-for-byte with the ModelSim golden output,
     except bytes 4-7 (cycles_first_byte_to_done: depends on SPI speed; the golden
     was captured at 50 MHz SPI) and bytes 24-25 (CRC16, which covers bytes 4-7).
     The received CRC16 is checked by recomputing it over bytes 0-23 instead.

Default bus/device: SPI0 CE0 -> /dev/spidev0.0
Mode: SPI mode 0, MSB first.
"""

import argparse
import pathlib
import sys
import time

try:
    import spidev
except ImportError:
    print("ERROR: Python module 'spidev' is not installed.")
    print("Install it with: python3 -m pip install spidev")
    sys.exit(2)


EXPECTED_INPUT_BYTES = 86
EXPECTED_INPUT_CRC16 = 0x09DE
RESULT_BYTES = 26

GOLDEN_RESULT = bytes.fromhex(
    "01 00 01 01 00 00 05 89 "
    "00 00 00 59 00 00 00 00 "
    "05 A5 05 A5 00 C8 00 00 "
    "34 E4"
)


TIMING_BYTES = {4, 5, 6, 7}   # cycles_first_byte_to_done (depends on SPI speed)
CRC_BYTES = {24, 25}          # CRC16 over bytes 0-23, so it changes with the timing bytes
FPGA_CLK_MHZ = 100            # DE10-Lite core clock (clk_100)


def crc16_ccitt(data, crc=0xFFFF):
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def hex_line(data: bytes) -> str:
    return " ".join(f"{b:02X}" for b in data)


def load_regression_packet(path: pathlib.Path) -> bytes:
    if not path.exists():
        print(f"ERROR: {path} was not found.")
        print()
        print("The exact validated ModelSim input packet is required.")
        print(f"Create {path.name} from the same 86 input bytes used by")
        print("tb_de10_lite_yolov8_spi.sv (validated case CRC16 = 0x09DE).")
        print("Do not replace it with invented data for the byte-exact test.")
        sys.exit(2)

    data = path.read_bytes()
    if len(data) != EXPECTED_INPUT_BYTES:
        print(
            f"ERROR: {path} has {len(data)} bytes; "
            f"expected exactly {EXPECTED_INPUT_BYTES}."
        )
        sys.exit(2)

    return data


def compare_result(received: bytes) -> list:
    mismatches = []
    print("\nBYTE-EXACT COMPARISON (timing + CRC bytes excluded)")
    print("=" * 60)

    for i, (gold, got) in enumerate(zip(GOLDEN_RESULT, received)):
        if i in TIMING_BYTES or i in CRC_BYTES:
            print(f"[SKIP    ] byte[{i:02d}] = 0x{got:02X}  (timing/CRC field)")
        elif gold == got:
            print(f"[MATCH   ] byte[{i:02d}] = 0x{got:02X}")
        else:
            mismatches.append(i)
            print(
                f"[MISMATCH] byte[{i:02d}] "
                f"GOLDEN=0x{gold:02X} FPGA=0x{got:02X}"
            )

    return mismatches


def main() -> int:
    parser = argparse.ArgumentParser(
        description="DE10-Lite YOLOv8 SPI hardware regression"
    )
    parser.add_argument("--bus", type=int, default=0, help="SPI bus (default: 0)")
    parser.add_argument("--device", type=int, default=0, help="SPI CE device (default: 0)")
    parser.add_argument(
        "--speed",
        type=int,
        default=1_000_000,
        help="SPI speed in Hz (default: 1000000)",
    )
    parser.add_argument(
        "--packet",
        type=pathlib.Path,
        default=pathlib.Path(__file__).with_name("regression_packet.bin"),
        help="Path to exact 86-byte regression packet",
    )
    parser.add_argument(
        "--wait-us",
        type=int,
        default=1000,
        help="Delay between input transaction and result read, in microseconds (default: 1000)",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="Send the packet this many times in a row, without reset (default: 1)",
    )
    parser.add_argument(
        "--ready-gpio",
        type=int,
        default=None,
        help="Pi GPIO (BCM) wired to FPGA RESULT_READY (JP1 pin 5): wait for it instead of --wait-us",
    )
    parser.add_argument(
        "--ready-timeout-ms",
        type=float,
        default=100.0,
        help="Max wait for RESULT_READY (default: 100 ms)",
    )
    args = parser.parse_args()

    packet = load_regression_packet(args.packet)

    print("=" * 60)
    print("DE10-LITE YOLOV8 MODE-B HARDWARE REGRESSION")
    print("=" * 60)
    print(f"SPI device          : /dev/spidev{args.bus}.{args.device}")
    print(f"SPI mode            : 0")
    print(f"SPI speed           : {args.speed / 1e6:.3f} MHz")
    print(f"Input packet bytes  : {len(packet)}")
    print(f"Validated TB CRC16  : 0x{EXPECTED_INPUT_CRC16:04X}")
    print(f"Result bytes        : {RESULT_BYTES}")
    print(f"Post-write wait     : " + (f"RESULT_READY on GPIO{args.ready_gpio}" if args.ready_gpio is not None else f"{args.wait_us} us"))
    print(f"Repeats (no reset)  : {args.repeat}")
    print("=" * 60)

    ready = None
    if args.ready_gpio is not None:
        from mode_b_protocol import ReadyPin
        ready = ReadyPin(args.ready_gpio)

    spi = spidev.SpiDev()
    passed = 0
    try:
        spi.open(args.bus, args.device)
        spi.mode = 0
        spi.max_speed_hz = args.speed
        spi.bits_per_word = 8
        spi.lsbfirst = False

        for run in range(1, args.repeat + 1):
            ok = run_once(spi, packet, args, ready, run)
            passed += ok
    except PermissionError:
        print("ERROR: Permission denied opening SPI device.")
        print("Try running with sudo, or check SPI device permissions.")
        return 2
    except FileNotFoundError:
        print(f"ERROR: /dev/spidev{args.bus}.{args.device} does not exist.")
        print("Enable SPI in Raspberry Pi OS and reboot if necessary.")
        return 2
    finally:
        try:
            spi.close()
        except Exception:
            pass
        if ready is not None:
            ready.close()

    if args.repeat > 1:
        print(f"\n{passed}/{args.repeat} runs passed (no reset between runs)")
    if passed == args.repeat:
        print("\n*** HARDWARE REGRESSION PASSED ***")
        return 0

    print("\n*** HARDWARE REGRESSION FAILED ***")
    print("If 1 MHz fails, check wiring/mode/CS/GND/packet before changing FPGA RTL.")
    return 1


def run_once(spi, packet, args, ready, run) -> bool:
    """One write + wait + read + check. Returns True on PASS."""
    if ready is not None and ready.high():
        print(f"\nRUN {run}: WARNING RESULT_READY is already high before the write (an old reply is pending)")

    # Transaction 1: Pi -> FPGA input packet. xfer2 keeps CE asserted for the whole packet.
    t0 = time.perf_counter_ns()
    spi.xfer2(list(packet))
    t1 = time.perf_counter_ns()

    # Wait for the result: RESULT_READY if wired, else a fixed sleep.
    timed_out = False
    if ready is not None:
        try:
            ready.wait(args.ready_timeout_ms / 1000.0)
        except TimeoutError as e:
            timed_out = True
            print(f"\nRUN {run}: {e}")
    else:
        time.sleep(args.wait_us / 1_000_000.0)
    t2 = time.perf_counter_ns()

    # Transaction 2: read one dummy/prefetch byte + 26 result bytes (always read once after a write).
    raw = bytes(spi.xfer2([0x00] * (1 + RESULT_BYTES)))
    t3 = time.perf_counter_ns()

    dummy = raw[0]
    result = raw[1:]

    print(f"\nTRANSACTION RESULTS (run {run})")
    print("=" * 60)
    print(f"Input transfer time : {(t1 - t0) / 1000.0:.1f} us")
    print(f"Effective SPI clock : {len(packet) * 8 / ((t1 - t0) / 1000.0):.2f} MHz  (packet bits / write time; requested {args.speed / 1e6:g} MHz)")
    if ready is not None:
        print(f"Wait for READY      : {(t2 - t1) / 1000.0:.1f} us")
        print(f"Result read time    : {(t3 - t2) / 1000.0:.1f} us")
        print(f"Total (write+wait+read): {(t3 - t0) / 1000.0:.1f} us  (true end-to-end for this packet)")
    else:
        print(f"Total test time     : {(t3 - t0) / 1000.0:.1f} us  (includes the {args.wait_us} us wait: NOT end-to-end latency)")
    print(f"Prefetch dummy      : 0x{dummy:02X}")
    print(f"FPGA result         : {hex_line(result)}")
    print(f"Golden result       : {hex_line(GOLDEN_RESULT)}")

    if len(result) != RESULT_BYTES:
        print(f"\nFAIL: received {len(result)} result bytes, expected {RESULT_BYTES}.")
        return False

    mismatches = compare_result(result)

    print(f"\nREGRESSION SUMMARY (run {run})")
    print("=" * 60)
    print(f"Expected bytes      : {RESULT_BYTES}")
    print(f"Received bytes      : {len(result)}")
    crc_calc = crc16_ccitt(result[0:24])
    crc_rx = (result[24] << 8) | result[25]
    crc_ok = crc_calc == crc_rx
    first_to_done = int.from_bytes(result[4:8], "big")
    last_to_done = int.from_bytes(result[8:12], "big")

    print(f"Content mismatches  : {len(mismatches)}" + (f"  (bytes {mismatches})" if mismatches else ""))
    print(f"CRC16               : calc=0x{crc_calc:04X} rx=0x{crc_rx:04X} -> {'OK' if crc_ok else 'BAD'}")
    print(f"FPGA first->done    : {first_to_done} cycles = {first_to_done / FPGA_CLK_MHZ:.2f} us (includes SPI input transfer)")
    print(f"FPGA compute        : {last_to_done} cycles = {last_to_done / FPGA_CLK_MHZ:.2f} us (last input byte -> done)")
    ok = not mismatches and crc_ok and not timed_out
    print(f"Run {run}             : {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    raise SystemExit(main())
