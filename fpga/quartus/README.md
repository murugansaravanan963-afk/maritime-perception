# Quartus project: DE10-Lite (MAX 10 10M50DAF484C7G)

Quartus Prime Lite 25.1. All source paths are relative to this folder (`../RTL_v6`, `../mode_b_v1`, `../SPI`, `../PLL`).

| File | What |
|---|---|
| `Yolov8.qpf` / `Yolov8.qsf` | project, device, source list, pin assignments |
| `Yolov8.sdc` | timing constraints: CLOCK_50 → PLL 100 MHz core; SPI_SCLK constrained at 30 MHz |
| `output_files/Yolov8.sof` | final bitstream used for the paper (build of 2026-11-11) |

## Program the board (no compilation needed)

Quartus Programmer → Hardware Setup → USB-Blaster → Mode JTAG → Add File → `output_files/Yolov8.sof` → Start.
The `.sof` lives in SRAM and is lost at power-off; program it again after every power cycle.

## Rebuild

Open `Yolov8.qpf` → Processing → Start Compilation (about 15 min).

- Fitter report: resources (Tables 2–3 of the paper).
- Timing Analyzer, Slow 85 °C model: Fmax and slack for the core clock and `SPI_SCLK` (Table 4).

## Pins (JP1 header)

| Signal | FPGA pin | JP1 pin | Raspberry Pi 5 |
|---|---|---|---|
| SPI_SCLK | PIN_V10 | 1 | GPIO11, pin 23 |
| SPI_CS_N | PIN_W10 | 2 | GPIO8 (CE0), pin 24 |
| SPI_MOSI | PIN_V9 | 3 | GPIO10, pin 19 |
| SPI_MISO | PIN_W9 | 4 | GPIO9, pin 21 |
| RESULT_READY | PIN_V8 | 5 | GPIO25, pin 22 |
| GND | – | 12 / 30 | pin 20 / 25 |

All I/O is 3.3-V LVTTL. KEY0 (PIN_B8) is the active-low reset. LEDR[3:0] are sticky TX-path debug flags.
