# ============================================================
# DE10-Lite YOLOv8 Mode-B Board Timing Constraints
#
#   CLOCK_50 = 50 MHz board oscillator -> PLL -> 100 MHz core
#   SPI_SCLK = Raspberry Pi SPI clock, SCLK-clocked slave
#              (RX on posedge, TX on negedge), target 30 MHz
#
# Previous versions:
#   Yolov8_dual_edge_backup.sdc      (first dual-edge version)
#   SPI/backup_oversampled_8mhz/     (oversampled 8 MHz version)
# ============================================================


# ------------------------------------------------------------
# 1. Clocks
# ------------------------------------------------------------

create_clock -name CLOCK_50 -period 20.000 [get_ports {CLOCK_50}]

# 30 MHz target (33.333 ns). If timing fails here, the Timing
# Analyzer Fmax for SPI_SCLK is the real SPI limit.
create_clock -name SPI_SCLK -period 33.333 [get_ports {SPI_SCLK}]

derive_pll_clocks
derive_clock_uncertainty


# ------------------------------------------------------------
# 2. SPI_SCLK is asynchronous to the core clocks.
#
# Every crossing is a byte-level toggle handshake with 2-3 FF
# synchronisers; the data registers are stable for >= 1 SCLK
# period whenever they are sampled.
# ------------------------------------------------------------

set_clock_groups -asynchronous -group [get_clocks {SPI_SCLK}]


# ------------------------------------------------------------
# 3. SPI I/O timing (SPI mode 0)
#
# MOSI: the Pi changes it on the SCLK falling edge; the FPGA
#       samples it on the rising edge (half period later).
# MISO: the FPGA changes it on the falling edge; the Pi samples
#       it on the next rising edge (half period later).
#
# Board / Pi budget, a few ns each way for jumper wires
# (~10 cm) plus Pi output delay / input setup.
# ------------------------------------------------------------

set_input_delay  -clock SPI_SCLK -clock_fall -max 6.0 [get_ports {SPI_MOSI}]
set_input_delay  -clock SPI_SCLK -clock_fall -min 0.0 [get_ports {SPI_MOSI}]

set_output_delay -clock SPI_SCLK -max 6.0 [get_ports {SPI_MISO}]
set_output_delay -clock SPI_SCLK -min 0.0 [get_ports {SPI_MISO}]


# ------------------------------------------------------------
# 4. Asynchronous control / human-speed I/O
#
# SPI_CS_N: asynchronous reset of the per-transaction SPI
#           counters, synchronised into clk_100, and gates MISO.
#           The Pi asserts it long before the first SCLK edge.
# ------------------------------------------------------------

set_false_path -from [get_ports {SPI_CS_N}]
set_false_path -from [get_ports {RESET_N}]
set_false_path -to   [get_ports {RESULT_READY}]
set_false_path -to   [get_ports {LEDR[*]}]
