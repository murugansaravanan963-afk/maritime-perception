# Mode B over SPI: Raspberry Pi 5 <-> DE10-Lite

SPI mode 0 on `/dev/spidev0.0` at 20 MHz, RESULT_READY on GPIO25, exact-length reads.

| File | Purpose |
|---|---|
| `fpga_spi_test.py` | Byte-exact regression with `regression_packet.bin` (the 86-byte ModelSim input) |
| `fpga_power_test.py` | 60 s back-to-back Mode B load with every reply checked (115,275 frames, 0 errors), and board power with a USB meter |
| `mode_b_protocol.py` | Packet / reply format with `ReadyPin` (RESULT_READY) support |
| `golden_model.py` | Bit-exact software reference (same as `../golden_model.py`) |

Test vectors: download
[maritime6_test_vectors.zip](https://github.com/murugansaravanan963-afk/maritime-perception/releases/download/vectors-v1/maritime6_test_vectors.zip)
from the `vectors-v1` release and unzip it into `hailo/pi/`, so that `fpga_power_test.py` finds
`../fpga_vectors` by default.
