#include "Max7219.hpp"

#include <cstring>
#include <fcntl.h>
#include <linux/spi/spidev.h>
#include <stdexcept>
#include <sys/ioctl.h>
#include <unistd.h>

namespace {
// Internal MAX7219 control and digit register addresses (4-bit address in lower nibble of D11..D8)
constexpr uint8_t REG_DIGIT_0      = 0x01; // Digit 0 data register (digits 0..7 map to 0x01..0x08)
constexpr uint8_t REG_DECODE_MODE  = 0x09; // BCD vs. raw no-decode segment mode register
constexpr uint8_t REG_INTENSITY    = 0x0A; // PWM display brightness register (0x00..0x0F)
constexpr uint8_t REG_SCAN_LIMIT   = 0x0B; // Active multiplexed digit count register (0x00..0x07 -> 1..8 digits)
constexpr uint8_t REG_SHUTDOWN     = 0x0C; // Power control: 0x00 = shutdown, 0x01 = normal operation
constexpr uint8_t REG_DISPLAY_TEST = 0x0F; // Lamp test: 0x00 = normal, 0x01 = all segments forced on

// MAX7219 no-decode segment bit mapping: bit7=DP, bit6=A, bit5=B, bit4=C, bit3=D, bit2=E, bit1=F, bit0=G
constexpr uint8_t DIGIT_MAP[10] = {
    0x7E, // 0: 0b01111110 (A, B, C, D, E, F)
    0x30, // 1: 0b00110000 (B, C)
    0x6D, // 2: 0b01101101 (A, B, D, E, G)
    0x79, // 3: 0b01111001 (A, B, C, D, G)
    0x33, // 4: 0b00110011 (B, C, F, G)
    0x5B, // 5: 0b01011011 (A, C, D, F, G)
    0x5F, // 6: 0b01011111 (A, C, D, E, F, G)
    0x70, // 7: 0b01110000 (A, B, C)
    0x7F, // 8: 0b01111111 (A, B, C, D, E, F, G)
    0x7B  // 9: 0b01111011 (A, B, C, D, F, G)
};

constexpr uint8_t CHAR_DASH  = 0x01; // Segment G only ('-')
constexpr uint8_t CHAR_BLANK = 0x00; // All segments off
} // namespace

/**
 * @brief Opens the Linux SPI device, configures Mode 0 / 8-bit transfers, and initializes the MAX7219.
 *
 * Initialization sequence configures raw segment control across all 8 digits, blanks any
 * power-on garbage in digit SRAM, sets moderate brightness, and exits shutdown mode.
 *
 * @param device_path Linux `spidev` character device path (e.g., `"/dev/spidev0.0"`).
 * @param speed_hz    SPI clock rate in Hz (MAX7219 rated up to 10 MHz).
 *
 * @pre Device node exists and calling process has read/write access.
 * @post Display is active, blanked, and ready to accept digit updates.
 * @throws std::runtime_error on `open()`, SPI configuration `ioctl()`, or register write failure.
 *
 * @note If `ioctl()` fails, `fd_` is closed before throwing. If a `writeRegister()` call throws
 *       later in construction, `~Max7219()` will not run for the partially constructed object.
 */
Max7219::Max7219(const std::string& device_path, uint32_t speed_hz)
    : speed_hz_(speed_hz) {
    // Open spidev device in read/write mode (required by SPI_IOC_MESSAGE ioctl)
    fd_ = ::open(device_path.c_str(), O_RDWR);
    if (fd_ < 0) {
        throw std::runtime_error("Failed to open SPI device: " + device_path);
    }

    // MAX7219 clocks data on rising SCLK edge with idle-low clock (SPI Mode 0) in 8-bit words
    uint8_t mode = SPI_MODE_0;
    uint8_t bits = 8;

    // Configure SPI bus parameters; close fd_ explicitly on failure since destructor will not run
    if (::ioctl(fd_, SPI_IOC_WR_MODE, &mode) < 0 ||
        ::ioctl(fd_, SPI_IOC_WR_BITS_PER_WORD, &bits) < 0 ||
        ::ioctl(fd_, SPI_IOC_WR_MAX_SPEED_HZ, &speed_hz_) < 0) {
        ::close(fd_);
        throw std::runtime_error("Failed to configure SPI parameters on " + device_path);
    }

    // Standard MAX7219 startup register configuration sequence
    writeRegister(REG_DISPLAY_TEST, 0x00); // Ensure normal display mode (disable lamp test)
    writeRegister(REG_DECODE_MODE, 0x00);  // Use raw per-segment bitmasks on all digits (no BCD decode)
    writeRegister(REG_SCAN_LIMIT, 0x07);   // Enable scanning for all 8 digits (0..7) so clear() blanks all
    setIntensity(0x05);                    // Medium PWM brightness (5/15 -> 11/32 duty cycle)
    clear();                               // Clear random power-up state from all 8 digit registers
    writeRegister(REG_SHUTDOWN, 0x01);     // Exit shutdown and power on display drivers
}

/**
 * @brief Blanks the display, places the MAX7219 into shutdown mode, and closes the SPI descriptor.
 *
 * @post Hardware LEDs are turned off and `fd_` is closed (if `fd_ >= 0`).
 */
Max7219::~Max7219() {
    if (fd_ >= 0) {
        try {
            // Blank digits and enter low-power shutdown before releasing the SPI handle
            clear();
            writeRegister(REG_SHUTDOWN, 0x00);
        } catch (...) {
            // Suppress exceptions so destructor remains noexcept during stack unwinding
        }
        ::close(fd_);
    }
}

/**
 * @brief Sends a 2-byte `[reg, data]` SPI register write transaction to the MAX7219.
 *
 * The MAX7219 expects a 16-bit serial word `[D15..D8 = register, D7..D0 = data]` while CS is low,
 * latching the command into internal registers on the rising edge of CS at transfer completion.
 *
 * @param reg  Target register address (`0x00`..`0x0F`).
 * @param data 8-bit register payload.
 *
 * @pre `fd_ >= 0` is an open, configured `spidev` file descriptor.
 * @throws std::runtime_error if the kernel `SPI_IOC_MESSAGE(1)` ioctl returns `< 0`.
 */
void Max7219::writeRegister(uint8_t reg, uint8_t data) {
    // Pack 16-bit MAX7219 frame MSB-first: register byte followed by data byte
    uint8_t tx_buf[2] = {reg, data};

    // Zero-initialize entire spi_ioc_transfer struct so unused fields (cs_change, delay, pad) are 0
    struct spi_ioc_transfer tr{};
    // Linux spidev stores tx_buf as a 64-bit integer address (__u64)
    tr.tx_buf = reinterpret_cast<unsigned long>(tx_buf);
    tr.rx_buf = 0; // Write-only transfer; MAX7219 DOUT is ignored
    tr.len = 2;    // Assert CS for both bytes so MAX7219 latches the full 16-bit word on CS rising edge
    tr.speed_hz = speed_hz_;
    tr.bits_per_word = 8;

    if (::ioctl(fd_, SPI_IOC_MESSAGE(1), &tr) < 0) {
        throw std::runtime_error("SPI transfer failed");
    }
}

/**
 * @brief Displays a decimal digit (`0`-`9`) on Digit 0, or a dash if out of range.
 *
 * @param number Digit in `[0, 9]`; values `< 0` or `> 9` trigger `showDash()` to avoid
 *               out-of-bounds indexing into `DIGIT_MAP`.
 * @throws std::runtime_error if the SPI transfer fails.
 */
void Max7219::showDigit(int number) {
    // Bounds-check against DIGIT_MAP[10] and show '-' for invalid/sentinel finger counts
    if (number < 0 || number > 9) {
        showDash();
        return;
    }
    writeRegister(REG_DIGIT_0, DIGIT_MAP[number]);
}

/**
 * @brief Lights only segment G (`'-'`) on Digit 0 to indicate no hand is currently detected.
 *
 * @throws std::runtime_error if the SPI transfer fails.
 */
void Max7219::showDash() {
    writeRegister(REG_DIGIT_0, CHAR_DASH);
}

/**
 * @brief Writes `CHAR_BLANK` (`0x00`) to all 8 digit registers (`0x01`..`0x08`).
 *
 * @throws std::runtime_error if any SPI register write fails.
 */
void Max7219::clear() {
    // MAX7219 digit registers are addressed 1-based from 0x01 (Digit 0) through 0x08 (Digit 7)
    for (uint8_t digit = 1; digit <= 8; ++digit) {
        writeRegister(digit, CHAR_BLANK);
    }
}

/**
 * @brief Updates the MAX7219 internal PWM intensity register (`REG_INTENSITY`).
 *
 * @param intensity Desired 4-bit brightness level (`0x00` min to `0x0F` max); clamped to `0x0F`.
 * @throws std::runtime_error if the SPI transfer fails.
 */
void Max7219::setIntensity(uint8_t intensity) {
    // Clamp to 4-bit hardware range [0x00, 0x0F] (upper 4 bits are ignored/don't-care on MAX7219)
    if (intensity > 0x0F) {
        intensity = 0x0F;
    }
    writeRegister(REG_INTENSITY, intensity);
}